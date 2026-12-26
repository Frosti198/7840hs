#!/usr/bin/env python3
"""Headless PuliMiniEagle trainer for Google Colab Free T4 (google-colab-cli).

Reads PULITEA1 offline teacher taps from /content/teacher_puli15.bin[.zst],
trains a 1-layer D=1024 GQA 8:2 EAGLE speculative drafter (~45M params) with
3-step unrolled KL distillation under FP16 AMP, and exports a bit-exact
PULIEAG1 Q4_0 binary (~93 MiB) to /content/puli_eagle_q4.bin.
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_BIN = os.environ.get("PULI_DATA_BIN", "/content/teacher_puli15.bin")
DATA_ZST = os.environ.get("PULI_DATA_ZST", "/content/teacher_puli15.bin.zst")
OUT_PATH = os.environ.get("PULI_OUT_PATH", "/content/puli_eagle_q4.bin")

SHORT_VOCAB = 32768
FULL_VOCAB = 202048
DRAFT_DIM = 1024
INTER_DIM = 2816
NUM_HEADS = 8
NUM_KV = 2
HEAD_DIM = 128
RMS_EPS = 1e-5
ROPE_THETA = 500000.0
BATCH_SIZE = 16
UNROLL_K = 3
LR = 5e-4
TARGET_STEPS = int(os.environ.get("PULI_TARGET_STEPS", "2500"))


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dataset() -> str:
    if os.path.exists(DATA_BIN) and os.path.getsize(DATA_BIN) > 24:
        return DATA_BIN
    if not os.path.exists(DATA_ZST):
        raise FileNotFoundError(f"Missing {DATA_ZST} and {DATA_BIN}")
    log(f"Decompressing {DATA_ZST} -> {DATA_BIN} ...")
    if shutil.which("zstd"):
        subprocess.run(["zstd", "-d", "-f", DATA_ZST, "-o", DATA_BIN], check=True)
    else:
        try:
            import zstandard as zstd
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zstandard"], check=True)
            import zstandard as zstd
        with open(DATA_ZST, "rb") as fin, open(DATA_BIN, "wb") as fout:
            zstd.ZstdDecompressor().copy_stream(fin, fout)
    return DATA_BIN


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms * self.weight.float()).to(x.dtype)


def apply_rope(x: torch.Tensor, theta: float = ROPE_THETA) -> torch.Tensor:
    # Interleaved RoPE matching eagle_kernels.hip (x[..., 0::2], x[..., 1::2])
    t_len, dim = x.shape[2], x.shape[3]
    pos = torch.arange(t_len, device=x.device, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    ang = torch.outer(pos, inv)
    c, s = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return out.to(x.dtype)


class PuliMiniEagle(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.emb_short = nn.Embedding(SHORT_VOCAB, DRAFT_DIM)
        self.fc_h = nn.Linear(hidden_dim, DRAFT_DIM, bias=False)
        self.fc_fuse = nn.Linear(DRAFT_DIM * 2, DRAFT_DIM, bias=False)
        self.norm1 = RMSNorm(DRAFT_DIM)
        self.q_proj = nn.Linear(DRAFT_DIM, NUM_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(DRAFT_DIM, NUM_KV * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(DRAFT_DIM, NUM_KV * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(NUM_HEADS * HEAD_DIM, DRAFT_DIM, bias=False)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)
        self.norm2 = RMSNorm(DRAFT_DIM)
        self.gate_proj = nn.Linear(DRAFT_DIM, INTER_DIM, bias=False)
        self.up_proj = nn.Linear(DRAFT_DIM, INTER_DIM, bias=False)
        self.down_proj = nn.Linear(INTER_DIM, DRAFT_DIM, bias=False)
        self.final_norm = RMSNorm(DRAFT_DIM)
        self.head_short = nn.Linear(DRAFT_DIM, SHORT_VOCAB, bias=False)

    def forward_layer(self, h_proj: torch.Tensor, next_tok_short: torch.Tensor):
        b_sz, t_len, _ = h_proj.shape
        e = self.emb_short(next_tok_short)
        x = self.fc_fuse(torch.cat([h_proj, e], dim=-1))
        xn = self.norm1(x)
        q = self.q_norm(self.q_proj(xn).view(b_sz, t_len, NUM_HEADS, HEAD_DIM)).transpose(1, 2)
        k = self.k_norm(self.k_proj(xn).view(b_sz, t_len, NUM_KV, HEAD_DIM)).transpose(1, 2)
        v = self.v_proj(xn).view(b_sz, t_len, NUM_KV, HEAD_DIM).transpose(1, 2)
        q, k = apply_rope(q), apply_rope(k)
        k = k.repeat_interleave(NUM_HEADS // NUM_KV, dim=1)
        v = v.repeat_interleave(NUM_HEADS // NUM_KV, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b_sz, t_len, DRAFT_DIM))
        xn2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(xn2)) * self.up_proj(xn2))
        z = self.final_norm(x)
        return z, self.head_short(z)


def write_q4(f, w_tensor: torch.Tensor) -> None:
    w = w_tensor.detach().float().cpu()
    m_rows, k_cols = w.shape
    assert k_cols % 64 == 0, f"K={k_cols} must be divisible by 64"
    wb = w.view(m_rows, k_cols // 64, 64)
    amax = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = (amax / 7.5).to(torch.float16)
    q = torch.clamp(torch.round(wb / (s.float() + 1e-12) + 7.5), 0, 15).to(torch.uint8)
    q_packed = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(m_rows, k_cols // 2).contiguous()
    f.write(q_packed.numpy().tobytes())
    f.write(s.squeeze(-1).contiguous().numpy().tobytes())


def write_fp16(f, t: torch.Tensor) -> None:
    f.write(t.detach().to(torch.float16).cpu().contiguous().numpy().tobytes())


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"Device: {device} ({gpu_name})")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required for PuliMiniEagle training")

    data_bin = ensure_dataset()
    with open(data_bin, "rb") as f:
        magic, hidden_dim, topk, num_tokens, seq_len = struct.unpack("<8sIIII", f.read(24))
    assert magic == b"PULITEA1", f"Bad magic: {magic!r}"
    log(f"PULITEA1: hidden={hidden_dim}, topk={topk}, tokens={num_tokens:,}, seq_len={seq_len}")

    rec_dtype = np.dtype([
        ("tok_id", "<i4"),
        ("topk_ids", "<i4", (topk,)),
        ("topk_logits", "<f2", (topk,)),
        ("h_scale", "<f2"),
        ("pad", "<u2"),
        ("h_i8", "i1", (hidden_dim,)),
    ])
    assert rec_dtype.itemsize == 4 + 4 * topk + 2 * topk + 4 + hidden_dim
    recs = np.memmap(data_bin, dtype=rec_dtype, mode="r", offset=24, shape=(num_tokens,))
    n_seq = num_tokens // seq_len
    recs = recs[: n_seq * seq_len].reshape(n_seq, seq_len)

    # Build 32,768 shortlist vocab reserving slot 0 exclusively for fallback token 0
    counts = np.zeros(FULL_VOCAB, dtype=np.int64)
    flat_toks = recs["tok_id"].reshape(-1)
    flat_top1 = recs["topk_ids"][..., 0].reshape(-1)
    np.add.at(counts, np.clip(flat_toks, 0, FULL_VOCAB - 1), 2)
    np.add.at(counts, np.clip(flat_top1, 0, FULL_VOCAB - 1), 3)
    must_keep = [200000, 200001, 200007, 200008, 200022, 200023, 140680, 328, 41, 1556, 2540]
    for t in must_keep:
        counts[t] = 10**12
    counts[0] = -1
    short_to_full = np.concatenate([
        np.array([0], dtype=np.int32),
        np.argsort(-counts)[: SHORT_VOCAB - 1].astype(np.int32),
    ])
    full_to_short = np.zeros(FULL_VOCAB, dtype=np.int32)
    full_to_short[short_to_full] = np.arange(SHORT_VOCAB, dtype=np.int32)
    cov = (full_to_short[np.clip(flat_top1, 0, FULL_VOCAB - 1)] > 0).mean() * 100.0
    log(f"Loaded {n_seq} seqs x {seq_len} | shortlist {SHORT_VOCAB} coverage={cov:.2f}%")

    model = PuliMiniEagle(hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"PuliMiniEagle params: {n_params / 1e6:.2f}M")

    f2s_gpu = torch.from_numpy(full_to_short).to(device)
    val_seqs = max(8, n_seq // 15)
    train_idx = np.arange(0, n_seq - val_seqs)
    val_idx = np.arange(n_seq - val_seqs, n_seq)

    steps_per_ep = max(1, len(train_idx) // BATCH_SIZE)
    epochs = max(12, min(140, TARGET_STEPS // steps_per_ep))
    total_steps = epochs * steps_per_ep
    warmup_steps = max(20, total_steps // 20)
    log(f"Schedule: {len(train_idx)} train / {len(val_idx)} val seqs | {epochs} epochs ({total_steps} steps)")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    def load_batch(idxs):
        b = recs[idxs]
        h = torch.from_numpy(
            b["h_i8"].astype(np.float32) * b["h_scale"][..., None].astype(np.float32)
        ).to(device, non_blocking=True)
        toks = torch.from_numpy(b["tok_id"].astype(np.int64)).to(device, non_blocking=True)
        tk_ids = torch.from_numpy(b["topk_ids"].astype(np.int64)).to(device, non_blocking=True)
        tk_log = torch.from_numpy(b["topk_logits"].astype(np.float32)).to(device, non_blocking=True)
        return h, toks, tk_ids, tk_log

    def compute_step_loss(logits, tk_ids, tk_log):
        s_ids = f2s_gpu[tk_ids.clamp(0, FULL_VOCAB - 1)]
        valid = s_ids[..., 0] > 0
        if not valid.any():
            return logits.sum() * 0.0, 0.0
        v_sids = s_ids[valid]
        log_p = F.log_softmax(logits[valid].float(), dim=-1)
        in_mask = (v_sids > 0).float()
        t_probs = F.softmax(tk_log[valid].float(), dim=-1) * in_mask
        t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        gathered = log_p.gather(-1, v_sids)
        kl = -(t_probs * gathered).sum(dim=-1).mean()
        acc1 = (logits[valid].argmax(dim=-1) == v_sids[..., 0]).float().mean().item()
        return kl, acc1

    t0 = time.time()
    best_est = 0.0
    best_state = None
    log_every = max(1, epochs // 20)

    for ep in range(1, epochs + 1):
        model.train()
        np.random.shuffle(train_idx)
        tr_loss, n_b = 0.0, 0
        for i in range(0, len(train_idx) - BATCH_SIZE + 1, BATCH_SIZE):
            h, toks, tk_ids, tk_log = load_batch(train_idx[i : i + BATCH_SIZE])
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z = model.fc_h(h[:, :-UNROLL_K])
                loss = 0.0
                for k in range(UNROLL_K):
                    in_tok_s = f2s_gpu[toks[:, 1 + k : seq_len - UNROLL_K + 1 + k].clamp(0, FULL_VOCAB - 1)]
                    z, logits = model.forward_layer(z, in_tok_s)
                    lk, _ = compute_step_loss(
                        logits,
                        tk_ids[:, 1 + k : seq_len - UNROLL_K + 1 + k],
                        tk_log[:, 1 + k : seq_len - UNROLL_K + 1 + k],
                    )
                    loss = loss + (0.85**k) * lk
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += loss.item()
            n_b += 1

        model.eval()
        val_accs = [0.0] * UNROLL_K
        vn = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(val_idx), BATCH_SIZE):
                h, toks, tk_ids, tk_log = load_batch(val_idx[i : i + BATCH_SIZE])
                z = model.fc_h(h[:, :-UNROLL_K])
                for k in range(UNROLL_K):
                    in_tok_s = f2s_gpu[toks[:, 1 + k : seq_len - UNROLL_K + 1 + k].clamp(0, FULL_VOCAB - 1)]
                    z, logits = model.forward_layer(z, in_tok_s)
                    _, ak = compute_step_loss(
                        logits,
                        tk_ids[:, 1 + k : seq_len - UNROLL_K + 1 + k],
                        tk_log[:, 1 + k : seq_len - UNROLL_K + 1 + k],
                    )
                    val_accs[k] += ak
                vn += 1
        val_accs = [a / max(1, vn) for a in val_accs]
        exp_tok = 1.0 + val_accs[0] + val_accs[0] * val_accs[1] + val_accs[0] * val_accs[1] * val_accs[2]
        if exp_tok > best_est:
            best_est = exp_tok
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % log_every == 0 or ep == epochs:
            log(
                f"Epoch {ep:3d}/{epochs} ({time.time() - t0:5.1f}s) | loss={tr_loss / max(1, n_b):.3f} "
                f"| val_acc=[{val_accs[0] * 100:.1f}%, {val_accs[1] * 100:.1f}%, {val_accs[2] * 100:.1f}%] "
                f"| est_tok/step={exp_tok:.2f} (best={best_est:.2f})"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"Restored best validation checkpoint (est_tok/step={best_est:.2f})")

    # Export bit-exact PULIEAG1 Q4_0 binary
    with open(OUT_PATH, "wb") as f:
        f.write(
            struct.pack(
                "<8sIIIIII",
                b"PULIEAG1",
                hidden_dim,
                DRAFT_DIM,
                INTER_DIM,
                NUM_HEADS,
                NUM_KV,
                SHORT_VOCAB,
            )
        )
        f.write(short_to_full.astype("<i4").tobytes())
        write_fp16(f, model.emb_short.weight)
        write_fp16(f, model.norm1.weight)
        write_fp16(f, model.norm2.weight)
        write_fp16(f, model.final_norm.weight)
        write_fp16(f, model.q_norm.weight)
        write_fp16(f, model.k_norm.weight)
        for lin in [
            model.fc_h,
            model.fc_fuse,
            model.q_proj,
            model.k_proj,
            model.v_proj,
            model.o_proj,
            model.gate_proj,
            model.up_proj,
            model.down_proj,
            model.head_short,
        ]:
            write_q4(f, lin.weight)

    sz_bytes = os.path.getsize(OUT_PATH)
    with open(OUT_PATH, "rb") as f:
        assert f.read(8) == b"PULIEAG1"
    log(f"EXPORTED {OUT_PATH}: {sz_bytes:,} bytes ({sz_bytes / (1024 * 1024):.2f} MiB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
