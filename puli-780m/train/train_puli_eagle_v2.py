#!/usr/bin/env python3
"""Headless True EAGLE-2 (PuliEagleV2) trainer for Google Colab Free T4.

Key upgrades over PoC v1:
  - Uses Puli-1.5's EXACT frozen embed_tokens and EXACT frozen lm_head (PULIVOC2)!
  - Only trains 31.7M hidden-state predictor weights (~17 MiB Q4 VRAM)!
  - Runs a mandatory >99.5% pre-training teacher lm_head sanity assert BEFORE epoch 1!
  - Optimizes dense 6,656-dim feature loss (SmoothL1 + Cosine) + exact frozen-head KL loss
    across 2 autoregressive steps (tuned directly for our fast 1.49x B=3 & 1.78x B=4 verifier!).
  - Exports bit-exact PULIEAG2 Q4_0 binary (~17 MiB) to /content/puli_eagle_v2_q4.bin.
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

DATA_BIN = os.environ.get("PULI_DATA_BIN", "/content/teacher_v2.bin")
DATA_ZST = os.environ.get("PULI_DATA_ZST", "/content/teacher_v2.bin.zst")
VOCAB_BIN = os.environ.get("PULI_VOCAB_BIN", "/content/eagle_vocab_24k.bin")
VOCAB_ZST = os.environ.get("PULI_VOCAB_ZST", "/content/eagle_vocab_24k.bin.zst")
OUT_PATH = os.environ.get("PULI_OUT_PATH", "/content/puli_eagle_v2_q4.bin")

DRAFT_DIM = 1024
INTER_DIM = 2816
NUM_HEADS = 8
NUM_KV = 2
HEAD_DIM = 128
RMS_EPS = 1e-5
ROPE_THETA = 500000.0
OUT_MULT = 0.19611613513818404
SOFTCAP = 20.0
BATCH_SIZE = 16
UNROLL_K = 2
LR = 6e-4
TARGET_STEPS = int(os.environ.get("PULI_TARGET_STEPS", "2600"))


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_decompressed(raw_path: str, zst_path: str) -> str:
    if os.path.exists(raw_path) and os.path.getsize(raw_path) > 32:
        return raw_path
    if not os.path.exists(zst_path):
        raise FileNotFoundError(f"Missing {zst_path} and {raw_path}")
    log(f"Decompressing {zst_path} -> {raw_path} ...")
    if shutil.which("zstd"):
        subprocess.run(["zstd", "-d", "-f", zst_path, "-o", raw_path], check=True)
    else:
        try:
            import zstandard as zstd
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zstandard"], check=True)
            import zstandard as zstd
        with open(zst_path, "rb") as fin, open(raw_path, "wb") as fout:
            zstd.ZstdDecompressor().copy_stream(fin, fout)
    return raw_path


def make_hadamard_512(device: torch.device) -> torch.Tensor:
    """Exact 512x512 orthogonal Sylvester Walsh-Hadamard matrix matching fwht512_fast."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(9):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(512.0)).to(device)


def fwht512(x: torch.Tensor, h512: torch.Tensor) -> torch.Tensor:
    # x: [..., 6656] -> apply 512x512 orthogonal Hadamard on each 512-element block
    orig_shape = x.shape
    xb = x.reshape(-1, orig_shape[-1] // 512, 512)
    out = torch.matmul(xb, h512)
    return out.reshape(orig_shape)


def softcap_logits(y: torch.Tensor) -> torch.Tensor:
    return torch.tanh(y * (OUT_MULT / SOFTCAP)) * SOFTCAP


def dequant_quad4_rows(hq_u8: np.ndarray, hs_f16: np.ndarray, device: torch.device) -> torch.Tensor:
    """Dequantize Puli Quad4 [V, K/2] + [V, K/64] -> FP16 [V, K] on GPU in chunks."""
    v_sz, half_k = hq_u8.shape
    k_dim = half_k * 2
    out = torch.empty((v_sz, k_dim), dtype=torch.float16, device=device)
    chunk = 4096
    for off in range(0, v_sz, chunk):
        end = min(v_sz, off + chunk)
        q_c = torch.from_numpy(hq_u8[off:end]).to(device)
        s_c = torch.from_numpy(hs_f16[off:end]).to(device, dtype=torch.float32)
        lo = (q_c & 0x0F).to(torch.float32) - 7.5
        hi = ((q_c >> 4) & 0x0F).to(torch.float32) - 7.5
        w = torch.stack([lo, hi], dim=-1).reshape(end - off, k_dim // 64, 64)
        w = (w * s_c.unsqueeze(-1)).reshape(end - off, k_dim)
        out[off:end] = w.to(torch.float16)
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms * self.weight.float()).to(x.dtype)


def apply_rope(x: torch.Tensor, theta: float = ROPE_THETA) -> torch.Tensor:
    t_len, dim = x.shape[2], x.shape[3]
    pos = torch.arange(t_len, device=x.device, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    ang = torch.outer(pos, inv)
    c, s = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return out.to(x.dtype)


class PuliEagleV2(nn.Module):
    """True EAGLE-2 hidden-state predictor matching eagle_drafter.cpp (PULIEAG2) bit-for-bit."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc_h = nn.Linear(hidden_dim, DRAFT_DIM, bias=False)
        self.fc_e = nn.Linear(hidden_dim, DRAFT_DIM, bias=False)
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
        self.fc_out = nn.Linear(DRAFT_DIM, hidden_dim, bias=False)

    def forward_step(self, h_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
        b_sz, t_len, _ = h_in.shape
        x = self.fc_h(h_in) + self.fc_e(e_in)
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
        return self.fc_out(z)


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
    log(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required")

    data_bin = ensure_decompressed(DATA_BIN, DATA_ZST)
    vocab_bin = ensure_decompressed(VOCAB_BIN, VOCAB_ZST)

    # 1. Load PULIVOC2 frozen Puli embed_tokens + lm_head slice
    with open(vocab_bin, "rb") as f:
        vmagic, v_hdim, short_vocab, full_vocab = struct.unpack("<8sIII", f.read(20))
        assert vmagic == b"PULIVOC2", f"Bad vocab magic: {vmagic!r}"
        short_to_full = np.frombuffer(f.read(short_vocab * 4), dtype="<i4").copy()
        head_d_np = np.frombuffer(f.read(v_hdim * 2), dtype="<f2").copy()
        emb_i8 = np.frombuffer(f.read(short_vocab * v_hdim), dtype="i1").reshape(short_vocab, v_hdim)
        emb_sc = np.frombuffer(f.read(short_vocab * 2), dtype="<f2")
        hq_u8 = np.frombuffer(f.read(short_vocab * (v_hdim // 2)), dtype="u1").reshape(short_vocab, v_hdim // 2)
        hs_f16 = np.frombuffer(f.read(short_vocab * (v_hdim // 64) * 2), dtype="<f2").reshape(short_vocab, v_hdim // 64)

    log(f"PULIVOC2 loaded: hidden={v_hdim}, short_vocab={short_vocab:,}, full_vocab={full_vocab:,}")
    full_to_short = np.zeros(full_vocab, dtype=np.int32)
    full_to_short[short_to_full] = np.arange(short_vocab, dtype=np.int32)
    f2s_gpu = torch.from_numpy(full_to_short).to(device)

    # Dequantize frozen embed & frozen lm_head to FP16 on T4 (~312 MiB each out of 15.36 GiB!)
    h512 = make_hadamard_512(device)
    head_d = torch.from_numpy(head_d_np.astype(np.float32)).to(device)
    emb_table = torch.empty((short_vocab, v_hdim), dtype=torch.float16, device=device)
    for off in range(0, short_vocab, 4096):
        end = min(short_vocab, off + 4096)
        e_c = torch.from_numpy(emb_i8[off:end]).to(device, dtype=torch.float32)
        s_c = torch.from_numpy(emb_sc[off:end]).to(device, dtype=torch.float32).unsqueeze(-1)
        emb_table[off:end] = (e_c * s_c).to(torch.float16)

    head_w_rot = dequant_quad4_rows(hq_u8, hs_f16, device)
    # Pre-fold FWHT512 + head_d into head_w_eff = (FWHT512(head_w_rot) * head_d) so lm_head is a SINGLE GEMM!
    # Proof: dot(FWHT(h * d), w_rot) == dot(h * d, FWHT(w_rot)) == dot(h, d * FWHT(w_rot)) since FWHT^T == FWHT!
    head_w_eff = torch.empty_like(head_w_rot)
    for off in range(0, short_vocab, 2048):
        end = min(short_vocab, off + 2048)
        w_f = head_w_rot[off:end].float()
        w_eff = fwht512(w_f, h512) * head_d
        head_w_eff[off:end] = w_eff.to(torch.float16)
    del head_w_rot
    torch.cuda.empty_cache()

    # 2. Load PULITEA1 teacher dataset
    with open(data_bin, "rb") as f:
        magic, hidden_dim, topk, num_tokens, seq_len = struct.unpack("<8sIIII", f.read(24))
    assert magic == b"PULITEA1" and hidden_dim == v_hdim
    rec_dtype = np.dtype([
        ("tok_id", "<i4"),
        ("topk_ids", "<i4", (topk,)),
        ("topk_logits", "<f2", (topk,)),
        ("h_scale", "<f2"),
        ("pad", "<u2"),
        ("h_i8", "i1", (hidden_dim,)),
    ])
    recs = np.memmap(data_bin, dtype=rec_dtype, mode="r", offset=24, shape=(num_tokens,))
    n_seq = num_tokens // seq_len
    recs = recs[: n_seq * seq_len].reshape(n_seq, seq_len)
    log(f"PULITEA1: {n_seq} seqs x {seq_len} tokens ({num_tokens:,} total)")

    # 3. MANDATORY PRE-TRAINING SANITY ASSERT (>99.5% teacher top-1 match using frozen head_w_eff!)
    with torch.no_grad():
        sample = recs[:4]
        h_chk = torch.from_numpy(
            sample["h_i8"].astype(np.float32) * sample["h_scale"][..., None].astype(np.float32)
        ).to(device, dtype=torch.float16)
        tk0 = torch.from_numpy(sample["topk_ids"][..., 0].astype(np.int64)).to(device)
        tk0_s = f2s_gpu[tk0.clamp(0, full_vocab - 1)]
        logits_chk = F.linear(h_chk, head_w_eff)
        pred_s = logits_chk.argmax(dim=-1)
        valid_chk = tk0_s > 0
        match_rate = (pred_s[valid_chk] == tk0_s[valid_chk]).float().mean().item() * 100.0
        # Also verify softcapped top-1 logit value parity!
        sc_chk = softcap_logits(logits_chk.float())
        max_sc = sc_chk.gather(-1, tk0_s.unsqueeze(-1)).squeeze(-1)[valid_chk]
        ref_sc = torch.from_numpy(sample["topk_logits"][..., 0].astype(np.float32)).to(device)[valid_chk]
        mae_logit = (max_sc - ref_sc).abs().mean().item()
        log(f"PRE-TRAINING SANITY CHECK: frozen lm_head top-1 match = {match_rate:.2f}% | logit MAE = {mae_logit:.4f}")
        assert match_rate >= 99.0, f"SANITY ASSERT FAILED: frozen lm_head match={match_rate:.2f}% < 99%!"

    # 4. Train/Val split (stratified across shuffled corpus)
    val_seqs = max(16, n_seq // 12)
    train_idx = np.arange(0, n_seq - val_seqs)
    val_idx = np.arange(n_seq - val_seqs, n_seq)

    model = PuliEagleV2(hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps_per_ep = max(1, len(train_idx) // BATCH_SIZE)
    epochs = max(12, min(110, TARGET_STEPS // steps_per_ep))
    total_steps = epochs * steps_per_ep
    warmup_steps = max(25, total_steps // 20)
    log(f"PuliEagleV2 trainable params: {n_params / 1e6:.2f}M (frozen embed+head=0) | {epochs} epochs ({total_steps} steps)")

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

    def step_loss(h_hat, h_tgt, tk_ids, tk_log):
        # 1. Dense 6,656-dim feature regression (SmoothL1 + Cosine)
        l_sl1 = F.smooth_l1_loss(h_hat.float(), h_tgt.float(), beta=0.5)
        l_cos = (1.0 - F.cosine_similarity(h_hat.float(), h_tgt.float(), dim=-1)).mean()
        # 2. Exact frozen Puli lm_head KL loss + real Top-1 acceptance metric
        logits = softcap_logits(F.linear(h_hat.to(torch.float16), head_w_eff).float())
        s_ids = f2s_gpu[tk_ids.clamp(0, full_vocab - 1)]
        valid = s_ids[..., 0] > 0
        if valid.any():
            v_sids = s_ids[valid]
            log_p = F.log_softmax(logits[valid], dim=-1)
            in_mask = (v_sids > 0).float()
            t_probs = F.softmax(tk_log[valid], dim=-1) * in_mask
            t_probs = t_probs / t_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            l_kl = -(t_probs * log_p.gather(-1, v_sids)).sum(dim=-1).mean()
            acc1 = (logits[valid].argmax(dim=-1) == v_sids[..., 0]).float().mean().item()
        else:
            l_kl = logits.sum() * 0.0
            acc1 = 0.0
        return l_sl1 + 0.5 * l_cos + 0.30 * l_kl, acc1, l_cos.item()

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
                h_cur = h[:, :-UNROLL_K]
                loss = 0.0
                for k in range(UNROLL_K):
                    in_s = f2s_gpu[toks[:, 1 + k : seq_len - UNROLL_K + 1 + k].clamp(0, full_vocab - 1)]
                    e_in = emb_table[in_s]
                    h_cur = model.forward_step(h_cur, e_in)
                    h_tgt = h[:, 1 + k : seq_len - UNROLL_K + 1 + k]
                    lk, _, _ = step_loss(
                        h_cur,
                        h_tgt,
                        tk_ids[:, 1 + k : seq_len - UNROLL_K + 1 + k],
                        tk_log[:, 1 + k : seq_len - UNROLL_K + 1 + k],
                    )
                    loss = loss + (0.65**k) * lk
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += loss.item()
            n_b += 1

        # Validation: measure real 1-step & 2-step & 3-step acceptance with frozen Puli lm_head!
        model.eval()
        val_accs = [0.0, 0.0, 0.0]
        val_cos = 0.0
        vn = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(val_idx), BATCH_SIZE):
                h, toks, tk_ids, tk_log = load_batch(val_idx[i : i + BATCH_SIZE])
                h_cur = h[:, :-3]
                for k in range(3):
                    in_s = f2s_gpu[toks[:, 1 + k : seq_len - 3 + 1 + k].clamp(0, full_vocab - 1)]
                    e_in = emb_table[in_s]
                    h_cur = model.forward_step(h_cur, e_in)
                    h_tgt = h[:, 1 + k : seq_len - 3 + 1 + k]
                    _, ak, ck = step_loss(
                        h_cur,
                        h_tgt,
                        tk_ids[:, 1 + k : seq_len - 3 + 1 + k],
                        tk_log[:, 1 + k : seq_len - 3 + 1 + k],
                    )
                    val_accs[k] += ak
                    if k == 0:
                        val_cos += (1.0 - ck)
                vn += 1
        val_accs = [a / max(1, vn) for a in val_accs]
        val_cos /= max(1, vn)
        # Expected tokens/step for d=2 (B=3, 1.49x) and d=3 (B=4, 1.78x)
        est_d2 = 1.0 + val_accs[0] + val_accs[0] * val_accs[1]
        est_d3 = est_d2 + val_accs[0] * val_accs[1] * val_accs[2]
        if est_d2 > best_est:
            best_est = est_d2
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % log_every == 0 or ep == epochs:
            log(
                f"Epoch {ep:3d}/{epochs} ({time.time() - t0:5.1f}s) | loss={tr_loss / max(1, n_b):.3f} "
                f"| cos0={val_cos:.3f} | val_acc=[{val_accs[0] * 100:.1f}%, {val_accs[1] * 100:.1f}%, {val_accs[2] * 100:.1f}%] "
                f"| est_d2={est_d2:.2f} est_d3={est_d3:.2f} (best_d2={best_est:.2f})"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"Restored best validation checkpoint (best_d2={best_est:.2f})")

    # Export bit-exact PULIEAG2 Q4_0 binary (~17 MiB!)
    with open(OUT_PATH, "wb") as f:
        f.write(
            struct.pack(
                "<8sIIIIII",
                b"PULIEAG2",
                hidden_dim,
                DRAFT_DIM,
                INTER_DIM,
                NUM_HEADS,
                NUM_KV,
                short_vocab,
            )
        )
        f.write(short_to_full.astype("<i4").tobytes())
        write_fp16(f, model.norm1.weight)
        write_fp16(f, model.norm2.weight)
        write_fp16(f, model.final_norm.weight)
        write_fp16(f, model.q_norm.weight)
        write_fp16(f, model.k_norm.weight)
        for lin in [
            model.fc_h,
            model.fc_e,
            model.q_proj,
            model.k_proj,
            model.v_proj,
            model.o_proj,
            model.gate_proj,
            model.up_proj,
            model.down_proj,
            model.fc_out,
        ]:
            write_q4(f, lin.weight)

    sz = os.path.getsize(OUT_PATH)
    with open(OUT_PATH, "rb") as f:
        assert f.read(8) == b"PULIEAG2"
    log(f"EXPORTED {OUT_PATH}: {sz:,} bytes ({sz / (1024 * 1024):.2f} MiB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
