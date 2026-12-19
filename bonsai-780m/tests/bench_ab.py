#!/usr/bin/env python3
"""Gate 3: End-to-End Greedy Parity & Live A/B Benchmark (bonsai-780m vs prism-llama.cpp)."""

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

MODEL = "/home/erolox/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
BONSAI_BIN = "/home/erolox/Games/bonsai-780m/bonsai-780m"
LLAMA_BIN = "/home/erolox/bmoe-7840hs/prism-llama.cpp/build/bin/llama-cli"
LLAMA_DIR = Path(LLAMA_BIN).parent


def get_platform_profile() -> str:
    p = Path("/sys/firmware/acpi/platform_profile")
    return p.read_text().strip() if p.exists() else "unknown"


def get_binary_sizes():
    bonsai_bytes = Path(BONSAI_BIN).stat().st_size
    llama_exe = Path(LLAMA_BIN).stat().st_size
    llama_libs = sum(
        f.stat().st_size
        for f in LLAMA_DIR.glob("lib*.so*")
        if not f.is_symlink() and "server" not in f.name and "mtmd" not in f.name
    )
    return bonsai_bytes, llama_exe, llama_exe + llama_libs


def run_with_rusage(cmd, env, timeout=180):
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    out_buf, err_buf = [], []

    def _drain(pipe, buf):
        buf.append(pipe.read())
        pipe.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf))
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf))
    t_out.start()
    t_err.start()
    _, status, rusage = os.wait4(proc.pid, 0)
    t_out.join(timeout=timeout)
    t_err.join(timeout=timeout)
    wall_ms = (time.monotonic() - t0) * 1000.0
    rc = os.waitstatus_to_exitcode(status)
    return rc, out_buf[0], err_buf[0], wall_ms, rusage.ru_maxrss


def run_bonsai(prompt: str, n_tokens: int = 32, chat: bool = True, no_think: bool = True):
    cmd = [
        BONSAI_BIN,
        "-m", MODEL,
        "-p", prompt,
        "-n", str(n_tokens),
        "--temp", "0.0",
        "--ctx", "2048",
        "-v",
    ]
    if chat:
        cmd.append("--chat")
    if no_think:
        cmd.append("--no-think")
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    rc, out, err, wall_ms, rss_kb = run_with_rusage(cmd, env=env, timeout=180)

    pm = re.search(r"Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Decode:\s*([\d.]+)\s*t/s", out + "\n" + err)
    prefill_tps = float(pm.group(1)) if pm else 0.0
    decode_tps = float(pm.group(2)) if pm else 0.0

    lm = re.search(r"load[^\d]*([\d.]+)\s*(ms|s)", err, re.IGNORECASE)
    load_ms = -1.0
    if lm:
        val = float(lm.group(1))
        load_ms = val * 1000.0 if lm.group(2).lower() == "s" else val

    ptm = re.search(r"prompt_tokens\s*=\s*(\d+)", err)
    prompt_toks = int(ptm.group(1)) if ptm else -1

    gen_lines = [ln for ln in out.splitlines() if not ln.startswith("[ Prompt:")]
    gen_text = "\n".join(gen_lines).strip()

    return {
        "rc": rc,
        "text": gen_text,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "wall_ms": wall_ms,
        "load_ms": load_ms,
        "rss_mib": rss_kb / 1024.0 if rss_kb > 0 else -1.0,
        "prompt_toks": prompt_toks,
        "stderr": err,
    }


def run_llama(prompt: str, n_tokens: int = 32):
    cmd = [
        LLAMA_BIN,
        "-m", MODEL,
        "-ngl", "999",
        "-c", "2048",
        "--temp", "0.0",
        "-n", str(n_tokens),
        "-st",
        "--simple-io",
        "--reasoning-budget", "0",
        "-p", prompt,
    ]
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    rc, out, err, wall_ms, rss_kb = run_with_rusage(cmd, env=env, timeout=180)

    pm = re.search(r"Prompt:\s*([\d.,]+)\s*t/s\s*\|\s*Generation:\s*([\d.,]+)\s*t/s", out + "\n" + err)
    prefill_tps = float(pm.group(1).replace(",", ".")) if pm else 0.0
    decode_tps = float(pm.group(2).replace(",", ".")) if pm else 0.0

    gen_text = ""
    lines = out.splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("> "):
            start_idx = i + 1
    if start_idx is not None:
        buf = []
        for ln in lines[start_idx:]:
            if ln.startswith("[ Prompt:") or ln.strip() == "Exiting...":
                break
            buf.append(ln)
        gen_text = "\n".join(buf).strip()

    return {
        "rc": rc,
        "text": gen_text,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "wall_ms": wall_ms,
        "rss_mib": rss_kb / 1024.0 if rss_kb > 0 else -1.0,
        "stderr": err,
    }


def common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    profile = get_platform_profile()
    print(f"=== Gate 3: End-to-End Parity & Live A/B Benchmark ===")
    print(f"platform_profile = {profile}")
    bonsai_b, llama_exe_b, llama_tot_b = get_binary_sizes()
    print(
        f"Binary size: bonsai-780m = {bonsai_b/1024:.1f} KiB standalone | "
        f"llama-cli = {llama_exe_b/1024:.1f} KiB exe + libs = {llama_tot_b/1024/1024:.2f} MiB total\n"
    )

    # 1. Greedy Parity Tests (32 tokens)
    parity_prompts = [
        ("EN short", "Explain in two concise sentences why ternary quantization helps integrated GPUs."),
        ("RU short", "Объясни в двух коротких предложениях, зачем нужна тернарная квантизация весов нейросетей."),
    ]
    print("--- Part A: Greedy (--temp 0.0, -n 32) Parity: bonsai-780m vs prism-llama.cpp ---")
    for label, prompt in parity_prompts:
        rb = run_bonsai(prompt, n_tokens=32)
        rl = run_llama(prompt, n_tokens=32)
        pref = common_prefix_chars(rb["text"], rl["text"])
        exact = (rb["text"] == rl["text"])
        print(f"\n[{label}] exact_match={exact} (common_prefix={pref}/{min(len(rb['text']), len(rl['text']))} chars)")
        print(f"  bonsai ({rb['prefill_tps']:.2f} pp / {rb['decode_tps']:.2f} tg): {rb['text']!r}")
        print(f"  llama  ({rl['prefill_tps']:.2f} pp / {rl['decode_tps']:.2f} tg): {rl['text']!r}")

    # 2. Live A/B Benchmark: ~256-token prompt + 32-token decode
    prompt_256 = (
        "You are a systems architect analyzing a unified-memory APU (AMD Ryzen 7 7840HS with Radeon 780M "
        "RDNA 3 iGPU, 12 Compute Units, Wave32, 55 GB/s LPDDR5 bandwidth at 15W low-power TDP). "
        "The workload is a 27-billion-parameter hybrid language model (Qwen3.5-27B) quantized to PTQ1_0 "
        "(1.75 bits per weight, 28 bytes per 128 ternary weights) with 48 Gated DeltaNet linear-attention "
        "layers, 16 full grouped-query attention layers, and normalized Sylvester Walsh-Hadamard block-1024 "
        "rotations folded into every ternary weight matrix. During prefill, activations are quantized per "
        "group of 32 into INT8 and multiplied on the fly against unpacked ternary weights using RDNA 3 "
        "v_wmma_i32_16x16x16_iu8 matrix instructions without materializing any FP16 dequantized weight "
        "buffer in global memory. During single-token decode, a fused Wave32 GEMV kernel streams 28-byte "
        "PTQ1_0 blocks directly from unified memory via zero-copy hipHostRegister on the mmap'd GGUF file, "
        "eliminating RAM duplication and keeping total RSS minimal. "
        "Summarize the three primary performance bottlenecks and why zero-copy mmap plus fused WMMA improves "
        "both prefill throughput and startup latency in one concise paragraph."
    )
    print("\n--- Part B: Live A/B Benchmark (~256-tok prompt + 32-tok decode, low-power) ---")
    # Run 1 warmup + 1 measured for each, plus measure startup separately
    rb1 = run_bonsai(prompt_256, n_tokens=32)
    rl1 = run_llama(prompt_256, n_tokens=32)

    # Estimate startup overhead = wall_ms - prefill_ms - decode_ms
    # Count tokens via bonsai -v or approximate 256
    pp_toks = rb1["prompt_toks"] if rb1["prompt_toks"] > 0 else 256
    b_pp_ms = (pp_toks / rb1["prefill_tps"] * 1000.0) if rb1["prefill_tps"] > 0 else 0.0
    b_tg_ms = (32.0 / rb1["decode_tps"] * 1000.0) if rb1["decode_tps"] > 0 else 0.0
    b_start_ms = rb1["load_ms"] if rb1["load_ms"] > 0 else max(0.0, rb1["wall_ms"] - b_pp_ms - b_tg_ms)

    l_pp_ms = (pp_toks / rl1["prefill_tps"] * 1000.0) if rl1["prefill_tps"] > 0 else 0.0
    l_tg_ms = (32.0 / rl1["decode_tps"] * 1000.0) if rl1["decode_tps"] > 0 else 0.0
    l_start_ms = max(0.0, rl1["wall_ms"] - l_pp_ms - l_tg_ms)

    pref256 = common_prefix_chars(rb1["text"], rl1["text"])
    print(f"Prompt tokens (ChatML wrapped): ~{pp_toks}")
    print(f"256-tok greedy match: exact={rb1['text']==rl1['text']} (common_prefix={pref256}/{min(len(rb1['text']), len(rl1['text']))} chars)")
    print(f"  bonsai: {rb1['text']!r}")
    print(f"  llama : {rl1['text']!r}")

    print("\n=== A/B Benchmark Summary Table (low-power, 256-tok prompt + 32-tok decode) ===")
    print(f"{'Metric':<22} | {'bonsai-780m':>16} | {'prism-llama.cpp':>16}")
    print("-" * 60)
    print(f"{'Prefill (tok/s)':<22} | {rb1['prefill_tps']:>16.2f} | {rl1['prefill_tps']:>16.2f}")
    print(f"{'Decode (tok/s)':<22} | {rb1['decode_tps']:>16.2f} | {rl1['decode_tps']:>16.2f}")
    print(f"{'Startup/Load (ms)':<22} | {b_start_ms:>16.0f} | {l_start_ms:>16.0f}")
    print(f"{'Total Wall (ms)':<22} | {rb1['wall_ms']:>16.0f} | {rl1['wall_ms']:>16.0f}")
    print(f"{'Peak RSS (MiB)':<22} | {rb1['rss_mib']:>16.1f} | {rl1['rss_mib']:>16.1f}")
    print(f"{'Binary Size':<22} | {f'{bonsai_b/1024:.1f} KiB':>16} | {f'{llama_tot_b/1024/1024:.2f} MiB':>16}")


if __name__ == "__main__":
    main()
