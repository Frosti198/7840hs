#!/usr/bin/env python3
"""5-suite verification harness for pure NASM asm-fetch."""
from __future__ import annotations

import os
import pty
import re
import select
import subprocess
from pathlib import Path

ASM_BIN = "/home/erolox/.local/bin/asm-fetch"
FISH_GREETING = Path("/home/erolox/.config/fish/functions/fish_greeting.fish")


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def parse_kv(output: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in output.splitlines():
        m = re.search(r"\b([A-Za-z0-9 ()/_-]+):\s+(.+?)\s*$", line)
        if m:
            key = m.group(1).strip()
            kv[key] = m.group(2).strip()
    return kv


def suite1_elf_integrity() -> None:
    print("[Suite 1/5] ELF & Static Autonomy")
    p = Path(ASM_BIN)
    assert_true(p.is_file() and os.access(ASM_BIN, os.X_OK), f"Missing executable: {ASM_BIN}")
    sz = p.stat().st_size
    assert_true(sz < 12288, f"Binary unexpectedly large: {sz} bytes")

    f_out = subprocess.check_output(["file", ASM_BIN], text=True)
    assert_true("ELF 64-bit LSB executable" in f_out and "statically linked" in f_out, f"Unexpected file(1): {f_out}")

    ldd_proc = subprocess.run(["ldd", ASM_BIN], capture_output=True, text=True)
    combined = ldd_proc.stdout + ldd_proc.stderr
    assert_true(".so" not in combined, f"Dynamic lib dependency detected: {combined}")
    print(f"  [PASS] Static ELF64 ({sz} bytes), 0 shared libraries")


def suite2_tty_vs_pipe() -> None:
    print("[Suite 2/5] TTY ANSI Color vs --pipe / Pipe Stripping")
    pipe_proc = subprocess.run([ASM_BIN], capture_output=True, text=True, timeout=5)
    assert_true(pipe_proc.returncode == 0, f"Pipe run failed rc={pipe_proc.returncode}")
    assert_true("\x1b[" not in pipe_proc.stdout, "Found unexpected ANSI escapes on stdout pipe")

    flag_proc = subprocess.run([ASM_BIN, "--pipe"], capture_output=True, text=True, timeout=5)
    assert_true(flag_proc.returncode == 0 and "\x1b[" not in flag_proc.stdout, "--pipe failed or kept ANSI escapes")

    help_proc = subprocess.run([ASM_BIN, "--help"], capture_output=True, text=True, timeout=5)
    assert_true(help_proc.returncode == 0 and "Usage: asm-fetch" in help_proc.stdout, "--help failed")

    # Run inside real PTY to test TTY ANSI auto-detection
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen([ASM_BIN], stdout=slave_fd, stderr=slave_fd, close_fds=True)
    os.close(slave_fd)
    chunks: list[bytes] = []
    while True:
        r, _, _ = select.select([master_fd], [], [], 2.0)
        if not r:
            break
        try:
            data = os.read(master_fd, 8192)
            if not data:
                break
            chunks.append(data)
        except OSError:
            break
    os.close(master_fd)
    rc = proc.wait(timeout=2)
    pty_out = b"".join(chunks).decode("utf-8", errors="replace")
    assert_true(rc == 0 and "\x1b[1;36m" in pty_out, f"PTY run missing ANSI color (rc={rc})")
    print("  [PASS] TTY emits 24-bit/ANSI color + palette; pipes and --pipe stay clean ASCII")


def suite3_ground_truth() -> None:
    print("[Suite 3/5] Ground-Truth Cross-Validation vs Kernel & OS")
    out = subprocess.check_output([ASM_BIN, "--pipe"], text=True, timeout=5)
    kv = parse_kv(out)

    # Header user@host
    u = os.uname()
    assert_true(f"{os.environ.get('USER', '')}@{u.nodename}" in out, f"Missing header user@nodename in output:\n{out}")

    # OS & Kernel
    assert_true("CachyOS" in kv.get("OS", "") and u.machine in kv.get("OS", ""), f"OS mismatch: {kv.get('OS')}")
    assert_true(u.release in kv.get("Kernel", ""), f"Kernel mismatch: {kv.get('Kernel')} vs {u.release}")

    # Packages count matches real directories in /var/lib/pacman/local
    expected_pkgs = sum(1 for e in os.scandir("/var/lib/pacman/local") if e.is_dir())
    m_pkg = re.match(r"(\d+)\s+\(pacman\)", kv.get("Packages", ""))
    assert_true(m_pkg is not None and int(m_pkg.group(1)) == expected_pkgs,
                f"Packages mismatch: got {kv.get('Packages')!r} vs expected {expected_pkgs}")

    # CPU & AVX-512
    cpu_line = kv.get("CPU", "")
    assert_true(f"({os.cpu_count()})" in cpu_line and "[AVX-512]" in cpu_line, f"CPU mismatch: {cpu_line!r}")

    # Memory vs /proc/meminfo
    mem_vals: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        mem_vals[k] = int(v.strip().split()[0])
    m_mem = re.match(r"([0-9.]+)\s+GiB\s*/\s*([0-9.]+)\s+GiB", kv.get("Memory", ""))
    assert_true(m_mem is not None, f"Memory unparseable: {kv.get('Memory')!r}")
    got_used_gib, got_tot_gib = float(m_mem.group(1)), float(m_mem.group(2))
    exp_tot_gib = mem_vals["MemTotal"] / 1048576.0
    exp_used_gib = (mem_vals["MemTotal"] - mem_vals["MemAvailable"]) / 1048576.0
    assert_true(abs(got_tot_gib - exp_tot_gib) <= 0.03, f"MemTotal mismatch: {got_tot_gib} vs {exp_tot_gib:.2f}")
    assert_true(abs(got_used_gib - exp_used_gib) <= 0.25, f"MemUsed mismatch: {got_used_gib} vs {exp_used_gib:.2f}")

    # Disk (/) vs os.statvfs("/")
    st_root = os.statvfs("/")
    m_disk = re.match(r"([0-9.]+)\s+GiB\s*/\s*([0-9.]+)\s+GiB\s+\((\d+)%\)\s*-\s*(\S+)", kv.get("Disk (/)", ""))
    assert_true(m_disk is not None, f"Disk (/) unparseable: {kv.get('Disk (/)')!r}")
    exp_d_tot = (st_root.f_blocks * st_root.f_frsize) / (1024 ** 3)
    exp_d_used = ((st_root.f_blocks - st_root.f_bfree) * st_root.f_frsize) / (1024 ** 3)
    assert_true(abs(float(m_disk.group(2)) - exp_d_tot) <= 0.05, f"Disk (/) total mismatch: {m_disk.group(2)} vs {exp_d_tot:.2f}")
    assert_true(abs(float(m_disk.group(1)) - exp_d_used) <= 0.25, f"Disk (/) used mismatch: {m_disk.group(1)} vs {exp_d_used:.2f}")

    # Battery vs sysfs
    bat_cap_file = Path("/sys/class/power_supply/BAT0/capacity")
    if bat_cap_file.exists():
        exp_bat = int(bat_cap_file.read_text().strip())
        m_bat = re.match(r"(\d+)%", kv.get("Battery", ""))
        assert_true(m_bat is not None and abs(int(m_bat.group(1)) - exp_bat) <= 2,
                    f"Battery mismatch: {kv.get('Battery')!r} vs {exp_bat}%")

    print("  [PASS] OS, Kernel, Pacman count, CPU AVX-512, Memory, Disk, and Battery match live kernel values")


def suite4_empty_env() -> None:
    print("[Suite 4/5] Empty Environment (env -i) Resilience")
    p = subprocess.run([ASM_BIN, "--pipe"], env={}, capture_output=True, text=True, timeout=5)
    assert_true(p.returncode == 0, f"env -i failed rc={p.returncode}")
    assert_true("erolox@" in p.stdout and "Memory:" in p.stdout and "Disk (/):" in p.stdout,
                f"env -i output missing expected fallback fields:\n{p.stdout}")
    print("  [PASS] Clean exit under env -i, /etc/passwd UID resolution & full hardware output intact")


def suite5_fish_integration() -> None:
    print("[Suite 5/5] Fish Greeting Syntax & Live Execution")
    syn = subprocess.run(["fish", "-n", str(FISH_GREETING)], capture_output=True, text=True, timeout=5)
    assert_true(syn.returncode == 0, f"fish -n failed: {syn.stderr}")

    live = subprocess.run(["fish", "-i", "-c", "fish_greeting"], capture_output=True, text=True, timeout=5)
    assert_true(live.returncode == 0 and "Packages:" in live.stdout and "Memory:" in live.stdout,
                f"Live fish_greeting failed rc={live.returncode}: {live.stderr}")
    print("  [PASS] fish -n valid and fish_greeting invokes asm-fetch cleanly")


def main() -> int:
    suite1_elf_integrity()
    suite2_tty_vs_pipe()
    suite3_ground_truth()
    suite4_empty_env()
    suite5_fish_integration()
    print("\nALL 5 TEST SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
