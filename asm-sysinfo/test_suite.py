#!/usr/bin/env python3
import os
import re
import subprocess
import sys

BIN = os.path.expanduser("~/.local/bin/asm-sysinfo")
ASM_PS = os.path.expanduser("~/.local/bin/asm-ps")
ASM_FREE = os.path.expanduser("~/.local/bin/asm-free")
ASM_DF = os.path.expanduser("~/.local/bin/asm-df")

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True)

def check_elf():
    st = os.stat(BIN)
    assert st.st_size < 8192, f"Binary too large: {st.st_size} bytes"
    f = run(["file", BIN]).stdout
    assert "statically linked" in f and "stripped" in f, f"Unexpected file output: {f}"
    r = run(["readelf", "-d", BIN]).stdout
    assert "NEEDED" not in r and "Shared library" not in r, f"Dynamic deps found: {r}"
    print(f"[PASS] ELF check: {st.st_size} bytes, static, stripped, zero dynamic section")

def check_free():
    out = run([ASM_FREE]).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    assert len(lines) >= 3, f"Expected >=3 lines: {out}"
    assert lines[1].startswith("Mem:"), lines[1]
    assert lines[2].startswith("Swap:"), lines[2]
    if os.path.exists("/sys/block/zram0/mm_stat"):
        assert len(lines) >= 4 and lines[3].startswith("Zram:"), f"Missing Zram line: {out}"
        assert "orig=" in lines[3] and "compr=" in lines[3] and "ratio=" in lines[3], lines[3]
    # Also test subcommand invocation
    out2 = run([BIN, "free"]).stdout
    assert "Mem:" in out2 and "Swap:" in out2
    print("[PASS] asm-free check (Mem, Swap, Zram, subcommand)")

def check_df():
    out = run([ASM_DF]).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    assert lines[0].startswith("Filesystem"), lines[0]
    mounts = [l.split()[-1] for l in lines[1:]]
    assert "/" in mounts, f"Root mount missing: {mounts}"
    for bad in ("/proc", "/sys", "/dev", "/dev/shm", "/sys/fs/cgroup", "/tmp"):
        assert bad not in mounts, f"Pseudo-fs leaked into asm-df: {bad}"
    # Verify root Use% matches GNU df within 1%
    gnu_df = run(["df", "-h", "/"]).stdout.splitlines()[1].split()
    gnu_pct = int(gnu_df[4].rstrip("%"))
    asm_root = [l for l in lines[1:] if l.split()[-1] == "/"][0].split()
    asm_pct = int(asm_root[4].rstrip("%"))
    assert abs(gnu_pct - asm_pct) <= 1, f"Root Use% mismatch: asm={asm_pct}% gnu={gnu_pct}%"
    print(f"[PASS] asm-df check (root {asm_pct}% vs GNU {gnu_pct}%, pseudo-fs skipped)")

def check_ps():
    out_all = run([ASM_PS, "-e"]).stdout.splitlines()
    assert out_all[0].strip().startswith("PID"), out_all[0]
    assert len(out_all) > 20, f"Too few processes: {len(out_all)}"

    out_top = run([ASM_PS, "--sort=-%mem", "-n", "5"]).stdout.splitlines()
    assert len(out_top) == 6, f"Expected header + 5 rows, got {len(out_top)}: {out_top}"

    out_rss = run([ASM_PS, "--sort=-rss", "-n3"]).stdout.splitlines()
    assert len(out_rss) == 4, f"Expected header + 3 rows, got {len(out_rss)}: {out_rss}"

    # Verify top RSS PID overlaps with GNU ps top 5
    gnu_top = run(["ps", "-eo", "pid", "--no-headers", "--sort=-rss"]).stdout.splitlines()[:5]
    gnu_pids = {int(x.strip()) for x in gnu_top}
    asm_pids = {int(l.split()[0]) for l in out_top[1:]}
    overlap = gnu_pids & asm_pids
    assert len(overlap) >= 4, f"Top-5 RSS PID overlap too low: asm={asm_pids} gnu={gnu_pids}"

    # Verify sorting by cpu works
    out_cpu = run([ASM_PS, "--sort=-%cpu", "-n", "5"]).stdout.splitlines()
    assert len(out_cpu) == 6
    print(f"[PASS] asm-ps check ({len(out_all)-1} procs, top-5 RSS overlap {len(overlap)}/5)")

if __name__ == "__main__":
    check_elf()
    check_free()
    check_df()
    check_ps()
    print("ALL TESTS PASSED")
