#!/usr/bin/env python3
import os
import statistics
import subprocess
import time

N = 50
CASES = [
    ("asm-ps -e", [os.path.expanduser("~/.local/bin/asm-ps"), "-e"]),
    ("GNU ps -eo pid,rss,vsz,pcpu,comm", ["ps", "-eo", "pid,rss,vsz,pcpu,comm"]),
    ("asm-ps --sort=-%mem -n 10", [os.path.expanduser("~/.local/bin/asm-ps"), "--sort=-%mem", "-n", "10"]),
    ("asm-free", [os.path.expanduser("~/.local/bin/asm-free")]),
    ("GNU free -h", ["free", "-h"]),
    ("asm-df", [os.path.expanduser("~/.local/bin/asm-df")]),
    ("GNU df -h", ["df", "-h"]),
]

def bench(cmd, n=N):
    # Warmup
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    times = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1e6)
    return min(times), statistics.median(times), statistics.mean(times)

if __name__ == "__main__":
    print(f"{'Command':<36} {'min ms':>8} {'med ms':>8} {'avg ms':>8}")
    print("-" * 64)
    for label, cmd in CASES:
        mn, md, av = bench(cmd)
        print(f"{label:<36} {mn:8.3f} {md:8.3f} {av:8.3f}")
