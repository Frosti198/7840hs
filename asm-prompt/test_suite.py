#!/usr/bin/env python3
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

BIN = Path(__file__).resolve().parent / "asm-prompt"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run(args, cwd=None, env=None):
    return subprocess.run(
        [str(BIN), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )


def test_elf_static():
    out = subprocess.check_output(["file", str(BIN)], text=True)
    assert "statically linked" in out and "ELF 64-bit" in out, out
    size = BIN.stat().st_size
    assert size < 8192, f"unexpectedly large binary: {size} B"
    print(f"[PASS] Suite 1: Static ELF64 ({size} bytes, 0 .so libs)")


def test_left_prompt_dirs_and_status():
    home = os.environ["HOME"]
    r_home = run(["--left", "--status=0"], cwd=home)
    assert r_home.returncode == 0
    plain = strip_ansi(r_home.stdout)
    assert plain.startswith("\n~ \n❯ "), repr(plain)
    assert "\x1b[1;38;2;163;190;140m❯" in r_home.stdout  # bold aurora_green

    r_err = run(["--left", "--status=1"], cwd=home)
    assert "\x1b[1;38;2;191;97;106m❯" in r_err.stdout  # bold aurora_red

    # Truncation > 3 segments -> …/a/b/c
    with tempfile.TemporaryDirectory() as td:
        deep = Path(td) / "alpha" / "beta" / "gamma" / "delta"
        deep.mkdir(parents=True)
        r_deep = run(["--left", "--no-newline"], cwd=deep)
        plain_deep = strip_ansi(r_deep.stdout)
        assert plain_deep.startswith("…/beta/gamma/delta \n❯ "), repr(plain_deep)
    print("[PASS] Suite 2: Left Prompt (~, truncation …/a/b/c, success/error Nord colors)")


def test_git_and_languages():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / ".git").mkdir()
        (p / ".git" / "HEAD").write_text("ref: refs/heads/feat-avx512\n")
        (p / ".git" / "refs").mkdir()
        (p / ".git" / "refs" / "stash").write_text("deadbeef\n")
        (p / "Cargo.toml").write_text("[package]\n")
        (p / "pyproject.toml").write_text("[project]\n")
        (p / "package.json").write_text("{}\n")

        r = run(["--left", "--no-newline"], cwd=p)
        plain = strip_ansi(r.stdout)
        assert "on 󰘬 feat-avx512 " in plain, repr(plain)
        assert "feat-avx512\n" not in plain, repr(plain)
        assert "[*]" in plain, repr(plain)
        assert "via  " in plain and "via  " in plain and "via  " in plain, repr(plain)

        # Detached HEAD in subdirectory
        (p / ".git" / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n")
        sub = p / "src"
        sub.mkdir()
        r_sub = run(["--left", "--no-newline"], cwd=sub)
        assert "on 󰘬 0123456 " in strip_ansi(r_sub.stdout), repr(r_sub.stdout)
    print("[PASS] Suite 3: Zero-Fork Git (.git/HEAD walk, detached SHA, stash) + Lang Badges")


def test_right_prompt_duration_and_time():
    expected_hm = time.strftime("%H:%M")
    for ms, expected_dur in [
        ("0", "0ms"),
        ("42", "42ms"),
        ("1234", "1s234ms"),
        ("135000", "2m15s"),
        ("3665000", "1h1m5s"),
    ]:
        r = run(["--right", f"--duration={ms}"])
        assert r.returncode == 0
        plain = strip_ansi(r.stdout)
        assert f"󱦟 {expected_dur} · {expected_hm}" == plain, (ms, repr(plain), expected_hm)
    print(f"[PASS] Suite 4: Right Prompt Durations + Local TZif Time ({expected_hm})")


if __name__ == "__main__":
    test_elf_static()
    test_left_prompt_dirs_and_status()
    test_git_and_languages()
    test_right_prompt_duration_and_time()
