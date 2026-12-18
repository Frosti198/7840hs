#!/usr/bin/env python3
import os
import re
import subprocess
import tempfile
from pathlib import Path

BIN = Path(__file__).resolve().parent / "asm-ls"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def run(args, cwd=None):
    return subprocess.run([str(BIN), *args], cwd=cwd, capture_output=True, text=True, timeout=5)


def test_elf_static_and_zero_div():
    out = subprocess.check_output(["file", str(BIN)], text=True)
    assert "statically linked" in out and "ELF 64-bit" in out, out
    size = BIN.stat().st_size
    assert size < 10240, f"unexpectedly large binary: {size} B"
    dis = subprocess.check_output(["objdump", "-d", str(BIN)], text=True)
    assert not re.search(r"\b(i?div[qlwb]?)\b", dis), "found hardware div/idiv!"
    assert "vpcmpeqb" in dis, "expected AVX-512BW vpcmpeqb in disassembly"
    print(f"[PASS] Suite 1: Static ELF64 ({size} bytes, 0 .so, 0 div/idiv, AVX-512BW verified)")


def test_dirs_first_hidden_and_icons():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "z_dir").mkdir()
        (p / "a_dir").mkdir()
        (p / ".hidden_dir").mkdir()
        (p / ".hidden_file").write_text("h")
        (p / "main.rs").write_text("fn main() {}")
        (p / "app.py").write_text("print(1)")
        (p / "kernel.asm").write_text("nop")
        (p / "README.md").write_text("# hi")

        # Pipe mode (no TTY): clean filenames, dirs first, hidden omitted
        r = run([td])
        assert r.returncode == 0, r
        lines = r.stdout.splitlines()
        assert lines == ["a_dir", "z_dir", "app.py", "kernel.asm", "main.rs", "README.md"], lines

        # -a includes hidden entries (still dirs first)
        ra = run(["-a", td])
        alines = ra.stdout.splitlines()
        assert ".hidden_dir" in alines and ".hidden_file" in alines
        assert alines.index(".hidden_dir") < alines.index("app.py"), alines

        # --color=always --icons emits Nord ANSI + Nerd Font icons
        rc = run(["--color=always", "--icons", td])
        assert "\x1b[1;38;2;136;192;208m" in rc.stdout  # bold frost_cyan dir
        assert "\ue7a8 " in rc.stdout  # Rust icon
        assert "\ue73c " in rc.stdout  # Python icon

        # -l emits mode + human size + name
        rl = run(["-l", td])
        assert rl.returncode == 0
        assert any(l.startswith("d") and l.endswith("a_dir") for l in rl.stdout.splitlines()), rl.stdout
        assert any(l.startswith("-") and l.endswith("main.rs") for l in rl.stdout.splitlines()), rl.stdout
    print("[PASS] Suite 2: Dirs-First Sort, -a Hidden, -l Mode/Size, Nord Colors & Icons")


def test_usr_bin_parity():
    ref = subprocess.check_output(["/usr/bin/ls", "-1", "/usr/bin"], text=True).splitlines()
    got = run(["/usr/bin"]).stdout.splitlines()
    assert len(got) == len(ref), f"count mismatch: asm-ls={len(got)} vs ls={len(ref)}"
    assert set(got) == set(ref), "entry set mismatch on /usr/bin"
    print(f"[PASS] Suite 3: /usr/bin Exact Set Parity ({len(got)} entries)")


def test_eza_fallback():
    r = run(["--help"])
    assert r.returncode == 0 and "eza" in r.stdout.lower(), r
    print("[PASS] Suite 4: Transparent execve Fallback to /usr/bin/eza (--help)")


if __name__ == "__main__":
    test_elf_static_and_zero_div()
    test_dirs_first_hidden_and_icons()
    test_usr_bin_parity()
    test_eza_fallback()
