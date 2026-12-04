#!/usr/bin/env python3
"""5-layer verification suite for NASM noctalia-msg and Niri keybind integration."""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ASM_BIN = "/home/erolox/.local/bin/noctalia-msg"
ORIG_BIN = "/usr/bin/noctalia"
KEYBINDS_KDL = Path("/home/erolox/.config/niri/cfg/keybinds.kdl")
MISC_KDL = Path("/home/erolox/.config/niri/cfg/misc.kdl")
NOCTALIA_LOG = Path("/home/erolox/.cache/noctalia/noctalia.log")

HOTKEY_COMMANDS: list[list[str]] = [
    ["panel-toggle", "launcher"],
    ["panel-toggle", "control-center"],
    ["settings-toggle"],
    ["panel-toggle", "wallpaper"],
    ["session", "lock"],
    ["panel-toggle", "session"],
    ["panel-toggle", "noctalia/timer:panel"],
    ["panel-toggle", "nilsonlinux/speedtest-meter:speedtest"],
    ["volume-up"],
    ["volume-down"],
    ["volume-mute"],
    ["mic-mute"],
    ["media", "next"],
    ["media", "previous"],
    ["media", "play"],
    ["media", "stop"],
    ["brightness-up"],
    ["brightness-down"],
    ["screenshot-region"],
    ["plugin", "noctalia/screen_recorder:service", "all", "toggle"],
    ["plugin", "noctalia/screen_recorder:service", "all", "start", "region"],
]

SPECIAL_ARG_COMMANDS: list[list[str]] = [
    ["clipboard-copy", 'hello world "quoted"'],
    ["wallpaper-set", "/tmp/my wall.png"],
    ["clipboard-copy", ""],
]


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def capture_wire(bin_args: list[str], extra_env: dict[str, str] | None = None) -> tuple[int, bytes, bytes, bytes]:
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "noctalia-mock0.sock")
        payloads: list[bytes] = []
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(4)

        def accept_one() -> None:
            conn, _ = srv.accept()
            data = b""
            while chunk := conn.recv(4096):
                data += chunk
            payloads.append(data)
            conn.sendall(b"ok\n")
            conn.close()
            srv.close()

        th = threading.Thread(target=accept_one, daemon=True)
        th.start()

        env = os.environ.copy()
        env["XDG_RUNTIME_DIR"] = td
        env["WAYLAND_DISPLAY"] = "mock0"
        if extra_env:
            env.update(extra_env)

        proc = subprocess.run(bin_args, env=env, capture_output=True, timeout=5)
        th.join(timeout=2)
        srv.close()
        return proc.returncode, proc.stdout, proc.stderr, (payloads[0] if payloads else b"")


def suite1_binary_integrity() -> None:
    print("[Suite 1/5] Binary & Static ELF Integrity")
    p = Path(ASM_BIN)
    assert_true(p.is_file(), f"Missing binary: {ASM_BIN}")
    assert_true(os.access(ASM_BIN, os.X_OK), f"Binary not executable: {ASM_BIN}")
    sz = p.stat().st_size
    assert_true(sz < 4096, f"Binary too large: {sz} bytes")

    f_out = subprocess.check_output(["file", ASM_BIN], text=True)
    assert_true("ELF 64-bit LSB executable" in f_out and "statically linked" in f_out, f"Unexpected file(1): {f_out}")

    ldd_proc = subprocess.run(["ldd", ASM_BIN], capture_output=True, text=True)
    combined = ldd_proc.stdout + ldd_proc.stderr
    assert_true(".so" not in combined, f"Found shared library dependency in ldd output: {combined}")
    print(f"  [PASS] ELF64 static, {sz} bytes, 0 shared libraries")


def suite2_wire_parity() -> None:
    all_cmds = HOTKEY_COMMANDS + SPECIAL_ARG_COMMANDS
    print(f"[Suite 2/5] Mock Socket Wire-Byte Parity ({len(all_cmds)} commands)")
    for cmd in all_cmds:
        rc_o, out_o, err_o, wire_o = capture_wire([ORIG_BIN, "msg", *cmd])
        rc_a, out_a, err_a, wire_a = capture_wire([ASM_BIN, *cmd])
        assert_true(rc_o == rc_a == 0, f"Exit code mismatch on {cmd}: orig={rc_o} asm={rc_a} err={err_a!r}")
        assert_true(out_o == out_a == b"ok\n", f"Stdout mismatch on {cmd}: orig={out_o!r} asm={out_a!r}")
        assert_true(wire_o == wire_a, f"Wire mismatch on {cmd}:\n  orig={wire_o!r}\n  asm={wire_a!r}")
    print(f"  [PASS] Exact wire-byte & stdout parity across all {len(HOTKEY_COMMANDS)} hotkey + {len(SPECIAL_ARG_COMMANDS)} quoted/space commands")


def suite3_fallback_and_discovery() -> None:
    print("[Suite 3/5] Self-Healing Fallback & Envless Socket Discovery")

    # 3a. Auto-discovery with WAYLAND_DISPLAY unset + dmenu socket present
    with tempfile.TemporaryDirectory() as td:
        dmenu_sock = os.path.join(td, "noctalia-dmenu-mock0.sock")
        main_sock = os.path.join(td, "noctalia-mock0.sock")
        dmenu_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        main_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        dmenu_srv.bind(dmenu_sock)
        main_srv.bind(main_sock)
        dmenu_srv.listen(2)
        main_srv.listen(2)
        dmenu_srv.settimeout(2.0)
        main_srv.settimeout(2.0)

        hits = {"dmenu": 0, "main": 0}
        payloads: list[bytes] = []

        def serve_main() -> None:
            conn, _ = main_srv.accept()
            hits["main"] += 1
            data = b""
            while chunk := conn.recv(4096):
                data += chunk
            payloads.append(data)
            conn.sendall(b"on\n")
            conn.close()

        def serve_dmenu() -> None:
            try:
                conn, _ = dmenu_srv.accept()
                hits["dmenu"] += 1
                conn.close()
            except TimeoutError:
                pass

        th_main = threading.Thread(target=serve_main, daemon=True)
        th_main.start()
        env = os.environ.copy()
        env["XDG_RUNTIME_DIR"] = td
        env.pop("WAYLAND_DISPLAY", None)
        proc = subprocess.run([ASM_BIN, "bluetooth-status"], env=env, capture_output=True, timeout=5)
        th_main.join(timeout=2)
        dmenu_srv.close()
        main_srv.close()

        assert_true(proc.returncode == 0 and proc.stdout == b"on\n", f"Envless discovery failed: rc={proc.returncode} out={proc.stdout!r}")
        assert_true(hits["dmenu"] == 0 and hits["main"] == 1, f"Wrong socket chosen: {hits}")
    print("  [PASS] WAYLAND_DISPLAY unset skips dmenu socket & connects to main socket")

    # 3b. Help delegation parity (--help, -h, panel-toggle -h)
    for hargs in (["--help"], ["-h"], ["panel-toggle", "-h"]):
        p_o = subprocess.run([ORIG_BIN, "msg", *hargs], capture_output=True, timeout=5)
        p_a = subprocess.run([ASM_BIN, *hargs], capture_output=True, timeout=5)
        assert_true(
            p_o.returncode == p_a.returncode and p_o.stdout == p_a.stdout and p_o.stderr == p_a.stderr,
            f"Help parity failed for {hargs}: rc=({p_o.returncode},{p_a.returncode})",
        )
    print("  [PASS] Help delegation parity (--help, -h, panel-toggle -h)")

    # 3c. Protocol/error response triggers transparent execve fallback to /usr/bin/noctalia msg
    with tempfile.TemporaryDirectory() as td:
        main_sock = os.path.join(td, "noctalia-mock0.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(main_sock)
        srv.listen(4)
        srv.settimeout(3.0)
        seen: list[bytes] = []

        def serve_two() -> None:
            for idx in range(2):
                conn, _ = srv.accept()
                data = b""
                while chunk := conn.recv(4096):
                    data += chunk
                seen.append(data)
                if idx == 0:
                    conn.sendall(b"error: simulated protocol mismatch\n")
                else:
                    conn.sendall(b"fallback-ok\n")
                conn.close()

        th = threading.Thread(target=serve_two, daemon=True)
        th.start()
        env = os.environ.copy()
        env["XDG_RUNTIME_DIR"] = td
        env["WAYLAND_DISPLAY"] = "mock0"
        proc = subprocess.run([ASM_BIN, "bluetooth-status"], env=env, capture_output=True, timeout=5)
        th.join(timeout=3)
        srv.close()
        assert_true(len(seen) == 2, f"Expected 2 connections (ASM + fallback /usr/bin/noctalia), got {len(seen)}")
        assert_true(proc.returncode == 0 and proc.stdout == b"fallback-ok\n", f"Fallback output unexpected: rc={proc.returncode} out={proc.stdout!r}")
    print("  [PASS] 'error:' response seamlessly triggers execve(/usr/bin/noctalia msg)")

    # 3d. Broken socket path fallback matches original binary error & exit code
    env = os.environ.copy()
    env["XDG_RUNTIME_DIR"] = "/nonexistent_dir_test"
    p_o = subprocess.run([ORIG_BIN, "msg", "bluetooth-status"], env=env, capture_output=True, timeout=5)
    p_a = subprocess.run([ASM_BIN, "bluetooth-status"], env=env, capture_output=True, timeout=5)
    assert_true(
        p_o.returncode == p_a.returncode == 1 and p_o.stdout == p_a.stdout and p_o.stderr == p_a.stderr,
        f"Broken socket fallback mismatch: orig=({p_o.returncode},{p_o.stderr!r}) asm=({p_a.returncode},{p_a.stderr!r})",
    )
    print("  [PASS] Broken XDG_RUNTIME_DIR triggers clean execve fallback")


def suite4_niri_config_audit() -> None:
    print("[Suite 4/5] Niri Config & Keybinds Audit")
    misc_text = MISC_KDL.read_text(encoding="utf-8")
    assert_true("@HOME@" not in misc_text, f"Found unexpanded @HOME@ placeholder in {MISC_KDL}")
    assert_true("/home/erolox/.local/bin" in misc_text, f"Missing /home/erolox/.local/bin in {MISC_KDL}")

    kb_text = KEYBINDS_KDL.read_text(encoding="utf-8")
    assert_true("noctalia msg" not in kb_text, f"Found unmigrated 'noctalia msg' call in {KEYBINDS_KDL}")

    matches = re.findall(r'spawn\s+"([^"]*noctalia-msg[^"]*)"', kb_text)
    assert_true(len(matches) == 23, f"Expected 23 noctalia-msg bindings in {KEYBINDS_KDL}, found {len(matches)}")
    for bin_ref in matches:
        assert_true(bin_ref == ASM_BIN, f"Keybind uses non-absolute or unexpected path: {bin_ref!r}")
        assert_true(os.path.isabs(bin_ref) and os.access(bin_ref, os.X_OK), f"Keybind target not executable: {bin_ref!r}")

    val = subprocess.run(["niri", "validate"], capture_output=True, text=True, timeout=5)
    assert_true(val.returncode == 0 and "config is valid" in (val.stdout + val.stderr), f"niri validate failed:\n{val.stdout}\n{val.stderr}")
    print("  [PASS] misc.kdl expanded, 23 keybinds point to /home/erolox/.local/bin/noctalia-msg, niri validate OK")


def get_noctalia_status() -> dict:
    out = subprocess.check_output([ASM_BIN, "status"], text=True, timeout=5)
    import json
    return json.loads(out)


def wait_status_panel(expected_open: bool, timeout_s: float = 2.0) -> tuple[dict, float]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        st = get_noctalia_status()
        if bool(st.get("panelOpen")) == expected_open:
            return st, (time.monotonic() - t0) * 1000.0
        time.sleep(0.015)
    raise AssertionError(f"Timed out after {timeout_s}s waiting for panelOpen={expected_open}; last={get_noctalia_status()}")


def suite5_live_niri_e2e() -> None:
    print("[Suite 5/5] Live Niri Compositor E2E Spawn & Status JSON Parity Test")
    # Also verify live read-only IPC parity directly against running Noctalia daemon
    for ro_cmd in (["bluetooth-status"], ["wifi-status"], ["color-scheme-get"], ["status"], ["plugins", "list"]):
        p_o = subprocess.run([ORIG_BIN, "msg", *ro_cmd], capture_output=True, timeout=5)
        p_a = subprocess.run([ASM_BIN, *ro_cmd], capture_output=True, timeout=5)
        assert_true(
            p_o.returncode == p_a.returncode == 0 and p_o.stdout == p_a.stdout,
            f"Live IPC parity failed for {ro_cmd}: orig={p_o.stdout!r} asm={p_a.stdout!r}",
        )

    st0 = get_noctalia_status()
    target_open = not bool(st0.get("panelOpen"))

    sp1 = subprocess.run(
        ["niri", "msg", "action", "spawn", "--", ASM_BIN, "panel-toggle", "control-center"],
        capture_output=True, text=True, timeout=5,
    )
    assert_true(sp1.returncode == 0, f"niri msg action spawn #1 failed: {sp1.stderr}")
    st1, dt1 = wait_status_panel(target_open)

    time.sleep(0.25)
    sp2 = subprocess.run(
        ["niri", "msg", "action", "spawn", "--", ASM_BIN, "panel-toggle", "control-center"],
        capture_output=True, text=True, timeout=5,
    )
    assert_true(sp2.returncode == 0, f"niri msg action spawn #2 failed: {sp2.stderr}")
    st2, dt2 = wait_status_panel(not target_open)

    print(
        f"  [PASS] Live Niri -> noctalia-msg -> Noctalia verified! "
        f"(panelOpen={st1['panelOpen']} in {dt1:.1f} ms; restored panelOpen={st2['panelOpen']} in {dt2:.1f} ms)"
    )


def main() -> int:
    suite1_binary_integrity()
    suite2_wire_parity()
    suite3_fallback_and_discovery()
    suite4_niri_config_audit()
    suite5_live_niri_e2e()
    print("\nALL 5 TEST SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
