#!/usr/bin/env python3
import json
import os
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

BIN = Path(__file__).resolve().parent / "niri-msg"


def run(args, env=None):
    return subprocess.run(
        [str(BIN), *args],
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


def test_mock_socket():
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "niri.mock.sock")
        received = []
        responses = {
            '"Workspaces"\n': '{"Ok":{"Workspaces":[{"id":1,"idx":1}]}}\n',
            '"FocusedWindow"\n': '{"Ok":{"FocusedWindow":null}}\n',
            '"Outputs"\n': '{"Ok":{"Outputs":{"eDP-1":{"name":"eDP-1"}}}}\n',
            '{"Action":{"ToggleOverview":{}}}\n': '{"Ok":"Handled"}\n',
            '{"Action":{"FocusWorkspace":{"reference":{"Index":3}}}}\n': '{"Ok":"Handled"}\n',
            '"BadReq"\n': '{"Err":"Unknown request"}\n',
        }

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(16)
        stop = threading.Event()

        def serve():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                data = b""
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                req = data.decode()
                received.append(req)
                reply = responses.get(req, '{"Err":"unexpected"}\n')
                conn.sendall(reply.encode())
                conn.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        try:
            env = {"NIRI_SOCKET": sock_path, "PATH": os.environ.get("PATH", "")}
            r1 = run(["-j", "workspaces"], env=env)
            assert r1.returncode == 0 and json.loads(r1.stdout) == [{"id": 1, "idx": 1}], r1

            r2 = run(["-j", "focused-window"], env=env)
            assert r2.returncode == 0 and r2.stdout.strip() == "null", r2

            r3 = run(["-j", "outputs"], env=env)
            assert r3.returncode == 0 and json.loads(r3.stdout) == {"eDP-1": {"name": "eDP-1"}}, r3

            r4 = run(["action", "toggle-overview"], env=env)
            assert r4.returncode == 0 and r4.stdout == "", r4

            r5 = run(["action", "focus-workspace", "3"], env=env)
            assert r5.returncode == 0 and r5.stdout == "", r5

            r6 = run(["-r", '"BadReq"'], env=env)
            assert r6.returncode == 1 and '"Err"' in r6.stderr, r6
        finally:
            stop.set()
            t.join(timeout=2)
            srv.close()
    print(f"[PASS] Suite 2: Mock Socket Wire-Protocol ({len(received)}/6 requests verified)")


def test_live_niri_parity():
    for q in ("workspaces", "outputs", "focused-window", "overview-state", "keyboard-layouts"):
        ref = subprocess.run(["/usr/bin/niri", "msg", "-j", q], capture_output=True, text=True, timeout=5)
        got = run(["-j", q])
        assert ref.returncode == got.returncode == 0, (q, ref, got)
        assert json.loads(ref.stdout) == json.loads(got.stdout), (q, ref.stdout, got.stdout)
    # Test envless auto-discovery (unset NIRI_SOCKET)
    env_no_sock = {k: v for k, v in os.environ.items() if k != "NIRI_SOCKET"}
    got_envless = run(["-j", "overview-state"], env=env_no_sock)
    assert got_envless.returncode == 0 and "is_open" in got_envless.stdout, got_envless
    print("[PASS] Suite 3: Live Niri JSON Parity + Envless Socket Discovery (6/6)")


def test_fallback():
    ref_help = subprocess.run(["/usr/bin/niri", "msg", "--help"], capture_output=True, text=True, timeout=5)
    got_help = run(["--help"])
    assert got_help.returncode == ref_help.returncode == 0
    assert "Usage:" in got_help.stdout
    got_ver = run(["version"])
    assert got_ver.returncode == 0 and "Compositor version:" in got_ver.stdout
    print("[PASS] Suite 4: Transparent execve Fallback (--help, version)")


if __name__ == "__main__":
    test_elf_static()
    test_mock_socket()
    test_live_niri_parity()
    test_fallback()
