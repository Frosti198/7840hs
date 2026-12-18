#!/usr/bin/env python3
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

BIN = Path(__file__).resolve().parent / "niri-game-mode"


def test_elf_static():
    out = subprocess.check_output(["file", str(BIN)], text=True)
    assert "statically linked" in out and "ELF 64-bit" in out, out
    size = BIN.stat().st_size
    assert size < 12288, f"unexpectedly large binary: {size} B"
    print(f"[PASS] Suite 1: Static ELF64 ({size} bytes, 0 .so libs)")


def test_oneshot_and_dry_run():
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "niri.mock.sock")
        cfg_dir = Path(td) / ".config" / "niri" / "cfg"
        cfg_dir.mkdir(parents=True)
        cfg_file = cfg_dir / "game-mode.kdl"
        reloads = []

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(16)
        stop = threading.Event()

        state = {"ww": 1920, "hh": 1200}

        def serve():
            srv.settimeout(0.1)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                raw = conn.recv(4096).decode()
                for line in raw.splitlines():
                    req = line + "\n"
                    if req == '"Outputs"\n':
                        conn.sendall(b'{"Ok":{"Outputs":{"eDP-1":{"name":"eDP-1","logical":{"width":1920,"height":1200}}}}}\n')
                    elif req == '"Workspaces"\n':
                        conn.sendall(b'{"Ok":{"Workspaces":[{"id":2,"output":"eDP-1","is_active":true}]}}\n')
                    elif req == '"Windows"\n':
                        w, h = state["ww"], state["hh"]
                        msg = f'{{"Ok":{{"Windows":[{{"id":10,"title":"Game \\"quote\\" {{}} ' + ('x' * 80) + f'","workspace_id":2,"layout":{{"window_size":[{w},{h}]}}}}]}}}}\n'
                        conn.sendall(msg.encode())
                    elif "LoadConfigFile" in req:
                        reloads.append(req)
                        conn.sendall(b'{"Ok":"Handled"}\n')
                conn.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        try:
            env = {"HOME": td, "NIRI_SOCKET": sock_path, "PATH": os.environ.get("PATH", "")}
            # 1. Dry-run fullscreen -> prints "on", does NOT create file or reload
            r = subprocess.run([str(BIN), "--dry-run"], env=env, capture_output=True, text=True, timeout=5)
            assert r.returncode == 0 and r.stdout == "on\n", r
            assert "(dry run)" in r.stderr and not cfg_file.exists() and len(reloads) == 0

            # 2. Real apply ON -> writes ON KDL + reloads once
            r = subprocess.run([str(BIN)], env=env, capture_output=True, text=True, timeout=5)
            assert r.returncode == 0 and r.stdout == "on\n", r
            assert "animations {\n    off\n}" in cfg_file.read_text()
            assert len(reloads) == 1

            # 3. Idempotent second run -> no extra reload
            r = subprocess.run([str(BIN)], env=env, capture_output=True, text=True, timeout=5)
            assert r.returncode == 0 and r.stdout == "on\n" and len(reloads) == 1

            # 4. Non-covering window -> writes OFF KDL + reloads
            state["ww"], state["hh"] = 1000, 700
            r = subprocess.run([str(BIN)], env=env, capture_output=True, text=True, timeout=5)
            assert r.returncode == 0 and r.stdout == "off\n", r
            assert "inactive" in cfg_file.read_text()
            assert len(reloads) == 2
        finally:
            stop.set()
            t.join(timeout=2)
            srv.close()
    print("[PASS] Suite 2: One-Shot, Escaped Titles, Dry-Run, Atomic KDL & Idempotency")


def test_watch_hysteresis():
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "niri.mock.sock")
        cfg_dir = Path(td) / ".config" / "niri" / "cfg"
        cfg_dir.mkdir(parents=True)
        cfg_file = cfg_dir / "game-mode.kdl"
        reloads = []
        stream_conns = []

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(16)
        stop = threading.Event()

        def serve():
            srv.settimeout(0.1)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                req = conn.recv(4096).decode()
                if req == '"Outputs"\n':
                    conn.sendall(b'{"Ok":{"Outputs":{"eDP-1":{"logical":{"width":1920,"height":1200}}}}}\n')
                    conn.close()
                elif req == '"EventStream"\n':
                    conn.sendall(b'{"Ok":"Handled"}\n')
                    conn.sendall(b'{"WorkspacesChanged":{"workspaces":[{"id":2,"output":"eDP-1","is_active":true}]}}\n')
                    conn.sendall(b'{"WindowsChanged":{"windows":[{"id":1,"workspace_id":2,"layout":{"window_size":[900,600]}}]}}\n')
                    stream_conns.append(conn)
                elif "LoadConfigFile" in req:
                    reloads.append(time.monotonic())
                    conn.sendall(b'{"Ok":"Handled"}\n')
                    conn.close()
                else:
                    conn.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        env = {"HOME": td, "NIRI_SOCKET": sock_path}
        proc = subprocess.Popen([str(BIN), "--watch"], env=env, stderr=subprocess.PIPE, text=True)
        try:
            # Wait for initial OFF commit
            deadline = time.monotonic() + 2.0
            while not cfg_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert "inactive" in cfg_file.read_text() and len(reloads) == 1
            sc = stream_conns[0]

            # Glitch: fullscreen for 100ms (< 300ms ON_DELAY), then back -> must NOT trigger reload
            sc.sendall(b'{"WindowLayoutsChanged":{"changes":[[1,{"window_size":[1920,1200]}]]}}\n')
            time.sleep(0.10)
            sc.sendall(b'{"WindowLayoutsChanged":{"changes":[[1,{"window_size":[900,600]}]]}}\n')
            time.sleep(0.35)
            assert len(reloads) == 1, f"glitch should not trigger reload, got {len(reloads)}"

            # Sustained fullscreen (> 300ms) -> must trigger ON
            sc.sendall(b'{"WindowOpenedOrChanged":{"window":{"id":2,"workspace_id":2,"layout":{"window_size":[1920,1200]}}}}\n')
            time.sleep(0.45)
            assert "animations {\n    off\n}" in cfg_file.read_text()
            assert len(reloads) == 2

            # Close window -> wait > 600ms OFF_DELAY -> must trigger OFF
            sc.sendall(b'{"WindowClosed":{"id":2}}\n')
            time.sleep(0.25)
            assert len(reloads) == 2, "must not flip OFF before 600ms hysteresis"
            time.sleep(0.50)
            assert "inactive" in cfg_file.read_text()
            assert len(reloads) == 3

            # Measure live VmRSS of running NASM daemon
            status = Path(f"/proc/{proc.pid}/status").read_text()
            rss_line = [l for l in status.splitlines() if l.startswith("VmRSS:")][0]
            rss_kb = int(rss_line.split()[1])
            assert rss_kb < 2048, f"unexpected RSS: {rss_kb} kB"
            print(f"[PASS] Suite 3: Watch Daemon Hysteresis (300ms/600ms, glitch filter, VmRSS={rss_kb} kB)")
        finally:
            proc.terminate()
            proc.wait(timeout=2)
            for c in stream_conns:
                c.close()
            stop.set()
            t.join(timeout=2)
            srv.close()


def test_live_parity():
    py_orig = Path("/home/erolox/.local/bin/niri-game-mode.py.bak")
    if not py_orig.exists():
        py_orig = Path("/home/erolox/.local/bin/niri-game-mode")
    ref = subprocess.run([str(py_orig), "--dry-run"], capture_output=True, text=True, timeout=5)
    got = subprocess.run([str(BIN), "--dry-run"], capture_output=True, text=True, timeout=5)
    assert ref.returncode == got.returncode == 0, (ref, got)
    assert ref.stdout == got.stdout, (ref.stdout, got.stdout)
    print(f"[PASS] Suite 4: Live Niri Parity (--dry-run -> {got.stdout.strip()!r})")


if __name__ == "__main__":
    test_elf_static()
    test_oneshot_and_dry_run()
    test_watch_hysteresis()
    test_live_parity()
