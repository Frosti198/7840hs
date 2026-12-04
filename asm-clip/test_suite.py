#!/usr/bin/env python3
"""Comprehensive verification suite for pure x86-64 NASM asm-clip."""
from __future__ import annotations

import array
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

BIN = "/home/erolox/.local/bin/asm-clip"


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def wait_until(pred, timeout: float = 4.0, desc: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"Timeout waiting for {desc}")


def wl_pack_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    pad = (-len(raw)) % 4
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def wl_unpack_str(buf: bytes, offset: int) -> tuple[str, int]:
    (slen,) = struct.unpack_from("<I", buf, offset)
    raw = buf[offset + 4 : offset + 4 + slen - 1]
    padded = (slen + 3) & ~3
    return raw.decode("utf-8", errors="replace"), offset + 4 + padded


def wl_msg(obj_id: int, opcode: int, payload: bytes = b"") -> bytes:
    size = 8 + len(payload)
    return struct.pack("<II", obj_id, (size << 16) | opcode) + payload


class MockWaylandServer:
    """Minimal Wayland wire server supporting wl_registry + zwlr_data_control_manager_v1."""

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(str(sock_path))
        self.srv.listen(4)
        self.conn: socket.socket | None = None
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()

        self.seat_id = 0
        self.dcm_id = 0
        self.dev_id = 0
        self.next_srv_id = 0xFF000001
        self.sources: dict[int, list[str]] = {}
        self.current_selection_source: int | None = None
        self.destroyed_objs: list[int] = []
        self.offer_blobs: dict[int, dict[str, bytes]] = {}
        self.selection_ready = threading.Event()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop_ev.set()
        if self.conn:
            try:
                self.conn.close()
            except OSError:
                pass
        try:
            self.srv.close()
        except OSError:
            pass
        if self.thread:
            self.thread.join(timeout=2)

    def _send(self, data: bytes, fds: list[int] | None = None) -> None:
        assert self.conn is not None
        with self.lock:
            if fds:
                self.conn.sendmsg([data], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])
            else:
                self.conn.sendall(data)

    def push_selection(self, offers: dict[str, bytes], primary: bool = False) -> int:
        oid = self.next_srv_id
        self.next_srv_id += 1
        self.offer_blobs[oid] = offers
        pkts = [wl_msg(self.dev_id, 0, struct.pack("<I", oid))]  # data_offer(new_id)
        for mime in offers:
            pkts.append(wl_msg(oid, 0, wl_pack_str(mime)))  # offer(mime)
        op = 3 if primary else 1  # primary_selection vs selection
        pkts.append(wl_msg(self.dev_id, op, struct.pack("<I", oid)))
        self._send(b"".join(pkts))
        return oid

    def read_from_source(self, source_id: int, mime: str) -> bytes:
        rfd, wfd = os.pipe()
        try:
            self._send(wl_msg(source_id, 0, wl_pack_str(mime)), [wfd])
        finally:
            os.close(wfd)
        chunks: list[bytes] = []
        while True:
            b = os.read(rfd, 65536)
            if not b:
                break
            chunks.append(b)
        os.close(rfd)
        return b"".join(chunks)

    def _run(self) -> None:
        self.srv.settimeout(3.0)
        try:
            self.conn, _ = self.srv.accept()
        except OSError:
            return
        self.conn.settimeout(0.2)
        rx = b""
        rx_fds: list[int] = []
        while not self.stop_ev.is_set():
            try:
                data, ancdata, _flags, _addr = self.conn.recvmsg(65536, socket.CMSG_SPACE(16))
                if not data:
                    break
                rx += data
                for level, ctype, cdata in ancdata:
                    if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                        arr = array.array("i")
                        arr.frombytes(cdata[: len(cdata) - (len(cdata) % arr.itemsize)])
                        rx_fds.extend(arr)
            except TimeoutError:
                continue
            except OSError:
                break

            while len(rx) >= 8:
                obj_id, hdr2 = struct.unpack_from("<II", rx, 0)
                size = hdr2 >> 16
                opcode = hdr2 & 0xFFFF
                if size < 8 or len(rx) < size:
                    break
                payload = rx[8:size]
                rx = rx[size:]
                self._handle_req(obj_id, opcode, payload, rx_fds)

        for fd in rx_fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def _handle_req(self, obj_id: int, opcode: int, payload: bytes, rx_fds: list[int]) -> None:
        if obj_id == 1:  # wl_display
            if opcode == 0:  # sync(cb_id)
                (cb_id,) = struct.unpack_from("<I", payload, 0)
                self._send(wl_msg(cb_id, 0, struct.pack("<I", 1)) + wl_msg(1, 1, struct.pack("<I", cb_id)))
            elif opcode == 1:  # get_registry(reg_id)
                (reg_id,) = struct.unpack_from("<I", payload, 0)
                g1 = wl_msg(reg_id, 0, struct.pack("<I", 1) + wl_pack_str("wl_seat") + struct.pack("<I", 7))
                g2 = wl_msg(reg_id, 0, struct.pack("<I", 2) + wl_pack_str("zwlr_data_control_manager_v1") + struct.pack("<I", 2))
                self._send(g1 + g2)
        elif obj_id == 2 and opcode == 0:  # wl_registry.bind
            name, off = struct.unpack_from("<I", payload, 0)[0], 4
            iface, off = wl_unpack_str(payload, off)
            _ver, new_id = struct.unpack_from("<II", payload, off)
            if iface == "wl_seat":
                self.seat_id = new_id
            elif iface == "zwlr_data_control_manager_v1":
                self.dcm_id = new_id
        elif obj_id == self.dcm_id:
            if opcode == 0:  # create_data_source(id)
                (sid,) = struct.unpack_from("<I", payload, 0)
                self.sources[sid] = []
            elif opcode == 1:  # get_data_device(id, seat)
                (did, _seat) = struct.unpack_from("<II", payload, 0)
                self.dev_id = did
        elif obj_id == self.dev_id and opcode == 0:  # set_selection(source)
            (sid,) = struct.unpack_from("<I", payload, 0)
            old = self.current_selection_source
            self.current_selection_source = sid if sid != 0 else None
            if old and old != sid:
                self._send(wl_msg(old, 1))  # cancelled
            self.selection_ready.set()
            if sid != 0:
                # Re-advertise daemon's own source back (mimics real Niri behavior)
                self.push_selection({m: b"" for m in self.sources.get(sid, [])}, primary=False)
        elif obj_id in self.sources:
            if opcode == 0:  # offer(mime)
                mime, _ = wl_unpack_str(payload, 0)
                self.sources[obj_id].append(mime)
            elif opcode == 1:  # destroy
                self.destroyed_objs.append(obj_id)
                self.sources.pop(obj_id, None)
        elif obj_id in self.offer_blobs:
            if opcode == 0:  # receive(mime, fd)
                mime, _ = wl_unpack_str(payload, 0)
                fd = rx_fds.pop(0)
                data = self.offer_blobs[obj_id].get(mime, b"")
                try:
                    off = 0
                    while off < len(data):
                        off += os.write(fd, data[off:])
                finally:
                    os.close(fd)
            elif opcode == 1:  # destroy
                self.destroyed_objs.append(obj_id)


def suite1_binary() -> None:
    print("[Suite 1/5] Static ELF64 Binary Verification")
    p = Path(BIN)
    assert_true(p.is_file() and os.access(BIN, os.X_OK), f"Missing binary: {BIN}")
    sz = p.stat().st_size
    assert_true(sz < 32768, f"Binary too large: {sz} B")
    fout = subprocess.check_output(["file", BIN], text=True)
    assert_true("ELF 64-bit LSB executable" in fout and "statically linked" in fout, f"Unexpected file(1): {fout}")
    print(f"  [PASS] {BIN}: {sz} B, statically linked, 0 external .so libs")


def suite2_capture_dedup_utf8_and_primary() -> None:
    print("[Suite 2/5] Wayland Capture, UTF-8 Truncation, Deduplication & Primary Selection Ignore")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        wl_sock = tdir / "wl-test.sock"
        ipc_sock = tdir / "clip.sock"
        state_dir = tdir / "state"
        srv = MockWaylandServer(wl_sock)
        srv.start()

        env = os.environ.copy()
        env["WAYLAND_DISPLAY"] = str(wl_sock)
        env["ASM_CLIP_DIR"] = str(state_dir)
        env["ASM_CLIP_SOCK"] = str(ipc_sock)

        proc = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv.dev_id != 0 and ipc_sock.exists(), desc="daemon handshake & socket")

            # 1. Primary selection must be ignored
            p_oid = srv.push_selection({"text/plain;charset=utf-8": b"primary_only_noise"}, primary=True)
            wait_until(lambda: p_oid in srv.destroyed_objs, desc="primary offer destroyed")

            # 2. Multi-line + tab + UTF-8 Cyrillic clipping (longer than 96 bytes to verify clean UTF-8 boundary)
            long_ru = "Привет мир!\n\tЭто длинная кириллическая строка для проверки обрезки UTF-8 на границе девяноста шести байт без битых символов."
            oid1 = srv.push_selection({"text/plain;charset=utf-8": long_ru.encode("utf-8"), "text/plain": b"fallback"})
            wait_until(lambda: oid1 in srv.destroyed_objs, desc="first text offer consumed")

            # 3. Second item
            oid2 = srv.push_selection({"text/plain;charset=utf-8": b"second item"})
            wait_until(lambda: oid2 in srv.destroyed_objs, desc="second text offer consumed")

            # 4. Duplicate of item 1 must promote it back to top without creating a 3rd entry
            oid3 = srv.push_selection({"text/plain;charset=utf-8": long_ru.encode("utf-8")})
            wait_until(lambda: oid3 in srv.destroyed_objs, desc="duplicate offer promoted")

            lst = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst) == 2, f"Expected 2 deduplicated items, got {len(lst)}: {lst}")
            assert_true(lst[0].startswith("1\tT\t"), f"Promoted item id=1 not on top: {lst}")
            assert_true("primary_only_noise" not in "\n".join(lst), "Primary selection leaked into history!")
            # Verify valid UTF-8 in preview (check_output with text=True already validates UTF-8!)
            print(f"  [PASS] Captured & deduplicated UTF-8 items, ignored primary selection ({len(lst)} slots)")
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            srv.close()


def suite3_png_fuzzel_pick_and_persistence() -> None:
    print("[Suite 3/5] PNG Thumbnail Protocol, fuzzel --dmenu Pick & Persistent Wayland Selection")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        wl_sock = tdir / "wl-test.sock"
        ipc_sock = tdir / "clip.sock"
        state_dir = tdir / "state"
        fake_fuzzel = tdir / "fake_fuzzel.py"
        seen_stdin = tdir / "fuzzel_stdin.bin"

        # Fake fuzzel prints stdin & returns index 1 (selecting older item!)
        fake_fuzzel.write_text(
            f"#!/usr/bin/env python3\n"
            f"import sys\n"
            f"data = sys.stdin.buffer.read()\n"
            f"open({str(seen_stdin)!r}, 'wb').write(data)\n"
            f"sys.stdout.write('1\\n')\n",
            encoding="utf-8",
        )
        fake_fuzzel.chmod(0o755)

        srv = MockWaylandServer(wl_sock)
        srv.start()

        env = os.environ.copy()
        env["WAYLAND_DISPLAY"] = str(wl_sock)
        env["ASM_CLIP_DIR"] = str(state_dir)
        env["ASM_CLIP_SOCK"] = str(ipc_sock)
        env["ASM_CLIP_FUZZEL"] = str(fake_fuzzel)

        proc = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv.dev_id != 0 and ipc_sock.exists(), desc="daemon ready")

            png_bytes = b"\x89PNG\r\n\x1a\n" + (b"PNGDATA" * 300)
            oid_png = srv.push_selection({"image/png": png_bytes})
            wait_until(lambda: oid_png in srv.destroyed_objs, desc="PNG offer stored")

            oid_txt = srv.push_selection({"text/plain;charset=utf-8": b"newer text"})
            wait_until(lambda: oid_txt in srv.destroyed_objs, desc="newer text stored")

            # Run `asm-clip pick` -> selects index 1 (the PNG item!)
            srv.selection_ready.clear()
            subprocess.run([BIN, "pick"], env=env, check=True)

            menu_raw = seen_stdin.read_bytes()
            assert_true(b"\x00icon\x1f" in menu_raw and b"/blobs/1.png\n" in menu_raw, f"Missing PNG icon line: {menu_raw!r}")
            assert_true("[ Очистить историю ]".encode("utf-8") in menu_raw, f"Missing clear row: {menu_raw!r}")

            wait_until(lambda: srv.selection_ready.is_set() and srv.current_selection_source is not None, desc="set_selection")
            src_id = srv.current_selection_source
            assert src_id is not None
            assert_true("image/png" in srv.sources[src_id], f"Unexpected offered MIMEs: {srv.sources[src_id]}")

            # Ensure self-rebound offer didn't duplicate!
            time.sleep(0.1)
            lst = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst) == 2 and lst[0].startswith("1\tP\t"), f"Promoted PNG not at slot 0: {lst}")

            # Mock another app pasting image/png from daemon source!
            pasted = srv.read_from_source(src_id, "image/png")
            assert_true(pasted == png_bytes, f"Pasted PNG mismatch: {len(pasted)} vs {len(png_bytes)}")
            print(f"  [PASS] Win+V fuzzel menu passed PNG icon + persistent paste delivered {len(pasted)} bytes")
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            srv.close()


def suite4_delete_clear_and_4mb_cap() -> None:
    print("[Suite 4/5] 4 MiB Blob Cap Guard, Delete & Clear Cleanup")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        wl_sock = tdir / "wl-test.sock"
        ipc_sock = tdir / "clip.sock"
        state_dir = tdir / "state"
        srv = MockWaylandServer(wl_sock)
        srv.start()

        env = os.environ.copy()
        env["WAYLAND_DISPLAY"] = str(wl_sock)
        env["ASM_CLIP_DIR"] = str(state_dir)
        env["ASM_CLIP_SOCK"] = str(ipc_sock)

        proc = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv.dev_id != 0 and ipc_sock.exists(), desc="daemon ready")
            o1 = srv.push_selection({"text/plain": b"keep me"})
            wait_until(lambda: o1 in srv.destroyed_objs, desc="o1")
            o2 = srv.push_selection({"text/plain": b"delete me"})
            wait_until(lambda: o2 in srv.destroyed_objs, desc="o2")
            o3 = srv.push_selection({"image/png": b"X" * (4 * 1024 * 1024 + 512)})
            wait_until(lambda: o3 in srv.destroyed_objs, desc="oversized blob rejected")

            lst = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst) == 2, f"Oversized item should be skipped, got {lst}")

            subprocess.run([BIN, "delete", "2"], env=env, check=True)
            lst2 = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst2) == 1 and lst2[0].startswith("1\tT\t"), f"Delete failed: {lst2}")
            assert_true(not (state_dir / "blobs" / "2.txt").exists(), "Blob 2.txt still on disk after delete")

            subprocess.run([BIN, "clear"], env=env, check=True)
            lst3 = subprocess.check_output([BIN, "list"], env=env, text=True).strip()
            assert_true(lst3 == "", f"Clear failed: {lst3}")
            assert_true(list((state_dir / "blobs").iterdir()) == [], "Leftover blobs after clear")
            print("  [PASS] 4 MiB guard rejected oversize blob, delete & clear removed files cleanly")
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            srv.close()


def suite5_memory_footprint() -> None:
    print("[Suite 5/5] Daemon Idle PSS Memory Footprint Audit")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        wl_sock = tdir / "wl-test.sock"
        ipc_sock = tdir / "clip.sock"
        state_dir = tdir / "state"
        srv = MockWaylandServer(wl_sock)
        srv.start()

        env = os.environ.copy()
        env["WAYLAND_DISPLAY"] = str(wl_sock)
        env["ASM_CLIP_DIR"] = str(state_dir)
        env["ASM_CLIP_SOCK"] = str(ipc_sock)

        proc = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv.dev_id != 0 and ipc_sock.exists(), desc="daemon ready")
            # Copy a 2 MiB image then confirm mmap released memory back down!
            o1 = srv.push_selection({"image/png": b"\x89PNG\r\n\x1a\n" + b"A" * (2 * 1024 * 1024)})
            wait_until(lambda: o1 in srv.destroyed_objs, desc="2 MiB blob captured & unmapped")

            smaps = Path(f"/proc/{proc.pid}/smaps_rollup").read_text()
            metrics = {k.strip(): int(v.strip().split()[0]) for ln in smaps.splitlines() if ":" in ln for k, v in [ln.split(":", 1)]}
            pss = metrics["Pss"]
            rss = metrics["Rss"]
            assert_true(pss < 512, f"Daemon PSS too high after 2 MiB capture: {pss} kB")
            print(f"  [PASS] Daemon PID {proc.pid} after 2 MiB copy+unmap: PSS={pss} kB, RSS={rss} kB (< 512 kB!)")
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            srv.close()


def suite6_reboot_restore_ttl_manual_delete_and_ui_clear() -> None:
    print("[Suite 6/6] Reboot Restore, ~/ClipboardHistory Default, 7-Day TTL, Manual Delete & UI Clear")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        fake_home = tdir / "home"
        fake_home.mkdir()
        wl_sock1 = tdir / "wl-1.sock"
        ipc_sock = tdir / "clip.sock"
        fake_fuzzel = tdir / "fake_fuzzel_clear.py"

        # Verify default storage under $HOME/ClipboardHistory when ASM_CLIP_DIR is unset
        srv1 = MockWaylandServer(wl_sock1)
        srv1.start()
        env = os.environ.copy()
        env.pop("ASM_CLIP_DIR", None)
        env["HOME"] = str(fake_home)
        env["WAYLAND_DISPLAY"] = str(wl_sock1)
        env["ASM_CLIP_SOCK"] = str(ipc_sock)
        env["ASM_CLIP_FUZZEL"] = str(fake_fuzzel)
        env["ASM_CLIP_TTL_SEC"] = "2"

        proc1 = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv1.dev_id != 0 and ipc_sock.exists(), desc="daemon 1 ready")
            o1 = srv1.push_selection({"text/plain;charset=utf-8": b"survive reboot item"})
            wait_until(lambda: o1 in srv1.destroyed_objs, desc="o1 saved")
            o2 = srv1.push_selection({"text/plain;charset=utf-8": b"manual delete me"})
            wait_until(lambda: o2 in srv1.destroyed_objs, desc="o2 saved")
        finally:
            proc1.terminate()
            proc1.wait(timeout=3)
            srv1.close()

        hist_dir = fake_home / "ClipboardHistory"
        assert_true((hist_dir / "index.bin").is_file(), "Missing default ~/ClipboardHistory/index.bin")

        # 1. Manual deletion of file 2.txt while daemon offline + reboot into daemon 2
        (hist_dir / "blobs" / "2.txt").unlink()
        wl_sock2 = tdir / "wl-2.sock"
        srv2 = MockWaylandServer(wl_sock2)
        srv2.start()
        env["WAYLAND_DISPLAY"] = str(wl_sock2)
        proc2 = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv2.dev_id != 0 and srv2.selection_ready.is_set(), desc="reboot restore set_selection")
            src_id = srv2.current_selection_source
            assert src_id is not None
            restored = srv2.read_from_source(src_id, "text/plain;charset=utf-8")
            assert_true(restored == b"survive reboot item", f"Wrong restored selection: {restored!r}")

            lst = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst) == 1 and lst[0].startswith("1\tT\t"), f"Orphan manual-deleted entry not pruned: {lst}")

            # 2. Test UI "[ Очистить историю ]" selection in fuzzel (index == count == 1)
            fake_fuzzel.write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\nsys.stdout.write('1\\n')\n", encoding="utf-8")
            fake_fuzzel.chmod(0o755)
            subprocess.run([BIN, "pick"], env=env, check=True, timeout=5)
            lst_after_ui = subprocess.check_output([BIN, "list"], env=env, text=True).strip()
            assert_true(lst_after_ui == "", f"UI clear failed: {lst_after_ui}")

            # 3. Test TTL expiry (ASM_CLIP_TTL_SEC=2 -> sleep >3s -> prune)
            o3 = srv2.push_selection({"text/plain": b"ephemeral 7d item"})
            wait_until(lambda: o3 in srv2.destroyed_objs, desc="o3 stored")
            time.sleep(3.1)
            subprocess.run([BIN, "prune"], env=env, check=True)
            lst_exp = subprocess.check_output([BIN, "list"], env=env, text=True).strip()
            assert_true(lst_exp == "", f"Expired item not pruned after TTL: {lst_exp}")
            assert_true(list((hist_dir / "blobs").iterdir()) == [], "Expired blob file left behind")
            print("  [PASS] ~/ClipboardHistory + reboot restore + manual delete sync + UI clear + TTL prune verified!")
        finally:
            proc2.terminate()
            proc2.wait(timeout=3)
            srv2.close()


def suite7_utf8_repair_7day_boundary_and_custom_delete() -> None:
    print("[Suite 7/7] UTF-8 Auto-Repair, Exact 7-Day (604800s) TTL & Shift+Delete Custom Keys")
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        wl_sock = tdir / "wl.sock"
        ipc_sock = tdir / "clip.sock"
        state_dir = tdir / "state"
        fake_fuzzel = tdir / "fake_fuzzel_keys.py"
        count_file = tdir / "fuzzel_calls.txt"
        args_file = tdir / "fuzzel_args.txt"
        count_file.write_text("0", encoding="utf-8")

        # 1st call: return index 0 with exit code 10 (custom-1 = Shift+Delete)
        # 2nd call: return exit code 1 (Esc) after recording argv (--select-index=0)
        fake_fuzzel.write_text(
            f"#!/usr/bin/env python3\n"
            f"import sys\n"
            f"from pathlib import Path\n"
            f"cf = Path({str(count_file)!r})\n"
            f"af = Path({str(args_file)!r})\n"
            f"n = int(cf.read_text()) + 1\n"
            f"cf.write_text(str(n))\n"
            f"af.write_text(' '.join(sys.argv[1:]))\n"
            f"sys.stdin.buffer.read()\n"
            f"if n == 1:\n"
            f"    sys.stdout.write('0\\n')\n"
            f"    sys.exit(10)\n"
            f"sys.exit(1)\n",
            encoding="utf-8",
        )
        fake_fuzzel.chmod(0o755)

        # Seed 2 items first, then inject broken UTF-8 + 7-day boundary timestamps!
        srv = MockWaylandServer(wl_sock)
        srv.start()
        env = os.environ.copy()
        env["WAYLAND_DISPLAY"] = str(wl_sock)
        env["ASM_CLIP_DIR"] = str(state_dir)
        env["ASM_CLIP_SOCK"] = str(ipc_sock)
        env["ASM_CLIP_FUZZEL"] = str(fake_fuzzel)
        env.pop("ASM_CLIP_TTL_SEC", None)  # Use exact 604800s default!

        proc = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv.dev_id != 0 and ipc_sock.exists(), desc="daemon ready")
            # Raw non-UTF-8 text/plain + broken bytes must be sanitized automatically
            o_raw = srv.push_selection({"text/plain": b"Valid\xffBad\xd1"})
            wait_until(lambda: o_raw in srv.destroyed_objs, desc="o_raw")
            o_keep = srv.push_selection({"text/plain": b"Keep 6d23h"})
            wait_until(lambda: o_keep in srv.destroyed_objs, desc="o_keep")
            o_old = srv.push_selection({"text/plain": b"Expire 7d10s"})
            wait_until(lambda: o_old in srv.destroyed_objs, desc="o_old")
            o_top = srv.push_selection({"text/plain": b"Top Delete Active"})
            wait_until(lambda: o_top in srv.destroyed_objs, desc="o_top")

            # Verify raw non-UTF-8 was sanitized cleanly on capture
            out_txt = subprocess.check_output([BIN, "list"], env=env, text=True)
            assert_true("Valid?Bad" in out_txt, f"Unexpected sanitized text: {out_txt!r}")
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            srv.close()

        # Patch index.bin offline: corrupt slot[1] preview UTF-8 (0xd1 tail),
        # set o_old (id=3) age = 604810s (>7d), o_keep (id=2) age = 604700s (<7d)
        idx_path = state_dir / "index.bin"
        buf = bytearray(idx_path.read_bytes())
        now = int(time.time())
        count = struct.unpack_from("<I", buf, 8)[0]
        assert_true(count == 4, f"Expected 4 slots, got {count}")
        for i in range(count):
            off = 16 + i * 128
            sid = struct.unpack_from("<Q", buf, off)[0]
            if sid == 3:  # o_old -> 7d + 10s
                struct.pack_into("<Q", buf, off + 24, now - 604810)
            elif sid == 2:  # o_keep -> 6d 23h 58m + inject trailing broken UTF-8 0xd1
                struct.pack_into("<Q", buf, off + 24, now - 604700)
                buf[off + 32 + 9] = 0xD1
                struct.pack_into("<H", buf, off + 22, 10)
        idx_path.write_bytes(buf)

        # Restart daemon -> must prune id=3 (>7d), keep id=2 (<7d), AND auto-repair broken 0xd1 UTF-8!
        wl_sock2 = tdir / "wl2.sock"
        srv2 = MockWaylandServer(wl_sock2)
        srv2.start()
        env["WAYLAND_DISPLAY"] = str(wl_sock2)
        proc2 = subprocess.Popen([BIN, "daemon"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_until(lambda: srv2.dev_id != 0 and srv2.selection_ready.is_set(), desc="daemon 2 ready & restored")
            assert_true(not (state_dir / "blobs" / "3.txt").exists(), "7d+10s blob 3.txt was not expired!")
            assert_true((state_dir / "blobs" / "2.txt").exists(), "6d23h blob 2.txt was prematurely pruned!")

            lst = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst) == 3, f"Expected 3 valid UTF-8 items after 7d prune, got {lst}")

            # Trigger Shift+Delete (custom-1 exit 10) on top active item (id=4)
            subprocess.run([BIN, "pick"], env=env, check=True, timeout=5)
            assert_true(count_file.read_text() == "2", f"Expected fuzzel reopen after Shift+Delete, calls={count_file.read_text()}")
            assert_true("--select-index=0" in args_file.read_text(), f"Missing --select-index=0: {args_file.read_text()}")
            lst2 = subprocess.check_output([BIN, "list"], env=env, text=True).strip().splitlines()
            assert_true(len(lst2) == 2 and all(not ln.startswith("4\t") for ln in lst2), f"Shift+Delete failed: {lst2}")
            assert_true(not (state_dir / "blobs" / "4.txt").exists(), "Deleted 4.txt still exists")
            wait_until(lambda: srv2.current_selection_source is None, desc="deleting active item cleared selection")

            # Trigger Ctrl+Shift+Delete (custom-2 exit 11) -> clear all remaining!
            fake_fuzzel.write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\nsys.exit(11)\n", encoding="utf-8")
            subprocess.run([BIN, "pick"], env=env, check=True, timeout=5)
            lst3 = subprocess.check_output([BIN, "list"], env=env, text=True).strip()
            assert_true(lst3 == "", f"custom-2 Ctrl+Shift+Delete failed: {lst3}")
            print("  [PASS] Sanitized bad UTF-8, kept 6d23h, expired 7d+10s, Shift+Delete & Ctrl+Shift+Delete work!")
        finally:
            proc2.terminate()
            proc2.wait(timeout=3)
            srv2.close()


def main() -> int:
    suite1_binary()
    suite2_capture_dedup_utf8_and_primary()
    suite3_png_fuzzel_pick_and_persistence()
    suite4_delete_clear_and_4mb_cap()
    suite5_memory_footprint()
    suite6_reboot_restore_ttl_manual_delete_and_ui_clear()
    suite7_utf8_repair_7day_boundary_and_custom_delete()
    print("\nALL ASM-CLIP SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
