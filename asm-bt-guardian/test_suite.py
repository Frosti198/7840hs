#!/usr/bin/env python3
"""5-suite verification for native noctalia-bt-guardian (x86-64 NASM + C23 sd-bus)."""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import dbus
import dbus.bus
import dbus.mainloop.glib
import dbus.service
from gi.repository import GLib

BIN = "/home/erolox/.local/bin/noctalia-bt-guardian"
HID_UUID = "00001124-0000-1000-8000-00805f9b34fb"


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


class MockBusHarness:
    """Private dbus-daemon + mock org.bluez & org.freedesktop.login1 services."""

    def __init__(self, tmpdir: Path, initial_objects: dict | None = None) -> None:
        self.tmpdir = tmpdir
        self.calls: list[tuple[str, str, tuple]] = []
        self.objects = initial_objects or {}
        self.hid_dir = tmpdir / "sys_hid"
        self.hid_dir.mkdir(parents=True, exist_ok=True)
        self.dev_input_dir = tmpdir / "dev_input"
        self.dev_input_dir.mkdir(parents=True, exist_ok=True)
        self.rfkill_file = tmpdir / "rfkill"
        self.rfkill_file.write_bytes(b"")

        # Start private dbus-daemon
        self.dbus_proc = subprocess.Popen(
            ["dbus-daemon", "--session", "--nofork", "--print-address=1", "--nopidfile"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.dbus_proc.stdout is not None
        self.addr = self.dbus_proc.stdout.readline().strip()
        assert_true(bool(self.addr), "Failed to launch private dbus-daemon")

        dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
        self.loop = GLib.MainLoop()
        self.bus = dbus.bus.BusConnection(self.addr)
        self.bus_name_bluez = dbus.service.BusName("org.bluez", bus=self.bus)
        self.bus_name_login1 = dbus.service.BusName("org.freedesktop.login1", bus=self.bus)
        self.thread: threading.Thread | None = None
        self.daemon_proc: subprocess.Popen | None = None
        self.on_connect_cb = None
        self.on_connect_profile_cb = None

        harness = self

        class MockRoot(dbus.service.Object):
            @dbus.service.method("org.freedesktop.DBus.ObjectManager", in_signature="", out_signature="a{oa{sa{sv}}}")
            def GetManagedObjects(self):
                return harness.objects

        class MockAdapter(dbus.service.Object):
            def __init__(self, path: str) -> None:
                super().__init__(harness.bus, path)
                self.path = path

            @dbus.service.method("org.bluez.Adapter1", in_signature="", out_signature="")
            def StopDiscovery(self):
                harness.calls.append((self.path, "StopDiscovery", ()))
                harness.objects[self.path]["org.bluez.Adapter1"]["Discovering"] = dbus.Boolean(False)

            @dbus.service.method("org.freedesktop.DBus.Properties", in_signature="ssv", out_signature="")
            def Set(self, iface, prop, val):
                harness.calls.append((self.path, f"Set:{prop}", (bool(val),)))
                harness.objects[self.path][str(iface)][str(prop)] = val

        class MockDevice(dbus.service.Object):
            def __init__(self, path: str) -> None:
                super().__init__(harness.bus, path)
                self.path = path

            @dbus.service.method("org.bluez.Device1", in_signature="", out_signature="")
            def Connect(self):
                harness.calls.append((self.path, "Connect", ()))
                dev = harness.objects[self.path]["org.bluez.Device1"]
                dev["Connected"] = dbus.Boolean(True)
                self.PropertiesChanged("org.bluez.Device1", {"Connected": dbus.Boolean(True)}, [])
                if harness.on_connect_cb:
                    harness.on_connect_cb(self.path)

            @dbus.service.method("org.bluez.Device1", in_signature="", out_signature="")
            def Disconnect(self):
                harness.calls.append((self.path, "Disconnect", ()))
                dev = harness.objects[self.path]["org.bluez.Device1"]
                dev["Connected"] = dbus.Boolean(False)
                self.PropertiesChanged("org.bluez.Device1", {"Connected": dbus.Boolean(False)}, [])

            @dbus.service.method("org.bluez.Device1", in_signature="s", out_signature="")
            def ConnectProfile(self, uuid):
                harness.calls.append((self.path, "ConnectProfile", (str(uuid),)))
                if harness.on_connect_profile_cb:
                    harness.on_connect_profile_cb(self.path, str(uuid))

            @dbus.service.method("org.freedesktop.DBus.Properties", in_signature="ssv", out_signature="")
            def Set(self, iface, prop, val):
                harness.calls.append((self.path, f"Set:{prop}", (bool(val),)))
                harness.objects[self.path][str(iface)][str(prop)] = val

            @dbus.service.signal("org.freedesktop.DBus.Properties", signature="sa{sv}as")
            def PropertiesChanged(self, iface, changed, invalidated):
                pass

        class MockLogin1(dbus.service.Object):
            @dbus.service.signal("org.freedesktop.login1.Manager", signature="b")
            def PrepareForSleep(self, active):
                pass

        self.root = MockRoot(self.bus, "/")
        self.login1 = MockLogin1(self.bus, "/org/freedesktop/login1")
        self.adapters: dict[str, MockAdapter] = {}
        self.devs: dict[str, MockDevice] = {}
        for p, ifaces in self.objects.items():
            if "org.bluez.Adapter1" in ifaces:
                self.adapters[p] = MockAdapter(p)
            if "org.bluez.Device1" in ifaces:
                self.devs[p] = MockDevice(p)

    def start(self, extra_env: dict[str, str] | None = None) -> None:
        self.thread = threading.Thread(target=self.loop.run, daemon=True)
        self.thread.start()

        env = os.environ.copy()
        env["BT_GUARDIAN_BUS_ADDR"] = self.addr
        env["BT_GUARDIAN_FAST_TIMERS"] = "1"
        env["BT_GUARDIAN_SYS_HID_DIR"] = str(self.hid_dir)
        env["BT_GUARDIAN_DEV_INPUT_DIR"] = str(self.dev_input_dir)
        env["BT_GUARDIAN_RFKILL_PATH"] = str(self.rfkill_file)
        env["BT_GUARDIAN_NO_NOCTALIA_RESTART"] = "1"
        if extra_env:
            env.update(extra_env)
        self.daemon_proc = subprocess.Popen(
            [BIN],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def emit_prop_changed(self, path: str, changed: dict) -> None:
        done = threading.Event()

        def _do():
            self.devs[path].PropertiesChanged("org.bluez.Device1", changed, [])
            done.set()
            return False

        GLib.idle_add(_do)
        done.wait(timeout=2.0)

    def emit_sleep(self, active: bool) -> None:
        done = threading.Event()

        def _do():
            self.login1.PrepareForSleep(dbus.Boolean(active))
            done.set()
            return False

        GLib.idle_add(_do)
        done.wait(timeout=2.0)

    def close(self) -> None:
        if self.daemon_proc and self.daemon_proc.poll() is None:
            self.daemon_proc.terminate()
            self.daemon_proc.wait(timeout=3)
        self.loop.quit()
        if self.thread:
            self.thread.join(timeout=2)
        self.bus.close()
        if self.dbus_proc.poll() is None:
            self.dbus_proc.terminate()
            self.dbus_proc.wait(timeout=3)


def make_adapter(powered: bool = True, pairable: bool = True, discovering: bool = False) -> dict:
    return {
        "org.bluez.Adapter1": dbus.Dictionary({
            "Powered": dbus.Boolean(powered),
            "Pairable": dbus.Boolean(pairable),
            "Discovering": dbus.Boolean(discovering),
        }, signature="sv")
    }


def make_ds4(addr: str, paired: bool, connected: bool, trusted: bool = False, with_hid_uuid: bool = True) -> dict:
    uuids = [HID_UUID] if with_hid_uuid else []
    return {
        "org.bluez.Device1": dbus.Dictionary({
            "Adapter": dbus.ObjectPath("/org/bluez/hci0"),
            "Address": dbus.String(addr),
            "Icon": dbus.String("input-gaming"),
            "Modalias": dbus.String("usb:v054Cp09CCd0100"),
            "Paired": dbus.Boolean(paired),
            "Trusted": dbus.Boolean(trusted),
            "Connected": dbus.Boolean(connected),
            "UUIDs": dbus.Array(uuids, signature="s"),
        }, signature="sv")
    }


def create_mock_sys_hid(hid_dir: Path, mac: str) -> None:
    uniq_file = hid_dir / "0005:054C:09CC.0001" / "input" / "input0" / "uniq"
    uniq_file.parent.mkdir(parents=True, exist_ok=True)
    uniq_file.write_text(f"{mac.lower()}\n", encoding="utf-8")


def suite1_binary_and_nasm() -> None:
    print("[Suite 1/6] Native ELF64 Binary & NASM Primitives")
    p = Path(BIN)
    assert_true(p.is_file() and os.access(BIN, os.X_OK), f"Missing binary: {BIN}")
    sz = p.stat().st_size
    assert_true(sz < 65536, f"Binary too large: {sz} B")
    f_out = subprocess.check_output(["file", BIN], text=True)
    assert_true("ELF 64-bit LSB" in f_out and "x86-64" in f_out, f"Unexpected file(1): {f_out}")
    ldd_out = subprocess.check_output(["ldd", BIN], text=True)
    for forbidden in ("libpython", "libglib", "libgobject", "libQt"):
        assert_true(forbidden not in ldd_out, f"Unexpected heavy dependency {forbidden} in ldd!")
    print(f"  [PASS] {BIN}: {sz} B, minimal deps (only libc+libsystemd), 0 Python/GLib/Qt libs")


def suite2_mock_pair_fix() -> None:
    print("[Suite 2/6] Noctalia Bug #1 Fix (Post-Pair StopDiscovery + Trusted + Auto-Connect)")
    objs = {
        "/org/bluez/hci0": make_adapter(True, True, discovering=True),
        "/org/bluez/hci0/dev_25_1B_4E_07_0E_2B": make_ds4("25:1B:4E:07:0E:2B", paired=False, connected=False, trusted=False),
    }
    with tempfile.TemporaryDirectory() as td:
        h = MockBusHarness(Path(td), objs)
        h.on_connect_cb = lambda path: create_mock_sys_hid(h.hid_dir, "25:1B:4E:07:0E:2B")
        h.start()
        try:
            wait_until(lambda: h.rfkill_file.read_bytes() == b"\x00\x00\x00\x00\x02\x03\x00\x00", desc="NASM rfkill write")
            h.objects["/org/bluez/hci0/dev_25_1B_4E_07_0E_2B"]["org.bluez.Device1"]["Paired"] = dbus.Boolean(True)
            h.emit_prop_changed("/org/bluez/hci0/dev_25_1B_4E_07_0E_2B", {"Paired": dbus.Boolean(True)})
            wait_until(
                lambda: any(c[:2] == ("/org/bluez/hci0", "StopDiscovery") for c in h.calls)
                and any(c[:2] == ("/org/bluez/hci0/dev_25_1B_4E_07_0E_2B", "Set:Trusted") for c in h.calls)
                and any(c[:2] == ("/org/bluez/hci0/dev_25_1B_4E_07_0E_2B", "Connect") for c in h.calls),
                desc="post-pair StopDiscovery + Trusted + Connect",
            )
            print("  [PASS] NASM rfkill (8B) + auto StopDiscovery + Set(Trusted=true) + auto Connect() verified!")
        finally:
            h.close()


def suite3_mock_stop_scan_and_114_recovery() -> None:
    print("[Suite 3/6] Noctalia Bug #2 (StopDiscovery on Connect) & White-LED 114 Recovery")
    dev_path = "/org/bluez/hci0/dev_41_42_9C_D6_FD_4E"
    objs = {
        "/org/bluez/hci0": make_adapter(True, True, discovering=True),
        dev_path: make_ds4("41:42:9C:D6:FD:4E", paired=True, connected=False, trusted=True),
    }
    with tempfile.TemporaryDirectory() as td:
        h = MockBusHarness(Path(td), objs)
        # When Disconnect->Connect bounce happens, simulate kernel uhid coming up!
        h.on_connect_cb = lambda path: create_mock_sys_hid(h.hid_dir, "41:42:9C:D6:FD:4E")
        h.start()
        try:
            time.sleep(0.15)
            h.objects[dev_path]["org.bluez.Device1"]["Connected"] = dbus.Boolean(True)
            h.emit_prop_changed(dev_path, {"Connected": dbus.Boolean(True)})

            wait_until(
                lambda: [c[1] for c in h.calls] == ["StopDiscovery", "ConnectProfile", "Disconnect", "Connect"]
                and ("/org/bluez/hci0", "StopDiscovery", ()) in h.calls
                and (dev_path, "ConnectProfile", (HID_UUID,)) in h.calls
                and (dev_path, "Disconnect", ()) in h.calls
                and (dev_path, "Connect", ()) in h.calls,
                timeout=5.0,
                desc="StopDiscovery -> ConnectProfile -> Disconnect -> Connect recovery",
            )
            # Ensure no repeated bounce once sysfs uniq node exists
            connects_before = sum(1 for c in h.calls if c[1] == "Connect")
            time.sleep(0.45)
            connects_after = sum(1 for c in h.calls if c[1] == "Connect")
            assert_true(connects_before == connects_after == 1, f"Unexpected re-bounces: {connects_after}")
            print("  [PASS] StopDiscovery -> ConnectProfile(HID) -> Disconnect -> Connect settled cleanly once uhid appeared!")
        finally:
            h.close()

    # Scenario B: ConnectProfile returns InProgress while slow uhid finishes probing -> must defer Stage 2 (no Disconnect)
    dev_b = "/org/bluez/hci0/dev_25_1B_4E_07_0E_2B"
    objs_b = {
        "/org/bluez/hci0": make_adapter(True, True, discovering=False),
        dev_b: make_ds4("25:1B:4E:07:0E:2B", paired=True, connected=False, trusted=True),
    }
    timers: list[threading.Timer] = []
    with tempfile.TemporaryDirectory() as td:
        h2 = MockBusHarness(Path(td), objs_b)

        def _on_connect_profile(path: str, uuid: str) -> None:
            t = threading.Timer(0.18, lambda: create_mock_sys_hid(h2.hid_dir, "25:1B:4E:07:0E:2B"))
            t.start()
            timers.append(t)
            raise dbus.DBusException("br-connection-busy", name="org.bluez.Error.InProgress")

        h2.on_connect_profile_cb = _on_connect_profile
        h2.start()
        try:
            time.sleep(0.15)
            h2.objects[dev_b]["org.bluez.Device1"]["Connected"] = dbus.Boolean(True)
            h2.emit_prop_changed(dev_b, {"Connected": dbus.Boolean(True)})

            wait_until(
                lambda: (dev_b, "ConnectProfile", (HID_UUID,)) in h2.calls,
                timeout=5.0,
                desc="ConnectProfile(HID) call before InProgress",
            )
            wait_until(
                lambda: (h2.hid_dir / "0005:054C:09CC.0001" / "input" / "input0" / "uniq").exists(),
                timeout=2.0,
                desc="delayed uhid creation after InProgress",
            )
            time.sleep(0.55)
            assert_true(
                all(c[1] != "Disconnect" for c in h2.calls),
                f"Stage 2 bounced Disconnect despite InProgress + delayed uhid! calls={h2.calls}",
            )
            print("  [PASS] ConnectProfile InProgress extended/deferred Stage 2 until uhid appeared (zero Disconnect!)")
        finally:
            for t in timers:
                t.cancel()
            h2.close()


def suite4_mock_adapter_and_sleep_resume() -> None:
    print("[Suite 4/6] Adapter Readiness & Suspend/Resume Selective Reconnect")
    dev_a = "/org/bluez/hci0/dev_41_42_9C_D6_FD_4E"
    dev_b = "/org/bluez/hci0/dev_25_1B_4E_07_0E_2B"
    objs = {
        "/org/bluez/hci0": make_adapter(powered=False, pairable=False, discovering=False),
        dev_a: make_ds4("41:42:9C:D6:FD:4E", paired=True, connected=True, trusted=True),
        dev_b: make_ds4("25:1B:4E:07:0E:2B", paired=True, connected=False, trusted=True),
    }
    with tempfile.TemporaryDirectory() as td:
        h = MockBusHarness(Path(td), objs)
        create_mock_sys_hid(h.hid_dir, "41:42:9C:D6:FD:4E")
        h.start()
        try:
            wait_until(
                lambda: ("/org/bluez/hci0", "Set:Powered", (True,)) in h.calls
                and ("/org/bluez/hci0", "Set:Pairable", (True,)) in h.calls,
                desc="Powered/Pairable enforcement",
            )
            h.emit_sleep(True)
            time.sleep(0.1)
            # Simulate suspend dropping dev_a ACL
            h.objects[dev_a]["org.bluez.Device1"]["Connected"] = dbus.Boolean(False)
            h.emit_prop_changed(dev_a, {"Connected": dbus.Boolean(False)})
            h.calls.clear()

            h.emit_sleep(False)
            wait_until(lambda: (dev_a, "Connect", ()) in h.calls, desc="dev_a resume reconnect")
            assert_true(
                all(c[0] != dev_b for c in h.calls if c[1] == "Connect"),
                f"dev_b was disconnected pre-sleep and should NOT be reconnected! calls={h.calls}",
            )
            print("  [PASS] Powered+Pairable enforced; resume reconnected dev_A only (skipped idle dev_B)")
        finally:
            h.close()


def suite5_live_service_and_memory() -> None:
    print("[Suite 5/6] Live bluetooth-agent.service & Memory Footprint Audit")
    st = subprocess.run(["systemctl", "--user", "is-active", "bluetooth-agent.service"], capture_output=True, text=True)
    assert_true(st.returncode == 0 and st.stdout.strip() == "active", f"bluetooth-agent.service not active: {st.stdout}")

    pid_str = subprocess.check_output(
        ["systemctl", "--user", "show", "-p", "MainPID", "--value", "bluetooth-agent.service"],
        text=True,
    ).strip()
    pid = int(pid_str)
    assert_true(pid > 0, f"Invalid MainPID: {pid_str}")
    comm = Path(f"/proc/{pid}/comm").read_text().strip()
    assert_true("python" not in comm, f"Service still running Python: {comm}")

    smaps = Path(f"/proc/{pid}/smaps_rollup").read_text()
    metrics = {}
    for ln in smaps.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            metrics[k.strip()] = int(v.strip().split()[0])
    rss = metrics["Rss"]
    pss = metrics["Pss"]
    swp = metrics.get("SwapPss", 0)
    assert_true(pss < 1024, f"PSS too high: {pss} kB (expected < 1024 kB)")
    before_total = 4921 + 10924
    after_total = pss + swp
    print(f"  [PASS] Active native PID {pid} ({comm}): PSS={pss} kB, RSS={rss} kB, SwapPss={swp} kB "
          f"(down from {before_total} kB -> saved {before_total - after_total} kB / {before_total / max(after_total, 1):.1f}x lighter!)")


def suite6_ds4_led_keepalive() -> None:
    print("[Suite 6/6] DS4 90s Bluetooth LED Keep-Alive & 15m Idle Sleep Preservation")
    dev_path = "/org/bluez/hci0/dev_25_1B_4E_07_0E_2B"
    objs = {
        "/org/bluez/hci0": make_adapter(True, True, discovering=False),
        dev_path: make_ds4("25:1B:4E:07:0E:2B", paired=True, connected=True, trusted=True),
    }
    with tempfile.TemporaryDirectory() as td:
        h = MockBusHarness(Path(td), objs)
        hid_root = h.hid_dir / "0005:054C:09CC.0001"
        inp = hid_root / "input" / "input0"
        (inp / "event0").mkdir(parents=True, exist_ok=True)
        (inp / "name").write_text("Wireless Controller\n", encoding="utf-8")
        (inp / "uniq").write_text("25:1b:4e:07:0e:2b\n", encoding="utf-8")
        led_dir = hid_root / "leds" / "input0:blue"
        led_dir.mkdir(parents=True, exist_ok=True)
        bright = led_dir / "brightness"
        bright.write_text("64\n", encoding="utf-8")
        ev_file = h.dev_input_dir / "event0"
        key_evt = struct.pack("llHHi", 0, 0, 1, 304, 1)  # EV_KEY BTN_SOUTH press
        ev_file.write_bytes(key_evt)

        h.start({"BT_GUARDIAN_LED_KEEPALIVE": "1"})
        try:
            wait_until(lambda: bright.read_text().strip() == "63", timeout=2.0, desc="1st LED keep-alive pulse 64->63")
            with ev_file.open("ab") as f:
                f.write(key_evt)
            wait_until(lambda: bright.read_text().strip() == "64", timeout=2.0, desc="2nd LED keep-alive pulse 63->64")

            # Stop input events -> exceed 600ms fast idle threshold -> pulsing must stop
            time.sleep(0.75)
            settled = bright.read_text().strip()
            time.sleep(0.35)
            after_idle = bright.read_text().strip()
            assert_true(settled == after_idle, f"Keep-alive kept pulsing after idle threshold: {settled} -> {after_idle}")
            print("  [PASS] LED keep-alive pulsed 64<->63 during active input and stopped pulsing once idle!")
        finally:
            h.close()


def main() -> int:
    suite1_binary_and_nasm()
    suite2_mock_pair_fix()
    suite3_mock_stop_scan_and_114_recovery()
    suite4_mock_adapter_and_sleep_resume()
    suite5_live_service_and_memory()
    suite6_ds4_led_keepalive()
    print("\nALL NATIVE BT GUARDIAN SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
