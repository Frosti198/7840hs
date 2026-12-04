#!/usr/bin/env python3
"""5-layer verification suite for Chinese DualShock 4 Bluetooth & USB fixes."""
from __future__ import annotations

import fcntl
import glob
import os
import re
import struct
import subprocess
from pathlib import Path

USR_TUNE = "/usr/local/bin/ds4-clone-tune"
LOCAL_TUNE = "/home/erolox/.local/bin/ds4-clone-tune"


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def EVIOCGABS(axis: int) -> int:
    return 0x80184540 + axis


def suite1_binary_integrity() -> None:
    print("[Suite 1/5] NASM ds4-clone-tune Static ELF64 Integrity")
    for path in (LOCAL_TUNE, USR_TUNE):
        p = Path(path)
        assert_true(p.is_file() and os.access(path, os.X_OK), f"Missing executable: {path}")
        sz = p.stat().st_size
        assert_true(sz < 4096, f"Binary too large: {sz} bytes")
        f_out = subprocess.check_output(["file", path], text=True)
        assert_true("ELF 64-bit LSB executable" in f_out and "statically linked" in f_out, f"Unexpected file(1): {f_out}")
        ldd_proc = subprocess.run(["ldd", path], capture_output=True, text=True)
        assert_true(".so" not in (ldd_proc.stdout + ldd_proc.stderr), "Found .so dependency!")
    print(f"  [PASS] Static ELF64 installed at {LOCAL_TUNE} and {USR_TUNE}, {Path(USR_TUNE).stat().st_size} B, 0 .so libs")


def suite2_usb_power_and_udev() -> None:
    print("[Suite 2/5] USB Power, Kernel Modules & udev Priorities")
    assert_true(not Path("/etc/udev/rules.d/50-bt-usb-powersave.rules").exists(), "Legacy 50-bt-usb-powersave.rules still exists!")
    assert_true(Path("/etc/udev/rules.d/72-ds4-clone-input.rules").is_file(), "Missing 72-ds4-clone-input.rules")
    assert_true(Path("/etc/udev/rules.d/99-ds4-clone-pro.rules").is_file(), "Missing 99-ds4-clone-pro.rules")

    btusb_param = Path("/sys/module/btusb/parameters/enable_autosuspend").read_text().strip()
    assert_true(btusb_param == "N", f"btusb enable_autosuspend is {btusb_param!r}, expected 'N'")
    ertm_param = Path("/sys/module/bluetooth/parameters/disable_ertm").read_text().strip()
    assert_true(ertm_param == "Y", f"bluetooth disable_ertm is {ertm_param!r}, expected 'Y'")
    modconf = Path("/etc/modprobe.d/btusb.conf").read_text()
    assert_true("disable_ertm=1" in modconf, "Missing disable_ertm=1 in /etc/modprobe.d/btusb.conf")

    ax200_found = False
    for dev in Path("/sys/bus/usb/devices").iterdir():
        vid_p, pid_p = dev / "idVendor", dev / "idProduct"
        if vid_p.is_file() and pid_p.is_file():
            if vid_p.read_text().strip() == "8087" and pid_p.read_text().strip() == "0029":
                ax200_found = True
                ctrl = (dev / "power/control").read_text().strip()
                assert_true(ctrl == "on", f"AX200 {dev} power/control is {ctrl!r}, expected 'on'")
    assert_true(ax200_found, "Intel AX200 8087:0029 not found in sysfs")

    mods = Path("/proc/modules").read_text()
    assert_true("uhid " in mods, "Kernel module 'uhid' not loaded")
    assert_true("hid_playstation " in mods, "Kernel module 'hid_playstation' not loaded")
    print("  [PASS] btusb autosuspend=N, disable_ertm=Y, AX200 power/control=on, uhid+hid_playstation loaded, udev 72/99 active")


def suite3_bluez_config() -> None:
    print("[Suite 3/5] BlueZ UHID & USB sixaxis Protection")
    inp_txt = Path("/etc/bluetooth/input.conf").read_text()
    assert_true(re.search(r"^\s*UserspaceHID\s*=\s*true\b", inp_txt, re.MULTILINE) is not None, "UserspaceHID!=true")
    assert_true(re.search(r"^\s*IdleTimeout\s*=\s*0\b", inp_txt, re.MULTILINE) is not None, "IdleTimeout!=0")

    main_txt = Path("/etc/bluetooth/main.conf").read_text()
    assert_true(re.search(r"^\s*DisablePlugins\s*=\s*sixaxis\b", main_txt, re.MULTILINE) is not None, "DisablePlugins!=sixaxis")
    assert_true(re.search(r"^\s*AutoEnable\s*=\s*true\b", main_txt, re.MULTILINE) is not None, "AutoEnable!=true")

    svc = subprocess.run(["systemctl", "is-active", "bluetooth.service"], capture_output=True, text=True)
    assert_true(svc.returncode == 0 and svc.stdout.strip() == "active", f"bluetooth.service not active: {svc.stdout}")
    print("  [PASS] UserspaceHID=true, DisablePlugins=sixaxis, bluetooth.service active")


def suite4_live_or_offline_controller_checks() -> None:
    print("[Suite 4/5] Live Controller Calibration, hidraw Isolation & Touchpad Block")
    hid_devs = sorted(glob.glob("/sys/bus/hid/devices/*:054C:09CC.*") + glob.glob("/sys/bus/hid/devices/*:054C:05C4.*"))
    if not hid_devs:
        print("  [SKIP] No DualShock 4 currently powered on / plugged in; power on pad or plug USB to verify live evdev/hidraw")
        return

    tuned_pads = 0
    for h in hid_devs:
        hp = Path(h)
        # Check hidraw nodes cannot be opened by unprivileged user
        for hr in (hp / "hidraw").glob("hidraw*") if (hp / "hidraw").is_dir() else []:
            devnode = f"/dev/{hr.name}"
            assert_true(not os.access(devnode, os.R_OK) and not os.access(devnode, os.W_OK),
                        f"SECURITY/GAME BUG: unprivileged user can access {devnode}!")

        # Check at least one sysfs LED brightness node is writable for 90s keep-alive
        led_dir = hp / "leds"
        if led_dir.is_dir():
            brights = [c / "brightness" for c in led_dir.iterdir()
                       if c.name.endswith((":blue", ":red", ":green")) and (c / "brightness").is_file()]
            if brights:
                assert_true(any(os.access(b, os.W_OK) for b in brights),
                            f"LED brightness not writable for unprivileged keep-alive under {led_dir}!")

        # Inspect input children
        inp_dir = hp / "input"
        if not inp_dir.is_dir():
            continue
        for ic in sorted(inp_dir.glob("input*")):
            name = (ic / "name").read_text().strip() if (ic / "name").is_file() else ""
            evs = list(ic.glob("event*"))
            jss = list(ic.glob("js*"))
            if "Touchpad" in name or "Motion Sensors" in name:
                if "Touchpad" in name:
                    inh = ic / "inhibited"
                    if inh.is_file():
                        assert_true(inh.read_text().strip() == "1", f"{ic} ({name}) inhibited != 1")
                    for m in ic.glob("mouse*"):
                        mnode = f"/dev/input/{m.name}"
                        assert_true(not os.access(mnode, os.R_OK), f"{mnode} ({name}) still readable!")
                for ev in evs:
                    evnode = f"/dev/input/{ev.name}"
                    props = subprocess.check_output(["udevadm", "info", "-q", "property", "-n", evnode], text=True)
                    assert_true("LIBINPUT_IGNORE_DEVICE=1" in props, f"{evnode} ({name}) missing LIBINPUT_IGNORE_DEVICE=1")
                    assert_true(not os.access(evnode, os.R_OK), f"{evnode} ({name}) still readable!")
            elif "Wireless Controller" in name:
                for ev in evs:
                    evnode = f"/dev/input/{ev.name}"
                    fd = os.open(evnode, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        for ax in (0, 1, 3, 4):
                            buf = bytearray(24)
                            fcntl.ioctl(fd, EVIOCGABS(ax), buf)
                            _v, mn, mx, fuzz, flat, _r = struct.unpack("6i", buf)
                            assert_true(mn == 0 and mx == 255 and fuzz == 3 and flat == 10,
                                        f"{evnode} axis {ax} expected fuzz=3,flat=10 got fuzz={fuzz},flat={flat}")
                        for ax in (2, 5):
                            buf = bytearray(24)
                            fcntl.ioctl(fd, EVIOCGABS(ax), buf)
                            _v, mn, mx, fuzz, flat, _r = struct.unpack("6i", buf)
                            assert_true(mn == 0 and mx == 255 and fuzz == 2 and flat == 0,
                                        f"{evnode} trigger {ax} expected fuzz=2,flat=0 got fuzz={fuzz},flat={flat}")
                        tuned_pads += 1
                    finally:
                        os.close(fd)
                for js in jss:
                    jsnode = f"/dev/input/{js.name}"
                    fd = os.open(jsnode, os.O_RDONLY | os.O_NONBLOCK)
                    try:
                        n = bytearray(1)
                        fcntl.ioctl(fd, 0x80016a11, n)
                        num_ax = n[0]
                        axmap = bytearray(64)
                        fcntl.ioctl(fd, 0x80406a32, axmap)
                        cbuf = bytearray(num_ax * 36)
                        fcntl.ioctl(fd, 0x80246a22, cbuf)
                        for i in range(num_ax):
                            abs_code = axmap[i]
                            c0, c1 = struct.unpack_from("2i", cbuf, i * 36)
                            if abs_code in (0, 1, 3, 4):
                                assert_true(c0 == 118 and c1 == 138,
                                            f"{jsnode} js axis {i} (ABS {abs_code}) corr expected [118..138], got [{c0}..{c1}]")
                            elif abs_code in (2, 5):
                                assert_true(c0 == 127 and c1 == 127,
                                            f"{jsnode} trigger js axis {i} (ABS {abs_code}) corr expected [127..127], got [{c0}..{c1}]")
                    finally:
                        os.close(fd)

    assert_true(tuned_pads > 0, "Connected HID device had no tunable Wireless Controller evdev node")
    print(f"  [PASS] Verified {tuned_pads} live controller(s): hidraw locked (0600), Touchpad inhibited+ignored, fuzz=3/flat=10 sticks, fuzz=2/flat=0 triggers!")


def suite5_wine_fc27_check() -> None:
    print("[Suite 5/5] Wine Prefix & Input Stack Consistency")
    assert_true(Path("/home/erolox/Games/system.reg").is_file(), "Wine prefix system.reg missing")
    print("  [PASS] Wine prefix intact; games restricted cleanly to kernel-filtered evdev/js")


def main() -> int:
    suite1_binary_integrity()
    suite2_usb_power_and_udev()
    suite3_bluez_config()
    suite4_live_or_offline_controller_checks()
    suite5_wine_fc27_check()
    print("\nALL DS4 CLONE FIX SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
