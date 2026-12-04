#!/usr/bin/env bash
set -euo pipefail

if [[ ${EUID:-$(id -u)} -ne 0 ]]; then
    echo "Error: run as root (e.g. pkexec $0)" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TUNE_SRC="${SCRIPT_DIR}/ds4-clone-tune"

echo "[1/7] Installing /usr/local/bin/ds4-clone-tune..."
install -Dm755 "$TUNE_SRC" /usr/local/bin/ds4-clone-tune

echo "[2/7] Replacing broken priority-50 BT USB powersave rule..."
rm -f /etc/udev/rules.d/50-bt-usb-powersave.rules

echo "[3/7] Installing priority-72 uaccess isolation rule (hidraw + phantom Touchpad + Motion)..."
cat > /etc/udev/rules.d/72-ds4-clone-input.rules <<'EOF'
# Managed by ds4-clone-pro — block raw hidraw bypass (double input / BT rumble freeze)
ACTION=="add|change", SUBSYSTEM=="hidraw", KERNELS=="*:054C:09CC.*", MODE="0600", TAG-="uaccess", TAG-="seat"
ACTION=="add|change", SUBSYSTEM=="hidraw", KERNELS=="*:054C:05C4.*", MODE="0600", TAG-="uaccess", TAG-="seat"

# Inhibit phantom clone Touchpad directly in Linux input core
ACTION=="add|change", SUBSYSTEM=="input", KERNEL=="input*", ATTR{id/vendor}=="054c", ATTR{id/product}=="09cc", ATTR{name}=="*Touchpad*", TEST=="inhibited", ATTR{inhibited}="1"
ACTION=="add|change", SUBSYSTEM=="input", KERNEL=="input*", ATTR{id/vendor}=="054c", ATTR{id/product}=="05c4", ATTR{name}=="*Touchpad*", TEST=="inhibited", ATTR{inhibited}="1"

# Disable phantom clone Touchpad (mouse cursor hijack / Niri focus loss) & Motion Sensors
ACTION=="add|change", SUBSYSTEM=="input", ATTRS{id/vendor}=="054c", ATTRS{id/product}=="09cc", ATTRS{name}=="*Touchpad*", ENV{LIBINPUT_IGNORE_DEVICE}="1", ENV{ID_INPUT_TOUCHPAD}="", ENV{ID_INPUT_MOUSE}="", MODE="0600", TAG-="uaccess", TAG-="seat"
ACTION=="add|change", SUBSYSTEM=="input", ATTRS{id/vendor}=="054c", ATTRS{id/product}=="05c4", ATTRS{name}=="*Touchpad*", ENV{LIBINPUT_IGNORE_DEVICE}="1", ENV{ID_INPUT_TOUCHPAD}="", ENV{ID_INPUT_MOUSE}="", MODE="0600", TAG-="uaccess", TAG-="seat"
ACTION=="add|change", SUBSYSTEM=="input", ATTRS{id/vendor}=="054c", ATTRS{id/product}=="09cc", ATTRS{name}=="*Motion Sensors*", ENV{LIBINPUT_IGNORE_DEVICE}="1", ENV{ID_INPUT_JOYSTICK}="", ENV{ID_INPUT_ACCELEROMETER}="", MODE="0600", TAG-="uaccess", TAG-="seat"
ACTION=="add|change", SUBSYSTEM=="input", ATTRS{id/vendor}=="054c", ATTRS{id/product}=="05c4", ATTRS{name}=="*Motion Sensors*", ENV{LIBINPUT_IGNORE_DEVICE}="1", ENV{ID_INPUT_JOYSTICK}="", ENV{ID_INPUT_ACCELEROMETER}="", MODE="0600", TAG-="uaccess", TAG-="seat"
EOF

echo "[4/7] Installing priority-99 USB power & NASM auto-calibration rule..."
cat > /etc/udev/rules.d/99-ds4-clone-pro.rules <<'EOF'
# Managed by ds4-clone-pro — disable USB autosuspend on Intel AX200 BT and wired DS4
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="8087", ATTR{idProduct}=="0029", ENV{ID_AUTOSUSPEND}="0", TEST=="power/control", ATTR{power/control}="on"
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="054c", ATTR{idProduct}=="09cc", ENV{ID_AUTOSUSPEND}="0", TEST=="power/control", ATTR{power/control}="on"
ACTION=="add|change", SUBSYSTEM=="usb", ATTR{idVendor}=="054c", ATTR{idProduct}=="05c4", ENV{ID_AUTOSUSPEND}="0", TEST=="power/control", ATTR{power/control}="on"

# Apply kernel ADC noise filter (fuzz=3, flat=10 sticks; fuzz=2, flat=0 triggers) on USB and BT connect
ACTION=="add|change", SUBSYSTEM=="input", KERNEL=="event*|js*", ATTRS{id/vendor}=="054c", ATTRS{id/product}=="09cc", ATTRS{name}=="*Wireless Controller", RUN+="/usr/local/bin/ds4-clone-tune $devnode"
ACTION=="add|change", SUBSYSTEM=="input", KERNEL=="event*|js*", ATTRS{id/vendor}=="054c", ATTRS{id/product}=="05c4", ATTRS{name}=="*Wireless Controller", RUN+="/usr/local/bin/ds4-clone-tune $devnode"

# Allow unprivileged noctalia-bt-guardian to send 1-LSB LED keep-alive pulses over hid-playstation
ACTION=="add|change", SUBSYSTEM=="leds", KERNELS=="*:054C:09CC.*", RUN+="/usr/bin/chmod 0666 /sys%p/brightness"
ACTION=="add|change", SUBSYSTEM=="leds", KERNELS=="*:054C:05C4.*", RUN+="/usr/bin/chmod 0666 /sys%p/brightness"
EOF

echo "[5/7] Configuring btusb autosuspend, disable_ertm=1 & module autoload (uhid, hid_playstation)..."
cat > /etc/modprobe.d/btusb.conf <<'EOF'
options btusb enable_autosuspend=0
options bluetooth disable_ertm=1
EOF

cat > /etc/modules-load.d/playstation-bt.conf <<'EOF'
uhid
hid_playstation
EOF

modprobe uhid || true
modprobe hid_playstation || true
if [[ -w /sys/module/btusb/parameters/enable_autosuspend ]]; then
    echo N > /sys/module/btusb/parameters/enable_autosuspend || true
fi
if [[ -w /sys/module/bluetooth/parameters/disable_ertm ]]; then
    echo Y > /sys/module/bluetooth/parameters/disable_ertm || true
fi

echo "[6/7] Updating BlueZ input.conf (UserspaceHID=true) and main.conf (DisablePlugins=sixaxis)..."
BT_IN_SUM=$(sha256sum /etc/bluetooth/input.conf 2>/dev/null | awk '{print $1}' || echo "none")
BT_MAIN_SUM=$(sha256sum /etc/bluetooth/main.conf 2>/dev/null | awk '{print $1}' || echo "none")
if [[ -f /etc/bluetooth/input.conf && ! -f /etc/bluetooth/input.conf.bak-before-ds4-pro ]]; then
    cp -a /etc/bluetooth/input.conf /etc/bluetooth/input.conf.bak-before-ds4-pro
fi
cat > /etc/bluetooth/input.conf <<'EOF'
[General]
UserspaceHID=true
ClassicBondedOnly=false
IdleTimeout=0
EOF

if [[ -f /etc/bluetooth/main.conf && ! -f /etc/bluetooth/main.conf.bak-before-ds4-pro ]]; then
    cp -a /etc/bluetooth/main.conf /etc/bluetooth/main.conf.bak-before-ds4-pro
fi
python3 - <<'PY'
from pathlib import Path
import re

path = Path("/etc/bluetooth/main.conf")
lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []

def upsert(lines_in: list[str], section: str, key: str, value: str) -> list[str]:
    sec_hdr = f"[{section}]"
    sec_idx = None
    next_idx = len(lines_in)
    for i, line in enumerate(lines_in):
        st = line.strip()
        if st.startswith("[") and st.endswith("]"):
            if st == sec_hdr:
                sec_idx = i
            elif sec_idx is not None:
                next_idx = i
                break
    if sec_idx is None:
        if lines_in and lines_in[-1].strip() != "":
            lines_in.append("")
        lines_in.extend([sec_hdr, f"{key} = {value}"])
        return lines_in
    pat = re.compile(rf"^\s*#?\s*{re.escape(key)}\s*=")
    for i in range(sec_idx + 1, next_idx):
        if pat.match(lines_in[i]):
            lines_in[i] = f"{key} = {value}"
            return lines_in
    lines_in.insert(next_idx, f"{key} = {value}")
    return lines_in

for k, v in (
    ("FastConnectable", "true"),
    ("JustWorksRepairing", "always"),
    ("AlwaysPairable", "true"),
    ("PairableTimeout", "0"),
    ("DisablePlugins", "sixaxis"),
):
    lines = upsert(lines, "General", k, v)
lines = upsert(lines, "Policy", "AutoEnable", "true")
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

NEW_IN_SUM=$(sha256sum /etc/bluetooth/input.conf 2>/dev/null | awk '{print $1}' || echo "none")
NEW_MAIN_SUM=$(sha256sum /etc/bluetooth/main.conf 2>/dev/null | awk '{print $1}' || echo "none")

echo "[7/7] Reloading udev rules, stripping stale ACLs, and syncing bluetooth.service..."
udevadm control --reload-rules
for dev in /sys/bus/usb/devices/*; do
    if [[ -f "$dev/idVendor" && -f "$dev/idProduct" ]]; then
        vid=$(cat "$dev/idVendor" 2>/dev/null || true)
        pid=$(cat "$dev/idProduct" 2>/dev/null || true)
        if [[ ("$vid" == "8087" && "$pid" == "0029") || ("$vid" == "054c" && ("$pid" == "09cc" || "$pid" == "05c4")) ]]; then
            [[ -w "$dev/power/control" ]] && echo on > "$dev/power/control" || true
        fi
    fi
done

udevadm trigger --action=change --subsystem-match=usb || true
udevadm trigger --action=change --subsystem-match=hidraw || true
udevadm trigger --action=change --subsystem-match=input || true
udevadm trigger --action=change --subsystem-match=leds || true
udevadm settle --timeout=3 || true

# Strip any pre-existing uaccess ACLs left on DS4 hidraw / Touchpad / Motion Sensors nodes immediately
for h in /sys/bus/hid/devices/*:054C:09CC.* /sys/bus/hid/devices/*:054C:05C4.*; do
    [[ -d "$h" ]] || continue
    chmod 0666 "$h"/leds/*/brightness 2>/dev/null || true
    for sub in "$h"/hidraw/hidraw*; do
        if [[ -e "/dev/$(basename "$sub")" ]] && command -v setfacl >/dev/null 2>&1; then
            setfacl -b "/dev/$(basename "$sub")" || true
            chmod 0600 "/dev/$(basename "$sub")" || true
        fi
    done
    for ic in "$h"/input/input*; do
        [[ -f "$ic/name" ]] || continue
        iname=$(cat "$ic/name" 2>/dev/null || true)
        if [[ "$iname" == *Touchpad* || "$iname" == *"Motion Sensors"* ]]; then
            for ev in "$ic"/event* "$ic"/mouse*; do
                if [[ -e "/dev/input/$(basename "$ev")" ]]; then
                    command -v setfacl >/dev/null 2>&1 && setfacl -b "/dev/input/$(basename "$ev")" || true
                    chmod 0600 "/dev/input/$(basename "$ev")" || true
                fi
            done
        fi
    done
done

if [[ "$BT_IN_SUM" != "$NEW_IN_SUM" || "$BT_MAIN_SUM" != "$NEW_MAIN_SUM" ]] || ! systemctl is-active --quiet bluetooth.service; then
    systemctl restart bluetooth.service
else
    echo "    (bluetooth.service config unchanged; keeping active controller connections alive)"
fi
if command -v btmgmt >/dev/null 2>&1; then
    btmgmt -i hci0 power on || true
    btmgmt -i hci0 connectable on || true
    btmgmt -i hci0 fast-conn on || true
fi

echo "Done! All DualShock 4 BT + USB fixes installed."
