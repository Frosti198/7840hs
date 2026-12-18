#!/usr/bin/env bash
set -euo pipefail

# Must be numbered < 73 so 73-seat-late.rules processes TAG+="uaccess"!
rm -f /etc/udev/rules.d/99-fiio-jd10.rules
RULE_FILE="/etc/udev/rules.d/70-fiio-jd10.rules"
echo "==> Installing udev rule for FiiO JD10 (31b2:3212) -> $RULE_FILE"
cat <<'EOF' > "$RULE_FILE"
# Allow active local user non-root HID access to FiiO JD10 (KTMicro KT02H20) DSP
KERNEL=="hidraw*", SUBSYSTEM=="hidraw", ATTRS{idVendor}=="31b2", ATTRS{idProduct}=="3212", MODE="0660", TAG+="uaccess"
EOF

udevadm control --reload-rules
udevadm trigger --action=change --subsystem-match=hidraw
udevadm settle
echo "==> Done! Current hidraw permissions:"
ls -la /dev/hidraw*
getfacl -p /dev/hidraw1 2>/dev/null | grep -E "user:|#" || true
