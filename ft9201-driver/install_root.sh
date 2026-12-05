#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
OMGRANT_DIR="${BASE_DIR}/upstream/omgrant-ft9201"
LIB_SO="${OMGRANT_DIR}/libfprint/build/libfprint/libfprint-2.so.2.0.0"
ENGINE_DLL="${OMGRANT_DIR}/blobs/ftWbioEngineAdapter.dll"
DEST_LIB_DIR="/usr/local/lib/ft9201"
DROPIN="/etc/systemd/system/fprintd.service.d/ft9201.conf"
UDEV_RULE="/etc/udev/rules.d/60-ft9201.rules"
PAM_SUDO="/etc/pam.d/sudo"
PAM_SUDO_BAK="/etc/pam.d/sudo.bak-before-ft9201"
PAM_DUAL_SO="${BASE_DIR}/pam_ft_dual.so"
PAM_DUAL_DEST="/usr/lib/security/pam_ft_dual.so"

if [ "${1:-}" = "--uninstall" ]; then
    [ "$(id -u)" -eq 0 ] || { echo "Run with sudo"; exit 1; }
    rm -rf "${DEST_LIB_DIR}"
    rm -f "${DROPIN}" /usr/lib/libfprint-2/ftWbioEngineAdapter.dll "${UDEV_RULE}" /usr/local/bin/ft9201-ctl "${PAM_DUAL_DEST}"
    if [ -f "${PAM_SUDO_BAK}" ]; then
        cp -a "${PAM_SUDO_BAK}" "${PAM_SUDO}"
    fi
    udevadm control --reload-rules || true
    systemctl daemon-reload || true
    systemctl restart fprintd 2>/dev/null || true
    echo "Uninstalled FT9201 driver and restored PAM/udev state."
    exit 0
fi

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo $0"; exit 1; }
[ -x "${BASE_DIR}/ft9201-ctl" ] || { echo "Missing ft9201-ctl; run make first"; exit 1; }
[ -f "${LIB_SO}" ] || { echo "Missing ${LIB_SO}; run build.sh first"; exit 1; }
[ -f "${ENGINE_DLL}" ] || { echo "Missing ${ENGINE_DLL}"; exit 1; }

echo "==> Installing fprintd (if not present)"
pacman -S --needed --noconfirm fprintd

echo "==> Installing ft9201-ctl to /usr/local/bin/ft9201-ctl"
install -Dm755 "${BASE_DIR}/ft9201-ctl" /usr/local/bin/ft9201-ctl

echo "==> Installing udev rule (${UDEV_RULE})"
udevadm verify "${BASE_DIR}/60-ft9201.rules"
install -Dm644 "${BASE_DIR}/60-ft9201.rules" "${UDEV_RULE}"
udevadm control --reload-rules
udevadm trigger --subsystem-match=usb --attr-match=idVendor=2808 || true

echo "==> Installing side-by-side libfprint-2.so and vendor matcher DLL"
install -d "${DEST_LIB_DIR}"
install -m755 "${LIB_SO}" "${DEST_LIB_DIR}/libfprint-2.so.2.0.0"
ln -sf libfprint-2.so.2.0.0 "${DEST_LIB_DIR}/libfprint-2.so.2"
install -Dm644 "${ENGINE_DLL}" /usr/lib/libfprint-2/ftWbioEngineAdapter.dll

echo "==> Configuring fprintd systemd drop-in"
install -d "$(dirname "${DROPIN}")"
cat > "${DROPIN}" <<EOF
[Service]
Environment=LD_LIBRARY_PATH=${DEST_LIB_DIR}
Environment=FT9201_ENGINE_DLL=/usr/lib/libfprint-2/ftWbioEngineAdapter.dll
EOF
systemctl daemon-reload
systemctl restart fprintd

echo "==> Installing dual-auth PAM module (${PAM_DUAL_DEST})"
[ -f "${PAM_DUAL_SO}" ] || { echo "Missing ${PAM_DUAL_SO}; run make first"; exit 1; }
install -Dm755 "${PAM_DUAL_SO}" "${PAM_DUAL_DEST}"

echo "==> Configuring PAM for sudo (simultaneous password + fingerprint)"
if [ ! -f "${PAM_SUDO_BAK}" ]; then
    cp -a "${PAM_SUDO}" "${PAM_SUDO_BAK}"
fi
if grep -q "pam_fprintd.so" "${PAM_SUDO}"; then
    sed -i 's/pam_fprintd\.so/pam_ft_dual.so/g' "${PAM_SUDO}"
elif ! grep -q "pam_ft_dual.so" "${PAM_SUDO}"; then
    awk '
        BEGIN { inserted = 0 }
        /^auth/ && !inserted {
            print "auth\t\tsufficient\tpam_ft_dual.so"
            inserted = 1
        }
        { print }
    ' "${PAM_SUDO}" > "${PAM_SUDO}.tmp"
    mv "${PAM_SUDO}.tmp" "${PAM_SUDO}"
fi

echo "==> Done! Test commands:"
echo "  ft9201-ctl probe"
echo "  fprintd-enroll"
echo "  sudo -k && sudo true"
