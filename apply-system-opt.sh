#!/usr/bin/env bash
# apply-system-opt.sh — Idempotent root system optimization installer
# Run once with: sudo /home/erolox/Games/apply-system-opt.sh
#
# What this does:
#   1. Disables unneeded always-on services/timers:
#        - ollama.service
#        - bpftune.service (replaced by static sysctls below)
#        - libvirtd.service (keeps libvirtd.socket for on-demand activation)
#        - NetworkManager-wait-online.service
#        - fstrim.timer
#   2. Writes /etc/sysctl.d/99-memory-tuning.conf and applies it immediately:
#        - vm.watermark_scale_factor = 60
#        - Static network sysctls observed from bpftune journal
#   3. Compiles /etc/ananicy.d/ rules to /etc/asm-nice.bin.
#   4. Installs zero-libc NASM ELF64 binaries to /usr/local/sbin/:
#        - asm-oomd
#        - asm-nice
#        - asm-zram-recomp
#   5. Installs systemd units for asm-oomd and asm-nice (replacing systemd-oomd
#      and ananicy-cpp) and updates zram-recomp.service to call asm-zram-recomp.
#
# Safe to re-run multiple times.

set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "ERROR: Run this script as root: sudo $0" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/5] Disabling unneeded services/timers..."
for unit in \
    ollama.service \
    bpftune.service \
    NetworkManager-wait-online.service \
    fstrim.timer \
    avahi-daemon.service \
    avahi-daemon.socket \
    libvirtd.service \
    libvirtd.socket \
    libvirtd-ro.socket \
    libvirtd-admin.socket
do
    if systemctl list-unit-files "$unit" &>/dev/null; then
        systemctl disable --now "$unit" || true
    fi
done

for unit in lvm2-monitor.service systemd-binfmt.service; do
    systemctl mask "$unit" 2>/dev/null || true
done

echo "[2/5] Writing /etc/sysctl.d/99-memory-tuning.conf & hardware tuning rules..."
cat > /etc/sysctl.d/99-memory-tuning.conf <<'EOF'
# Smoother kswapd wakeups & lower direct-reclaim stalls on 12 GiB RAM
vm.watermark_scale_factor = 100
vm.vfs_cache_pressure = 100
vm.compaction_proactiveness = 20
vm.swappiness = 80

# Static network sysctls (16M buffers + low-latency tcp_notsent_lowat)
net.ipv4.tcp_rmem = 4096 131072 16777216
net.core.rmem_max = 16777216
net.core.wmem_max = 16777216
net.core.netdev_budget = 375
net.core.netdev_budget_usecs = 2500
net.ipv4.tcp_notsent_lowat = 131072
EOF
sysctl -p /etc/sysctl.d/99-memory-tuning.conf

# YMTC PC300 NVMe ADIOS 1ms low-latency udev rule
cat > /etc/udev/rules.d/61-nvme-opt.rules <<'EOF'
ACTION=="add|change", SUBSYSTEM=="block", KERNEL=="nvme[0-9]n[0-9]", ATTR{queue/scheduler}="adios", ATTR{queue/rq_affinity}="2", ATTR{queue/iostats}="0", RUN+="/bin/sh -c 'echo 128 > /sys/%p/queue/read_ahead_kb; echo 32 > /sys/%p/queue/iosched/batch_limit_write; echo 1000000 > /sys/%p/queue/iosched/lat_target_read; echo 12 > /sys/%p/queue/iosched/read_priority'"
EOF

# PCI Runtime PM & auto amdgpu ABM on battery
cat > /etc/udev/rules.d/80-pci-pm.rules <<'EOF'
ACTION=="add", SUBSYSTEM=="pci", ATTR{power/control}="auto"
EOF
cat > /etc/udev/rules.d/81-amdgpu-abm.rules <<'EOF'
SUBSYSTEM=="power_supply", ATTR{type}=="Mains", ATTR{online}=="0", RUN+="/bin/sh -c 'for p in /sys/class/drm/card*/amdgpu/panel_power_savings; do [ -w \"$p\" ] && echo 1 > \"$p\"; done'"
SUBSYSTEM=="power_supply", ATTR{type}=="Mains", ATTR{online}=="1", RUN+="/bin/sh -c 'for p in /sys/class/drm/card*/amdgpu/panel_power_savings; do [ -w \"$p\" ] && echo 0 > \"$p\"; done'"
EOF
# Override /usr/lib/udev/rules.d/30-zram.rules (keeps vm.swappiness=80 instead of resetting to 150)
cat > /etc/udev/rules.d/99-zram-swappiness.rules <<'EOF'
ACTION=="change", KERNEL=="zram0", ATTR{initstate}=="1", SYSCTL{vm.swappiness}="80"
EOF
udevadm control --reload-rules

# snd_hda_intel idle powersave & systemd-resolved stale cache retention
cat > /etc/modprobe.d/99-snd-hda-powersave.conf <<'EOF'
options snd_hda_intel power_save=10 power_save_controller=Y
EOF
mkdir -p /etc/systemd/resolved.conf.d
cat > /etc/systemd/resolved.conf.d/99-stale-cache.conf <<'EOF'
[Resolve]
StaleRetentionSec=1h
EOF
systemctl restart systemd-resolved 2>/dev/null || true

echo "[3/5] Installing zero-libc NASM binaries to /usr/local/sbin/..."
install -Dm755 "${SCRIPT_DIR}/asm-oomd/asm-oomd" /usr/local/sbin/asm-oomd
install -Dm755 "${SCRIPT_DIR}/asm-nice/asm-nice" /usr/local/sbin/asm-nice
install -Dm755 "${SCRIPT_DIR}/asm-zram-recomp/asm-zram-recomp" /usr/local/sbin/asm-zram-recomp

echo "[4/5] Compiling /etc/ananicy.d/ rules to /etc/asm-nice.bin..."
if [[ -d /etc/ananicy.d ]]; then
    python3 "${SCRIPT_DIR}/asm-nice/compile_rules.py" \
        --input /etc/ananicy.d \
        --output /etc/asm-nice.bin
else
    echo "WARN: /etc/ananicy.d not found, skipping rule compilation."
fi

echo "[5/5] Installing systemd units (replacing systemd-oomd and ananicy-cpp)..."
cat > /etc/systemd/system/asm-oomd.service <<'EOF'
[Unit]
Description=asm-oomd (zero-libc PSI memory pressure OOM killer)
DefaultDependencies=no
After=sysinit.target local-fs.target
Conflicts=systemd-oomd.service

[Service]
Type=simple
ExecStart=/usr/local/sbin/asm-oomd
Restart=on-failure
RestartSec=2s
OOMScoreAdjust=-900
MemoryAccounting=yes

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/asm-nice.service <<'EOF'
[Unit]
Description=asm-nice (zero-libc NETLINK_CONNECTOR process nice/ionice daemon)
After=local-fs.target
Conflicts=ananicy-cpp.service

[Service]
Type=simple
ExecStart=/usr/local/sbin/asm-nice --rules /etc/asm-nice.bin
Restart=on-failure
RestartSec=2s
OOMScoreAdjust=-900
MemoryAccounting=yes

[Install]
WantedBy=multi-user.target
EOF

if [[ -f /etc/systemd/system/zram-recomp.service ]]; then
    cat > /etc/systemd/system/zram-recomp.service <<'EOF'
[Unit]
Description=ZRAM background recompression (idle/huge -> zstd) and zsmalloc compaction
ConditionPathExists=/sys/block/zram0/mm_stat

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/asm-zram-recomp
Nice=19
IOSchedulingClass=idle
CPUQuota=20%
EOF
fi

# Stop and disable legacy daemons before enabling asm-* replacements
for legacy in systemd-oomd.service ananicy-cpp.service; do
    if systemctl list-unit-files "$legacy" &>/dev/null; then
        systemctl disable --now "$legacy" || true
    fi
done

systemctl daemon-reload
systemctl enable --now asm-oomd.service
systemctl enable --now asm-nice.service

# 5. Fix Mechrevo Wujie 14 (7840HS) s2idle 30-second spurious wake loop on AMDI0030:00 GPIO 0
if [[ -f /etc/default/grub ]] && ! grep -q 'gpiolib_acpi.ignore_wake=AMDI0030:00@0' /etc/default/grub; then
    echo "Patching /etc/default/grub with gpiolib_acpi.ignore_wake=AMDI0030:00@0..."
    cp -a /etc/default/grub /etc/default/grub.bak-before-s2idle-fix
    sed -i "s|\(GRUB_CMDLINE_LINUX_DEFAULT='[^']*\)'|\1 gpiolib_acpi.ignore_wake=AMDI0030:00@0'|" /etc/default/grub
    grub-mkconfig -o /boot/grub/grub.cfg
fi

echo "Done! Reboot to activate GRUB s2idle fix, then verify with:"
echo "  cat /proc/cmdline | grep ignore_wake"
echo "  systemctl status asm-oomd asm-nice --no-pager"
echo "  sysctl vm.watermark_scale_factor net.ipv4.tcp_rmem net.core.netdev_budget net.core.netdev_budget_usecs"
echo "  /usr/local/sbin/asm-zram-recomp --dry-run"
