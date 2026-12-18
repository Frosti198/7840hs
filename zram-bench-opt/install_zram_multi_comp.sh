#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Запустите от root: sudo $0" >&2
    exit 1
fi

echo "==> [1/4] Создаём /etc/systemd/zram-generator.conf (Вариант A: lz4 + zstd(level=6))..."
cat <<'EOF' > /etc/systemd/zram-generator.conf
[zram0]
compression-algorithm = lz4 zstd(level=6)
zram-size = ram
swap-priority = 100
fs-type = swap
EOF

echo "==> [2/4] Устанавливаем /usr/local/sbin/zram-recomp-tick..."
cat <<'EOF' > /usr/local/sbin/zram-recomp-tick
#!/usr/bin/env bash
set -euo pipefail

ZRAM="/sys/block/zram0"
[[ -r "$ZRAM/mm_stat" ]] || exit 0

fmt_stat() {
    awk '{
        orig=$1/1048576; compr=$2/1048576; total=$3/1048576;
        same=$6; huge=$7;
        ratio=(compr>0)?orig/compr:0;
        printf "orig=%.1fMiB compr=%.1fMiB total=%.1fMiB ratio=%.2fx huge=%d same=%d", orig, compr, total, ratio, huge, same
    }' "$ZRAM/mm_stat"
}

BEFORE="$(fmt_stat)"

if [[ -r "$ZRAM/recomp_algorithm" ]] && [[ -s "$ZRAM/recomp_algorithm" ]]; then
    # 1. Пережимаем huge (плохо сжатые lz4) и idle (нетронутые с прошлого тика) страницы в zstd(level=6)
    echo "type=huge" > "$ZRAM/recompress" 2>/dev/null || true
    echo "type=idle" > "$ZRAM/recompress" 2>/dev/null || true
    # 2. Помечаем текущие страницы как idle для следующего цикла через 15 минут
    echo all > "$ZRAM/idle" 2>/dev/null || true
fi

# 3. Схлопываем фрагментацию zsmalloc
echo 1 > "$ZRAM/compact" 2>/dev/null || true

AFTER="$(fmt_stat)"
echo "zram-recomp: BEFORE[$BEFORE] -> AFTER[$AFTER]"
EOF
chmod 0755 /usr/local/sbin/zram-recomp-tick

echo "==> [3/4] Создаём systemd service и timer (каждые 15 минут, Nice=19, Idle I/O)..."
cat <<'EOF' > /etc/systemd/system/zram-recomp.service
[Unit]
Description=ZRAM background recompression (idle/huge -> zstd) and zsmalloc compaction
ConditionPathExists=/sys/block/zram0/mm_stat

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/zram-recomp-tick
Nice=19
IOSchedulingClass=idle
CPUQuota=20%
EOF

cat <<'EOF' > /etc/systemd/system/zram-recomp.timer
[Unit]
Description=Periodic ZRAM recompression and compaction (every 15 min)

[Timer]
OnBootSec=5m
OnUnitActiveSec=15m
RandomizedDelaySec=60s
Persistent=false

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now zram-recomp.timer

echo "==> [4/4] Проверяем возможность безопасного пересоздания /dev/zram0 на лету..."
MEM_AVAIL_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
ORIG_BYTES=$(awk '{print $1}' /sys/block/zram0/mm_stat 2>/dev/null || echo 0)
ORIG_KB=$(( ORIG_BYTES / 1024 ))
NEED_KB=$(( ORIG_KB + 1048576 )) # orig_data_size + 1 GiB запаса

if (( MEM_AVAIL_KB > NEED_KB )); then
    echo "Свободной RAM достаточно (${MEM_AVAIL_KB} KiB > ${NEED_KB} KiB) — пересоздаём /dev/zram0 прямо сейчас..."
    systemctl stop dev-zram0.swap 2>/dev/null || true
    swapoff /dev/zram0 2>/dev/null || true
    udevadm settle 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        [[ "$(cat /sys/block/zram0/initstate)" == "0" ]] && break
        echo 1 > /sys/block/zram0/reset 2>/dev/null && break
        sleep 0.3
    done
    if [[ "$(cat /sys/block/zram0/initstate)" != "0" ]]; then
        echo "ОШИБКА: /dev/zram0 всё ещё занят (initstate=1). Перезагрузите ПК для применения." >&2
        exit 1
    fi
    systemctl daemon-reload
    systemctl start dev-zram0.swap
    echo ""
    echo "=== ПРОВЕРКА /dev/zram0 ==="
    echo "comp_algorithm:   $(cat /sys/block/zram0/comp_algorithm)"
    echo "recomp_algorithm: $(cat /sys/block/zram0/recomp_algorithm)"
    echo "disksize:         $(cat /sys/block/zram0/disksize) bytes"
    swapon --show
else
    echo "Свободной RAM сейчас меньше, чем нужно для безопасного swapoff (${MEM_AVAIL_KB} KiB <= ${NEED_KB} KiB)."
    echo "Чтобы не рисковать OOM, /dev/zram0 переключится на lz4 + zstd(level=6) автоматически при следующей перезагрузке."
    echo "Запускаем немедленный compact, чтобы вернуть фрагментированную память прямо сейчас:"
    /usr/local/sbin/zram-recomp-tick
fi

echo ""
echo "Таймер активен:"
systemctl status zram-recomp.timer --no-pager | head -n 8
