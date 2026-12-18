#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Запусти с правами root: sudo $0" >&2
    exit 1
fi

show_stat() {
    local label="$1"
    read -r orig compr total _ _ same _ huge _ < /sys/block/zram0/mm_stat
    awk -v l="$label" -v o="$orig" -v c="$compr" -v t="$total" -v s="$same" -v h="$huge" '
    BEGIN {
        printf "%-10s | orig=%7.1f MiB | compr=%6.1f MiB | total=%6.1f MiB | ratio=%5.2fx | huge=%d | same=%d\n",
            l, o/1048576, c/1048576, t/1048576, (c>0 ? o/c : 0), h, s
    }'
}

echo "=== Текущий /dev/zram0 ==="
show_stat "BEFORE"

echo "==> Настраиваем secondary recomp_algorithm (zstd priority=1)..."
if ! grep -q 'zstd' /sys/block/zram0/recomp_algorithm 2>/dev/null; then
    echo "algo=zstd priority=1" > /sys/block/zram0/recomp_algorithm || true
fi
echo "recomp_algorithm: $(cat /sys/block/zram0/recomp_algorithm)"

echo "==> Запускаем recompress type=huge + compact..."
echo "type=huge" > /sys/block/zram0/recompress || true
echo 1 > /sys/block/zram0/compact || true

show_stat "AFTER"
