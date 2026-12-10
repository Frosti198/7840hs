#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/erolox/780m"
RESULTS_DIR="${ROOT}/results"
mkdir -p "${RESULTS_DIR}"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${RESULTS_DIR}/ab-${STAMP}"
mkdir -p "${OUT_DIR}"

ROUNDS="${ROUNDS:-3}"
DURATION="${DURATION:-4}"
SIZE="${SIZE:-2880x1800}"

VKMARK_ARGS=(
  --winsys wayland
  --size "${SIZE}"
  -p mailbox
  -b "vertex:device-local=true:duration=${DURATION}"
  -b "texture:texture-filter=linear:anisotropy=16:duration=${DURATION}"
  -b "shading:shading=phong:duration=${DURATION}"
  -b "shading:shading=cel:duration=${DURATION}"
  -b "effect2d:kernel=edge:duration=${DURATION}"
  -b "desktop:windows=4:duration=${DURATION}"
  -b "cube:duration=${DURATION}"
  -b "clear:duration=${DURATION}"
)

sample_telemetry() {
  local card="/sys/class/drm/card1/device"
  [ ! -d "$card" ] && card="/sys/class/drm/card0/device"
  local sclk ppt temp
  sclk=$(grep '\*' "${card}/pp_dpm_sclk" 2>/dev/null | awk '{print $2}' || echo "N/A")
  ppt=$(awk '{printf "%.1fW", $1/1000000}' "${card}"/hwmon/hwmon*/power1_average 2>/dev/null || echo "N/A")
  temp=$(awk '{printf "%.1fC", $1/1000}' "${card}"/hwmon/hwmon*/temp1_input 2>/dev/null || echo "N/A")
  echo "sclk=${sclk} PPT=${ppt} edge=${temp}"
}

run_vkmark() {
  local name="$1"
  local log="$2"
  case "$name" in
    stock)
      VK_DRIVER_FILES="/usr/share/vulkan/icd.d/radeon_icd.json" \
        vkmark "${VKMARK_ARGS[@]}" > "${log}" 2>&1
      ;;
    vanilla)
      VK_DRIVER_FILES="${ROOT}/install-vanilla/share/vulkan/icd.d/radeon_icd.x86_64.json" \
      LD_LIBRARY_PATH="${ROOT}/install-vanilla/lib:${LD_LIBRARY_PATH:-}" \
        vkmark "${VKMARK_ARGS[@]}" > "${log}" 2>&1
      ;;
    patched)
      VK_DRIVER_FILES="${ROOT}/install-patched/share/vulkan/icd.d/radeon_icd.x86_64.json" \
      LD_LIBRARY_PATH="${ROOT}/install-patched/lib:${LD_LIBRARY_PATH:-}" \
        vkmark "${VKMARK_ARGS[@]}" > "${log}" 2>&1
      ;;
  esac
}

VARIANTS=("$@")
if [ ${#VARIANTS[@]} -eq 0 ]; then
  VARIANTS=(stock vanilla patched)
fi

echo "=== DRIVER VERIFICATION ==="
for v in "${VARIANTS[@]}"; do
  case "$v" in
    stock)
      info=$(VK_DRIVER_FILES="/usr/share/vulkan/icd.d/radeon_icd.json" vulkaninfo --summary 2>/dev/null | grep -E "driverInfo|apiVersion" | tr '\n' ' ')
      ;;
    vanilla)
      info=$(VK_DRIVER_FILES="${ROOT}/install-vanilla/share/vulkan/icd.d/radeon_icd.x86_64.json" LD_LIBRARY_PATH="${ROOT}/install-vanilla/lib" vulkaninfo --summary 2>/dev/null | grep -E "driverInfo|apiVersion" | tr '\n' ' ')
      ;;
    patched)
      info=$(VK_DRIVER_FILES="${ROOT}/install-patched/share/vulkan/icd.d/radeon_icd.x86_64.json" LD_LIBRARY_PATH="${ROOT}/install-patched/lib" vulkaninfo --summary 2>/dev/null | grep -E "driverInfo|apiVersion" | tr '\n' ' ')
      ;;
  esac
  printf "  %-8s -> %s\n" "$v" "$info"
done

echo ""
echo "=== THERMAL / STAPM WARMUP (10s @ ${SIZE}) ==="
vkmark --winsys wayland --size "${SIZE}" -p mailbox -b "shading:shading=phong:duration=10" >/dev/null 2>&1 || true
echo "  Post-warmup: $(sample_telemetry)"

echo ""
echo "=== INTERLEAVED A/B/C BENCHMARK (${ROUNDS} rounds, ${SIZE}, ${DURATION}s/scene) ==="
for r in $(seq 1 "${ROUNDS}"); do
  echo "--- Round ${r}/${ROUNDS} ---"
  for v in "${VARIANTS[@]}"; do
    log="${OUT_DIR}/${v}-round${r}.log"
    run_vkmark "$v" "$log"
    score=$(grep -oP 'vkmark Score:\s*\K[0-9]+' "${log}" || echo "0")
    printf "  %-8s Score=%-6s | %s\n" "$v" "$score" "$(sample_telemetry)"
  done
done

echo ""
echo "=== FINAL COMPARISON TABLE (MEDIAN FPS) ==="
python3 - "${OUT_DIR}" "${VARIANTS[@]}" <<'PY'
import sys, os, re, statistics, glob

out_dir = sys.argv[1]
variants = sys.argv[2:]
scenes = ["vertex", "texture", "shading:phong", "shading:cel", "effect2d", "desktop", "cube", "clear", "TOTAL"]

data = {v: {s: [] for s in scenes} for v in variants}

for v in variants:
    for path in sorted(glob.glob(os.path.join(out_dir, f"{v}-round*.log"))):
        with open(path) as f:
            txt = f.read()
        for line in txt.splitlines():
            m = re.match(r'^\[(\w+)\]\s*(.*?):\s*FPS:\s*(\d+)', line)
            if m:
                sc, opts, fps = m.group(1), m.group(2), int(m.group(3))
                if sc == "shading":
                    key = "shading:phong" if "phong" in opts else "shading:cel"
                else:
                    key = sc
                if key in data[v]:
                    data[v][key].append(fps)
            m2 = re.search(r'vkmark Score:\s*(\d+)', line)
            if m2:
                data[v]["TOTAL"].append(int(m2.group(1)))

base = variants[0]
header = f"{'Scene':<16}" + "".join(f"{v:>12}" for v in variants)
if len(variants) > 1:
    for v in variants[1:]:
        header += f"{'Δ ' + v + ' vs ' + base:>18}"
print(header)
print("-" * len(header))

for s in scenes:
    row = f"{s:<16}"
    meds = {}
    for v in variants:
        vals = data[v][s]
        med = statistics.median(vals) if vals else 0.0
        meds[v] = med
        row += f"{med:>12.1f}"
    if len(variants) > 1:
        b = meds[base]
        for v in variants[1:]:
            pct = ((meds[v] - b) / b * 100.0) if b else 0.0
            row += f"{pct:>+17.2f}%"
    print(row)
PY

echo ""
echo "Raw logs: ${OUT_DIR}"
