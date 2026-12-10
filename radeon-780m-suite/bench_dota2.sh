#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/erolox/780m"
SNIPER="$HOME/.local/share/Steam/steamapps/common/SteamLinuxRuntime_sniper/run"
DOTA_GAME="/mnt/games/SteamLibrary/steamapps/common/dota 2 beta/game"
REPLAY="${REPLAY:-replays/8932925059}"
START_TICK="${START_TICK:-40000}"
END_TICK="${END_TICK:-42500}"

OUT_DIR="${ROOT}/results/dota2-$(date +%Y%m%d-%H%M%S)"
mkdir -p "${OUT_DIR}"

run_dota() {
  local name="$1"
  local vrs="${2:-2x1}"
  local log="${OUT_DIR}/${name}.log"
  local bench_csv="${DOTA_GAME}/dota/Source2Bench.csv"
  local console_log="${DOTA_GAME}/dota/console.log"

  rm -f "${bench_csv}" "${console_log}"

  local -a env_vars=(
    "PRESSURE_VESSEL_FILESYSTEMS_RO=${ROOT}/install-patched"
  )

  if [ "$name" = "stock" ]; then
    env_vars+=(
      "VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json"
      "VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json"
    )
  else
    env_vars+=(
      "VK_DRIVER_FILES=${ROOT}/install-patched/share/vulkan/icd.d/radeon_icd.x86_64.json"
      "VK_ICD_FILENAMES=${ROOT}/install-patched/share/vulkan/icd.d/radeon_icd.x86_64.json"
      "RADV_780M_VRS=${vrs}"
      "AMD_VULKAN_ICD=RADV"
    )
  fi

  echo "============================================================"
  echo "RUNNING DOTA 2 TIMEDEMO: ${name} (VRS=${vrs}, ticks ${START_TICK}..${END_TICK})"
  echo "============================================================"

  timeout 120 env "${env_vars[@]}" "${SNIPER}" -- \
    "${DOTA_GAME}/dota.sh" \
    -vulkan -novid -condebug -nocrashdialog \
    +fps_max 0 \
    +timedemo_start "${START_TICK}" \
    +timedemo_end "${END_TICK}" \
    +timedemoquit "${REPLAY}" > "${log}" 2>&1 || true

  if [ -f "${console_log}" ]; then
    cp "${console_log}" "${OUT_DIR}/${name}-console.log"
    echo "  Driver:"
    grep -iE "RADV|Mesa|Vulkan.*Device|Driver Version" "${console_log}" | head -n 6 || true
    echo "  Result:"
    grep -iE "\[Demo\].*frames.*fps" "${console_log}" || echo "  (timedemo line not found)"
  fi

  if [ -f "${bench_csv}" ]; then
    cp "${bench_csv}" "${OUT_DIR}/${name}-Source2Bench.csv"
    echo "  Source2Bench.csv:"
    cat "${bench_csv}"
  else
    echo "  NOTE: Source2Bench.csv not found; check ${log}"
    tail -n 15 "${log}" || true
  fi
}

MODES=("$@")
if [ ${#MODES[@]} -eq 0 ]; then
  MODES=(stock patched_vrs2x1 patched_vrsoff)
fi

for m in "${MODES[@]}"; do
  case "$m" in
    stock)          run_dota stock off ;;
    patched_vrs2x1) run_dota patched_vrs2x1 2x1 ;;
    patched_vrsoff) run_dota patched_vrsoff off ;;
    *) echo "Unknown mode: $m" >&2; exit 1 ;;
  esac
done

echo ""
echo "All Dota 2 logs saved in: ${OUT_DIR}"
