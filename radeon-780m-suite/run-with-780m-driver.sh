#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/erolox/780m/install-patched"

if [ ! -f "${ROOT}/lib/libvulkan_radeon.so" ]; then
  echo "ERROR: Patched Mesa driver not installed at ${ROOT}" >&2
  exit 1
fi

export VK_DRIVER_FILES="${ROOT}/share/vulkan/icd.d/radeon_icd.x86_64.json"
export LD_LIBRARY_PATH="${ROOT}/lib:${LD_LIBRARY_PATH:-}"
export LIBGL_DRIVERS_PATH="${ROOT}/lib/dri"
export __EGL_VENDOR_LIBRARY_FILENAMES="${ROOT}/share/glvnd/egl_vendor.d/50_mesa.json"
export AMD_VULKAN_ICD=RADV
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-16G}"

# Smart Adaptive Hardware VRS for RDNA 3 (2x1 default, 2x2 turbo, off = 1x1 native)
export RADV_780M_VRS="${RADV_780M_VRS:-2x1}"

exec "$@"
