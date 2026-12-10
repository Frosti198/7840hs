#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:-vanilla}"
ROOT="/home/erolox/780m"
SRC="${ROOT}/mesa"
BUILD="${ROOT}/build-${VARIANT}"
PREFIX="${ROOT}/install-${VARIANT}"

export PATH="/home/erolox/.local/bin:${PATH}"
export CC=clang
export CXX=clang++

CFLAGS_OPT="-march=znver4 -mtune=znver4 -O3 -fno-semantic-interposition"

if [ ! -d "${SRC}/.git" ]; then
  echo "ERROR: Mesa source not found at ${SRC}" >&2
  exit 1
fi

echo "==> Configuring Mesa (${VARIANT}) in ${BUILD} -> ${PREFIX}"
if [ ! -f "${BUILD}/build.ninja" ]; then
  meson setup "${BUILD}" "${SRC}" \
    --prefix="${PREFIX}" \
    --libdir=lib \
    -Dbuildtype=release \
    -Db_ndebug=true \
    -Dc_args="${CFLAGS_OPT}" \
    -Dcpp_args="${CFLAGS_OPT}" \
    -Dc_link_args="-fuse-ld=lld" \
    -Dcpp_link_args="-fuse-ld=lld" \
    -Dplatforms=x11,wayland \
    -Dvulkan-drivers=amd \
    -Dgallium-drivers=radeonsi \
    -Dvulkan-layers= \
    -Dglx=dri \
    -Degl=enabled \
    -Dgles1=disabled \
    -Dgles2=enabled \
    -Dllvm=enabled \
    -Dshared-llvm=enabled \
    -Dgallium-va=disabled \
    -Dgallium-mediafoundation=disabled \
    -Dgallium-rusticl=false \
    -Dmicrosoft-clc=disabled \
    -Dintel-rt=disabled \
    -Dvalgrind=disabled \
    -Dlibunwind=disabled \
    -Dlmsensors=disabled \
    -Dbuild-tests=false
else
  echo "==> Reusing existing build directory ${BUILD}"
fi

echo "==> Building Mesa (${VARIANT}) with $(nproc) threads..."
ninja -C "${BUILD}" -j"$(nproc)"

echo "==> Installing Mesa (${VARIANT}) into ${PREFIX}..."
ninja -C "${BUILD}" install

echo "==> Done: ${PREFIX}"
ls -la "${PREFIX}/share/vulkan/icd.d/" "${PREFIX}/lib/libvulkan_radeon.so"
