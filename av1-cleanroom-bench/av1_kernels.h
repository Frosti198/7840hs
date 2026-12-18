#ifndef AV1_KERNELS_H
#define AV1_KERNELS_H

#include <stdint.h>
#include <stddef.h>

/*
 * Clean-Room AV1 DSP Kernels (8-bit)
 * Written strictly from the open AV1 Bitstream & Decoding Process Specification.
 * Zero code from dav1d, ffmpeg, libaom, or SVT-AV1.
 */

/* 1. AV1 8-tap Subpel Motion Compensation (64x64 block, 2D separable H+V)
 * src points to top-left of 64x64 block inside a padded buffer (needs >=3px top/left, >=4px bottom/right).
 * h_filt, v_filt: 8-tap signed 8-bit filters (sum = 128).
 */
void av1_mc_8tap_64x64_ref(uint8_t *dst, ptrdiff_t dst_stride,
                           const uint8_t *src, ptrdiff_t src_stride,
                           const int8_t h_filt[8], const int8_t v_filt[8]);

void av1_mc_8tap_64x64_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                           const uint8_t * restrict src, ptrdiff_t src_stride,
                           const int8_t h_filt[8], const int8_t v_filt[8]);

void av1_mc_8tap_64x64_asm(uint8_t *dst, ptrdiff_t dst_stride,
                           const uint8_t *src, ptrdiff_t src_stride,
                           const int8_t h_filt[8], const int8_t v_filt[8]);

/* 2. AV1 2D Inverse DCT 8x8 (batched 4 blocks in parallel for SIMD efficiency)
 * coeffs: 4 contiguous 8x8 int16_t blocks (4 * 64 = 256 int16_t, 64-byte aligned).
 * dst: 4 adjacent 8x8 blocks horizontally (32x8 region in dst, dst_stride >= 32).
 * Adds residual ((col_out + 8) >> 4) to dst and clamps to [0, 255].
 */
void av1_idct_8x8_x4_ref(uint8_t *dst, ptrdiff_t dst_stride, const int16_t *coeffs);
void av1_idct_8x8_x4_c23(uint8_t * restrict dst, ptrdiff_t dst_stride, const int16_t * restrict coeffs);
void av1_idct_8x8_x4_asm(uint8_t *dst, ptrdiff_t dst_stride, const int16_t *coeffs);

/* 3. AV1 CDEF (Constrained Directional Enhancement Filter, 8x8 block)
 * src points to top-left of 8x8 block inside a padded buffer (needs >=2px border on all sides).
 * dir: 0..7, pri_strength: 0..60, sec_strength: 0..16, damping: 3..6.
 */
void av1_cdef_8x8_ref(uint8_t *dst, ptrdiff_t dst_stride,
                      const uint8_t *src, ptrdiff_t src_stride,
                      int dir, int pri_strength, int sec_strength, int damping);

void av1_cdef_8x8_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                      const uint8_t * restrict src, ptrdiff_t src_stride,
                      int dir, int pri_strength, int sec_strength, int damping);

void av1_cdef_8x8_asm(uint8_t *dst, ptrdiff_t dst_stride,
                      const uint8_t *src, ptrdiff_t src_stride,
                      int dir, int pri_strength, int sec_strength, int damping);

/* 4. AV1 Loop Restoration: Separable Symmetric 7x7 Wiener Filter (64x64 tile)
 * src points to top-left of 64x64 tile inside a padded buffer (needs >=3px border on all sides).
 * h_filt, v_filt: 4 symmetric taps {w0, w1, w2, w3}, where full 7-tap is {w0, w1, w2, w3, w2, w1, w0}, sum=128.
 */
void av1_wiener_7x7_64x64_ref(uint8_t *dst, ptrdiff_t dst_stride,
                              const uint8_t *src, ptrdiff_t src_stride,
                              const int16_t h_filt[4], const int16_t v_filt[4]);

void av1_wiener_7x7_64x64_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                              const uint8_t * restrict src, ptrdiff_t src_stride,
                              const int16_t h_filt[4], const int16_t v_filt[4]);

void av1_wiener_7x7_64x64_asm(uint8_t *dst, ptrdiff_t dst_stride,
                              const uint8_t *src, ptrdiff_t src_stride,
                              const int16_t h_filt[4], const int16_t v_filt[4]);

#endif /* AV1_KERNELS_H */
