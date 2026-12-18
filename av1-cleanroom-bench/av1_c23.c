#include "av1_kernels.h"

/*
 * Clean-Room Max-Opt C23 implementations (-O3 -march=native -flto)
 * Structured for maximum GCC auto-vectorization on Zen 4 (AVX-512).
 */

static inline uint8_t clamp_u8(int32_t v) {
    v = v < 0 ? 0 : v;
    return (uint8_t)(v > 255 ? 255 : v);
}

/* 1. AV1 8-tap Subpel Motion Compensation (64x64) */
void av1_mc_8tap_64x64_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                           const uint8_t * restrict src, ptrdiff_t src_stride,
                           const int8_t h_filt[8], const int8_t v_filt[8]) {
    alignas(64) int16_t tmp[71][64];
    const uint8_t *s_base = src - 3 * src_stride - 3;

    const int32_t h0 = h_filt[0], h1 = h_filt[1], h2 = h_filt[2], h3 = h_filt[3];
    const int32_t h4 = h_filt[4], h5 = h_filt[5], h6 = h_filt[6], h7 = h_filt[7];

    for (int y = 0; y < 71; y++) {
        const uint8_t * restrict row = s_base + y * src_stride;
        int16_t * restrict trow = tmp[y];
        for (int x = 0; x < 64; x++) {
            int32_t sum = row[x + 0] * h0 + row[x + 1] * h1 +
                          row[x + 2] * h2 + row[x + 3] * h3 +
                          row[x + 4] * h4 + row[x + 5] * h5 +
                          row[x + 6] * h6 + row[x + 7] * h7;
            trow[x] = (int16_t)((sum + 64) >> 7);
        }
    }

    const int32_t v0 = v_filt[0], v1 = v_filt[1], v2 = v_filt[2], v3 = v_filt[3];
    const int32_t v4 = v_filt[4], v5 = v_filt[5], v6 = v_filt[6], v7 = v_filt[7];

    for (int y = 0; y < 64; y++) {
        uint8_t * restrict drow = dst + y * dst_stride;
        const int16_t * restrict t0 = tmp[y + 0];
        const int16_t * restrict t1 = tmp[y + 1];
        const int16_t * restrict t2 = tmp[y + 2];
        const int16_t * restrict t3 = tmp[y + 3];
        const int16_t * restrict t4 = tmp[y + 4];
        const int16_t * restrict t5 = tmp[y + 5];
        const int16_t * restrict t6 = tmp[y + 6];
        const int16_t * restrict t7 = tmp[y + 7];
        for (int x = 0; x < 64; x++) {
            int32_t sum = t0[x] * v0 + t1[x] * v1 + t2[x] * v2 + t3[x] * v3 +
                          t4[x] * v4 + t5[x] * v5 + t6[x] * v6 + t7[x] * v7;
            drow[x] = clamp_u8((sum + 64) >> 7);
        }
    }
}

/* 2. AV1 2D Inverse DCT 8x8 (batched 4 blocks) */
enum {
    C4  = 4017,
    C8  = 3784,
    C12 = 3406,
    C16 = 2896,
    C20 = 2276,
    C24 = 1567,
    C28 =  799
};

static inline int16_t round12(int32_t x) {
    return (int16_t)((x + 2048) >> 12);
}

void av1_idct_8x8_x4_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                         const int16_t * restrict coeffs) {
    for (int b = 0; b < 4; b++) {
        const int16_t * restrict cb = coeffs + b * 64;
        alignas(64) int16_t t[8][8];

        /* Row pass -> store transposed into t[x][y] for vectorized column pass */
        for (int y = 0; y < 8; y++) {
            const int16_t *in = cb + y * 8;
            int16_t s0 = round12((int32_t)(in[0] + in[4]) * C16);
            int16_t s1 = round12((int32_t)(in[0] - in[4]) * C16);
            int16_t s2 = round12((int32_t)in[2] * C24 - (int32_t)in[6] * C8);
            int16_t s3 = round12((int32_t)in[2] * C8  + (int32_t)in[6] * C24);
            int16_t e0 = (int16_t)(s0 + s3), e3 = (int16_t)(s0 - s3);
            int16_t e1 = (int16_t)(s1 + s2), e2 = (int16_t)(s1 - s2);

            int16_t o4 = round12((int32_t)in[1] * C28 - (int32_t)in[7] * C4);
            int16_t o7 = round12((int32_t)in[1] * C4  + (int32_t)in[7] * C28);
            int16_t o5 = round12((int32_t)in[5] * C12 - (int32_t)in[3] * C20);
            int16_t o6 = round12((int32_t)in[5] * C20 + (int32_t)in[3] * C12);
            int16_t t4 = (int16_t)(o4 + o5), t5 = (int16_t)(o4 - o5);
            int16_t t7 = (int16_t)(o7 + o6), t6 = (int16_t)(o7 - o6);
            int16_t u5 = round12((int32_t)(t6 - t5) * C16);
            int16_t u6 = round12((int32_t)(t6 + t5) * C16);

            t[0][y] = (int16_t)(e0 + t7);
            t[7][y] = (int16_t)(e0 - t7);
            t[1][y] = (int16_t)(e1 + u6);
            t[6][y] = (int16_t)(e1 - u6);
            t[2][y] = (int16_t)(e2 + u5);
            t[5][y] = (int16_t)(e2 - u5);
            t[3][y] = (int16_t)(e3 + t4);
            t[4][y] = (int16_t)(e3 - t4);
        }

        /* Column pass across x = 0..7 simultaneously */
        for (int x = 0; x < 8; x++) {
            const int16_t *in = t[x];
            int16_t s0 = round12((int32_t)(in[0] + in[4]) * C16);
            int16_t s1 = round12((int32_t)(in[0] - in[4]) * C16);
            int16_t s2 = round12((int32_t)in[2] * C24 - (int32_t)in[6] * C8);
            int16_t s3 = round12((int32_t)in[2] * C8  + (int32_t)in[6] * C24);
            int16_t e0 = (int16_t)(s0 + s3), e3 = (int16_t)(s0 - s3);
            int16_t e1 = (int16_t)(s1 + s2), e2 = (int16_t)(s1 - s2);

            int16_t o4 = round12((int32_t)in[1] * C28 - (int32_t)in[7] * C4);
            int16_t o7 = round12((int32_t)in[1] * C4  + (int32_t)in[7] * C28);
            int16_t o5 = round12((int32_t)in[5] * C12 - (int32_t)in[3] * C20);
            int16_t o6 = round12((int32_t)in[5] * C20 + (int32_t)in[3] * C12);
            int16_t t4 = (int16_t)(o4 + o5), t5 = (int16_t)(o4 - o5);
            int16_t t7 = (int16_t)(o7 + o6), t6 = (int16_t)(o7 - o6);
            int16_t u5 = round12((int32_t)(t6 - t5) * C16);
            int16_t u6 = round12((int32_t)(t6 + t5) * C16);

            int16_t col[8] = {
                (int16_t)(e0 + t7), (int16_t)(e1 + u6), (int16_t)(e2 + u5), (int16_t)(e3 + t4),
                (int16_t)(e3 - t4), (int16_t)(e2 - u5), (int16_t)(e1 - u6), (int16_t)(e0 - t7)
            };
            for (int y = 0; y < 8; y++) {
                uint8_t *p = &dst[y * dst_stride + b * 8 + x];
                *p = clamp_u8((int32_t)(*p) + ((col[y] + 8) >> 4));
            }
        }
    }
}

/* 3. AV1 CDEF 8x8 */
static const int8_t cdef_dirs_c23[8][2][2] = {
    { { -1,  1 }, { -2,  2 } },
    { {  0,  1 }, { -1,  2 } },
    { {  0,  1 }, {  0,  2 } },
    { {  0,  1 }, {  1,  2 } },
    { {  1,  1 }, {  2,  2 } },
    { {  1,  0 }, {  2,  1 } },
    { {  1,  0 }, {  2,  0 } },
    { {  1,  0 }, {  2, -1 } }
};

static inline int cdef_constrain_fast(int diff, int threshold, int shift) {
    int adiff = diff < 0 ? -diff : diff;
    int v = threshold - (adiff >> shift);
    v = v < 0 ? 0 : v;
    v = adiff < v ? adiff : v;
    return diff < 0 ? -v : v;
}

void av1_cdef_8x8_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                      const uint8_t * restrict src, ptrdiff_t src_stride,
                      int dir, int pri_strength, int sec_strength, int damping) {
    const int pri_taps[2] = { (pri_strength & 1) ? 3 : 4, (pri_strength & 1) ? 3 : 2 };
    const int sec_taps[2] = { 2, 1 };
    const int d1 = (dir + 2) & 7;
    const int d2 = (dir + 6) & 7;

    int pri_shift = pri_strength ? (damping - (31 - __builtin_clz((unsigned)pri_strength))) : 0;
    if (pri_shift < 0) pri_shift = 0;
    int sec_shift = sec_strength ? (damping - (31 - __builtin_clz((unsigned)sec_strength))) : 0;
    if (sec_shift < 0) sec_shift = 0;

    for (int y = 0; y < 8; y++) {
        uint8_t * restrict drow = dst + y * dst_stride;
        const uint8_t * restrict srow = src + y * src_stride;
        for (int x = 0; x < 8; x++) {
            int p = srow[x];
            int sum = 0;
            int min_v = p;
            int max_v = p;

            for (int k = 0; k < 2; k++) {
                ptrdiff_t off_p = cdef_dirs_c23[dir][k][0] * src_stride + cdef_dirs_c23[dir][k][1];
                int p0 = srow[x + off_p];
                int p1 = srow[x - off_p];
                min_v = p0 < min_v ? p0 : min_v; max_v = p0 > max_v ? p0 : max_v;
                min_v = p1 < min_v ? p1 : min_v; max_v = p1 > max_v ? p1 : max_v;
                if (pri_strength) {
                    sum += pri_taps[k] * (cdef_constrain_fast(p0 - p, pri_strength, pri_shift) +
                                          cdef_constrain_fast(p1 - p, pri_strength, pri_shift));
                }

                ptrdiff_t off_s1 = cdef_dirs_c23[d1][k][0] * src_stride + cdef_dirs_c23[d1][k][1];
                ptrdiff_t off_s2 = cdef_dirs_c23[d2][k][0] * src_stride + cdef_dirs_c23[d2][k][1];
                int q0 = srow[x + off_s1], q1 = srow[x - off_s1];
                int q2 = srow[x + off_s2], q3 = srow[x - off_s2];
                min_v = q0 < min_v ? q0 : min_v; max_v = q0 > max_v ? q0 : max_v;
                min_v = q1 < min_v ? q1 : min_v; max_v = q1 > max_v ? q1 : max_v;
                min_v = q2 < min_v ? q2 : min_v; max_v = q2 > max_v ? q2 : max_v;
                min_v = q3 < min_v ? q3 : min_v; max_v = q3 > max_v ? q3 : max_v;
                if (sec_strength) {
                    sum += sec_taps[k] * (cdef_constrain_fast(q0 - p, sec_strength, sec_shift) +
                                          cdef_constrain_fast(q1 - p, sec_strength, sec_shift) +
                                          cdef_constrain_fast(q2 - p, sec_strength, sec_shift) +
                                          cdef_constrain_fast(q3 - p, sec_strength, sec_shift));
                }
            }

            int out = p + ((8 + sum - (sum < 0)) >> 4);
            out = out < min_v ? min_v : out;
            out = out > max_v ? max_v : out;
            drow[x] = (uint8_t)out;
        }
    }
}

/* 4. AV1 Loop Restoration: Separable Symmetric 7x7 Wiener Filter (64x64) */
void av1_wiener_7x7_64x64_c23(uint8_t * restrict dst, ptrdiff_t dst_stride,
                              const uint8_t * restrict src, ptrdiff_t src_stride,
                              const int16_t h_filt[4], const int16_t v_filt[4]) {
    alignas(64) int16_t tmp[70][64];
    const uint8_t *s_base = src - 3 * src_stride;

    const int32_t h0 = h_filt[0], h1 = h_filt[1], h2 = h_filt[2], h3 = h_filt[3];
    for (int y = 0; y < 70; y++) {
        const uint8_t * restrict row = s_base + y * src_stride;
        int16_t * restrict trow = tmp[y];
        for (int x = 0; x < 64; x++) {
            int32_t sum = h0 * ((int32_t)row[x - 3] + (int32_t)row[x + 3]) +
                          h1 * ((int32_t)row[x - 2] + (int32_t)row[x + 2]) +
                          h2 * ((int32_t)row[x - 1] + (int32_t)row[x + 1]) +
                          h3 * (int32_t)row[x];
            trow[x] = (int16_t)((sum + 4) >> 3);
        }
    }

    const int32_t v0 = v_filt[0], v1 = v_filt[1], v2 = v_filt[2], v3 = v_filt[3];
    for (int y = 0; y < 64; y++) {
        uint8_t * restrict drow = dst + y * dst_stride;
        const int16_t * restrict t0 = tmp[y + 0];
        const int16_t * restrict t1 = tmp[y + 1];
        const int16_t * restrict t2 = tmp[y + 2];
        const int16_t * restrict t3 = tmp[y + 3];
        const int16_t * restrict t4 = tmp[y + 4];
        const int16_t * restrict t5 = tmp[y + 5];
        const int16_t * restrict t6 = tmp[y + 6];
        for (int x = 0; x < 64; x++) {
            int32_t sum = v0 * ((int32_t)t0[x] + (int32_t)t6[x]) +
                          v1 * ((int32_t)t1[x] + (int32_t)t5[x]) +
                          v2 * ((int32_t)t2[x] + (int32_t)t4[x]) +
                          v3 * (int32_t)t3[x];
            drow[x] = clamp_u8((sum + 1024) >> 11);
        }
    }
}
