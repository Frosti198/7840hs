#include "av1_kernels.h"

static inline uint8_t clamp_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

/* ============================================================================
 * 1. AV1 8-tap Subpel Motion Compensation (64x64, 2D separable H+V)
 * ============================================================================ */
void av1_mc_8tap_64x64_ref(uint8_t *dst, ptrdiff_t dst_stride,
                           const uint8_t *src, ptrdiff_t src_stride,
                           const int8_t h_filt[8], const int8_t v_filt[8]) {
    int16_t tmp[71][64];
    const uint8_t *s_base = src - 3 * src_stride - 3;

    /* Horizontal pass: 71 rows x 64 cols, Round2(sum, 7) -> int16 */
    for (int y = 0; y < 71; y++) {
        const uint8_t *row = s_base + y * src_stride;
        for (int x = 0; x < 64; x++) {
            int sum = 0;
            for (int k = 0; k < 8; k++) {
                sum += (int)row[x + k] * (int)h_filt[k];
            }
            tmp[y][x] = (int16_t)((sum + 64) >> 7);
        }
    }

    /* Vertical pass: 64 rows x 64 cols, Round2(sum, 7) -> clamp [0, 255] */
    for (int y = 0; y < 64; y++) {
        uint8_t *drow = dst + y * dst_stride;
        for (int x = 0; x < 64; x++) {
            int sum = 0;
            for (int k = 0; k < 8; k++) {
                sum += (int)tmp[y + k][x] * (int)v_filt[k];
            }
            drow[x] = clamp_u8((sum + 64) >> 7);
        }
    }
}

/* ============================================================================
 * 2. AV1 2D Inverse DCT 8x8 (batched 4 blocks)
 * Exact 12-bit integer cosine butterflies from AV1 Spec 7.13.2.4
 * ============================================================================ */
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

static void idct8_1d_ref(const int16_t in[8], int16_t out[8]) {
    /* Even part */
    int16_t s0 = round12((int32_t)(in[0] + in[4]) * C16);
    int16_t s1 = round12((int32_t)(in[0] - in[4]) * C16);
    int16_t s2 = round12((int32_t)in[2] * C24 - (int32_t)in[6] * C8);
    int16_t s3 = round12((int32_t)in[2] * C8  + (int32_t)in[6] * C24);

    int16_t e0 = (int16_t)(s0 + s3);
    int16_t e3 = (int16_t)(s0 - s3);
    int16_t e1 = (int16_t)(s1 + s2);
    int16_t e2 = (int16_t)(s1 - s2);

    /* Odd part */
    int16_t o4 = round12((int32_t)in[1] * C28 - (int32_t)in[7] * C4);
    int16_t o7 = round12((int32_t)in[1] * C4  + (int32_t)in[7] * C28);
    int16_t o5 = round12((int32_t)in[5] * C12 - (int32_t)in[3] * C20);
    int16_t o6 = round12((int32_t)in[5] * C20 + (int32_t)in[3] * C12);

    int16_t t4 = (int16_t)(o4 + o5);
    int16_t t5 = (int16_t)(o4 - o5);
    int16_t t7 = (int16_t)(o7 + o6);
    int16_t t6 = (int16_t)(o7 - o6);

    int16_t u5 = round12((int32_t)(t6 - t5) * C16);
    int16_t u6 = round12((int32_t)(t6 + t5) * C16);

    out[0] = (int16_t)(e0 + t7);
    out[7] = (int16_t)(e0 - t7);
    out[1] = (int16_t)(e1 + u6);
    out[6] = (int16_t)(e1 - u6);
    out[2] = (int16_t)(e2 + u5);
    out[5] = (int16_t)(e2 - u5);
    out[3] = (int16_t)(e3 + t4);
    out[4] = (int16_t)(e3 - t4);
}

void av1_idct_8x8_x4_ref(uint8_t *dst, ptrdiff_t dst_stride, const int16_t *coeffs) {
    for (int b = 0; b < 4; b++) {
        const int16_t *cb = coeffs + b * 64;
        int16_t row_out[8][8];
        int16_t col_in[8], col_out[8];

        /* Row 1D iDCT */
        for (int y = 0; y < 8; y++) {
            idct8_1d_ref(cb + y * 8, row_out[y]);
        }

        /* Column 1D iDCT + add to dst */
        for (int x = 0; x < 8; x++) {
            for (int y = 0; y < 8; y++) col_in[y] = row_out[y][x];
            idct8_1d_ref(col_in, col_out);
            for (int y = 0; y < 8; y++) {
                int res = (col_out[y] + 8) >> 4;
                uint8_t *p = &dst[y * dst_stride + b * 8 + x];
                *p = clamp_u8((int)(*p) + res);
            }
        }
    }
}

/* ============================================================================
 * 3. AV1 CDEF 8x8 (Constrained Directional Enhancement Filter)
 * Exact AV1 Spec 7.15.1
 * ============================================================================ */
static const int8_t cdef_dirs[8][2][2] = {
    { { -1,  1 }, { -2,  2 } }, /* dir 0: 45 deg */
    { {  0,  1 }, { -1,  2 } }, /* dir 1: 22.5 deg */
    { {  0,  1 }, {  0,  2 } }, /* dir 2: horizontal */
    { {  0,  1 }, {  1,  2 } }, /* dir 3: -22.5 deg */
    { {  1,  1 }, {  2,  2 } }, /* dir 4: -45 deg */
    { {  1,  0 }, {  2,  1 } }, /* dir 5: -67.5 deg */
    { {  1,  0 }, {  2,  0 } }, /* dir 6: vertical */
    { {  1,  0 }, {  2, -1 } }  /* dir 7: 67.5 deg */
};

static inline int cdef_constrain(int diff, int threshold, int damping) {
    if (!threshold) return 0;
    int shift = damping - (31 - __builtin_clz((unsigned)threshold));
    if (shift < 0) shift = 0;
    int adiff = diff < 0 ? -diff : diff;
    int v = threshold - (adiff >> shift);
    if (v < 0) v = 0;
    if (adiff < v) v = adiff;
    return diff < 0 ? -v : v;
}

void av1_cdef_8x8_ref(uint8_t *dst, ptrdiff_t dst_stride,
                      const uint8_t *src, ptrdiff_t src_stride,
                      int dir, int pri_strength, int sec_strength, int damping) {
    const int pri_taps[2] = { (pri_strength & 1) ? 3 : 4, (pri_strength & 1) ? 3 : 2 };
    const int sec_taps[2] = { 2, 1 };
    const int d1 = (dir + 2) & 7;
    const int d2 = (dir + 6) & 7;

    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            int p = src[y * src_stride + x];
            int sum = 0;
            int min_v = p;
            int max_v = p;

            for (int k = 0; k < 2; k++) {
                int dy = cdef_dirs[dir][k][0];
                int dx = cdef_dirs[dir][k][1];
                int p0 = src[(y + dy) * src_stride + (x + dx)];
                int p1 = src[(y - dy) * src_stride + (x - dx)];
                if (p0 < min_v) min_v = p0;
                if (p0 > max_v) max_v = p0;
                if (p1 < min_v) min_v = p1;
                if (p1 > max_v) max_v = p1;
                sum += pri_taps[k] * cdef_constrain(p0 - p, pri_strength, damping);
                sum += pri_taps[k] * cdef_constrain(p1 - p, pri_strength, damping);

                int s1y = cdef_dirs[d1][k][0], s1x = cdef_dirs[d1][k][1];
                int s2y = cdef_dirs[d2][k][0], s2x = cdef_dirs[d2][k][1];
                int q0 = src[(y + s1y) * src_stride + (x + s1x)];
                int q1 = src[(y - s1y) * src_stride + (x - s1x)];
                int q2 = src[(y + s2y) * src_stride + (x + s2x)];
                int q3 = src[(y - s2y) * src_stride + (x - s2x)];
                if (q0 < min_v) min_v = q0;
                if (q0 > max_v) max_v = q0;
                if (q1 < min_v) min_v = q1;
                if (q1 > max_v) max_v = q1;
                if (q2 < min_v) min_v = q2;
                if (q2 > max_v) max_v = q2;
                if (q3 < min_v) min_v = q3;
                if (q3 > max_v) max_v = q3;
                sum += sec_taps[k] * cdef_constrain(q0 - p, sec_strength, damping);
                sum += sec_taps[k] * cdef_constrain(q1 - p, sec_strength, damping);
                sum += sec_taps[k] * cdef_constrain(q2 - p, sec_strength, damping);
                sum += sec_taps[k] * cdef_constrain(q3 - p, sec_strength, damping);
            }

            int out = p + ((8 + sum - (sum < 0)) >> 4);
            if (out < min_v) out = min_v;
            if (out > max_v) out = max_v;
            dst[y * dst_stride + x] = (uint8_t)out;
        }
    }
}

/* ============================================================================
 * 4. AV1 Loop Restoration: Separable Symmetric 7x7 Wiener Filter (64x64)
 * Exact AV1 Spec 7.17.4 (WIENER_ROUND0_BITS=3, WIENER_ROUND1_BITS=11)
 * ============================================================================ */
void av1_wiener_7x7_64x64_ref(uint8_t *dst, ptrdiff_t dst_stride,
                              const uint8_t *src, ptrdiff_t src_stride,
                              const int16_t h_filt[4], const int16_t v_filt[4]) {
    int16_t tmp[70][64];
    const uint8_t *s_base = src - 3 * src_stride;

    /* Horizontal pass: 70 rows x 64 cols, symmetric 7-tap, >> 3 */
    for (int y = 0; y < 70; y++) {
        const uint8_t *row = s_base + y * src_stride;
        for (int x = 0; x < 64; x++) {
            int32_t sum =
                (int32_t)h_filt[0] * ((int32_t)row[x - 3] + (int32_t)row[x + 3]) +
                (int32_t)h_filt[1] * ((int32_t)row[x - 2] + (int32_t)row[x + 2]) +
                (int32_t)h_filt[2] * ((int32_t)row[x - 1] + (int32_t)row[x + 1]) +
                (int32_t)h_filt[3] * (int32_t)row[x];
            tmp[y][x] = (int16_t)((sum + 4) >> 3);
        }
    }

    /* Vertical pass: 64 rows x 64 cols, symmetric 7-tap, >> 11 */
    for (int y = 0; y < 64; y++) {
        uint8_t *drow = dst + y * dst_stride;
        for (int x = 0; x < 64; x++) {
            int32_t sum =
                (int32_t)v_filt[0] * ((int32_t)tmp[y + 0][x] + (int32_t)tmp[y + 6][x]) +
                (int32_t)v_filt[1] * ((int32_t)tmp[y + 1][x] + (int32_t)tmp[y + 5][x]) +
                (int32_t)v_filt[2] * ((int32_t)tmp[y + 2][x] + (int32_t)tmp[y + 4][x]) +
                (int32_t)v_filt[3] * (int32_t)tmp[y + 3][x];
            drow[x] = clamp_u8((sum + 1024) >> 11);
        }
    }
}
