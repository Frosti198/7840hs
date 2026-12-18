#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <x86intrin.h>
#include "av1_kernels.h"

/* 4K YUV420: Y = 3840x2160 (8.29M px), U+V = 2 * 1920x1080 (4.15M px), total = 12.44M px
 * For 64x64 tile count: 3840/64 = 60 cols, 2176/64 = 34 rows -> 2040 Y tiles (x1.5 = 3060 YUV420 tiles)
 */
#define W4K      3840
#define H4K      2176
#define PAD      64
#define STRIDE   (W4K + 2 * PAD)
#define FRAME_SZ ((H4K + 2 * PAD) * STRIDE)
#define TILES_X  (W4K / 64)   /* 60 */
#define TILES_Y  (H4K / 64)   /* 34 */

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t rdtscp_now(void) {
    unsigned aux;
    return __rdtscp(&aux);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void *xaligned_alloc(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (sz + 63) & ~63ULL) != 0) abort();
    return p;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* Standard AV1 filter taps (all non-zero!) */
static const int8_t  MC_H_FILT[8] = { -2, 6, -16, 94, 58, -16, 6, -2 }; /* sum = 128 */
static const int8_t  MC_V_FILT[8] = { -2, 6, -18, 78, 78, -18, 6, -2 }; /* sum = 128 */
static const int16_t WIENER_H[4]  = { -2, 8, -22, 160 };                /* 2*(-2+8-22)+160 = 128 */
static const int16_t WIENER_V[4]  = { -3, 10, -24, 162 };               /* 2*(-3+10-24)+162 = 128 */

/* ============================================================================
 * Bit-Exact Verification (ASM == C23 == Scalar Ref)
 * ============================================================================ */
static int verify_all(void) {
    uint32_t rng = 0xDEADBEEFu;
    uint8_t *src = xaligned_alloc(256 * 256);
    uint8_t *d_ref = xaligned_alloc(256 * 256);
    uint8_t *d_c23 = xaligned_alloc(256 * 256);
    uint8_t *d_asm = xaligned_alloc(256 * 256);
    int16_t *coeffs = xaligned_alloc(4 * 64 * sizeof(int16_t));
    int fails = 0;

    /* Test 3 patterns: random, checkerboard (0/255 extremes), gradient */
    for (int pat = 0; pat < 3; pat++) {
        for (int i = 0; i < 256 * 256; i++) {
            if (pat == 0) src[i] = (uint8_t)(xorshift32(&rng) & 0xFF);
            else if (pat == 1) src[i] = ((i ^ (i >> 8)) & 1) ? 255 : 0;
            else src[i] = (uint8_t)(i & 0xFF);
        }
        uint8_t *s_ptr = src + 32 * 256 + 32;

        /* 1. MC 8-tap 64x64 */
        memset(d_ref, 0, 256 * 256);
        memset(d_c23, 0, 256 * 256);
        memset(d_asm, 0, 256 * 256);
        av1_mc_8tap_64x64_ref(d_ref, 256, s_ptr, 256, MC_H_FILT, MC_V_FILT);
        av1_mc_8tap_64x64_c23(d_c23, 256, s_ptr, 256, MC_H_FILT, MC_V_FILT);
        av1_mc_8tap_64x64_asm(d_asm, 256, s_ptr, 256, MC_H_FILT, MC_V_FILT);
        if (memcmp(d_ref, d_c23, 256 * 256) != 0 || memcmp(d_ref, d_asm, 256 * 256) != 0) {
            printf("[FAIL] av1_mc_8tap_64x64 pat=%d\n", pat);
            fails++;
        }

        /* 2. iDCT 8x8 x4 */
        for (int i = 0; i < 256; i++) {
            int v = (int)(xorshift32(&rng) % 2049) - 1024;
            if (pat == 1) v = (i & 1) ? 1024 : -1024;
            coeffs[i] = (int16_t)v;
        }
        memcpy(d_ref, src, 256 * 256);
        memcpy(d_c23, src, 256 * 256);
        memcpy(d_asm, src, 256 * 256);
        av1_idct_8x8_x4_ref(d_ref, 256, coeffs);
        av1_idct_8x8_x4_c23(d_c23, 256, coeffs);
        av1_idct_8x8_x4_asm(d_asm, 256, coeffs);
        if (memcmp(d_ref, d_c23, 256 * 256) != 0 || memcmp(d_ref, d_asm, 256 * 256) != 0) {
            printf("[FAIL] av1_idct_8x8_x4 pat=%d\n", pat);
            fails++;
        }

        /* 3. CDEF 8x8 across all 8 directions and both even/odd strengths */
        for (int dir = 0; dir < 8; dir++) {
            for (int ps = 12; ps <= 13; ps++) {
                memset(d_ref, 0, 256 * 256);
                memset(d_c23, 0, 256 * 256);
                memset(d_asm, 0, 256 * 256);
                av1_cdef_8x8_ref(d_ref, 256, s_ptr, 256, dir, ps, 4, 5);
                av1_cdef_8x8_c23(d_c23, 256, s_ptr, 256, dir, ps, 4, 5);
                av1_cdef_8x8_asm(d_asm, 256, s_ptr, 256, dir, ps, 4, 5);
                if (memcmp(d_ref, d_c23, 256 * 256) != 0 || memcmp(d_ref, d_asm, 256 * 256) != 0) {
                    printf("[FAIL] av1_cdef_8x8 pat=%d dir=%d ps=%d\n", pat, dir, ps);
                    fails++;
                }
            }
        }

        /* 4. Wiener 7x7 64x64 */
        memset(d_ref, 0, 256 * 256);
        memset(d_c23, 0, 256 * 256);
        memset(d_asm, 0, 256 * 256);
        av1_wiener_7x7_64x64_ref(d_ref, 256, s_ptr, 256, WIENER_H, WIENER_V);
        av1_wiener_7x7_64x64_c23(d_c23, 256, s_ptr, 256, WIENER_H, WIENER_V);
        av1_wiener_7x7_64x64_asm(d_asm, 256, s_ptr, 256, WIENER_H, WIENER_V);
        if (memcmp(d_ref, d_c23, 256 * 256) != 0 || memcmp(d_ref, d_asm, 256 * 256) != 0) {
            printf("[FAIL] av1_wiener_7x7_64x64 pat=%d\n", pat);
            fails++;
        }
    }

    free(src); free(d_ref); free(d_c23); free(d_asm); free(coeffs);
    return fails;
}

/* ============================================================================
 * L1d Hot Microbenchmark (cycles/block & equivalent 4K YUV420 ms)
 * ============================================================================ */
static void run_microbench(void) {
    uint32_t rng = 0x12345678u;
    uint8_t *src = xaligned_alloc(128 * 128);
    uint8_t *dst = xaligned_alloc(128 * 128);
    int16_t *coeffs = xaligned_alloc(4 * 64 * sizeof(int16_t));
    for (int i = 0; i < 128 * 128; i++) src[i] = (uint8_t)(xorshift32(&rng) & 0xFF);
    for (int i = 0; i < 256; i++) coeffs[i] = (int16_t)((int)(xorshift32(&rng) % 512) - 256);
    uint8_t *s_ptr = src + 16 * 128 + 16;

    printf("\n=== 1. L1d Hot Microbenchmark (Median of 11 runs, TSC cycles/call) ===\n");
    printf("%-24s | %10s | %10s | %10s | %8s | %8s\n",
           "Kernel", "Ref (cyc)", "C23 (cyc)", "ASM (cyc)", "ASM/Ref", "ASM/C23");
    printf("-------------------------+------------+------------+------------+----------+---------\n");

    const int RUNS = 11;
    const int ITERS_BIG = 4000;
    const int ITERS_SMALL = 40000;
    double r_arr[11], c_arr[11], a_arr[11];

    /* 1. MC 8-tap 64x64 */
    for (int r = 0; r < RUNS; r++) {
        uint64_t t0 = rdtscp_now();
        for (int i = 0; i < ITERS_BIG; i++) av1_mc_8tap_64x64_ref(dst, 128, s_ptr, 128, MC_H_FILT, MC_V_FILT);
        r_arr[r] = (double)(rdtscp_now() - t0) / ITERS_BIG;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_BIG; i++) av1_mc_8tap_64x64_c23(dst, 128, s_ptr, 128, MC_H_FILT, MC_V_FILT);
        c_arr[r] = (double)(rdtscp_now() - t0) / ITERS_BIG;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_BIG; i++) av1_mc_8tap_64x64_asm(dst, 128, s_ptr, 128, MC_H_FILT, MC_V_FILT);
        a_arr[r] = (double)(rdtscp_now() - t0) / ITERS_BIG;
    }
    qsort(r_arr, RUNS, sizeof(double), cmp_double);
    qsort(c_arr, RUNS, sizeof(double), cmp_double);
    qsort(a_arr, RUNS, sizeof(double), cmp_double);
    printf("%-24s | %10.1f | %10.1f | %10.1f | %7.2fx | %7.2fx\n",
           "av1_mc_8tap_64x64", r_arr[5], c_arr[5], a_arr[5], r_arr[5]/a_arr[5], c_arr[5]/a_arr[5]);

    /* 2. iDCT 8x8 x4 */
    for (int r = 0; r < RUNS; r++) {
        uint64_t t0 = rdtscp_now();
        for (int i = 0; i < ITERS_SMALL; i++) av1_idct_8x8_x4_ref(dst, 128, coeffs);
        r_arr[r] = (double)(rdtscp_now() - t0) / ITERS_SMALL;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_SMALL; i++) av1_idct_8x8_x4_c23(dst, 128, coeffs);
        c_arr[r] = (double)(rdtscp_now() - t0) / ITERS_SMALL;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_SMALL; i++) av1_idct_8x8_x4_asm(dst, 128, coeffs);
        a_arr[r] = (double)(rdtscp_now() - t0) / ITERS_SMALL;
    }
    qsort(r_arr, RUNS, sizeof(double), cmp_double);
    qsort(c_arr, RUNS, sizeof(double), cmp_double);
    qsort(a_arr, RUNS, sizeof(double), cmp_double);
    printf("%-24s | %10.1f | %10.1f | %10.1f | %7.2fx | %7.2fx\n",
           "av1_idct_8x8_x4 (4 blk)", r_arr[5], c_arr[5], a_arr[5], r_arr[5]/a_arr[5], c_arr[5]/a_arr[5]);

    /* 3. CDEF 8x8 */
    for (int r = 0; r < RUNS; r++) {
        uint64_t t0 = rdtscp_now();
        for (int i = 0; i < ITERS_SMALL; i++) av1_cdef_8x8_ref(dst, 128, s_ptr, 128, 3, 12, 4, 5);
        r_arr[r] = (double)(rdtscp_now() - t0) / ITERS_SMALL;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_SMALL; i++) av1_cdef_8x8_c23(dst, 128, s_ptr, 128, 3, 12, 4, 5);
        c_arr[r] = (double)(rdtscp_now() - t0) / ITERS_SMALL;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_SMALL; i++) av1_cdef_8x8_asm(dst, 128, s_ptr, 128, 3, 12, 4, 5);
        a_arr[r] = (double)(rdtscp_now() - t0) / ITERS_SMALL;
    }
    qsort(r_arr, RUNS, sizeof(double), cmp_double);
    qsort(c_arr, RUNS, sizeof(double), cmp_double);
    qsort(a_arr, RUNS, sizeof(double), cmp_double);
    printf("%-24s | %10.1f | %10.1f | %10.1f | %7.2fx | %7.2fx\n",
           "av1_cdef_8x8", r_arr[5], c_arr[5], a_arr[5], r_arr[5]/a_arr[5], c_arr[5]/a_arr[5]);

    /* 4. Wiener 7x7 64x64 */
    for (int r = 0; r < RUNS; r++) {
        uint64_t t0 = rdtscp_now();
        for (int i = 0; i < ITERS_BIG; i++) av1_wiener_7x7_64x64_ref(dst, 128, s_ptr, 128, WIENER_H, WIENER_V);
        r_arr[r] = (double)(rdtscp_now() - t0) / ITERS_BIG;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_BIG; i++) av1_wiener_7x7_64x64_c23(dst, 128, s_ptr, 128, WIENER_H, WIENER_V);
        c_arr[r] = (double)(rdtscp_now() - t0) / ITERS_BIG;

        t0 = rdtscp_now();
        for (int i = 0; i < ITERS_BIG; i++) av1_wiener_7x7_64x64_asm(dst, 128, s_ptr, 128, WIENER_H, WIENER_V);
        a_arr[r] = (double)(rdtscp_now() - t0) / ITERS_BIG;
    }
    qsort(r_arr, RUNS, sizeof(double), cmp_double);
    qsort(c_arr, RUNS, sizeof(double), cmp_double);
    qsort(a_arr, RUNS, sizeof(double), cmp_double);
    printf("%-24s | %10.1f | %10.1f | %10.1f | %7.2fx | %7.2fx\n",
           "av1_wiener_7x7_64x64", r_arr[5], c_arr[5], a_arr[5], r_arr[5]/a_arr[5], c_arr[5]/a_arr[5]);

    free(src); free(dst); free(coeffs);
}

/* ============================================================================
 * Full 4K Frame Pipeline Benchmark (1T and 8T): MC -> iDCT -> CDEF -> Wiener
 * Processes full 3840x2176 Y-plane + scaled x1.5 for YUV420 (U+V)
 * ============================================================================ */
typedef struct {
    uint8_t *ref_frame;
    uint8_t *buf_a;
    uint8_t *buf_b;
    int16_t *coeffs;
    int y_start;
    int y_end;
    int mode; /* 0=C23, 1=ASM */
} worker_arg_t;

static void *pipeline_worker(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    for (int ty = w->y_start; ty < w->y_end; ty++) {
        for (int tx = 0; tx < TILES_X; tx++) {
            size_t off = (size_t)(PAD + ty * 64) * STRIDE + (PAD + tx * 64);
            uint8_t *src_p = w->ref_frame + off;
            uint8_t *a_p   = w->buf_a + off;
            uint8_t *b_p   = w->buf_b + off;

            if (w->mode == 0) {
                av1_mc_8tap_64x64_c23(a_p, STRIDE, src_p, STRIDE, MC_H_FILT, MC_V_FILT);
                for (int by = 0; by < 64; by += 8) {
                    av1_idct_8x8_x4_c23(a_p + by * STRIDE + 0,  STRIDE, w->coeffs);
                    av1_idct_8x8_x4_c23(a_p + by * STRIDE + 32, STRIDE, w->coeffs);
                }
                for (int by = 0; by < 64; by += 8) {
                    for (int bx = 0; bx < 64; bx += 8) {
                        av1_cdef_8x8_c23(b_p + by * STRIDE + bx, STRIDE,
                                         a_p + by * STRIDE + bx, STRIDE, (tx + ty) & 7, 12, 4, 5);
                    }
                }
                av1_wiener_7x7_64x64_c23(a_p, STRIDE, b_p, STRIDE, WIENER_H, WIENER_V);
            } else {
                av1_mc_8tap_64x64_asm(a_p, STRIDE, src_p, STRIDE, MC_H_FILT, MC_V_FILT);
                for (int by = 0; by < 64; by += 8) {
                    av1_idct_8x8_x4_asm(a_p + by * STRIDE + 0,  STRIDE, w->coeffs);
                    av1_idct_8x8_x4_asm(a_p + by * STRIDE + 32, STRIDE, w->coeffs);
                }
                for (int by = 0; by < 64; by += 8) {
                    for (int bx = 0; bx < 64; bx += 8) {
                        av1_cdef_8x8_asm(b_p + by * STRIDE + bx, STRIDE,
                                         a_p + by * STRIDE + bx, STRIDE, (tx + ty) & 7, 12, 4, 5);
                    }
                }
                av1_wiener_7x7_64x64_asm(a_p, STRIDE, b_p, STRIDE, WIENER_H, WIENER_V);
            }
        }
    }
    return NULL;
}

static double bench_4k_pipeline(int mode, int nthreads, uint8_t *ref_f, uint8_t *buf_a, uint8_t *buf_b, int16_t *coeffs) {
    const int RUNS = 9;
    double ms_arr[9];
    pthread_t th[16];
    worker_arg_t args[16];

    for (int r = 0; r < RUNS; r++) {
        uint64_t t0 = now_ns();
        if (nthreads == 1) {
            args[0] = (worker_arg_t){ ref_f, buf_a, buf_b, coeffs, 0, TILES_Y, mode };
            pipeline_worker(&args[0]);
        } else {
            int rows_per = TILES_Y / nthreads;
            int rem = TILES_Y % nthreads;
            int cur = 0;
            for (int t = 0; t < nthreads; t++) {
                int cnt = rows_per + (t < rem ? 1 : 0);
                args[t] = (worker_arg_t){ ref_f, buf_a, buf_b, coeffs, cur, cur + cnt, mode };
                cur += cnt;
                pthread_create(&th[t], NULL, pipeline_worker, &args[t]);
            }
            for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
        }
        ms_arr[r] = (double)(now_ns() - t0) / 1e6;
    }
    qsort(ms_arr, RUNS, sizeof(double), cmp_double);
    return ms_arr[RUNS / 2];
}

int main(void) {
    printf("=== Clean-Room AV1 DSP Benchmark (AMD Zen 4 AVX-512) ===\n");
    int fails = verify_all();
    if (fails != 0) {
        printf("VERIFICATION FAILED (%d failures)!\n", fails);
        return 1;
    }
    printf("[PASS] Bit-exact verification: ASM == C23 == Scalar Ref (0 mismatches across all 4 kernels!)\n");

    run_microbench();

    uint32_t rng = 0xCAFEBABEu;
    uint8_t *ref_f = xaligned_alloc(FRAME_SZ);
    uint8_t *buf_a = xaligned_alloc(FRAME_SZ);
    uint8_t *buf_b = xaligned_alloc(FRAME_SZ);
    int16_t *coeffs = xaligned_alloc(4 * 64 * sizeof(int16_t));
    for (size_t i = 0; i < FRAME_SZ; i++) ref_f[i] = (uint8_t)(xorshift32(&rng) & 0xFF);
    memset(buf_a, 128, FRAME_SZ);
    memset(buf_b, 128, FRAME_SZ);
    for (int i = 0; i < 256; i++) coeffs[i] = (int16_t)((int)(xorshift32(&rng) % 256) - 128);

    printf("\n=== 2. Full 4K (3840x2176) DSP Pipeline: MC + iDCT + CDEF + Wiener ===\n");
    printf("%-28s | %10s | %10s | %12s | %10s\n",
           "Config", "Y-plane ms", "YUV420 ms*", "4K YUV420 FPS", "Speedup");
    printf("-----------------------------+------------+------------+--------------+-----------\n");

    double c23_1t = bench_4k_pipeline(0, 1, ref_f, buf_a, buf_b, coeffs);
    double asm_1t = bench_4k_pipeline(1, 1, ref_f, buf_a, buf_b, coeffs);
    double c23_8t = bench_4k_pipeline(0, 8, ref_f, buf_a, buf_b, coeffs);
    double asm_8t = bench_4k_pipeline(1, 8, ref_f, buf_a, buf_b, coeffs);
    double asm_16t = bench_4k_pipeline(1, 16, ref_f, buf_a, buf_b, coeffs);

    printf("%-28s | %10.3f | %10.3f | %10.1f fps | %9s\n",
           "Clean-Room C23 (1 thread)",  c23_1t, c23_1t * 1.5, 1000.0 / (c23_1t * 1.5), "1.00x");
    printf("%-28s | %10.3f | %10.3f | %10.1f fps | %8.2fx\n",
           "Clean-Room ASM AVX-512 (1T)", asm_1t, asm_1t * 1.5, 1000.0 / (asm_1t * 1.5), c23_1t / asm_1t);
    printf("%-28s | %10.3f | %10.3f | %10.1f fps | %8.2fx\n",
           "Clean-Room C23 (8 threads)", c23_8t, c23_8t * 1.5, 1000.0 / (c23_8t * 1.5), c23_1t / c23_8t);
    printf("%-28s | %10.3f | %10.3f | %10.1f fps | %8.2fx\n",
           "Clean-Room ASM AVX-512 (8T)", asm_8t, asm_8t * 1.5, 1000.0 / (asm_8t * 1.5), c23_8t / asm_8t);
    printf("%-28s | %10.3f | %10.3f | %10.1f fps | %8.2fx\n",
           "Clean-Room ASM AVX-512 (16T)", asm_16t, asm_16t * 1.5, 1000.0 / (asm_16t * 1.5), c23_1t / asm_16t);
    printf("*YUV420 ms = Y-plane * 1.5 (accounts for U+V chroma planes; excludes ~10-15%% CDF entropy overhead)\n");

    free(ref_f); free(buf_a); free(buf_b); free(coeffs);
    return 0;
}
