#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/* Extern declarations for all 3 implementations */
extern float dot_fma_asm(const float *, const float *, size_t);
extern float dot_fma_c(const float *, const float *, size_t);
extern float dot_fma_rust(const float *, const float *, size_t);

extern size_t compact_ws_asm(const uint8_t *, uint8_t *, size_t);
extern size_t compact_ws_c(const uint8_t *, uint8_t *, size_t);
extern size_t compact_ws_rust(const uint8_t *, uint8_t *, size_t);

extern int64_t vnni_dot_asm(const uint8_t *, const int8_t *, size_t);
extern int64_t vnni_dot_c(const uint8_t *, const int8_t *, size_t);
extern int64_t vnni_dot_rust(const uint8_t *, const int8_t *, size_t);

extern void lut_stream_asm(const uint8_t *, uint8_t *, size_t);
extern void lut_stream_c(const uint8_t *, uint8_t *, size_t);
extern void lut_stream_rust(const uint8_t *, uint8_t *, size_t);

extern float rsqrt_soa_asm(const float *, const float *, const float *, float *, size_t);
extern float rsqrt_soa_c(const float *, const float *, const float *, float *, size_t);
extern float rsqrt_soa_rust(const float *, const float *, const float *, float *, size_t);

extern void biquad7_asm(const double *, const double *, double *, double *, const double *, size_t);
extern void biquad7_c(const double *, const double *, double *, double *, const double *, size_t);
extern void biquad7_rust(const double *, const double *, double *, double *, const double *, size_t);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* Single mmap + MADV_HUGEPAGE bump arena (align 64) */
typedef struct {
    uint8_t *base;
    size_t cap;
    size_t off;
} Arena;

static Arena arena_create(size_t bytes) {
    bytes = (bytes + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    uint8_t *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    madvise(p, bytes, MADV_HUGEPAGE);
    return (Arena){ .base = p, .cap = bytes, .off = 0 };
}

static void *arena_alloc(Arena *a, size_t n) {
    size_t aligned = (a->off + 63ULL) & ~63ULL;
    if (aligned + n > a->cap) { fprintf(stderr, "Arena OOM\n"); exit(1); }
    void *ptr = a->base + aligned;
    a->off = aligned + n;
    return ptr;
}

/* Multi-threaded SoA rsqrt with alignas(64) per-thread slot (zero False Sharing!) */
typedef float (*rsqrt_fn)(const float *, const float *, const float *, float *, size_t);
typedef struct __attribute__((aligned(64))) {
    rsqrt_fn fn;
    const float *x, *y, *z;
    float *out;
    size_t n;
    float sum;
} ThreadJob;

static void *thread_worker(void *arg) {
    ThreadJob *j = (ThreadJob *)arg;
    j->sum = j->fn(j->x, j->y, j->z, j->out, j->n);
    return NULL;
}

static double run_mt_rsqrt(rsqrt_fn fn, const float *x, const float *y, const float *z,
                           float *out, size_t n, int nthreads, int iters, float *out_sum) {
    ThreadJob jobs[16];
    size_t chunk = (n / (size_t)nthreads) & ~31ULL;
    double best = 1e18;
    float sum = 0.0f;
    for (int it = 0; it < iters; ++it) {
        pthread_t th[16];
        double t0 = now_ms();
        for (int t = 0; t < nthreads; ++t) {
            size_t off = (size_t)t * chunk;
            jobs[t] = (ThreadJob){ fn, x + off, y + off, z + off, out + off, chunk, 0.0f };
            pthread_create(&th[t], NULL, thread_worker, &jobs[t]);
        }
        sum = 0.0f;
        for (int t = 0; t < nthreads; ++t) {
            pthread_join(th[t], NULL);
            sum += jobs[t].sum;
        }
        double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    *out_sum = sum;
    return best;
}

int main(void) {
    Arena a = arena_create(256ULL << 20);
    printf("=========================================================================================\n");
    printf(" MAX-OPT SHOWDOWN on AMD Zen 4 (AVX-512): NASM ASM vs C23 (-O3 -march=native) vs Rust\n");
    printf("=========================================================================================\n");
    printf("%-34s | %9s | %9s | %9s | %s\n", "Kernel (All 14 Opts)", "ASM (ms)", "C23 (ms)", "Rust (ms)", "Winner / Speedup");
    printf("-----------------------------------+-----------+-----------+-----------+-----------------\n");

    /* 1. FMA Dot Product (8M floats = 64 MiB read) */
    {
        const size_t N = 8 * 1024 * 1024;
        float *fa = arena_alloc(&a, N * 4), *fb = arena_alloc(&a, N * 4);
        for (size_t i = 0; i < N; ++i) { fa[i] = (float)(i & 15) * 0.01f; fb[i] = (float)((i + 3) & 15) * 0.02f; }
        float r_a = dot_fma_asm(fa, fb, N), r_c = dot_fma_c(fa, fb, N), r_r = dot_fma_rust(fa, fb, N);
        if (fabsf(r_a - r_c) > 1.0f || fabsf(r_a - r_r) > 1.0f) fprintf(stderr, "T1 mismatch!\n");

        double ta = 1e18, tc = 1e18, tr = 1e18;
        for (int k = 0; k < 15; ++k) {
            double t0 = now_ms(); r_a += dot_fma_asm(fa, fb, N);  double d = now_ms() - t0; if (d < ta) ta = d;
            t0 = now_ms();        r_c += dot_fma_c(fa, fb, N);    d = now_ms() - t0;        if (d < tc) tc = d;
            t0 = now_ms();        r_r += dot_fma_rust(fa, fb, N); d = now_ms() - t0;        if (d < tr) tr = d;
        }
        printf("%-34s | %9.3f | %9.3f | %9.3f | ASM %.2fx vs C, %.2fx vs Rust\n",
               "1. FMA Dot 4xILP (64MB)", ta, tc, tr, tc / ta, tr / ta);
    }

    /* 2. Stream Compaction (vpcompressb + k-masks + SWAR tail, 32 MiB) */
    {
        a.off = 0;
        const size_t N = 32 * 1024 * 1024 + 27;
        uint8_t *src = arena_alloc(&a, N + 64), *dst = arena_alloc(&a, N + 64);
        for (size_t i = 0; i < N; ++i) src[i] = ((i * 7 + 3) % 5 == 0) ? ' ' : (uint8_t)('a' + (i % 26));
        size_t ra = compact_ws_asm(src, dst, N), rc = compact_ws_c(src, dst, N), rr = compact_ws_rust(src, dst, N);
        if (ra != rc || ra != rr) fprintf(stderr, "T2 mismatch: %zu %zu %zu\n", ra, rc, rr);

        double ta = 1e18, tc = 1e18, tr = 1e18;
        for (int k = 0; k < 12; ++k) {
            double t0 = now_ms(); ra ^= compact_ws_asm(src, dst, N);  double d = now_ms() - t0; if (d < ta) ta = d;
            t0 = now_ms();        rc ^= compact_ws_c(src, dst, N);    d = now_ms() - t0;        if (d < tc) tc = d;
            t0 = now_ms();        rr ^= compact_ws_rust(src, dst, N); d = now_ms() - t0;        if (d < tr) tr = d;
        }
        printf("%-34s | %9.3f | %9.3f | %9.3f | ASM %.2fx vs C, %.2fx vs Rust\n",
               "2. vpcompressb + SWAR (32MB)", ta, tc, tr, tc / ta, tr / ta);
    }

    /* 3. INT8 VNNI Neural Dot (vpdpbusd, 32M bytes = 64 MiB read) */
    {
        a.off = 0;
        const size_t N = 32 * 1024 * 1024;
        uint8_t *u = arena_alloc(&a, N); int8_t *s = arena_alloc(&a, N);
        for (size_t i = 0; i < N; ++i) { u[i] = (uint8_t)(i & 127); s[i] = (int8_t)((i & 63) - 32); }
        int64_t ra = vnni_dot_asm(u, s, N), rc = vnni_dot_c(u, s, N), rr = vnni_dot_rust(u, s, N);
        if (ra != rc || ra != rr) fprintf(stderr, "T3 mismatch: %ld %ld %ld\n", ra, rc, rr);

        double ta = 1e18, tc = 1e18, tr = 1e18;
        for (int k = 0; k < 15; ++k) {
            double t0 = now_ms(); ra ^= vnni_dot_asm(u, s, N);  double d = now_ms() - t0; if (d < ta) ta = d;
            t0 = now_ms();        rc ^= vnni_dot_c(u, s, N);    d = now_ms() - t0;        if (d < tc) tc = d;
            t0 = now_ms();        rr ^= vnni_dot_rust(u, s, N); d = now_ms() - t0;        if (d < tr) tr = d;
        }
        printf("%-34s | %9.3f | %9.3f | %9.3f | ASM %.2fx vs C, %.2fx vs Rust\n",
               "3. INT8 VNNI vpdpbusd (64MB)", ta, tc, tr, tc / ta, tr / ta);
    }

    /* 4. In-Register 64B LUT + Non-Temporal Store (64 MiB > L3, HugePages) */
    {
        a.off = 0;
        const size_t N = 64 * 1024 * 1024;
        uint8_t *src = arena_alloc(&a, N), *dst = arena_alloc(&a, N);
        for (size_t i = 0; i < N; ++i) src[i] = (uint8_t)(i & 63);
        lut_stream_asm(src, dst, N); uint8_t ca = dst[12345];
        lut_stream_c(src, dst, N);   uint8_t cc = dst[12345];
        lut_stream_rust(src, dst, N);uint8_t cr = dst[12345];
        if (ca != cc || ca != cr) fprintf(stderr, "T4 mismatch!\n");

        double ta = 1e18, tc = 1e18, tr = 1e18;
        for (int k = 0; k < 8; ++k) {
            double t0 = now_ms(); lut_stream_asm(src, dst, N);  double d = now_ms() - t0; if (d < ta) ta = d;
            t0 = now_ms();        lut_stream_c(src, dst, N);    d = now_ms() - t0;        if (d < tc) tc = d;
            t0 = now_ms();        lut_stream_rust(src, dst, N); d = now_ms() - t0;        if (d < tr) tr = d;
        }
        printf("%-34s | %9.3f | %9.3f | %9.3f | %.1f GB/s (ASM %.2fx C, %.2fx Rs)\n",
               "4. vpermb LUT + vmovntdq (64MB)", ta, tc, tr, (128.0 / 1024.0) / (ta * 1e-3), tc / ta, tr / ta);
    }

    /* 5. Multi-Threaded SoA Fast InvSqrt (vrsqrt14ps+NR, 8 threads, align64 no false sharing) */
    {
        a.off = 0;
        const size_t N = 4 * 1024 * 1024;
        float *x = arena_alloc(&a, N * 4), *y = arena_alloc(&a, N * 4), *z = arena_alloc(&a, N * 4), *o = arena_alloc(&a, N * 4);
        for (size_t i = 0; i < N; ++i) { x[i] = 1.0f + (i & 7); y[i] = 2.0f; z[i] = 3.0f; }
        float sa, sc, sr;
        double ta = run_mt_rsqrt(rsqrt_soa_asm,  x, y, z, o, N, 8, 8, &sa);
        double tc = run_mt_rsqrt(rsqrt_soa_c,    x, y, z, o, N, 8, 8, &sc);
        double tr = run_mt_rsqrt(rsqrt_soa_rust, x, y, z, o, N, 8, 8, &sr);
        if (fabsf(sa - sc) > 10.0f || fabsf(sa - sr) > 10.0f) fprintf(stderr, "T5 mismatch: %.1f %.1f %.1f\n", sa, sc, sr);
        printf("%-34s | %9.3f | %9.3f | %9.3f | ASM %.2fx vs C, %.2fx vs Rust\n",
               "5. MT 8T SoA vrsqrt14ps+NR (4M)", ta, tc, tr, tc / ta, tr / ta);
    }

    /* 6. 7-Band 64-bit Stereo Biquad EQ (jd10-hifi hot loop: 2M stereo samples = ~41s @ 48kHz) */
    {
        a.off = 0;
        const size_t N = 2 * 1024 * 1024;
        double *il = arena_alloc(&a, N * 8), *ir = arena_alloc(&a, N * 8);
        double *ol = arena_alloc(&a, N * 8), *orr = arena_alloc(&a, N * 8);
        for (size_t i = 0; i < N; ++i) { il[i] = 0.25 * sin((double)i * 0.03); ir[i] = 0.25 * cos((double)i * 0.03); }
        double coeffs[35] __attribute__((aligned(64)));
        for (int s = 0; s < 7; ++s) {
            coeffs[s * 5 + 0] = 1.02; coeffs[s * 5 + 1] = -1.90; coeffs[s * 5 + 2] = 0.91;
            coeffs[s * 5 + 3] = -1.90; coeffs[s * 5 + 4] = 0.93;
        }
        biquad7_asm(il, ir, ol, orr, coeffs, N);  double va = ol[N - 1];
        biquad7_c(il, ir, ol, orr, coeffs, N);    double vc = ol[N - 1];
        biquad7_rust(il, ir, ol, orr, coeffs, N); double vr = ol[N - 1];
        if (fabs(va - vc) > 1e-9 || fabs(va - vr) > 1e-9) fprintf(stderr, "T6 mismatch: %.12f %.12f %.12f\n", va, vc, vr);

        double ta = 1e18, tc = 1e18, tr = 1e18;
        for (int k = 0; k < 6; ++k) {
            double t0 = now_ms(); biquad7_asm(il, ir, ol, orr, coeffs, N);  double d = now_ms() - t0; if (d < ta) ta = d;
            t0 = now_ms();        biquad7_c(il, ir, ol, orr, coeffs, N);    d = now_ms() - t0;        if (d < tc) tc = d;
            t0 = now_ms();        biquad7_rust(il, ir, ol, orr, coeffs, N); d = now_ms() - t0;        if (d < tr) tr = d;
        }
        printf("%-34s | %9.3f | %9.3f | %9.3f | ASM %.2fx vs C, %.2fx vs Rust\n",
               "6. 7-Band 64b Stereo EQ (2M smp)", ta, tc, tr, tc / ta, tr / ta);
    }

    printf("=========================================================================================\n");
    return 0;
}
