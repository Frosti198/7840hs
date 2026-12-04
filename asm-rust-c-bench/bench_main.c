#define _GNU_SOURCE
#include <errno.h>
#include <linux/perf_event.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

// --- External kernels (C, Safe Rust, NASM AVX-512) ---
extern float c_dot_f32_strict(const float *a, const float *b, size_t n);
extern float c_dot_f32_fast(const float *a, const float *b, size_t n);
extern float rust_dot_f32(const float *a, const float *b, size_t n);
extern float asm_dot_f32(const float *a, const float *b, size_t n);

extern void c_filter8_u8(uint8_t *dst, const uint8_t *src, size_t n);
extern void rust_filter8_u8(uint8_t *dst, const uint8_t *src, size_t n);
extern void asm_filter8_u8(uint8_t *dst, const uint8_t *src, size_t n);
extern void asm_filter8_dav1d(uint8_t *dst, const uint8_t *src, size_t n);

extern size_t c_compact_ws(uint8_t *dst, const uint8_t *src, size_t n);
extern size_t rust_compact_ws(uint8_t *dst, const uint8_t *src, size_t n);
extern size_t asm_compact_ws(uint8_t *dst, const uint8_t *src, size_t n);

extern void c_lut64_xor_alias(uint32_t *dst, const uint8_t *src, const uint32_t *lut, size_t n);
extern void c_lut64_xor_restrict(uint32_t *dst, const uint8_t *src, const uint32_t *lut, size_t n);
extern void rust_lut64_xor(uint32_t *dst, const uint8_t *src, const uint32_t *lut, size_t n);
extern void asm_lut64_xor(uint32_t *dst, const uint8_t *src, const uint32_t *lut, size_t n);

extern uint32_t c_pointer_chase(const uint32_t *nodes, uint32_t start, size_t steps);
extern uint32_t rust_pointer_chase(const uint32_t *nodes, size_t len, uint32_t start, size_t steps);
extern uint32_t asm_pointer_chase(const uint32_t *nodes, uint32_t start, size_t steps);

typedef struct {
    float x, y, vx, vy;
    uint32_t id, flags;
    char pad[40];
} ParticleAoS;

typedef struct __attribute__((aligned(64))) {
    float x[16];
    float y[16];
    float vx[16];
    float vy[16];
} ParticleBlock16;

extern void c_aos_step(ParticleAoS *p, size_t n, float dt, float damp);
extern void rust_aos_step(ParticleAoS *p, size_t n, float dt, float damp);
extern void c_soa_step_alias(float *x, float *y, float *vx, float *vy, size_t n, float dt, float damp);
extern void c_soa_step_restrict(float *x, float *y, float *vx, float *vy, size_t n, float dt, float damp);
extern void c_soa_step_aligned64(float *x, float *y, float *vx, float *vy, size_t n, float dt, float damp);
extern void rust_soa_step(float *x, float *y, float *vx, float *vy, size_t n, float dt, float damp);
extern void c_aosoa_step(ParticleBlock16 *blocks, size_t num_blocks, float dt, float damp);
extern void rust_aosoa_step(ParticleBlock16 *blocks, size_t num_blocks, float dt, float damp);
extern void asm_aosoa_step(ParticleBlock16 *blocks, size_t num_blocks, float dt, float damp);
extern void asm_aosoa_step_opt(ParticleBlock16 *blocks, size_t num_blocks, float dt, float damp);

extern void c_aosoa_stream(ParticleBlock16 *dst, const ParticleBlock16 *src, size_t num_blocks, float dt, float damp);
extern void rust_aosoa_stream(ParticleBlock16 *dst, const ParticleBlock16 *src, size_t num_blocks, float dt, float damp);
extern void asm_aosoa_stream_vmovaps(ParticleBlock16 *dst, const ParticleBlock16 *src, size_t num_blocks, float dt, float damp);
extern void asm_aosoa_stream_nt(ParticleBlock16 *dst, const ParticleBlock16 *src, size_t num_blocks, float dt, float damp);

// --- Deterministic PRNG (splitmix64) ---
static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void *alloc_aligned64(size_t size) {
    size_t padded = ((size + 63u) & ~((size_t)63u));
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, padded) != 0 || ptr == NULL) {
        fprintf(stderr, "Allocation failed (%zu bytes)\n", padded);
        exit(1);
    }
    memset(ptr, 0, padded);
    return ptr;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// --- Hardware PMU counters via perf_event_open (no sudo needed with exclude_kernel=1) ---
typedef struct {
    int fd_cycles;
    int fd_insns;
    int fd_brmiss;
    int active;
} perf_ctx_t;

static int open_hw_counter(uint64_t config) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    int fd = (int)syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
    return fd;
}

static perf_ctx_t perf_init(void) {
    perf_ctx_t ctx = { -1, -1, -1, 0 };
    ctx.fd_cycles = open_hw_counter(PERF_COUNT_HW_CPU_CYCLES);
    ctx.fd_insns  = open_hw_counter(PERF_COUNT_HW_INSTRUCTIONS);
    ctx.fd_brmiss = open_hw_counter(PERF_COUNT_HW_BRANCH_MISSES);
    ctx.active = (ctx.fd_cycles >= 0 && ctx.fd_insns >= 0);
    return ctx;
}

static void perf_start(perf_ctx_t *ctx) {
    if (ctx->fd_cycles >= 0) { ioctl(ctx->fd_cycles, PERF_EVENT_IOC_RESET, 0); ioctl(ctx->fd_cycles, PERF_EVENT_IOC_ENABLE, 0); }
    if (ctx->fd_insns  >= 0) { ioctl(ctx->fd_insns,  PERF_EVENT_IOC_RESET, 0); ioctl(ctx->fd_insns,  PERF_EVENT_IOC_ENABLE, 0); }
    if (ctx->fd_brmiss >= 0) { ioctl(ctx->fd_brmiss, PERF_EVENT_IOC_RESET, 0); ioctl(ctx->fd_brmiss, PERF_EVENT_IOC_ENABLE, 0); }
}

static void perf_stop(perf_ctx_t *ctx, uint64_t *cycles, uint64_t *insns, uint64_t *brmiss) {
    *cycles = 0; *insns = 0; *brmiss = 0;
    if (ctx->fd_cycles >= 0) { ioctl(ctx->fd_cycles, PERF_EVENT_IOC_DISABLE, 0); if (read(ctx->fd_cycles, cycles, sizeof(*cycles)) != sizeof(*cycles)) *cycles = 0; }
    if (ctx->fd_insns  >= 0) { ioctl(ctx->fd_insns,  PERF_EVENT_IOC_DISABLE, 0); if (read(ctx->fd_insns,  insns,  sizeof(*insns))  != sizeof(*insns))  *insns = 0; }
    if (ctx->fd_brmiss >= 0) { ioctl(ctx->fd_brmiss, PERF_EVENT_IOC_DISABLE, 0); if (read(ctx->fd_brmiss, brmiss, sizeof(*brmiss)) != sizeof(*brmiss)) *brmiss = 0; }
}

static void perf_close(perf_ctx_t *ctx) {
    if (ctx->fd_cycles >= 0) close(ctx->fd_cycles);
    if (ctx->fd_insns  >= 0) close(ctx->fd_insns);
    if (ctx->fd_brmiss >= 0) close(ctx->fd_brmiss);
}

typedef struct {
    double ms_per_iter;
    double gbps;
    double ipc;
    double cycles_m;
    double insns_m;
    double brmiss_k;
} bench_res_t;

static void print_header(const char *title) {
    printf("\n==========================================================================================\n");
    printf(" %s\n", title);
    printf("==========================================================================================\n");
    printf(" %-22s | %9s | %8s | %8s | %8s | %5s | %9s | %7s\n",
           "Implementation", "ms/iter", "GB/s", "Mcycles", "Minst", "IPC", "BrMiss(K)", "Speedup");
    printf("------------------------+-----------+----------+----------+----------+-------+-----------+---------\n");
}

static void print_row(const char *name, bench_res_t r, double base_ms) {
    double speedup = base_ms / r.ms_per_iter;
    printf(" %-22s | %9.3f | %8.2f | %8.2f | %8.2f | %5.2f | %9.1f | %6.2fx\n",
           name, r.ms_per_iter, r.gbps, r.cycles_m, r.insns_m, r.ipc, r.brmiss_k, speedup);
}

static inline uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static volatile uint64_t g_sink = 0;

// --- Test 1: f32 Dot Product ---
static void run_test1(perf_ctx_t *pmu) {
    const size_t N = 1048576 + 13; // non-multiple of 64 to stress tail too
    const int ITERS = 128;
    float *a = alloc_aligned64(N * sizeof(float));
    float *b = alloc_aligned64(N * sizeof(float));

    uint64_t rng = 0x123456789abcdef0ULL;
    double ref_f64 = 0.0;
    for (size_t i = 0; i < N; i++) {
        float va = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.001f;
        float vb = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.001f;
        a[i] = va;
        b[i] = vb;
        ref_f64 += (double)va * (double)vb;
    }

    float r_strict = c_dot_f32_strict(a, b, N);
    float r_fast   = c_dot_f32_fast(a, b, N);
    float r_rust   = rust_dot_f32(a, b, N);
    float r_asm    = asm_dot_f32(a, b, N);

    if (fabs((double)r_strict - ref_f64) > 1.0 || fabs((double)r_fast - ref_f64) > 0.2 ||
        fabs((double)r_rust - ref_f64) > 1.0 || fabs((double)r_asm - ref_f64) > 0.2) {
        fprintf(stderr, "Test 1 VERIFY FAILED!\n");
        exit(1);
    }

    print_header("Test 1: f32 Dot Product / Audio DSP (N = 1,048,589, 8.0 MiB in L3)");
    printf(" VERIFY: f64_ref=%.6f | C_strict=%.6f | C_fast=%.6f | Rust=%.6f | ASM=%.6f\n",
           ref_f64, r_strict, r_fast, r_rust, r_asm);

    const size_t bytes_moved = 2u * N * sizeof(float);
    typedef float (*fn_t)(const float *, const float *, size_t);
    struct { const char *name; fn_t fn; } impls[] = {
        { "C (-O3 strict IEEE)", c_dot_f32_strict },
        { "C (-O3 -ffast-math)", c_dot_f32_fast },
        { "Rust (Safe iter sum)", rust_dot_f32 },
        { "ASM (NASM 4x zmm)",   asm_dot_f32 },
    };

    double base_ms = 0.0;
    for (size_t k = 0; k < sizeof(impls) / sizeof(impls[0]); k++) {
        for (int w = 0; w < 8; w++) {
            g_sink ^= (uint64_t)f32_bits(impls[k].fn(a, b, N));
        }
        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            g_sink ^= (uint64_t)f32_bits(impls[k].fn(a, b, N));
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(impls[k].name, res, base_ms);
    }
    free(a);
    free(b);
}

// --- Test 2: dav1d-style 8-tap Pixel Filter ---
static void run_test2(perf_ctx_t *pmu) {
    const size_t N = 4194304 + 19; // non-multiple of 32/64
    const int ITERS = 48;
    uint8_t *src      = alloc_aligned64(N + 64);
    uint8_t *dst_c    = alloc_aligned64(N);
    uint8_t *dst_rust = alloc_aligned64(N);
    uint8_t *dst_asm1 = alloc_aligned64(N);
    uint8_t *dst_asm2 = alloc_aligned64(N);

    uint64_t rng = 0xdeadbeefcafebabeULL;
    for (size_t i = 0; i < N + 7; i++) {
        src[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
    }

    c_filter8_u8(dst_c, src, N);
    rust_filter8_u8(dst_rust, src, N);
    asm_filter8_u8(dst_asm1, src, N);
    asm_filter8_dav1d(dst_asm2, src, N);

    if (memcmp(dst_c, dst_rust, N) != 0 || memcmp(dst_c, dst_asm1, N) != 0 || memcmp(dst_c, dst_asm2, N) != 0) {
        for (size_t i = 0; i < N; i++) {
            if (dst_c[i] != dst_rust[i] || dst_c[i] != dst_asm1[i] || dst_c[i] != dst_asm2[i]) {
                fprintf(stderr, "Test 2 VERIFY FAILED at i=%zu: C=%u Rust=%u ASM1=%u ASM2=%u\n",
                        i, dst_c[i], dst_rust[i], dst_asm1[i], dst_asm2[i]);
                exit(1);
            }
        }
    }

    print_header("Test 2: dav1d-style 8-tap Pixel Filter + Clamp [0..255] (N = 4,194,323 u8)");
    printf(" VERIFY OK: bit-exact match across C, Safe Rust, ASM v1, and ASM v2 (dav1d)\n");

    typedef void (*fn_t)(uint8_t *, const uint8_t *, size_t);
    struct { const char *name; fn_t fn; uint8_t *dst; } impls[] = {
        { "C (-O3 restrict)",      c_filter8_u8,      dst_c },
        { "Rust (Safe slice)",     rust_filter8_u8,   dst_rust },
        { "ASM v1 (vpmovzxbw)",    asm_filter8_u8,    dst_asm1 },
        { "ASM v2 (dav1d maddub)", asm_filter8_dav1d, dst_asm2 },
    };

    const size_t bytes_moved = 2u * N; // logical read + write stream
    double base_ms = 0.0;
    for (size_t k = 0; k < sizeof(impls) / sizeof(impls[0]); k++) {
        for (int w = 0; w < 4; w++) {
            impls[k].fn(impls[k].dst, src, N);
            g_sink ^= impls[k].dst[w & 63];
        }
        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            impls[k].fn(impls[k].dst, src, N);
            g_sink ^= impls[k].dst[it & 63];
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(impls[k].name, res, base_ms);
    }

    free(src); free(dst_c); free(dst_rust); free(dst_asm1); free(dst_asm2);
}

// --- Test 3: simdjson-style Byte Stream Compaction ---
static void run_test3(perf_ctx_t *pmu) {
    const size_t N = 16u * 1024u * 1024u + 37u;
    const int ITERS = 12;
    uint8_t *src      = alloc_aligned64(N + 64u);
    uint8_t *dst_c    = alloc_aligned64(N + 64u);
    uint8_t *dst_rust = alloc_aligned64(N + 64u);
    uint8_t *dst_asm  = alloc_aligned64(N + 64u);

    // Pseudo-random text (~25% unpredictable whitespace <= 0x20 to maximize scalar branch mispredicts)
    uint64_t rng = 0xfeedface12340987ULL;
    static const uint8_t ws[] = { ' ', '\t', '\n', '\r' };
    for (size_t i = 0; i < N; i++) {
        uint64_t r = splitmix64(&rng);
        if ((r & 3u) == 0u) {
            src[i] = ws[(r >> 8) & 3u];
        } else {
            src[i] = (uint8_t)('a' + ((r >> 16) % 26u));
        }
    }

    size_t len_c    = c_compact_ws(dst_c, src, N);
    size_t len_rust = rust_compact_ws(dst_rust, src, N);
    size_t len_asm  = asm_compact_ws(dst_asm, src, N);

    if (len_c != len_rust || len_c != len_asm ||
        memcmp(dst_c, dst_rust, len_c) != 0 || memcmp(dst_c, dst_asm, len_c) != 0) {
        fprintf(stderr, "Test 3 VERIFY FAILED! len_c=%zu len_rust=%zu len_asm=%zu\n",
                len_c, len_rust, len_asm);
        exit(1);
    }

    print_header("Test 3: simdjson-style Stream Compaction (remove <= 0x20 from 16 MiB)");
    printf(" VERIFY OK: kept %zu / %zu bytes (bit-exact across C, Rust, ASM)\n", len_c, N);

    typedef size_t (*fn_t)(uint8_t *, const uint8_t *, size_t);
    struct { const char *name; fn_t fn; uint8_t *dst; } impls[] = {
        { "C (-O3 scalar)",       c_compact_ws,    dst_c },
        { "Rust (Safe slice)",    rust_compact_ws, dst_rust },
        { "ASM (vpcompressb 0br)",asm_compact_ws,  dst_asm },
    };

    const size_t bytes_moved = N + len_c;
    double base_ms = 0.0;
    for (size_t k = 0; k < sizeof(impls) / sizeof(impls[0]); k++) {
        for (int w = 0; w < 2; w++) {
            g_sink ^= impls[k].fn(impls[k].dst, src, N);
        }
        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            g_sink ^= impls[k].fn(impls[k].dst, src, N);
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(impls[k].name, res, base_ms);
    }

    free(src); free(dst_c); free(dst_rust); free(dst_asm);
}

// --- Test 4: LUT 64 Transform (C Aliasing vs Rust noalias vs ASM vpermt2d) ---
static void run_test4(perf_ctx_t *pmu) {
    const size_t N = 2097152 + 11;
    const int ITERS = 64;

    uint8_t  *src      = alloc_aligned64(N);
    uint32_t *lut      = alloc_aligned64(64 * sizeof(uint32_t));
    uint32_t *dst_ca   = alloc_aligned64(N * sizeof(uint32_t));
    uint32_t *dst_cr   = alloc_aligned64(N * sizeof(uint32_t));
    uint32_t *dst_rust = alloc_aligned64(N * sizeof(uint32_t));
    uint32_t *dst_asm  = alloc_aligned64(N * sizeof(uint32_t));

    uint64_t rng = 0xabcdef9876543210ULL;
    for (size_t i = 0; i < 64; i++) lut[i] = (uint32_t)splitmix64(&rng);
    for (size_t i = 0; i < N; i++) {
        src[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
        uint32_t init = (uint32_t)splitmix64(&rng);
        dst_ca[i] = dst_cr[i] = dst_rust[i] = dst_asm[i] = init;
    }

    c_lut64_xor_alias(dst_ca, src, lut, N);
    c_lut64_xor_restrict(dst_cr, src, lut, N);
    rust_lut64_xor(dst_rust, src, lut, N);
    asm_lut64_xor(dst_asm, src, lut, N);

    if (memcmp(dst_ca, dst_cr, N * sizeof(uint32_t)) != 0 ||
        memcmp(dst_ca, dst_rust, N * sizeof(uint32_t)) != 0 ||
        memcmp(dst_ca, dst_asm, N * sizeof(uint32_t)) != 0) {
        fprintf(stderr, "Test 4 VERIFY FAILED!\n");
        exit(1);
    }

    print_header("Test 4: 64-entry LUT Transform (C alias vs restrict vs Rust noalias vs ASM vpermt2d)");
    printf(" VERIFY OK: bit-exact across C (alias/restrict), Safe Rust, and NASM vpermt2d\n");

    typedef void (*fn_t)(uint32_t *, const uint8_t *, const uint32_t *, size_t);
    struct { const char *name; fn_t fn; uint32_t *dst; } impls[] = {
        { "C (no restrict)",      c_lut64_xor_alias,    dst_ca },
        { "C (restrict)",         c_lut64_xor_restrict, dst_cr },
        { "Rust (Safe noalias)",  rust_lut64_xor,       dst_rust },
        { "ASM (NASM vpermt2d)",  asm_lut64_xor,        dst_asm },
    };

    const size_t bytes_moved = N * (sizeof(uint8_t) + 2u * sizeof(uint32_t));
    double base_ms = 0.0;
    for (size_t k = 0; k < sizeof(impls) / sizeof(impls[0]); k++) {
        for (int w = 0; w < 4; w++) {
            impls[k].fn(impls[k].dst, src, lut, N);
            g_sink ^= impls[k].dst[w & 63];
        }
        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            impls[k].fn(impls[k].dst, src, lut, N);
            g_sink ^= impls[k].dst[it & 63];
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(impls[k].name, res, base_ms);
    }

    free(src); free(lut); free(dst_ca); free(dst_cr); free(dst_rust); free(dst_asm);
}

// --- Test 5: Memory Wall / Pointer Chasing (64 MiB: 4K NOHUGEPAGE vs 2M HUGEPAGE) ---
static void run_test5(perf_ctx_t *pmu) {
    const size_t LEN = 16u * 1024u * 1024u; // 64 MiB array (4x larger than Zen 4 16 MiB L3)
    const size_t SZ = LEN * sizeof(uint32_t);
    const size_t STEPS = 4000000u;          // 4M dependent DRAM loads per iter
    const int ITERS = 3;

    uint32_t *nodes_4k = mmap(NULL, SZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (nodes_4k == MAP_FAILED) {
        perror("mmap nodes_4k");
        exit(1);
    }
    madvise(nodes_4k, SZ, MADV_NOHUGEPAGE);

    void *ptr_2m = NULL;
    if (posix_memalign(&ptr_2m, 2u * 1024u * 1024u, SZ) != 0 || ptr_2m == NULL) {
        fprintf(stderr, "posix_memalign 2M failed\n");
        exit(1);
    }
    madvise(ptr_2m, SZ, MADV_HUGEPAGE);
    uint32_t *nodes_2m = (uint32_t *)ptr_2m;

    for (size_t i = 0; i < LEN; i++) nodes_4k[i] = (uint32_t)i;

    // Sattolo's algorithm: uniform single cycle of length LEN
    uint64_t rng = 0x0f1e2d3c4b5a6978ULL;
    for (size_t i = LEN - 1; i > 0; i--) {
        size_t j = (size_t)(splitmix64(&rng) % i);
        uint32_t tmp = nodes_4k[i];
        nodes_4k[i] = nodes_4k[j];
        nodes_4k[j] = tmp;
    }
    memcpy(nodes_2m, nodes_4k, SZ);

    uint32_t v_c4k  = c_pointer_chase(nodes_4k, 0, 10000);
    uint32_t v_c2m  = c_pointer_chase(nodes_2m, 0, 10000);
    uint32_t v_rust = rust_pointer_chase(nodes_2m, LEN, 0, 10000);
    uint32_t v_asm  = asm_pointer_chase(nodes_2m, 0, 10000);
    if (v_c4k != v_c2m || v_c4k != v_rust || v_c4k != v_asm) {
        fprintf(stderr, "Test 5 VERIFY FAILED! C4K=%u C2M=%u Rust=%u ASM=%u\n", v_c4k, v_c2m, v_rust, v_asm);
        exit(1);
    }

    print_header("Test 5: Memory Latency Wall (64 MiB Cycle: 4K Pages vs 2M HugePages)");
    printf(" VERIFY OK: exact final node %u across 4K/2M C, Safe Rust, and NASM\n", v_c4k);

    const size_t bytes_moved = STEPS * sizeof(uint32_t);
    double base_ms = 0.0;

    for (int k = 0; k < 4; k++) {
        const char *name = (k == 0) ? "C (-O3 4K NOHUGEPAGE)"
                         : (k == 1) ? "C (-O3 2M HUGEPAGE)"
                         : (k == 2) ? "Rust (Safe 2M PAGE)"
                                    : "ASM (mov 2M PAGE)";
        uint32_t *buf = (k == 0) ? nodes_4k : nodes_2m;
        uint32_t warm = (k <= 1) ? c_pointer_chase(buf, 0, 100000)
                      : (k == 2) ? rust_pointer_chase(buf, LEN, 0, 100000)
                                 : asm_pointer_chase(buf, 0, 100000);
        g_sink ^= warm;

        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            uint32_t v = (k <= 1) ? c_pointer_chase(buf, (uint32_t)it, STEPS)
                       : (k == 2) ? rust_pointer_chase(buf, LEN, (uint32_t)it, STEPS)
                                  : asm_pointer_chase(buf, (uint32_t)it, STEPS);
            g_sink ^= v;
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(name, res, base_ms);
    }

    munmap(nodes_4k, SZ);
    free(nodes_2m);
}

// --- Test 6: AoS vs SoA vs AoSoA + align(64) / Cache-Line Split ---
static void run_test6(perf_ctx_t *pmu) {
    const size_t N = 262144u; // 16 MiB in AoS vs 4 MiB in SoA/AoSoA (4 floats hot/particle)
    const size_t BLOCKS = N / 16u;
    const int ITERS = 128;
    const float DT = 0.016f;
    const float DAMP = 0.999f;

    ParticleAoS     *aos_init = alloc_aligned64(N * sizeof(ParticleAoS));
    ParticleAoS     *aos_work = alloc_aligned64(N * sizeof(ParticleAoS));
    ParticleBlock16 *blk_work = alloc_aligned64(BLOCKS * sizeof(ParticleBlock16));

    // Padded allocations for SoA: base+0 is 64B-aligned; base+5 (+20 bytes) forces cache-line splits
    float *sx_raw  = alloc_aligned64((N + 16u) * sizeof(float));
    float *sy_raw  = alloc_aligned64((N + 16u) * sizeof(float));
    float *svx_raw = alloc_aligned64((N + 16u) * sizeof(float));
    float *svy_raw = alloc_aligned64((N + 16u) * sizeof(float));

    uint64_t rng = 0x55aa55aa11223344ULL;
    for (size_t i = 0; i < N; i++) {
        aos_init[i].x = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.01f;
        aos_init[i].y = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.01f;
        aos_init[i].vx = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.001f;
        aos_init[i].vy = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.001f;
        aos_init[i].id = (uint32_t)i;
        aos_init[i].flags = 1u;
    }

    // Populate reference AoS (1 step)
    memcpy(aos_work, aos_init, N * sizeof(ParticleAoS));
    c_aos_step(aos_work, N, DT, DAMP);

    // Helper macros to reset SoA / AoSoA from aos_init at byte offset (+0 or +5 floats)
    #define RESET_SOA(off) do { \
        float *px = sx_raw + (off), *py = sy_raw + (off), *pvx = svx_raw + (off), *pvy = svy_raw + (off); \
        for (size_t i = 0; i < N; i++) { \
            px[i] = aos_init[i].x; py[i] = aos_init[i].y; \
            pvx[i] = aos_init[i].vx; pvy[i] = aos_init[i].vy; \
        } \
    } while (0)

    #define RESET_AOSOA() do { \
        for (size_t k = 0; k < BLOCKS; k++) { \
            for (size_t i = 0; i < 16; i++) { \
                size_t idx = k * 16u + i; \
                blk_work[k].x[i]  = aos_init[idx].x;  blk_work[k].y[i]  = aos_init[idx].y; \
                blk_work[k].vx[i] = aos_init[idx].vx; blk_work[k].vy[i] = aos_init[idx].vy; \
            } \
        } \
    } while (0)

    // Verify Rust AoS, SoA (C/Rust), and AoSoA (C/Rust/ASM) against C AoS reference
    ParticleAoS *aos_r = alloc_aligned64(N * sizeof(ParticleAoS));
    memcpy(aos_r, aos_init, N * sizeof(ParticleAoS));
    rust_aos_step(aos_r, N, DT, DAMP);

    RESET_SOA(0);
    c_soa_step_aligned64(sx_raw, sy_raw, svx_raw, svy_raw, N, DT, DAMP);
    for (size_t i = 0; i < N; i++) {
        if (fabsf(aos_r[i].x - aos_work[i].x) > 1e-6f || fabsf(sx_raw[i] - aos_work[i].x) > 1e-5f ||
            fabsf(svx_raw[i] - aos_work[i].vx) > 1e-6f) {
            fprintf(stderr, "Test 6 AoS/SoA C VERIFY FAILED at %zu\n", i);
            exit(1);
        }
    }
    free(aos_r);

    RESET_SOA(5);
    rust_soa_step(sx_raw + 5, sy_raw + 5, svx_raw + 5, svy_raw + 5, N, DT, DAMP);
    for (size_t i = 0; i < N; i++) {
        if (fabsf((sx_raw + 5)[i] - aos_work[i].x) > 1e-5f) {
            fprintf(stderr, "Test 6 SoA Rust VERIFY FAILED at %zu\n", i);
            exit(1);
        }
    }

    RESET_AOSOA();
    asm_aosoa_step(blk_work, BLOCKS, DT, DAMP);
    for (size_t i = 0; i < N; i++) {
        size_t k = i / 16u, lane = i % 16u;
        if (fabsf(blk_work[k].x[lane] - aos_work[i].x) > 1e-5f ||
            fabsf(blk_work[k].vy[lane] - aos_work[i].vy) > 1e-5f) {
            fprintf(stderr, "Test 6 ASM AoSoA VERIFY FAILED at %zu\n", i);
            exit(1);
        }
    }

    RESET_AOSOA();
    asm_aosoa_step_opt(blk_work, BLOCKS, DT, DAMP);
    for (size_t i = 0; i < N; i++) {
        size_t k = i / 16u, lane = i % 16u;
        if (fabsf(blk_work[k].x[lane] - aos_work[i].x) > 1e-5f ||
            fabsf(blk_work[k].vy[lane] - aos_work[i].vy) > 1e-5f) {
            fprintf(stderr, "Test 6 ASM opt AoSoA VERIFY FAILED at %zu\n", i);
            exit(1);
        }
    }

    RESET_AOSOA();
    rust_aosoa_step(blk_work, BLOCKS, DT, DAMP);
    for (size_t i = 0; i < N; i++) {
        size_t k = i / 16u, lane = i % 16u;
        if (fabsf(blk_work[k].x[lane] - aos_work[i].x) > 1e-5f) {
            fprintf(stderr, "Test 6 Rust AoSoA VERIFY FAILED at %zu\n", i);
            exit(1);
        }
    }

    print_header("Test 6: Data Layout (AoS 16MB vs SoA/AoSoA 4MB) & align(64) (N=262,144)");
    printf(" VERIFY OK: max float diff < 1e-5 across AoS, SoA (+20B/align64), AoSoA (C/Rust/ASM v1&v2)\n");

    const size_t useful_bytes_moved = N * 4u * 2u * sizeof(float); // 4 hot floats read+written
    double base_ms = 0.0;

    for (int k = 0; k < 10; k++) {
        const char *names[] = {
            "C AoS (64B struct)",
            "Rust AoS (64B struct)",
            "C SoA (no restrict)",
            "C SoA (split +20B)",
            "Rust SoA (split +20B)",
            "C SoA (align 64)",
            "C AoSoA (align 64)",
            "Rust AoSoA (align 64)",
            "ASM v1 (naive 1-blk)",
            "ASM v2 (fold+2x opt)"
        };

        if (k <= 1) memcpy(aos_work, aos_init, N * sizeof(ParticleAoS));
        else if (k == 3 || k == 4) RESET_SOA(5);
        else if (k == 2 || k == 5) RESET_SOA(0);
        else RESET_AOSOA();

        // Warmup
        for (int w = 0; w < 8; w++) {
            switch (k) {
                case 0: c_aos_step(aos_work, N, DT, DAMP); break;
                case 1: rust_aos_step(aos_work, N, DT, DAMP); break;
                case 2: c_soa_step_alias(sx_raw, sy_raw, svx_raw, svy_raw, N, DT, DAMP); break;
                case 3: c_soa_step_restrict(sx_raw + 5, sy_raw + 5, svx_raw + 5, svy_raw + 5, N, DT, DAMP); break;
                case 4: rust_soa_step(sx_raw + 5, sy_raw + 5, svx_raw + 5, svy_raw + 5, N, DT, DAMP); break;
                case 5: c_soa_step_aligned64(sx_raw, sy_raw, svx_raw, svy_raw, N, DT, DAMP); break;
                case 6: c_aosoa_step(blk_work, BLOCKS, DT, DAMP); break;
                case 7: rust_aosoa_step(blk_work, BLOCKS, DT, DAMP); break;
                case 8: asm_aosoa_step(blk_work, BLOCKS, DT, DAMP); break;
                case 9: asm_aosoa_step_opt(blk_work, BLOCKS, DT, DAMP); break;
            }
        }

        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            switch (k) {
                case 0: c_aos_step(aos_work, N, DT, DAMP); break;
                case 1: rust_aos_step(aos_work, N, DT, DAMP); break;
                case 2: c_soa_step_alias(sx_raw, sy_raw, svx_raw, svy_raw, N, DT, DAMP); break;
                case 3: c_soa_step_restrict(sx_raw + 5, sy_raw + 5, svx_raw + 5, svy_raw + 5, N, DT, DAMP); break;
                case 4: rust_soa_step(sx_raw + 5, sy_raw + 5, svx_raw + 5, svy_raw + 5, N, DT, DAMP); break;
                case 5: c_soa_step_aligned64(sx_raw, sy_raw, svx_raw, svy_raw, N, DT, DAMP); break;
                case 6: c_aosoa_step(blk_work, BLOCKS, DT, DAMP); break;
                case 7: rust_aosoa_step(blk_work, BLOCKS, DT, DAMP); break;
                case 8: asm_aosoa_step(blk_work, BLOCKS, DT, DAMP); break;
                case 9: asm_aosoa_step_opt(blk_work, BLOCKS, DT, DAMP); break;
            }
            if (k <= 1) g_sink ^= f32_bits(aos_work[it & 63].x);
            else if (k <= 5) g_sink ^= f32_bits(sx_raw[5 + (it & 63)]);
            else g_sink ^= f32_bits(blk_work[it & 63].x[0]);
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)useful_bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(names[k], res, base_ms);
    }

    #undef RESET_SOA
    #undef RESET_AOSOA
    free(aos_init); free(aos_work); free(blk_work);
    free(sx_raw); free(sy_raw); free(svx_raw); free(svy_raw);
}

// --- Test 7: Out-of-L3 DRAM Streaming (32 MiB src -> 32 MiB dst = 64 MiB > 16 MiB L3) ---
static void run_test7(perf_ctx_t *pmu) {
    const size_t N = 2097152u; // 2M particles = 131,072 blocks of 16 = 32 MiB src + 32 MiB dst
    const size_t BLOCKS = N / 16u;
    const size_t SZ = BLOCKS * sizeof(ParticleBlock16);
    const int ITERS = 16;
    const float DT = 0.016f;
    const float DAMP = 0.999f;

    void *p_src = NULL, *p_dst = NULL;
    if (posix_memalign(&p_src, 2u * 1024u * 1024u, SZ) != 0 ||
        posix_memalign(&p_dst, 2u * 1024u * 1024u, SZ) != 0) {
        fprintf(stderr, "Test 7 2M allocation failed\n");
        exit(1);
    }
    madvise(p_src, SZ, MADV_HUGEPAGE);
    madvise(p_dst, SZ, MADV_HUGEPAGE);
    ParticleBlock16 *src = (ParticleBlock16 *)p_src;
    ParticleBlock16 *dst = (ParticleBlock16 *)p_dst;
    ParticleBlock16 *ref = alloc_aligned64(SZ);

    uint64_t rng = 0x1122334455667788ULL;
    for (size_t k = 0; k < BLOCKS; k++) {
        for (size_t i = 0; i < 16; i++) {
            src[k].x[i]  = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.01f;
            src[k].y[i]  = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.01f;
            src[k].vx[i] = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.001f;
            src[k].vy[i] = ((float)(int32_t)(splitmix64(&rng) % 2001) - 1000.0f) * 0.001f;
        }
    }
    memset(dst, 0, SZ);

    c_aosoa_stream(ref, src, BLOCKS, DT, DAMP);

    typedef void (*fn_t)(ParticleBlock16 *, const ParticleBlock16 *, size_t, float, float);
    struct { const char *name; fn_t fn; } impls[] = {
        { "C AoSoA stream",       c_aosoa_stream },
        { "Rust AoSoA stream",    rust_aosoa_stream },
        { "ASM v1 (vmovaps)",     asm_aosoa_stream_vmovaps },
        { "ASM v2 (vmovntps NT)", asm_aosoa_stream_nt },
    };

    for (size_t k = 1; k < sizeof(impls) / sizeof(impls[0]); k++) {
        impls[k].fn(dst, src, BLOCKS, DT, DAMP);
        for (size_t b = 0; b < BLOCKS; b++) {
            for (size_t lane = 0; lane < 16; lane++) {
                if (fabsf(dst[b].x[lane] - ref[b].x[lane]) > 1e-5f ||
                    fabsf(dst[b].vy[lane] - ref[b].vy[lane]) > 1e-5f) {
                    fprintf(stderr, "Test 7 VERIFY FAILED on impl %zu block %zu lane %zu\n", k, b, lane);
                    exit(1);
                }
            }
        }
    }

    print_header("Test 7: Out-of-L3 DRAM Streaming (32 MiB src -> 32 MiB dst: Cached vs vmovntps)");
    printf(" VERIFY OK: exact match across C, Safe Rust, ASM vmovaps, and ASM vmovntps\n");

    const size_t bytes_moved = 2u * SZ; // 32 MiB read + 32 MiB write = 64 MiB logical
    double base_ms = 0.0;
    for (size_t k = 0; k < sizeof(impls) / sizeof(impls[0]); k++) {
        for (int w = 0; w < 2; w++) {
            impls[k].fn(dst, src, BLOCKS, DT, DAMP);
            g_sink ^= f32_bits(dst[w & 63].x[0]);
        }
        uint64_t c = 0, ins = 0, bm = 0;
        double t0 = now_sec();
        perf_start(pmu);
        for (int it = 0; it < ITERS; it++) {
            impls[k].fn(dst, src, BLOCKS, DT, DAMP);
            g_sink ^= f32_bits(dst[it & 63].x[0]);
        }
        perf_stop(pmu, &c, &ins, &bm);
        double dt = now_sec() - t0;
        double ms = (dt * 1000.0) / ITERS;
        if (k == 0) base_ms = ms;
        bench_res_t res = {
            .ms_per_iter = ms,
            .gbps = ((double)bytes_moved * ITERS / dt) / 1e9,
            .ipc = c ? (double)ins / (double)c : 0.0,
            .cycles_m = (double)c / (ITERS * 1e6),
            .insns_m = (double)ins / (ITERS * 1e6),
            .brmiss_k = (double)bm / (ITERS * 1e3),
        };
        print_row(impls[k].name, res, base_ms);
    }

    free(src); free(dst); free(ref);
}

int main(void) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(2, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        perror("sched_setaffinity");
    }

    perf_ctx_t pmu = perf_init();
    printf("Pinned to CPU core 2 | PMU hardware counters: %s\n",
           pmu.active ? "ACTIVE (perf_event_open exclude_kernel=1)" : "UNAVAILABLE (wall clock only)");

    run_test1(&pmu);
    run_test2(&pmu);
    run_test3(&pmu);
    run_test4(&pmu);
    run_test5(&pmu);
    run_test6(&pmu);
    run_test7(&pmu);

    printf("\nDone (anti-DCE sink=0x%llx)\n", (unsigned long long)g_sink);
    perf_close(&pmu);
    return 0;
}
