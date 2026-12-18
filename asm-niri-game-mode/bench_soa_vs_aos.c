#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <x86intrin.h>

extern int covering_aos_scalar(const int64_t *aos, int64_t n, int64_t ws_id, int64_t ow, int64_t oh);
extern int covering_soa_avx512(const int64_t *ws, const int64_t *w, const int64_t *h,
                               int64_t n, int64_t ws_id, int64_t ow, int64_t oh);
extern uint64_t ns_to_ms_div(uint64_t ns);
extern uint64_t ns_to_ms_mul(uint64_t ns);
extern uint64_t u64_digits_div(uint64_t x);
extern uint64_t u64_digits_mul(uint64_t x);

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void pin_core(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

int main(void) {
    pin_core(2);

    // Aligned SoA arrays and AoS array
    int64_t *aos = aligned_alloc(64, 264 * 4 * sizeof(int64_t));
    int64_t *ws  = aligned_alloc(64, 264 * sizeof(int64_t));
    int64_t *ww  = aligned_alloc(64, 264 * sizeof(int64_t));
    int64_t *hh  = aligned_alloc(64, 264 * sizeof(int64_t));

    printf("=== Benchmark A: Window Covering Scan (AoS scalar vs SoA align64 + AVX-512) ===\n");
    int sizes[] = {16, 64, 256};
    for (int s = 0; s < 3; s++) {
        int n = sizes[s];
        for (int i = 0; i < n + 8; i++) {
            int64_t wsid = (i < n) ? ((i % 4 == 0) ? 2 : 5) : -1;
            int64_t w = (i == n - 1) ? 1920 : 960;
            int64_t h = (i == n - 1) ? 1200 : 600;
            if (i == n - 1) wsid = 2; // worst-case hit at the very end!
            aos[i * 4 + 0] = i + 1;
            aos[i * 4 + 1] = wsid;
            aos[i * 4 + 2] = w;
            aos[i * 4 + 3] = h;
            ws[i] = wsid;
            ww[i] = w;
            hh[i] = h;
        }
        int r1 = covering_aos_scalar(aos, n, 2, 1920, 1200);
        int r2 = covering_soa_avx512(ws, ww, hh, n, 2, 1920, 1200);
        if (r1 != 1 || r2 != 1) {
            fprintf(stderr, "VERIFY FAIL for N=%d (%d vs %d)\n", n, r1, r2);
            return 1;
        }

        const int iters = 500000;
        volatile int sink = 0;

        uint64_t c0 = __rdtsc();
        double t0 = now_ns();
        for (int i = 0; i < iters; i++)
            sink += covering_aos_scalar(aos, n, 2, 1920, 1200);
        double dt_aos = (now_ns() - t0) / iters;
        double cyc_aos = (double)(__rdtsc() - c0) / iters;

        c0 = __rdtsc();
        t0 = now_ns();
        for (int i = 0; i < iters; i++)
            sink += covering_soa_avx512(ws, ww, hh, n, 2, 1920, 1200);
        double dt_soa = (now_ns() - t0) / iters;
        double cyc_soa = (double)(__rdtsc() - c0) / iters;

        printf("N=%3d | AoS scalar: %6.2f ns (%5.1f cyc) | SoA+AVX-512: %6.2f ns (%5.1f cyc) | Speedup: %.2fx\n",
               n, dt_aos, cyc_aos, dt_soa, cyc_soa, dt_aos / dt_soa);
    }

    printf("\n=== Benchmark B: Hardware div r64 vs Granlund-Montgomery mul+shr ===\n");
    // Verify exactness across sample range
    for (uint64_t x = 0; x < 1000000; x += 137) {
        uint64_t ns = (x * 997) % 1000000000ULL;
        if (ns_to_ms_div(ns) != ns_to_ms_mul(ns)) {
            fprintf(stderr, "ns_to_ms mismatch at %lu\n", ns);
            return 1;
        }
        if (u64_digits_div(ns) != u64_digits_mul(ns)) {
            fprintf(stderr, "u64_digits mismatch at %lu\n", ns);
            return 1;
        }
    }

    const int diters = 2000000;
    volatile uint64_t usink = 0;

    double t0 = now_ns();
    for (int i = 0; i < diters; i++) usink += ns_to_ms_div((uint64_t)i * 499ULL % 1000000000ULL);
    double dt_ns_div = (now_ns() - t0) / diters;

    t0 = now_ns();
    for (int i = 0; i < diters; i++) usink += ns_to_ms_mul((uint64_t)i * 499ULL % 1000000000ULL);
    double dt_ns_mul = (now_ns() - t0) / diters;

    printf("ns_to_ms (/1e6)  | div: %6.2f ns/op | mul+shr: %6.2f ns/op | Speedup: %.2fx\n",
           dt_ns_div, dt_ns_mul, dt_ns_div / dt_ns_mul);

    t0 = now_ns();
    for (int i = 0; i < diters; i++) usink += u64_digits_div(123456789ULL + (uint64_t)i);
    double dt_d_div = (now_ns() - t0) / diters;

    t0 = now_ns();
    for (int i = 0; i < diters; i++) usink += u64_digits_mul(123456789ULL + (uint64_t)i);
    double dt_d_mul = (now_ns() - t0) / diters;

    printf("u64_to_dec (/10) | div: %6.2f ns/op | mul+shr: %6.2f ns/op | Speedup: %.2fx\n",
           dt_d_div, dt_d_mul, dt_d_div / dt_d_mul);

    free(aos); free(ws); free(ww); free(hh);
    return 0;
}
