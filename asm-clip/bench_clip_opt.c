#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern uint64_t hash_fnv1a_old(const uint8_t *buf, size_t len);
extern uint64_t hash_crc32q_4way(const uint8_t *buf, size_t len);
extern void memcpy_rep_movsb(void *dst, const void *src, size_t n);
extern void memcpy_avx512_128(void *dst, const void *src, size_t n);
extern int dedup_aos_128(const uint8_t *slots, int n, uint64_t target);
extern int dedup_soa_avx512(const uint64_t *hashes, int n, uint64_t target);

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
    size_t max_sz = 4 * 1024 * 1024;
    uint8_t *src = aligned_alloc(64, max_sz);
    uint8_t *dst = aligned_alloc(64, max_sz);
    for (size_t i = 0; i < max_sz; i++) src[i] = (uint8_t)(i * 131 + 17);

    printf("=== 1. Hashing: byte-by-byte FNV-1a vs 4-way ILP CRC32Q ===\n");
    size_t hsizes[] = {4096, 262144, 4 * 1024 * 1024};
    int hiters[]    = {50000, 1000, 100};
    volatile uint64_t hsink = 0;
    for (int k = 0; k < 3; k++) {
        size_t sz = hsizes[k];
        int it = hiters[k];
        double t0 = now_ns();
        for (int i = 0; i < it; i++) hsink ^= hash_fnv1a_old(src, sz);
        double dt_old = (now_ns() - t0) / it;

        t0 = now_ns();
        for (int i = 0; i < it; i++) hsink ^= hash_crc32q_4way(src, sz);
        double dt_new = (now_ns() - t0) / it;

        printf("Size=%7zu B | FNV-1a: %9.2f us (%5.2f GB/s) | CRC32Q-4x: %8.2f us (%6.2f GB/s) | Speedup: %.1fx\n",
               sz, dt_old / 1e3, sz / dt_old, dt_new / 1e3, sz / dt_new, dt_old / dt_new);
    }

    printf("\n=== 2. memcpy: rep movsb vs 2x ILP AVX-512 vmovdqu64 ===\n");
    size_t msizes[] = {128, 4096, 1048576};
    int miters[]    = {2000000, 200000, 2000};
    for (int k = 0; k < 3; k++) {
        size_t sz = msizes[k];
        int it = miters[k];
        double t0 = now_ns();
        for (int i = 0; i < it; i++) memcpy_rep_movsb(dst, src, sz);
        double dt_old = (now_ns() - t0) / it;

        t0 = now_ns();
        for (int i = 0; i < it; i++) memcpy_avx512_128(dst, src, sz);
        double dt_new = (now_ns() - t0) / it;

        printf("Size=%7zu B | rep movsb: %8.2f ns (%5.2f GB/s) | AVX-512: %8.2f ns (%6.2f GB/s) | Speedup: %.2fx\n",
               sz, dt_old, sz / dt_old, dt_new, sz / dt_new, dt_old / dt_new);
    }

    printf("\n=== 3. Deduplication (500 slots): AoS stride-128B vs SoA align64 + AVX-512F ===\n");
    int n = 500;
    uint8_t *slots = aligned_alloc(64, 512 * 128);
    uint64_t *hashes = aligned_alloc(64, 512 * sizeof(uint64_t));
    memset(slots, 0, 512 * 128);
    memset(hashes, 0, 512 * sizeof(uint64_t));
    for (int i = 0; i < n; i++) {
        uint64_t h = (uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL;
        *(uint64_t *)(slots + i * 128 + 8) = h;
        hashes[i] = h;
    }
    uint64_t target = hashes[n - 1]; // worst case: last slot
    int r1 = dedup_aos_128(slots, n, target);
    int r2 = dedup_soa_avx512(hashes, n, target);
    if (r1 != n - 1 || r2 != n - 1) {
        fprintf(stderr, "DEDUP VERIFY FAIL (%d vs %d)\n", r1, r2);
        return 1;
    }
    int diters = 500000;
    volatile int dsink = 0;
    double t0 = now_ns();
    for (int i = 0; i < diters; i++) dsink += dedup_aos_128(slots, n, target);
    double dt_daos = (now_ns() - t0) / diters;

    t0 = now_ns();
    for (int i = 0; i < diters; i++) dsink += dedup_soa_avx512(hashes, n, target);
    double dt_dsoa = (now_ns() - t0) / diters;

    printf("Slots=500 | AoS (128B stride): %6.2f ns | SoA align64 + AVX-512F: %6.2f ns | Speedup: %.2fx\n",
           dt_daos, dt_dsoa, dt_daos / dt_dsoa);

    (void)hsink; (void)dsink;
    free(src); free(dst); free(slots); free(hashes);
    return 0;
}
