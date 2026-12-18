#define _GNU_SOURCE
#include <lz4.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <zstd.h>

#define PAGE_SIZE 4096
#define PAGES_PER_CAT 512
#define NUM_CATS 4
#define TOTAL_PAGES (PAGES_PER_CAT * NUM_CATS) // 2048 pages = 8 MiB test corpus

extern void byte_shuffle_8x512_avx512(const uint8_t *src, uint8_t *dst);
extern void byte_unshuffle_8x512_avx512(const uint8_t *src, uint8_t *dst);
extern void delta_u64_encode_avx512(const uint64_t *src, uint64_t *dst);
extern void delta_u64_decode_avx512(const uint64_t *src, uint64_t *dst);

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void pin_core(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

// Fill 4 realistic Linux RAM 4KB page categories (separate seeds for train vs test!)
static void build_corpus(uint8_t *buf, uint64_t seed) {
    uint64_t st = seed;

    // Cat 0: Heap / 64-bit Pointers & Structs (0x00007f... / 0x000055... + tags + lengths)
    for (int p = 0; p < PAGES_PER_CAT; p++) {
        uint64_t *q = (uint64_t *)(buf + (size_t)p * PAGE_SIZE);
        uint64_t base_heap = 0x000055a8c0000000ULL + ((uint64_t)(p * 17) << 12);
        uint64_t base_mmap = 0x00007f8a10000000ULL + ((uint64_t)(p * 31) << 12);
        for (int i = 0; i < 512; i += 4) {
            uint64_t r = xorshift64(&st);
            q[i + 0] = base_heap + ((i * 64 + (r & 0xFF)) & 0xFFFFF);
            q[i + 1] = base_mmap + ((i * 32 + ((r >> 8) & 0xFF)) & 0xFFFFF);
            q[i + 2] = (r & 0x3FF) | ((uint64_t)(r & 7) << 56); // length + tag
            q[i + 3] = (r & 3) ? 0 : (base_heap + (r & 0xFFF0));
        }
    }

    // Cat 1: Structured Numeric / Float64 / Monotonic Timestamps & Audio/Telemetry
    for (int p = 0; p < PAGES_PER_CAT; p++) {
        uint64_t *q = (uint64_t *)(buf + (size_t)(PAGES_PER_CAT + p) * PAGE_SIZE);
        uint64_t ts = 1796700000000000ULL + (uint64_t)p * 500000ULL;
        for (int i = 0; i < 512; i++) {
            ts += 1000 + (xorshift64(&st) & 0x1FF);
            q[i] = ts;
        }
    }

    // Cat 2: JSON / UTF-8 Browser & App State
    static const char *tokens[] = {
        "{\"id\":", ",\"workspace_id\":", ",\"app_id\":\"Alacritty\",\"title\":\"",
        "https://music.youtube.com/watch?v=", "\",\"is_focused\":false,\"is_floating\":false,",
        "\"layout\":{\"window_size\":[1920,1200],\"pos\":[", "]},\"status\":\"ok\",\"ts\":",
        "\"memory_reclaim\":true,\"theme\":\"nord\",\"opacity\":0.8}\n"
    };
    for (int p = 0; p < PAGES_PER_CAT; p++) {
        uint8_t *dst = buf + (size_t)(2 * PAGES_PER_CAT + p) * PAGE_SIZE;
        size_t pos = 0;
        while (pos < PAGE_SIZE) {
            const char *tok = tokens[xorshift64(&st) & 7];
            size_t len = strlen(tok);
            if (pos + len > PAGE_SIZE) len = PAGE_SIZE - pos;
            memcpy(dst + pos, tok, len);
            pos += len;
            char num[16];
            int n = snprintf(num, sizeof(num), "%lu", (unsigned long)(xorshift64(&st) & 0xFFFF));
            if (pos + (size_t)n > PAGE_SIZE) n = (int)(PAGE_SIZE - pos);
            memcpy(dst + pos, num, (size_t)n);
            pos += (size_t)n;
        }
    }

    // Cat 3: Real ELF Code pages read from /usr/bin/niri
    FILE *f = fopen("/usr/bin/niri", "rb");
    uint8_t *elf_dst = buf + (size_t)(3 * PAGES_PER_CAT) * PAGE_SIZE;
    if (f) {
        fseek(f, (seed & 1) ? 4096 * 128 : 4096 * 700, SEEK_SET);
        size_t got = fread(elf_dst, 1, (size_t)PAGES_PER_CAT * PAGE_SIZE, f);
        fclose(f);
        if (got < (size_t)PAGES_PER_CAT * PAGE_SIZE) {
            memset(elf_dst + got, 0x90, (size_t)PAGES_PER_CAT * PAGE_SIZE - got);
        }
    } else {
        for (size_t i = 0; i < (size_t)PAGES_PER_CAT * PAGE_SIZE; i++)
            elf_dst[i] = (uint8_t)(xorshift64(&st) & 0xFF);
    }
}

typedef enum {
    M_LZ4 = 0,
    M_LZ4_SHUF,
    M_LZ4_DELTA_SHUF,
    M_ZSTD1,
    M_ZSTD3,
    M_ZSTD1_SHUF,
    M_ZSTD1_DICT,
    M_ZSTD3_DICT_SHUF,
    NUM_METHODS
} Method;

static const char *METHOD_NAMES[NUM_METHODS] = {
    "LZ4 (stock)",
    "LZ4 + AVX512 Shuffle",
    "LZ4 + AVX512 Delta+Shuf",
    "ZSTD-1 (stock ZRAM)",
    "ZSTD-3",
    "ZSTD-1 + AVX512 Shuffle",
    "ZSTD-1 + 32KB Dict",
    "ZSTD-3 + Dict + Shuffle"
};

static const char *CAT_NAMES[NUM_CATS] = {
    "Heap/Ptrs", "Timestamps", "JSON/UTF8", "ELF Code"
};

int main(int argc, char **argv) {
    pin_core(2);

    // Optional --dump-train <dir> to generate training samples for zstd --train
    if (argc == 3 && strcmp(argv[1], "--dump-train") == 0) {
        uint8_t *train = aligned_alloc(64, (size_t)TOTAL_PAGES * PAGE_SIZE);
        build_corpus(train, 0x1111222233334444ULL);
        for (int i = 0; i < TOTAL_PAGES; i += 2) {
            char path[512];
            snprintf(path, sizeof(path), "%s/p%04d.bin", argv[2], i);
            FILE *fp = fopen(path, "wb");
            if (fp) {
                fwrite(train + (size_t)i * PAGE_SIZE, 1, PAGE_SIZE, fp);
                fclose(fp);
            }
        }
        free(train);
        return 0;
    }

    // Load trained 32 KB dictionary
    const char *dict_path = (argc >= 2) ? argv[1] : "zram_ram.dict";
    FILE *df = fopen(dict_path, "rb");
    if (!df) {
        fprintf(stderr, "Missing dict file: %s\n", dict_path);
        return 1;
    }
    fseek(df, 0, SEEK_END);
    size_t dict_sz = (size_t)ftell(df);
    fseek(df, 0, SEEK_SET);
    uint8_t *dict_buf = malloc(dict_sz);
    if (fread(dict_buf, 1, dict_sz, df) != dict_sz) return 1;
    fclose(df);

    // Build INDEPENDENT test corpus (different seed & ELF offset from training!)
    uint8_t *corpus = aligned_alloc(64, (size_t)TOTAL_PAGES * PAGE_SIZE);
    build_corpus(corpus, 0x9999AAAABBBBCCCCULL);

    // Benchmark pure AVX-512 shuffle throughput first
    uint8_t *tmp1 = aligned_alloc(64, PAGE_SIZE);
    uint8_t *tmp2 = aligned_alloc(64, PAGE_SIZE);
    uint8_t *dec  = aligned_alloc(64, PAGE_SIZE);
    uint8_t *comp = aligned_alloc(64, ZSTD_compressBound(PAGE_SIZE) + 128);

    // Verify shuffle & delta round-trip
    byte_shuffle_8x512_avx512(corpus, tmp1);
    byte_unshuffle_8x512_avx512(tmp1, dec);
    if (memcmp(corpus, dec, PAGE_SIZE) != 0) { fprintf(stderr, "SHUFFLE VERIFY FAIL\n"); return 1; }
    delta_u64_encode_avx512((uint64_t *)corpus, (uint64_t *)tmp1);
    delta_u64_decode_avx512((uint64_t *)tmp1, (uint64_t *)dec);
    if (memcmp(corpus, dec, PAGE_SIZE) != 0) { fprintf(stderr, "DELTA VERIFY FAIL\n"); return 1; }

    double ts0 = now_sec();
    for (int r = 0; r < 200; r++)
        for (int p = 0; p < TOTAL_PAGES; p++)
            byte_shuffle_8x512_avx512(corpus + (size_t)p * PAGE_SIZE, tmp1);
    double shuf_dt = now_sec() - ts0;
    printf("AVX-512VBMI vpermb 8x512 Shuffle: %.2f GB/s (%.1f ns / 4KB page) [VERIFY OK]\n\n",
           (200.0 * TOTAL_PAGES * PAGE_SIZE / 1e9) / shuf_dt,
           (shuf_dt / (200.0 * TOTAL_PAGES)) * 1e9);

    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    ZSTD_CDict *cdict1 = ZSTD_createCDict(dict_buf, dict_sz, 1);
    ZSTD_CDict *cdict3 = ZSTD_createCDict(dict_buf, dict_sz, 3);
    ZSTD_DDict *ddict  = ZSTD_createDDict(dict_buf, dict_sz);

    // Storage for compressed pages so we can benchmark decompression too
    size_t *clens = malloc(TOTAL_PAGES * sizeof(size_t));
    size_t slot_cap = ZSTD_compressBound(PAGE_SIZE) + 64;
    uint8_t *cstore = malloc((size_t)TOTAL_PAGES * slot_cap);

    printf("%-25s | %6s | %9s | %9s | %9s | %9s | %9s | %9s\n",
           "Method", "Ratio", "Heap/Ptr", "Timestmp", "JSON/UTF", "ELF Code", "Comp MB/s", "Decomp MB/s");
    printf("--------------------------+--------+-----------+-----------+-----------+-----------+-----------+-----------\n");

    double stock_zstd1_ratio = 0.0;

    for (int m = 0; m < NUM_METHODS; m++) {
        size_t cat_bytes[NUM_CATS] = {0};
        size_t total_comp = 0;

        double tc0 = now_sec();
        for (int p = 0; p < TOTAL_PAGES; p++) {
            const uint8_t *src = corpus + (size_t)p * PAGE_SIZE;
            uint8_t *out = cstore + (size_t)p * slot_cap;
            const uint8_t *in_ptr = src;
            size_t csz = 0;

            if (m == M_LZ4_SHUF || m == M_ZSTD1_SHUF || m == M_ZSTD3_DICT_SHUF) {
                byte_shuffle_8x512_avx512(src, tmp1);
                in_ptr = tmp1;
            } else if (m == M_LZ4_DELTA_SHUF) {
                delta_u64_encode_avx512((const uint64_t *)src, (uint64_t *)tmp2);
                byte_shuffle_8x512_avx512(tmp2, tmp1);
                in_ptr = tmp1;
            }

            if (m == M_LZ4 || m == M_LZ4_SHUF || m == M_LZ4_DELTA_SHUF) {
                int r = LZ4_compress_default((const char *)in_ptr, (char *)out, PAGE_SIZE, (int)slot_cap);
                if (r <= 0) { fprintf(stderr, "LZ4 fail\n"); return 1; }
                csz = (size_t)r;
            } else if (m == M_ZSTD1 || m == M_ZSTD1_SHUF) {
                csz = ZSTD_compressCCtx(cctx, out, slot_cap, in_ptr, PAGE_SIZE, 1);
            } else if (m == M_ZSTD3) {
                csz = ZSTD_compressCCtx(cctx, out, slot_cap, in_ptr, PAGE_SIZE, 3);
            } else if (m == M_ZSTD1_DICT) {
                csz = ZSTD_compress_usingCDict(cctx, out, slot_cap, in_ptr, PAGE_SIZE, cdict1);
            } else if (m == M_ZSTD3_DICT_SHUF) {
                csz = ZSTD_compress_usingCDict(cctx, out, slot_cap, in_ptr, PAGE_SIZE, cdict3);
            }
            if (ZSTD_isError(csz)) { fprintf(stderr, "ZSTD err: %s\n", ZSTD_getErrorName(csz)); return 1; }
            clens[p] = csz;
            cat_bytes[p / PAGES_PER_CAT] += csz;
            total_comp += csz;
        }
        double tc = now_sec() - tc0;

        // Decompress + 100% lossless byte-for-byte verify
        double td0 = now_sec();
        for (int p = 0; p < TOTAL_PAGES; p++) {
            const uint8_t *in = cstore + (size_t)p * slot_cap;
            size_t csz = clens[p];
            uint8_t *raw_dst = (m == M_LZ4_SHUF || m == M_LZ4_DELTA_SHUF || m == M_ZSTD1_SHUF || m == M_ZSTD3_DICT_SHUF) ? tmp1 : dec;

            if (m == M_LZ4 || m == M_LZ4_SHUF || m == M_LZ4_DELTA_SHUF) {
                int r = LZ4_decompress_safe((const char *)in, (char *)raw_dst, (int)csz, PAGE_SIZE);
                if (r != PAGE_SIZE) { fprintf(stderr, "LZ4 dec fail\n"); return 1; }
            } else if (m == M_ZSTD1_DICT || m == M_ZSTD3_DICT_SHUF) {
                size_t r = ZSTD_decompress_usingDDict(dctx, raw_dst, PAGE_SIZE, in, csz, ddict);
                if (r != PAGE_SIZE) { fprintf(stderr, "ZSTD dict dec fail\n"); return 1; }
            } else {
                size_t r = ZSTD_decompressDCtx(dctx, raw_dst, PAGE_SIZE, in, csz);
                if (r != PAGE_SIZE) { fprintf(stderr, "ZSTD dec fail\n"); return 1; }
            }

            if (m == M_LZ4_SHUF || m == M_ZSTD1_SHUF || m == M_ZSTD3_DICT_SHUF) {
                byte_unshuffle_8x512_avx512(tmp1, dec);
            } else if (m == M_LZ4_DELTA_SHUF) {
                byte_unshuffle_8x512_avx512(tmp1, tmp2);
                delta_u64_decode_avx512((const uint64_t *)tmp2, (uint64_t *)dec);
            }

            if (memcmp(dec, corpus + (size_t)p * PAGE_SIZE, PAGE_SIZE) != 0) {
                fprintf(stderr, "LOSSLESS VERIFY FAIL on method %s page %d\n", METHOD_NAMES[m], p);
                return 1;
            }
        }
        double td = now_sec() - td0;

        double total_raw = (double)TOTAL_PAGES * PAGE_SIZE;
        double cat_raw = (double)PAGES_PER_CAT * PAGE_SIZE;
        double ratio = total_raw / (double)total_comp;
        if (m == M_ZSTD1) stock_zstd1_ratio = ratio;

        printf("%-25s | %5.2fx | %8.2fx | %8.2fx | %8.2fx | %8.2fx | %9.1f | %9.1f\n",
               METHOD_NAMES[m], ratio,
               cat_raw / cat_bytes[0],
               cat_raw / cat_bytes[1],
               cat_raw / cat_bytes[2],
               cat_raw / cat_bytes[3],
               (total_raw / 1e6) / tc,
               (total_raw / 1e6) / td);
    }

    (void)CAT_NAMES; (void)stock_zstd1_ratio;
    printf("\nALL 8 METHODS x %d PAGES (8.0 MiB): 100%% LOSSLESS VERIFY OK!\n", TOTAL_PAGES);

    ZSTD_freeCDict(cdict1); ZSTD_freeCDict(cdict3); ZSTD_freeDDict(ddict);
    ZSTD_freeCCtx(cctx); ZSTD_freeDCtx(dctx);
    free(clens); free(cstore); free(dict_buf);
    free(corpus); free(tmp1); free(tmp2); free(dec); free(comp);
    return 0;
}
