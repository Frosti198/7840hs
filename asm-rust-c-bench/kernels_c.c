// kernels_c.c — Idiomatic C11 implementations compiled with -O3 -march=znver4
#include <stddef.h>
#include <stdint.h>

// 1a. Strict IEEE-754 dot product (compiler cannot reassociate additions)
float c_dot_f32_strict(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

// 1b. Fast-math dot product (compiler allowed to vectorize / use multiple accumulators)
#if defined(__clang__)
__attribute__((noinline))
float c_dot_f32_fast(const float *a, const float *b, size_t n) {
#pragma clang fp reassociate(on) contract(fast)
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}
#else
__attribute__((noinline, optimize("fast-math")))
float c_dot_f32_fast(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}
#endif

// 2. dav1d-style 8-tap symmetric pixel filter with saturation clamping [0..255]
void c_filter8_u8(uint8_t * restrict dst, const uint8_t * restrict src, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int32_t acc = -(int32_t)(src[i + 0] + src[i + 7])
                      + 3 * (int32_t)(src[i + 1] + src[i + 6])
                      - 7 * (int32_t)(src[i + 2] + src[i + 5])
                      + 21 * (int32_t)(src[i + 3] + src[i + 4])
                      + 16;
        acc >>= 5;
        if (acc < 0) {
            acc = 0;
        } else if (acc > 255) {
            acc = 255;
        }
        dst[i] = (uint8_t)acc;
    }
}

// 3. Stream compaction: keep all bytes > 0x20
size_t c_compact_ws(uint8_t * restrict dst, const uint8_t * restrict src, size_t n) {
    size_t out = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        if (b > 0x20u) {
            dst[out++] = b;
        }
    }
    return out;
}

// 4a. LUT 64 transform WITHOUT restrict (compiler must guard against pointer aliasing)
__attribute__((noinline))
void c_lut64_xor_alias(uint32_t *dst, const uint8_t *src, const uint32_t *lut, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] ^= lut[src[i] & 63u];
    }
}

// 4b. LUT 64 transform WITH restrict (allows hoisting/vectorization if compiler sees fit)
__attribute__((noinline))
void c_lut64_xor_restrict(uint32_t * restrict dst, const uint8_t * restrict src,
                          const uint32_t * restrict lut, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] ^= lut[src[i] & 63u];
    }
}

// 5. Pointer chasing (memory latency bound)
uint32_t c_pointer_chase(const uint32_t *nodes, uint32_t start, size_t steps) {
    uint32_t cur = start;
    for (size_t i = 0; i < steps; i++) {
        cur = nodes[cur];
    }
    return cur;
}

// --- Test 6: AoS vs SoA vs AoSoA + align(64) ---
typedef struct {
    float x, y, vx, vy;
    uint32_t id, flags;
    char pad[40];
} ParticleAoS; // 64 bytes (only 16B hot per step)

typedef struct __attribute__((aligned(64))) {
    float x[16];
    float y[16];
    float vx[16];
    float vy[16];
} ParticleBlock16; // 256 bytes

__attribute__((noinline))
void c_aos_step(ParticleAoS *p, size_t n, float dt, float damp) {
    for (size_t i = 0; i < n; i++) {
        p[i].x += p[i].vx * dt;
        p[i].y += p[i].vy * dt;
        p[i].vx *= damp;
        p[i].vy *= damp;
    }
}

__attribute__((noinline))
void c_soa_step_alias(float *x, float *y, float *vx, float *vy, size_t n, float dt, float damp) {
    for (size_t i = 0; i < n; i++) {
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        vx[i] *= damp;
        vy[i] *= damp;
    }
}

__attribute__((noinline))
void c_soa_step_restrict(float * restrict x, float * restrict y,
                         float * restrict vx, float * restrict vy,
                         size_t n, float dt, float damp) {
    for (size_t i = 0; i < n; i++) {
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        vx[i] *= damp;
        vy[i] *= damp;
    }
}

__attribute__((noinline))
void c_soa_step_aligned64(float * restrict x, float * restrict y,
                          float * restrict vx, float * restrict vy,
                          size_t n, float dt, float damp) {
    float *ax  = __builtin_assume_aligned(x, 64);
    float *ay  = __builtin_assume_aligned(y, 64);
    float *avx = __builtin_assume_aligned(vx, 64);
    float *avy = __builtin_assume_aligned(vy, 64);
    for (size_t i = 0; i < n; i++) {
        ax[i] += avx[i] * dt;
        ay[i] += avy[i] * dt;
        avx[i] *= damp;
        avy[i] *= damp;
    }
}

__attribute__((noinline))
void c_aosoa_step(ParticleBlock16 * restrict blocks, size_t num_blocks, float dt, float damp) {
    ParticleBlock16 *b = __builtin_assume_aligned(blocks, 64);
    for (size_t k = 0; k < num_blocks; k++) {
        for (size_t i = 0; i < 16; i++) {
            b[k].x[i] += b[k].vx[i] * dt;
            b[k].y[i] += b[k].vy[i] * dt;
            b[k].vx[i] *= damp;
            b[k].vy[i] *= damp;
        }
    }
}

__attribute__((noinline))
void c_aosoa_stream(ParticleBlock16 * restrict dst, const ParticleBlock16 * restrict src,
                    size_t num_blocks, float dt, float damp) {
    ParticleBlock16 *d = __builtin_assume_aligned(dst, 64);
    const ParticleBlock16 *s = __builtin_assume_aligned(src, 64);
    for (size_t k = 0; k < num_blocks; k++) {
        for (size_t i = 0; i < 16; i++) {
            float vx = s[k].vx[i];
            float vy = s[k].vy[i];
            d[k].x[i]  = s[k].x[i] + vx * dt;
            d[k].y[i]  = s[k].y[i] + vy * dt;
            d[k].vx[i] = vx * damp;
            d[k].vy[i] = vy * damp;
        }
    }
}
