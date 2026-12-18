#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

float dot_fma_c(const float *restrict a, const float *restrict b, size_t n) {
    a = __builtin_assume_aligned(a, 64);
    b = __builtin_assume_aligned(b, 64);
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    size_t lim = n & ~63ULL;
    for (size_t i = 0; i < lim; i += 64) {
        _mm_prefetch((const char *)(a + i + 128), _MM_HINT_T0);
        _mm_prefetch((const char *)(b + i + 128), _MM_HINT_T0);
        s0 = _mm512_fmadd_ps(_mm512_load_ps(a + i),      _mm512_load_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_load_ps(a + i + 16), _mm512_load_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_load_ps(a + i + 32), _mm512_load_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_load_ps(a + i + 48), _mm512_load_ps(b + i + 48), s3);
    }
    __m512 sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    return _mm512_reduce_add_ps(sum);
}

size_t compact_ws_c(const uint8_t *restrict src, uint8_t *restrict dst, size_t n) {
    const __m512i sp = _mm512_set1_epi8(' ');
    uint8_t *out = dst;
    size_t lim = n & ~63ULL;
    size_t i = 0;
    for (; i < lim; i += 64) {
        _mm_prefetch((const char *)(src + i + 512), _MM_HINT_T0);
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_cmpneq_epi8_mask(v, sp);
        _mm512_mask_compressstoreu_epi8(out, m, v);
        out += __builtin_popcountll(m);
    }
    for (; i < n; ++i) {
        if (src[i] != ' ') *out++ = src[i];
    }
    return (size_t)(out - dst);
}

int64_t vnni_dot_c(const uint8_t *restrict u, const int8_t *restrict s, size_t n) {
    u = __builtin_assume_aligned(u, 64);
    s = __builtin_assume_aligned(s, 64);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t lim = n & ~255ULL;
    for (size_t i = 0; i < lim; i += 256) {
        _mm_prefetch((const char *)(u + i + 512), _MM_HINT_T0);
        _mm_prefetch((const char *)(s + i + 512), _MM_HINT_T0);
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(u + i),       _mm512_load_si512(s + i));
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(u + i + 64),  _mm512_load_si512(s + i + 64));
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(u + i + 128), _mm512_load_si512(s + i + 128));
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(u + i + 192), _mm512_load_si512(s + i + 192));
    }
    __m512i sum = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
    int32_t tmp[16] __attribute__((aligned(64)));
    _mm512_store_si512(tmp, sum);
    int64_t total = 0;
    for (int k = 0; k < 16; ++k) total += tmp[k];
    return total;
}

void lut_stream_c(const uint8_t *restrict src, uint8_t *restrict dst, size_t n) {
    src = __builtin_assume_aligned(src, 64);
    dst = __builtin_assume_aligned(dst, 64);
    static const uint8_t lut_arr[64] __attribute__((aligned(64))) =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const __m512i lut = _mm512_load_si512(lut_arr);
    const __m512i m63 = _mm512_set1_epi8(0x3F);
    size_t lim = n & ~255ULL;
    for (size_t i = 0; i < lim; i += 256) {
        _mm_prefetch((const char *)(src + i + 1024), _MM_HINT_NTA);
        __m512i v0 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src + i),       m63), lut);
        __m512i v1 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src + i + 64),  m63), lut);
        __m512i v2 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src + i + 128), m63), lut);
        __m512i v3 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_load_si512(src + i + 192), m63), lut);
        _mm512_stream_si512((__m512i *)(dst + i),       v0);
        _mm512_stream_si512((__m512i *)(dst + i + 64),  v1);
        _mm512_stream_si512((__m512i *)(dst + i + 128), v2);
        _mm512_stream_si512((__m512i *)(dst + i + 192), v3);
    }
    _mm_sfence();
}

float rsqrt_soa_c(const float *restrict x, const float *restrict y, const float *restrict z,
                  float *restrict out, size_t n) {
    x = __builtin_assume_aligned(x, 64);
    y = __builtin_assume_aligned(y, 64);
    z = __builtin_assume_aligned(z, 64);
    out = __builtin_assume_aligned(out, 64);
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 three = _mm512_set1_ps(1.5f);
    const __m512 eps = _mm512_set1_ps(1e-6f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    size_t lim = n & ~31ULL;
    for (size_t i = 0; i < lim; i += 32) {
        __m512 x0 = _mm512_load_ps(x + i), y0 = _mm512_load_ps(y + i), z0 = _mm512_load_ps(z + i);
        __m512 d0 = _mm512_add_ps(_mm512_fmadd_ps(z0, z0, _mm512_fmadd_ps(y0, y0, _mm512_mul_ps(x0, x0))), eps);
        __m512 r0 = _mm512_rsqrt14_ps(d0);
        r0 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(_mm512_mul_ps(d0, half), _mm512_mul_ps(r0, r0), three));
        _mm512_store_ps(out + i, r0);
        acc0 = _mm512_add_ps(acc0, r0);

        __m512 x1 = _mm512_load_ps(x + i + 16), y1 = _mm512_load_ps(y + i + 16), z1 = _mm512_load_ps(z + i + 16);
        __m512 d1 = _mm512_add_ps(_mm512_fmadd_ps(z1, z1, _mm512_fmadd_ps(y1, y1, _mm512_mul_ps(x1, x1))), eps);
        __m512 r1 = _mm512_rsqrt14_ps(d1);
        r1 = _mm512_mul_ps(r1, _mm512_fnmadd_ps(_mm512_mul_ps(d1, half), _mm512_mul_ps(r1, r1), three));
        _mm512_store_ps(out + i + 16, r1);
        acc1 = _mm512_add_ps(acc1, r1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

void biquad7_c(const double *restrict in_l, const double *restrict in_r,
               double *restrict out_l, double *restrict out_r,
               const double *restrict coeffs, size_t n) {
    __m128d z1[7], z2[7];
    __m128d b0[7], b1[7], b2[7], a1[7], a2[7];
    for (int s = 0; s < 7; ++s) {
        z1[s] = _mm_setzero_pd();
        z2[s] = _mm_setzero_pd();
        b0[s] = _mm_set1_pd(coeffs[s * 5 + 0]);
        b1[s] = _mm_set1_pd(coeffs[s * 5 + 1]);
        b2[s] = _mm_set1_pd(coeffs[s * 5 + 2]);
        a1[s] = _mm_set1_pd(coeffs[s * 5 + 3]);
        a2[s] = _mm_set1_pd(coeffs[s * 5 + 4]);
    }
    for (size_t i = 0; i < n; ++i) {
        __m128d x = _mm_set_pd(in_r[i], in_l[i]);
        #pragma GCC unroll 7
        for (int s = 0; s < 7; ++s) {
            __m128d y = _mm_fmadd_pd(b0[s], x, z1[s]);
            z1[s] = _mm_fnmadd_pd(a1[s], y, _mm_fmadd_pd(b1[s], x, z2[s]));
            z2[s] = _mm_fnmadd_pd(a2[s], y, _mm_mul_pd(b2[s], x));
            x = y;
        }
        out_l[i] = _mm_cvtsd_f64(x);
        out_r[i] = _mm_cvtsd_f64(_mm_unpackhi_pd(x, x));
    }
}
