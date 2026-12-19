#include "kernels.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

// ============================================================================
// Exact CPU reference from prism-llama.cpp/ggml/src/ggml-quants.c
// ============================================================================
static float fp16_to_fp32(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, sizeof(h));
    return __half2float(hh);
}

static uint16_t fp32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t h;
    std::memcpy(&h, &hh, sizeof(h));
    return h;
}

static void ref_dequantize_ptq1_0(const bonsai::block_ptq1_0* x, float* y, int64_t k) {
    static const size_t stages[3] = {32, 16, 8};
    static const uint8_t pow3[6]  = {1, 3, 9, 27, 81, 243};
    const int64_t nb = k / bonsai::QK_PTQ1_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = stages[s];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < c; ++m) {
                        uint8_t q = static_cast<uint8_t>(x[i].qs[j + m] * pow3[n]);
                        int16_t xi = (static_cast<uint16_t>(q) * 3) >> 8;
                        *y++ = static_cast<float>(xi - 1) * d;
                    }
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                uint8_t q = static_cast<uint8_t>(x[i].qh[h] * pow3[n]);
                int16_t xi = (static_cast<uint16_t>(q) * 3) >> 8;
                *y++ = static_cast<float>(xi - 1) * d;
            }
        }
    }
}

static void ref_quantize_ptq1_0(const float* x, bonsai::block_ptq1_0* y, int64_t k) {
    static const size_t stages[3] = {32, 16, 8};
    const int64_t nb = k / bonsai::QK_PTQ1_0;
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < bonsai::QK_PTQ1_0; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d  = amax;
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = fp32_to_fp16(d);

        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = stages[s];
            for (; j + c <= sizeof(y->qs); j += c) {
                for (size_t m = 0; m < c; ++m) {
                    uint8_t q = 0;
                    for (size_t n = 0; n < 5; ++n) {
                        int xi = static_cast<int>(std::lround(x[m + n * c] * id)) + 1;
                        xi = std::clamp(xi, 0, 2);
                        q = static_cast<uint8_t>(q * 3 + xi);
                    }
                    q = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256 + 242) / 243);
                    y[i].qs[j + m] = q;
                }
                x += 5 * c;
            }
        }
        for (size_t h = 0; h < sizeof(y->qh); ++h) {
            uint8_t q = 0;
            for (size_t m = 0; m < 4; ++m) {
                int xi = static_cast<int>(std::lround(x[h + m * sizeof(y->qh)] * id)) + 1;
                xi = std::clamp(xi, 0, 2);
                q = static_cast<uint8_t>(q * 3 + xi);
            }
            q = static_cast<uint8_t>(q * 3);
            q = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256 + 242) / 243);
            y[i].qh[h] = q;
        }
        x += 4 * sizeof(y->qh);
    }
}

static void ref_fwht_1024(double* v) {
    for (int len = 1; len < 1024; len <<= 1) {
        for (int i = 0; i < 1024; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(1024.0);
    for (int i = 0; i < 1024; ++i) v[i] *= inv;
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2_rel  = 0.0;
};

static ErrStats compare_fp64(const float* got, const double* ref, size_t n) {
    ErrStats s;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = static_cast<double>(got[i]);
        double r = ref[i];
        double diff = std::fabs(g - r);
        s.max_abs = std::max(s.max_abs, diff);
        double denom = std::max(std::fabs(r), 1e-3);
        s.max_rel = std::max(s.max_rel, diff / denom);
        num += diff * diff;
        den += r * r;
    }
    s.l2_rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

static std::vector<bonsai::block_ptq1_0> make_random_ptq1(int N, int K, std::mt19937& rng) {
    std::uniform_int_distribution<int> trit(-1, 1);
    std::uniform_real_distribution<float> scale(0.02f, 0.25f);
    std::vector<float> tmp(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; k += 128) {
            float sc = scale(rng);
            for (int j = 0; j < 128; ++j) {
                tmp[static_cast<size_t>(n) * K + k + j] = trit(rng) * sc;
            }
        }
    }
    std::vector<bonsai::block_ptq1_0> out(static_cast<size_t>(N) * (K / 128));
    ref_quantize_ptq1_0(tmp.data(), out.data(), static_cast<int64_t>(N) * K);
    return out;
}

static int g_pass = 0, g_fail = 0;
static void check(const char* name, bool ok, const ErrStats& s, const char* extra = "") {
    if (ok) {
        std::printf("[PASS] %-34s max_abs=%.3e max_rel=%.3e l2_rel=%.3e %s\n",
                    name, s.max_abs, s.max_rel, s.l2_rel, extra);
        ++g_pass;
    } else {
        std::printf("[FAIL] %-34s max_abs=%.3e max_rel=%.3e l2_rel=%.3e %s\n",
                    name, s.max_abs, s.max_rel, s.l2_rel, extra);
        ++g_fail;
    }
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // ========================================================================
    // 1. Dequantize PTQ1_0 parity
    // ========================================================================
    {
        const int N = 16, K = 512;
        auto h_W = make_random_ptq1(N, K, rng);
        std::vector<float> ref_f(N * K);
        ref_dequantize_ptq1_0(h_W.data(), ref_f.data(), N * K);
        std::vector<double> ref_d(ref_f.begin(), ref_f.end());

        bonsai::block_ptq1_0* d_W = nullptr;
        float* d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_W, h_W.size() * sizeof(bonsai::block_ptq1_0)));
        HIP_CHECK(hipMalloc(&d_out, N * K * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_W, h_W.data(), h_W.size() * sizeof(bonsai::block_ptq1_0), hipMemcpyHostToDevice));
        bonsai::launch_dequantize_ptq1_0(d_W, d_out, N * K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(N * K);
        HIP_CHECK(hipMemcpy(got.data(), d_out, N * K * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got.data(), ref_d.data(), N * K);
        check("dequantize_ptq1_0", st.max_abs < 1e-6, st);
        HIP_CHECK(hipFree(d_W));
        HIP_CHECK(hipFree(d_out));
    }

    // ========================================================================
    // 2. PTQ1_0 GEMV (M=1, M=4) & WMMA GEMM (M=16, 17, 64, 256) accuracy
    // ========================================================================
    {
        const int N = 256, K = 1024;
        auto h_W = make_random_ptq1(N, K, rng);
        std::vector<float> h_W_f32(N * K);
        ref_dequantize_ptq1_0(h_W.data(), h_W_f32.data(), N * K);

        bonsai::block_ptq1_0* d_W = nullptr;
        HIP_CHECK(hipMalloc(&d_W, h_W.size() * sizeof(bonsai::block_ptq1_0)));
        HIP_CHECK(hipMemcpy(d_W, h_W.data(), h_W.size() * sizeof(bonsai::block_ptq1_0), hipMemcpyHostToDevice));

        int test_Ms[] = {1, 4, 16, 17, 64, 256};
        for (int M : test_Ms) {
            std::vector<float> h_X(M * K);
            for (auto& v : h_X) v = ndist(rng);
            std::vector<double> ref_Y(M * N, 0.0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        acc += static_cast<double>(h_X[m * K + k]) * static_cast<double>(h_W_f32[n * K + k]);
                    }
                    ref_Y[m * N + n] = acc;
                }
            }

            float *d_X = nullptr, *d_Y = nullptr;
            void* d_scratch = nullptr;
            HIP_CHECK(hipMalloc(&d_X, M * K * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_Y, M * N * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_scratch, bonsai::ptq1_matmul_scratch_bytes(M, K)));
            HIP_CHECK(hipMemcpy(d_X, h_X.data(), M * K * sizeof(float), hipMemcpyHostToDevice));

            bonsai::launch_ptq1_matmul(d_W, d_X, d_Y, M, N, K, d_scratch);
            HIP_CHECK(hipDeviceSynchronize());

            std::vector<float> got(M * N);
            HIP_CHECK(hipMemcpy(got.data(), d_Y, M * N * sizeof(float), hipMemcpyDeviceToHost));
            auto st = compare_fp64(got.data(), ref_Y.data(), M * N);

            char label[64];
            if (M < 16) {
                std::snprintf(label, sizeof(label), "ptq1_gemv (M=%d,N=%d,K=%d)", M, N, K);
                check(label, st.l2_rel < 1e-5 && st.max_abs < 1e-4, st);
            } else {
                std::snprintf(label, sizeof(label), "ptq1_wmma (M=%d,N=%d,K=%d)", M, N, K);
                // INT8 group-32 activation quant introduces ~0.5% L2 rel error
                check(label, st.l2_rel < 0.015, st);
            }

            HIP_CHECK(hipFree(d_X));
            HIP_CHECK(hipFree(d_Y));
            HIP_CHECK(hipFree(d_scratch));
        }
        HIP_CHECK(hipFree(d_W));
    }

    // ========================================================================
    // 3. PTQ1_0 get_rows & f32_matmul
    // ========================================================================
    {
        const int V = 64, K = 512, M = 5;
        auto h_W = make_random_ptq1(V, K, rng);
        std::vector<float> h_W_f32(V * K);
        ref_dequantize_ptq1_0(h_W.data(), h_W_f32.data(), V * K);
        int32_t h_ids[M] = {0, 7, 13, 63, 2};
        std::vector<double> ref(M * K);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                ref[m * K + k] = h_W_f32[h_ids[m] * K + k];

        bonsai::block_ptq1_0* d_W; int32_t* d_ids; float* d_out;
        HIP_CHECK(hipMalloc(&d_W, h_W.size() * sizeof(bonsai::block_ptq1_0)));
        HIP_CHECK(hipMalloc(&d_ids, M * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_out, M * K * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_W, h_W.data(), h_W.size() * sizeof(bonsai::block_ptq1_0), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids, h_ids, M * sizeof(int32_t), hipMemcpyHostToDevice));
        bonsai::launch_ptq1_get_rows(d_W, d_ids, d_out, M, K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(M * K);
        HIP_CHECK(hipMemcpy(got.data(), d_out, M * K * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got.data(), ref.data(), M * K);
        check("ptq1_get_rows", st.max_abs < 1e-6, st);
        HIP_CHECK(hipFree(d_W)); HIP_CHECK(hipFree(d_ids)); HIP_CHECK(hipFree(d_out));
    }
    {
        const int M = 4, N = 48, K = 5120;
        std::vector<float> h_W(N * K), h_X(M * K);
        for (auto& v : h_W) v = ndist(rng) * 0.1f;
        for (auto& v : h_X) v = ndist(rng);
        std::vector<double> ref(M * N, 0.0);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    ref[m * N + n] += (double)h_X[m * K + k] * (double)h_W[n * K + k];
        float *d_W, *d_X, *d_Y;
        HIP_CHECK(hipMalloc(&d_W, N * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_X, M * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_Y, M * N * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_W, h_W.data(), N * K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_X, h_X.data(), M * K * sizeof(float), hipMemcpyHostToDevice));
        bonsai::launch_f32_matmul(d_W, d_X, d_Y, M, N, K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(M * N);
        HIP_CHECK(hipMemcpy(got.data(), d_Y, M * N * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got.data(), ref.data(), M * N);
        check("f32_matmul (4x48x5120)", st.l2_rel < 1e-5, st);
        HIP_CHECK(hipFree(d_W)); HIP_CHECK(hipFree(d_X)); HIP_CHECK(hipFree(d_Y));
    }

    // ========================================================================
    // 4. Hadamard forward / inverse / gdn_grouped
    // ========================================================================
    {
        const int M = 3, K = 5120;
        std::vector<float> h_x(M * K), h_signs(K);
        for (auto& v : h_x) v = ndist(rng);
        for (auto& s : h_signs) s = (rng() & 1) ? 1.0f : -1.0f;

        std::vector<double> ref_fwd(M * K);
        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < K; b += 1024) {
                double buf[1024];
                for (int i = 0; i < 1024; ++i) buf[i] = (double)h_x[m * K + b + i] * (double)h_signs[b + i];
                ref_fwht_1024(buf);
                for (int i = 0; i < 1024; ++i) ref_fwd[m * K + b + i] = buf[i];
            }
        }
        std::vector<double> ref_orig(h_x.begin(), h_x.end());

        float *d_x, *d_s, *d_y, *d_inv;
        HIP_CHECK(hipMalloc(&d_x, M * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_s, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_y, M * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_inv, M * K * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s, h_signs.data(), K * sizeof(float), hipMemcpyHostToDevice));

        bonsai::launch_hadamard_forward(d_x, d_s, d_y, M, K, 1024);
        bonsai::launch_hadamard_inverse(d_y, d_s, d_inv, M, K, 1024);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_fwd(M * K), got_inv(M * K);
        HIP_CHECK(hipMemcpy(got_fwd.data(), d_y, M * K * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_inv.data(), d_inv, M * K * sizeof(float), hipMemcpyDeviceToHost));
        auto st1 = compare_fp64(got_fwd.data(), ref_fwd.data(), M * K);
        auto st2 = compare_fp64(got_inv.data(), ref_orig.data(), M * K);
        check("hadamard_forward (1024)", st1.l2_rel < 1e-5, st1);
        check("hadamard_inv(fwd(x))==x", st2.l2_rel < 1e-5, st2);
        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_s)); HIP_CHECK(hipFree(d_y)); HIP_CHECK(hipFree(d_inv));
    }
    {
        const int M = 2, hd = 128, nk = 16, rep = 3, K = hd * nk * rep; // 6144
        std::vector<float> h_x(M * K), h_signs(K);
        for (auto& v : h_x) v = ndist(rng);
        for (auto& s : h_signs) s = (rng() & 1) ? 1.0f : -1.0f;

        std::vector<double> ref(M * K);
        for (int m = 0; m < M; ++m) {
            std::vector<double> perm(K);
            for (int r = 0; r < rep; ++r)
                for (int ik = 0; ik < nk; ++ik)
                    for (int d = 0; d < hd; ++d) {
                        int src_idx = (r * nk + ik) * hd + d; // tiled: [rep, nk, hd] -> head = r*nk + ik
                        int dst_idx = (ik * rep + r) * hd + d; // grouped: [nk, rep, hd] -> head = ik*rep + r
                        perm[dst_idx] = (double)h_x[m * K + src_idx] * (double)h_signs[dst_idx];
                    }
            for (int b = 0; b < K; b += 1024) ref_fwht_1024(perm.data() + b);
            for (int i = 0; i < K; ++i) ref[m * K + i] = perm[i];
        }

        float *d_x, *d_s, *d_y;
        HIP_CHECK(hipMalloc(&d_x, M * K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_s, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_y, M * K * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s, h_signs.data(), K * sizeof(float), hipMemcpyHostToDevice));
        bonsai::launch_hadamard_forward_gdn_grouped(d_x, d_s, d_y, M, hd, nk, rep, 1024);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(M * K);
        HIP_CHECK(hipMemcpy(got.data(), d_y, M * K * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got.data(), ref.data(), M * K);
        check("hadamard_fwd_gdn_grouped", st.l2_rel < 1e-5, st);
        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_s)); HIP_CHECK(hipFree(d_y));
    }

    // ========================================================================
    // 5. RMSNorm, SwiGLU, Argmax
    // ========================================================================
    {
        const int M = 4, D = 5120;
        std::vector<float> h_x(M * D), h_w(D);
        for (auto& v : h_x) v = ndist(rng);
        for (auto& v : h_w) v = ndist(rng) * 0.5f + 1.0f;
        std::vector<double> ref(M * D);
        for (int m = 0; m < M; ++m) {
            double ss = 0.0;
            for (int i = 0; i < D; ++i) ss += (double)h_x[m * D + i] * (double)h_x[m * D + i];
            double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int i = 0; i < D; ++i) ref[m * D + i] = h_x[m * D + i] * inv * h_w[i];
        }
        float *d_x, *d_w, *d_y;
        HIP_CHECK(hipMalloc(&d_x, M * D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_w, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_y, M * D * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), M * D * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_w, h_w.data(), D * sizeof(float), hipMemcpyHostToDevice));
        bonsai::launch_rmsnorm(d_x, d_w, d_y, M, D, 1e-6f);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(M * D);
        HIP_CHECK(hipMemcpy(got.data(), d_y, M * D * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got.data(), ref.data(), M * D);
        check("rmsnorm (4x5120)", st.l2_rel < 1e-5, st);
        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_w)); HIP_CHECK(hipFree(d_y));
    }
    {
        const int N = 17408 * 2;
        std::vector<float> h_g(N), h_u(N);
        for (auto& v : h_g) v = ndist(rng);
        for (auto& v : h_u) v = ndist(rng);
        std::vector<double> ref(N);
        for (int i = 0; i < N; ++i) {
            double g = h_g[i];
            ref[i] = (g / (1.0 + std::exp(-g))) * h_u[i];
        }
        float *d_g, *d_u, *d_y;
        HIP_CHECK(hipMalloc(&d_g, N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_u, N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_y, N * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_g, h_g.data(), N * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_u, h_u.data(), N * sizeof(float), hipMemcpyHostToDevice));
        bonsai::launch_swiglu(d_g, d_u, d_y, N);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(N);
        HIP_CHECK(hipMemcpy(got.data(), d_y, N * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got.data(), ref.data(), N);
        check("swiglu (34816)", st.l2_rel < 1e-5, st);
        HIP_CHECK(hipFree(d_g)); HIP_CHECK(hipFree(d_u)); HIP_CHECK(hipFree(d_y));
    }
    {
        const int V = 248320;
        std::vector<float> h_logits(V);
        for (auto& v : h_logits) v = ndist(rng);
        h_logits[123456] = 42.5f;
        float* d_logits; int32_t* d_idx;
        HIP_CHECK(hipMalloc(&d_logits, V * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_idx, sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_logits, h_logits.data(), V * sizeof(float), hipMemcpyHostToDevice));
        bonsai::launch_argmax(d_logits, d_idx, V);
        HIP_CHECK(hipDeviceSynchronize());
        int32_t got_idx = -1;
        HIP_CHECK(hipMemcpy(&got_idx, d_idx, sizeof(int32_t), hipMemcpyDeviceToHost));
        ErrStats st{};
        st.max_abs = std::fabs((double)(got_idx - 123456));
        check("argmax (vocab=248320)", got_idx == 123456, st);
        HIP_CHECK(hipFree(d_logits)); HIP_CHECK(hipFree(d_idx));
    }

    // ========================================================================
    // 6. Full Attention (Q+gate split + QK-norm + partial NeoX RoPE + GQA)
    // ========================================================================
    {
        const int M = 8, n_head = 24, n_kv = 4, hd = 256, rope_dim = 64, pos0 = 5;
        const float theta = 10000000.0f, eps = 1e-6f;
        const float scale = 1.0f / std::sqrt((float)hd);
        const int max_ctx = 32;

        std::vector<float> h_qgate(M * n_head * 2 * hd), h_K(M * n_kv * hd), h_V(M * n_kv * hd);
        std::vector<float> h_qn(hd), h_kn(hd);
        for (auto& v : h_qgate) v = ndist(rng);
        for (auto& v : h_K) v = ndist(rng);
        for (auto& v : h_V) v = ndist(rng);
        for (auto& v : h_qn) v = 1.0f + 0.1f * ndist(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * ndist(rng);

        // Pre-fill KV cache [0..pos0-1] with random FP16 values
        std::vector<uint16_t> h_Kcache(max_ctx * n_kv * hd, 0), h_Vcache(max_ctx * n_kv * hd, 0);
        for (int p = 0; p < pos0; ++p)
            for (int i = 0; i < n_kv * hd; ++i) {
                h_Kcache[p * n_kv * hd + i] = fp32_to_fp16(ndist(rng) * 0.5f);
                h_Vcache[p * n_kv * hd + i] = fp32_to_fp16(ndist(rng) * 0.5f);
            }

        // CPU reference
        std::vector<double> ref_Q(M * n_head * hd), ref_gate(M * n_head * hd);
        auto ref_Kcache = h_Kcache;
        auto ref_Vcache = h_Vcache;
        for (int m = 0; m < M; ++m) {
            int pos = pos0 + m;
            for (int h = 0; h < n_head; ++h) {
                const float* src_q = &h_qgate[(m * n_head + h) * 2 * hd];
                const float* src_g = src_q + hd;
                double ss = 0.0;
                for (int d = 0; d < hd; ++d) ss += (double)src_q[d] * src_q[d];
                double inv = 1.0 / std::sqrt(ss / hd + eps);
                double qv[256];
                for (int d = 0; d < hd; ++d) {
                    qv[d] = src_q[d] * inv * h_qn[d];
                    ref_gate[(m * n_head + h) * hd + d] = src_g[d];
                }
                for (int d = 0; d < rope_dim / 2; ++d) {
                    double freq = std::pow((double)theta, -2.0 * d / rope_dim);
                    double ang = pos * freq;
                    double c = std::cos(ang), s = std::sin(ang);
                    double x0 = qv[d], x1 = qv[d + rope_dim / 2];
                    qv[d]                = x0 * c - x1 * s;
                    qv[d + rope_dim / 2] = x0 * s + x1 * c;
                }
                for (int d = 0; d < hd; ++d) ref_Q[(m * n_head + h) * hd + d] = qv[d];
            }
            for (int h = 0; h < n_kv; ++h) {
                const float* src_k = &h_K[(m * n_kv + h) * hd];
                const float* src_v = &h_V[(m * n_kv + h) * hd];
                double ss = 0.0;
                for (int d = 0; d < hd; ++d) ss += (double)src_k[d] * src_k[d];
                double inv = 1.0 / std::sqrt(ss / hd + eps);
                double kv[256];
                for (int d = 0; d < hd; ++d) kv[d] = src_k[d] * inv * h_kn[d];
                for (int d = 0; d < rope_dim / 2; ++d) {
                    double freq = std::pow((double)theta, -2.0 * d / rope_dim);
                    double ang = pos * freq;
                    double c = std::cos(ang), s = std::sin(ang);
                    double x0 = kv[d], x1 = kv[d + rope_dim / 2];
                    kv[d]                = x0 * c - x1 * s;
                    kv[d + rope_dim / 2] = x0 * s + x1 * c;
                }
                for (int d = 0; d < hd; ++d) {
                    ref_Kcache[(pos * n_kv + h) * hd + d] = fp32_to_fp16((float)kv[d]);
                    ref_Vcache[(pos * n_kv + h) * hd + d] = fp32_to_fp16(src_v[d]);
                }
            }
        }
        std::vector<double> ref_out(M * n_head * hd, 0.0);
        const int gqa = n_head / n_kv;
        for (int m = 0; m < M; ++m) {
            int seq_len = pos0 + m + 1;
            for (int h = 0; h < n_head; ++h) {
                int kh = h / gqa;
                std::vector<double> scores(seq_len);
                double mx = -1e30;
                for (int t = 0; t < seq_len; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d)
                        dot += ref_Q[(m * n_head + h) * hd + d] * fp16_to_fp32(ref_Kcache[(t * n_kv + kh) * hd + d]);
                    scores[t] = dot * scale;
                    mx = std::max(mx, scores[t]);
                }
                double sum = 0.0;
                for (int t = 0; t < seq_len; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < seq_len; ++t)
                        acc += (scores[t] / sum) * fp16_to_fp32(ref_Vcache[(t * n_kv + kh) * hd + d]);
                    double g = ref_gate[(m * n_head + h) * hd + d];
                    ref_out[(m * n_head + h) * hd + d] = acc / (1.0 + std::exp(-g));
                }
            }
        }

        float *d_qgate, *d_K, *d_V, *d_qn, *d_kn, *d_Q, *d_gate, *d_out;
        uint16_t *d_Kc, *d_Vc;
        HIP_CHECK(hipMalloc(&d_qgate, h_qgate.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_K, h_K.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_V, h_V.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_qn, hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_kn, hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_Q, M * n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_gate, M * n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_out, M * n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_Kc, h_Kcache.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_Vc, h_Vcache.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMemcpy(d_qgate, h_qgate.data(), h_qgate.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), hd * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), hd * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_Kc, h_Kcache.data(), h_Kcache.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_Vc, h_Vcache.data(), h_Vcache.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

        bonsai::launch_q_gate_split_norm_rope(d_qgate, d_qn, d_Q, d_gate, M, n_head, hd, rope_dim, pos0, theta, eps);
        bonsai::launch_k_norm_rope_kv_write(d_K, d_V, d_kn, d_Kc, d_Vc, M, n_kv, hd, rope_dim, pos0, theta, eps);
        bonsai::launch_gqa_attention_gated(d_Q, d_gate, d_Kc, d_Vc, d_out, M, pos0, n_head, n_kv, hd, scale);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_out(M * n_head * hd);
        HIP_CHECK(hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), hipMemcpyDeviceToHost));
        auto st = compare_fp64(got_out.data(), ref_out.data(), got_out.size());
        check("full_attn (norm+rope+GQA+gate)", st.l2_rel < 2e-3, st);

        HIP_CHECK(hipFree(d_qgate)); HIP_CHECK(hipFree(d_K)); HIP_CHECK(hipFree(d_V));
        HIP_CHECK(hipFree(d_qn)); HIP_CHECK(hipFree(d_kn)); HIP_CHECK(hipFree(d_Q));
        HIP_CHECK(hipFree(d_gate)); HIP_CHECK(hipFree(d_out)); HIP_CHECK(hipFree(d_Kc)); HIP_CHECK(hipFree(d_Vc));
    }

    // ========================================================================
    // 7. Gated DeltaNet (conv1d_silu + gated_delta_net recurrence)
    // ========================================================================
    {
        const int M = 4, hd = 128, nk = 16, nv = 48;
        const int conv_dim = 2 * nk * hd + nv * hd; // 10240
        const int ksz = 4;
        std::vector<float> h_qkv(M * conv_dim), h_cw(conv_dim * ksz), h_cstate(3 * conv_dim);
        for (auto& v : h_qkv) v = ndist(rng) * 0.3f;
        for (auto& v : h_cw) v = ndist(rng) * 0.2f;
        for (auto& v : h_cstate) v = ndist(rng) * 0.3f;

        // CPU ref conv1d + silu
        std::vector<double> ref_conv(M * conv_dim);
        std::vector<double> cstate_d(h_cstate.begin(), h_cstate.end());
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < conv_dim; ++c) {
                double sum = cstate_d[0 * conv_dim + c] * h_cw[c * 4 + 0]
                           + cstate_d[1 * conv_dim + c] * h_cw[c * 4 + 1]
                           + cstate_d[2 * conv_dim + c] * h_cw[c * 4 + 2]
                           + h_qkv[m * conv_dim + c]    * h_cw[c * 4 + 3];
                ref_conv[m * conv_dim + c] = sum / (1.0 + std::exp(-sum));
                cstate_d[0 * conv_dim + c] = cstate_d[1 * conv_dim + c];
                cstate_d[1 * conv_dim + c] = cstate_d[2 * conv_dim + c];
                cstate_d[2 * conv_dim + c] = h_qkv[m * conv_dim + c];
            }
        }

        float *d_qkv, *d_cw, *d_cstate, *d_conv_out;
        HIP_CHECK(hipMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cw, h_cw.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_cstate, h_cstate.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_conv_out, h_qkv.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * sizeof(float), hipMemcpyHostToDevice));

        bonsai::launch_ssm_conv1d_silu(d_qkv, d_cw, d_cstate, d_conv_out, M, conv_dim, ksz);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> got_conv(M * conv_dim);
        HIP_CHECK(hipMemcpy(got_conv.data(), d_conv_out, got_conv.size() * sizeof(float), hipMemcpyDeviceToHost));
        auto st_c = compare_fp64(got_conv.data(), ref_conv.data(), got_conv.size());
        check("ssm_conv1d_silu (M=4,C=10240)", st_c.l2_rel < 1e-5, st_c);

        // Now test launch_gated_delta_net on got_conv
        std::vector<float> h_z(M * nv * hd), h_alpha(M * nv), h_beta(M * nv), h_dt(nv), h_a(nv), h_snorm(hd);
        for (auto& v : h_z) v = ndist(rng);
        for (auto& v : h_alpha) v = ndist(rng) * 0.5f;
        for (auto& v : h_beta) v = ndist(rng) * 0.5f;
        for (auto& v : h_dt) v = ndist(rng) * 0.2f;
        for (auto& v : h_a) v = -0.5f - std::fabs(ndist(rng)) * 0.5f;
        for (auto& v : h_snorm) v = 1.0f + 0.1f * ndist(rng);

        // CPU ref Gated DeltaNet
        std::vector<double> ref_S(nv * hd * hd, 0.0);
        std::vector<double> ref_gdn(M * nv * hd, 0.0);
        const double q_scale = 1.0 / std::sqrt((double)hd);
        for (int m = 0; m < M; ++m) {
            const float* row = got_conv.data() + m * conv_dim;
            const float* Q_base = row;
            const float* K_base = row + nk * hd;
            const float* V_base = row + 2 * nk * hd;
            for (int hv = 0; hv < nv; ++hv) {
                int hk = hv % nk; // tiled order
                double q[128], k[128], v[128];
                double qn = 0.0, kn = 0.0;
                for (int d = 0; d < hd; ++d) {
                    q[d] = Q_base[hk * hd + d]; qn += q[d] * q[d];
                    k[d] = K_base[hk * hd + d]; kn += k[d] * k[d];
                    v[d] = V_base[hv * hd + d];
                }
                double iq = q_scale / std::sqrt(qn + 1e-6);
                double ik = 1.0 / std::sqrt(kn + 1e-6);
                for (int d = 0; d < hd; ++d) { q[d] *= iq; k[d] *= ik; }

                double beta = 1.0 / (1.0 + std::exp(-(double)h_beta[m * nv + hv]));
                double a_in = (double)h_alpha[m * nv + hv] + (double)h_dt[hv];
                double sp = (a_in > 20.0) ? a_in : std::log1p(std::exp(a_in));
                double decay = std::exp((double)h_a[hv] * sp);

                double* S = ref_S.data() + hv * hd * hd; // S[k*hd + v] or S[v*hd + k] (we index S[dk, dv])
                for (int i = 0; i < hd * hd; ++i) S[i] *= decay;
                double out_v[128];
                for (int dv = 0; dv < hd; ++dv) {
                    double kv_mem = 0.0;
                    for (int dk = 0; dk < hd; ++dk) kv_mem += S[dk * hd + dv] * k[dk];
                    double delta = (v[dv] - kv_mem) * beta;
                    for (int dk = 0; dk < hd; ++dk) S[dk * hd + dv] += k[dk] * delta;
                    double o = 0.0;
                    for (int dk = 0; dk < hd; ++dk) o += S[dk * hd + dv] * q[dk];
                    out_v[dv] = o;
                }
                double ss = 0.0;
                for (int dv = 0; dv < hd; ++dv) ss += out_v[dv] * out_v[dv];
                double inv = 1.0 / std::sqrt(ss / hd + 1e-6);
                for (int dv = 0; dv < hd; ++dv) {
                    double zv = h_z[(m * nv + hv) * hd + dv];
                    double silu_z = zv / (1.0 + std::exp(-zv));
                    ref_gdn[(m * nv + hv) * hd + dv] = out_v[dv] * inv * h_snorm[dv] * silu_z;
                }
            }
        }

        float *d_z, *d_a, *d_b, *d_dt, *d_sa, *d_sn, *d_S, *d_gdn_out;
        HIP_CHECK(hipMalloc(&d_z, h_z.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_a, h_alpha.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_b, h_beta.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_dt, nv * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sa, nv * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sn, hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_S, nv * hd * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_gdn_out, M * nv * hd * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_a, h_alpha.data(), h_alpha.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_b, h_beta.data(), h_beta.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dt, h_dt.data(), nv * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa, h_a.data(), nv * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sn, h_snorm.data(), hd * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_S, 0, nv * hd * hd * sizeof(float)));

        std::vector<float> got_gdn(M * nv * hd);
        double worst_l2 = 0.0;
        ErrStats st_g{};
        for (int iter = 0; iter < 100; ++iter) {
            HIP_CHECK(hipMemset(d_S, 0, nv * hd * hd * sizeof(float)));
            bonsai::launch_gated_delta_net(d_conv_out, d_z, d_a, d_b, d_dt, d_sa, d_sn, d_S, d_gdn_out, M, hd, nk, nv, 1e-6f);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(got_gdn.data(), d_gdn_out, got_gdn.size() * sizeof(float), hipMemcpyDeviceToHost));
            auto st = compare_fp64(got_gdn.data(), ref_gdn.data(), got_gdn.size());
            if (st.l2_rel >= worst_l2) { worst_l2 = st.l2_rel; st_g = st; }
        }
        check("gated_delta_net (100x stress)", st_g.l2_rel < 1e-4, st_g);

        HIP_CHECK(hipFree(d_qkv)); HIP_CHECK(hipFree(d_cw)); HIP_CHECK(hipFree(d_cstate)); HIP_CHECK(hipFree(d_conv_out));
        HIP_CHECK(hipFree(d_z)); HIP_CHECK(hipFree(d_a)); HIP_CHECK(hipFree(d_b)); HIP_CHECK(hipFree(d_dt));
        HIP_CHECK(hipFree(d_sa)); HIP_CHECK(hipFree(d_sn)); HIP_CHECK(hipFree(d_S)); HIP_CHECK(hipFree(d_gdn_out));
    }

    // ========================================================================
    // 8. Standalone Performance Benchmarks (real 27B layer shapes!)
    // ========================================================================
    std::printf("\n--- Standalone PTQ1_0 Kernel Benchmarks (gfx1103) ---\n");
    {
        struct Shape { const char* name; int M; int N; int K; };
        Shape shapes[] = {
            {"GEMV ffn_gate (M=1)",   1,   17408, 5120},
            {"GEMV ffn_down (M=1)",   1,   5120,  17408},
            {"GEMV attn_q   (M=1)",   1,   12288, 5120},
            {"WMMA ffn_gate (M=64)",  64,  17408, 5120},
            {"WMMA ffn_gate (M=256)", 256, 17408, 5120},
            {"WMMA ffn_down (M=256)", 256, 5120,  17408},
        };
        hipEvent_t ev0, ev1;
        HIP_CHECK(hipEventCreate(&ev0));
        HIP_CHECK(hipEventCreate(&ev1));

        for (const auto& sh : shapes) {
            size_t w_bytes = (size_t)sh.N * (sh.K / 128) * sizeof(bonsai::block_ptq1_0);
            bonsai::block_ptq1_0* d_W; float *d_X, *d_Y; void* d_sc;
            HIP_CHECK(hipMalloc(&d_W, w_bytes));
            HIP_CHECK(hipMalloc(&d_X, (size_t)sh.M * sh.K * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_Y, (size_t)sh.M * sh.N * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_sc, bonsai::ptq1_matmul_scratch_bytes(sh.M, sh.K)));
            HIP_CHECK(hipMemset(d_W, 0x55, w_bytes));
            HIP_CHECK(hipMemset(d_X, 0x3f, (size_t)sh.M * sh.K * sizeof(float)));

            // Warmup (ramp GPU clocks)
            const int warm = (sh.M == 1) ? 30 : 10;
            for (int i = 0; i < warm; ++i)
                bonsai::launch_ptq1_matmul(d_W, d_X, d_Y, sh.M, sh.N, sh.K, d_sc);
            HIP_CHECK(hipDeviceSynchronize());

            const int iters = (sh.M == 1) ? 50 : 20;
            HIP_CHECK(hipEventRecord(ev0));
            for (int i = 0; i < iters; ++i)
                bonsai::launch_ptq1_matmul(d_W, d_X, d_Y, sh.M, sh.N, sh.K, d_sc);
            HIP_CHECK(hipEventRecord(ev1));
            HIP_CHECK(hipEventSynchronize(ev1));

            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            double sec = (ms / iters) * 1e-3;
            double flops = 2.0 * sh.M * sh.N * sh.K;
            double tflops = (flops / sec) * 1e-12;
            double bytes = (double)w_bytes + (double)sh.M * sh.K * 4.0 + (double)sh.M * sh.N * 4.0;
            double gbps = (bytes / sec) * 1e-9;

            std::printf("  %-24s %6.3f ms | %6.2f GB/s | %5.2f TFLOPS\n",
                        sh.name, ms / iters, gbps, tflops);

            HIP_CHECK(hipFree(d_W)); HIP_CHECK(hipFree(d_X)); HIP_CHECK(hipFree(d_Y)); HIP_CHECK(hipFree(d_sc));
        }
        HIP_CHECK(hipEventDestroy(ev0));
        HIP_CHECK(hipEventDestroy(ev1));
    }

    std::printf("\nGate 2 Kernel Parity: %d/%d PASSED\n", g_pass, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}
