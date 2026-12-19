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

static float fp16_to_fp32(uint16_t h) {
    __half hh; std::memcpy(&hh, &h, sizeof(h)); return __half2float(hh);
}
static uint16_t fp32_to_fp16(float f) {
    __half hh = __float2half(f); uint16_t h; std::memcpy(&h, &hh, sizeof(h)); return h;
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
                        int xi = std::clamp(static_cast<int>(std::lround(x[m + n * c] * id)) + 1, 0, 2);
                        q = static_cast<uint8_t>(q * 3 + xi);
                    }
                    y[i].qs[j + m] = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256 + 242) / 243);
                }
                x += 5 * c;
            }
        }
        for (size_t h = 0; h < sizeof(y->qh); ++h) {
            uint8_t q = 0;
            for (size_t m = 0; m < 4; ++m) {
                int xi = std::clamp(static_cast<int>(std::lround(x[h + m * sizeof(y->qh)] * id)) + 1, 0, 2);
                q = static_cast<uint8_t>(q * 3 + xi);
            }
            q = static_cast<uint8_t>(q * 3);
            y[i].qh[h] = static_cast<uint8_t>((static_cast<uint16_t>(q) * 256 + 242) / 243);
        }
        x += 4 * sizeof(y->qh);
    }
}

static std::vector<bonsai::block_ptq1_0> make_random_ptq1(int N, int K, std::mt19937& rng) {
    std::uniform_int_distribution<int> trit(-1, 1);
    std::uniform_real_distribution<float> scale(0.02f, 0.25f);
    std::vector<float> tmp(static_cast<size_t>(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; k += 128) {
            float sc = scale(rng);
            for (int j = 0; j < 128; ++j)
                tmp[static_cast<size_t>(n) * K + k + j] = trit(rng) * sc;
        }
    std::vector<bonsai::block_ptq1_0> out(static_cast<size_t>(N) * (K / 128));
    ref_quantize_ptq1_0(tmp.data(), out.data(), static_cast<int64_t>(N) * K);
    return out;
}

static double l2_rel_err(const float* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

static int g_pass = 0, g_fail = 0;
static void check(const char* name, bool ok, double l2) {
    std::printf("[%s] %-36s l2_rel=%.3e\n", ok ? "PASS" : "FAIL", name, l2);
    if (ok) ++g_pass; else ++g_fail;
}

int main() {
    std::mt19937 rng(123);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // 1. sdot4 GEMV (no residual & with residual) + fused gate_up_swiglu
    {
        const int N = 512, K = 5120;
        auto h_Wg = make_random_ptq1(N, K, rng);
        auto h_Wu = make_random_ptq1(N, K, rng);
        std::vector<float> h_Wg_f(N * K), h_Wu_f(N * K), h_X(K), h_res(N);
        ref_dequantize_ptq1_0(h_Wg.data(), h_Wg_f.data(), N * K);
        ref_dequantize_ptq1_0(h_Wu.data(), h_Wu_f.data(), N * K);
        for (auto& v : h_X) v = ndist(rng);
        for (auto& v : h_res) v = ndist(rng) * 2.0f;

        std::vector<double> ref_g(N, 0.0), ref_g_res(N, 0.0), ref_sw(N, 0.0);
        for (int n = 0; n < N; ++n) {
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < K; ++k) {
                ag += (double)h_X[k] * h_Wg_f[n * K + k];
                au += (double)h_X[k] * h_Wu_f[n * K + k];
            }
            ref_g[n] = ag;
            ref_g_res[n] = ag + h_res[n];
            ref_sw[n] = (ag / (1.0 + std::exp(-ag))) * au;
        }

        bonsai::block_ptq1_0 *d_Wg, *d_Wu;
        bonsai::Q8ActBlock* d_Xq8;
        float *d_X, *d_res, *d_Y;
        HIP_CHECK(hipMalloc(&d_Wg, h_Wg.size() * sizeof(bonsai::block_ptq1_0)));
        HIP_CHECK(hipMalloc(&d_Wu, h_Wu.size() * sizeof(bonsai::block_ptq1_0)));
        HIP_CHECK(hipMalloc(&d_Xq8, bonsai::q8_act_blocks_bytes(K)));
        HIP_CHECK(hipMalloc(&d_X, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_res, N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_Y, N * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_Wg, h_Wg.data(), h_Wg.size() * sizeof(bonsai::block_ptq1_0), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_Wu, h_Wu.data(), h_Wu.size() * sizeof(bonsai::block_ptq1_0), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_X, h_X.data(), K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_res, h_res.data(), N * sizeof(float), hipMemcpyHostToDevice));

        bonsai::launch_quantize_q8_act(d_X, d_Xq8, K);
        bonsai::launch_ptq1_gemv_sdot4(d_Wg, d_Xq8, d_Y, N, K, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(N);
        HIP_CHECK(hipMemcpy(got.data(), d_Y, N * sizeof(float), hipMemcpyDeviceToHost));
        double e1 = l2_rel_err(got.data(), ref_g.data(), N);
        check("ptq1_gemv_sdot4 (no residual)", e1 < 0.015, e1);

        bonsai::launch_ptq1_gemv_sdot4(d_Wg, d_Xq8, d_Y, N, K, d_res);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got.data(), d_Y, N * sizeof(float), hipMemcpyDeviceToHost));
        double e2 = l2_rel_err(got.data(), ref_g_res.data(), N);
        check("ptq1_gemv_sdot4 (+ residual)", e2 < 0.015, e2);

        bonsai::launch_ptq1_gemv_gate_up_swiglu_sdot4(d_Wg, d_Wu, d_Xq8, d_Y, N, K);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got.data(), d_Y, N * sizeof(float), hipMemcpyDeviceToHost));
        double e3 = l2_rel_err(got.data(), ref_sw.data(), N);
        check("ptq1_gemv_gate_up_swiglu_sdot4", e3 < 0.02, e3);

        HIP_CHECK(hipFree(d_Wg)); HIP_CHECK(hipFree(d_Wu)); HIP_CHECK(hipFree(d_Xq8));
        HIP_CHECK(hipFree(d_X)); HIP_CHECK(hipFree(d_res)); HIP_CHECK(hipFree(d_Y));
    }

    // 2. Fused rmsnorm_hadamard_q8, hadamard_q8, hadamard_gdn_grouped_q8
    {
        const int D = 5120;
        std::vector<float> h_x(D), h_w(D), h_s(D);
        for (auto& v : h_x) v = ndist(rng);
        for (auto& v : h_w) v = 1.0f + 0.2f * ndist(rng);
        for (auto& v : h_s) v = (rng() & 1) ? 1.0f : -1.0f;

        float *d_x, *d_w, *d_s, *d_n1, *d_n2, *d_h1;
        bonsai::Q8ActBlock *d_q1, *d_q2;
        HIP_CHECK(hipMalloc(&d_x, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_w, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_s, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_n1, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_n2, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h1, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_q1, bonsai::q8_act_blocks_bytes(D)));
        HIP_CHECK(hipMalloc(&d_q2, bonsai::q8_act_blocks_bytes(D)));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), D * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_w, h_w.data(), D * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s, h_s.data(), D * sizeof(float), hipMemcpyHostToDevice));

        // Reference pipeline: rmsnorm -> hadamard_forward -> quantize_q8_act
        bonsai::launch_rmsnorm(d_x, d_w, d_n1, 1, D, 1e-6f);
        bonsai::launch_hadamard_forward(d_n1, d_s, d_h1, 1, D, 1024);
        bonsai::launch_quantize_q8_act(d_h1, d_q1, D);

        // Fused kernel
        bonsai::launch_rmsnorm_hadamard_q8(d_x, d_w, d_s, d_n2, d_q2, D, 1e-6f);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> n1(D), n2(D);
        HIP_CHECK(hipMemcpy(n1.data(), d_n1, D * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(n2.data(), d_n2, D * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<double> n1d(n1.begin(), n1.end());
        double en = l2_rel_err(n2.data(), n1d.data(), D);
        check("rmsnorm_hadamard_q8 (norm_out)", en < 1e-5, en);

        // Compare dequantized Q8 blocks
        std::vector<bonsai::Q8ActBlock> q1(D / 32), q2(D / 32);
        HIP_CHECK(hipMemcpy(q1.data(), d_q1, bonsai::q8_act_blocks_bytes(D), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(q2.data(), d_q2, bonsai::q8_act_blocks_bytes(D), hipMemcpyDeviceToHost));
        std::vector<float> dq2(D); std::vector<double> dq1(D);
        for (int b = 0; b < D / 32; ++b) {
            const int8_t* p1 = reinterpret_cast<const int8_t*>(q1[b].qs);
            const int8_t* p2 = reinterpret_cast<const int8_t*>(q2[b].qs);
            for (int j = 0; j < 32; ++j) {
                dq1[b * 32 + j] = p1[j] * q1[b].d;
                dq2[b * 32 + j] = p2[j] * q2[b].d;
            }
        }
        double eq = l2_rel_err(dq2.data(), dq1.data(), D);
        check("rmsnorm_hadamard_q8 (q8_out)", eq < 1e-4, eq);

        // hadamard_q8 vs separate
        bonsai::launch_hadamard_q8(d_n1, d_s, d_q2, D);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(q2.data(), d_q2, bonsai::q8_act_blocks_bytes(D), hipMemcpyDeviceToHost));
        for (int b = 0; b < D / 32; ++b) {
            const int8_t* p2 = reinterpret_cast<const int8_t*>(q2[b].qs);
            for (int j = 0; j < 32; ++j) dq2[b * 32 + j] = p2[j] * q2[b].d;
        }
        double ehq = l2_rel_err(dq2.data(), dq1.data(), D);
        check("hadamard_q8", ehq < 1e-4, ehq);

        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_w)); HIP_CHECK(hipFree(d_s));
        HIP_CHECK(hipFree(d_n1)); HIP_CHECK(hipFree(d_n2)); HIP_CHECK(hipFree(d_h1));
        HIP_CHECK(hipFree(d_q1)); HIP_CHECK(hipFree(d_q2));
    }
    {
        const int hd = 128, nk = 16, rep = 3, K = hd * nk * rep;
        std::vector<float> h_x(K), h_s(K);
        for (auto& v : h_x) v = ndist(rng);
        for (auto& v : h_s) v = (rng() & 1) ? 1.0f : -1.0f;
        float *d_x, *d_s, *d_h1;
        bonsai::Q8ActBlock *d_q1, *d_q2;
        HIP_CHECK(hipMalloc(&d_x, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_s, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h1, K * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_q1, bonsai::q8_act_blocks_bytes(K)));
        HIP_CHECK(hipMalloc(&d_q2, bonsai::q8_act_blocks_bytes(K)));
        HIP_CHECK(hipMemcpy(d_x, h_x.data(), K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_s, h_s.data(), K * sizeof(float), hipMemcpyHostToDevice));

        bonsai::launch_hadamard_forward_gdn_grouped(d_x, d_s, d_h1, 1, hd, nk, rep, 1024);
        bonsai::launch_quantize_q8_act(d_h1, d_q1, K);
        bonsai::launch_hadamard_gdn_grouped_q8(d_x, d_s, d_q2, hd, nk, rep);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<bonsai::Q8ActBlock> q1(K / 32), q2(K / 32);
        HIP_CHECK(hipMemcpy(q1.data(), d_q1, bonsai::q8_act_blocks_bytes(K), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(q2.data(), d_q2, bonsai::q8_act_blocks_bytes(K), hipMemcpyDeviceToHost));
        std::vector<float> dq2(K); std::vector<double> dq1(K);
        for (int b = 0; b < K / 32; ++b) {
            const int8_t* p1 = reinterpret_cast<const int8_t*>(q1[b].qs);
            const int8_t* p2 = reinterpret_cast<const int8_t*>(q2[b].qs);
            for (int j = 0; j < 32; ++j) {
                dq1[b * 32 + j] = p1[j] * q1[b].d;
                dq2[b * 32 + j] = p2[j] * q2[b].d;
            }
        }
        double e = l2_rel_err(dq2.data(), dq1.data(), K);
        check("hadamard_gdn_grouped_q8", e < 1e-4, e);

        HIP_CHECK(hipFree(d_x)); HIP_CHECK(hipFree(d_s)); HIP_CHECK(hipFree(d_h1));
        HIP_CHECK(hipFree(d_q1)); HIP_CHECK(hipFree(d_q2));
    }

    // 3. Static HIP Graph d_pos variants vs host pos_offset
    {
        const int n_head = 24, n_kv = 4, hd = 256, rope_dim = 64, max_ctx = 32;
        const float theta = 10000000.0f, scale = 1.0f / std::sqrt((float)hd);
        std::vector<float> h_qg(n_head * 2 * hd), h_K(n_kv * hd), h_V(n_kv * hd), h_qn(hd), h_kn(hd);
        for (auto& v : h_qg) v = ndist(rng);
        for (auto& v : h_K) v = ndist(rng);
        for (auto& v : h_V) v = ndist(rng);
        for (auto& v : h_qn) v = 1.0f;
        for (auto& v : h_kn) v = 1.0f;
        std::vector<uint16_t> h_Kc(max_ctx * n_kv * hd), h_Vc(max_ctx * n_kv * hd);
        for (auto& v : h_Kc) v = fp32_to_fp16(ndist(rng) * 0.5f);
        for (auto& v : h_Vc) v = fp32_to_fp16(ndist(rng) * 0.5f);

        float *d_qg, *d_K, *d_V, *d_qn, *d_kn, *d_Q, *d_g, *d_o1, *d_o2;
        uint16_t *d_Kc, *d_Vc;
        int32_t* d_pos;
        HIP_CHECK(hipMalloc(&d_qg, h_qg.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_K, h_K.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_V, h_V.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_qn, hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_kn, hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_Q, n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_g, n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_o1, n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_o2, n_head * hd * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_Kc, h_Kc.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_Vc, h_Vc.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_pos, sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_qn, h_qn.data(), hd * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kn, h_kn.data(), hd * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_Kc, h_Kc.data(), h_Kc.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_Vc, h_Vc.data(), h_Vc.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

        // Host pos=11
        bonsai::launch_q_gate_split_norm_rope(d_qg, d_qn, d_Q, d_g, 1, n_head, hd, rope_dim, 11, theta);
        bonsai::launch_k_norm_rope_kv_write(d_K, d_V, d_kn, d_Kc, d_Vc, 1, n_kv, hd, rope_dim, 11, theta);
        bonsai::launch_gqa_attention_gated(d_Q, d_g, d_Kc, d_Vc, d_o1, 1, 11, n_head, n_kv, hd, scale);

        // Device pos = 10 + inc(1) -> 11
        bonsai::launch_set_pos(d_pos, 10);
        bonsai::launch_inc_pos(d_pos, 1);
        bonsai::launch_q_gate_split_norm_rope_dpos(d_qg, d_qn, d_Q, d_g, 1, n_head, hd, rope_dim, d_pos, theta);
        bonsai::launch_k_norm_rope_kv_write_dpos(d_K, d_V, d_kn, d_Kc, d_Vc, 1, n_kv, hd, rope_dim, d_pos, theta);
        bonsai::launch_gqa_attention_gated_dpos(d_Q, d_g, d_Kc, d_Vc, d_o2, 1, d_pos, n_head, n_kv, hd, scale);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<float> o1(n_head * hd), o2(n_head * hd);
        HIP_CHECK(hipMemcpy(o1.data(), d_o1, o1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(o2.data(), d_o2, o2.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<double> o1d(o1.begin(), o1.end());
        double e = l2_rel_err(o2.data(), o1d.data(), o1.size());
        check("full_attn d_pos vs host pos", e == 0.0, e);

        HIP_CHECK(hipFree(d_qg)); HIP_CHECK(hipFree(d_K)); HIP_CHECK(hipFree(d_V));
        HIP_CHECK(hipFree(d_qn)); HIP_CHECK(hipFree(d_kn)); HIP_CHECK(hipFree(d_Q));
        HIP_CHECK(hipFree(d_g)); HIP_CHECK(hipFree(d_o1)); HIP_CHECK(hipFree(d_o2));
        HIP_CHECK(hipFree(d_Kc)); HIP_CHECK(hipFree(d_Vc)); HIP_CHECK(hipFree(d_pos));
    }

    // 4. Standalone Pass 2 sdot4 Decode Bandwidth Benchmarks
    std::printf("\n--- Pass 2 sdot4 Decode Kernel Benchmarks (gfx1103, STREAM=96.75 GB/s) ---\n");
    {
        struct Shape { const char* name; int N; int K; bool fused_gu; };
        Shape shapes[] = {
            {"sdot4 ffn_gate (17408x5120)",     17408,  5120, false},
            {"sdot4 ffn_down (5120x17408)",      5120, 17408, false},
            {"sdot4 attn_q   (12288x5120)",     12288,  5120, false},
            {"sdot4 output   (248320x5120)",   248320,  5120, false},
            {"sdot4 gate+up+swiglu (17408x5120)",17408, 5120, true},
        };
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));

        for (const auto& sh : shapes) {
            size_t wb = (size_t)sh.N * (sh.K / 128) * sizeof(bonsai::block_ptq1_0);
            bonsai::block_ptq1_0 *d_W1 = nullptr, *d_W2 = nullptr;
            bonsai::Q8ActBlock* d_Xq8 = nullptr;
            float* d_Y = nullptr;
            HIP_CHECK(hipMalloc(&d_W1, wb));
            HIP_CHECK(hipMemset(d_W1, 0x55, wb));
            if (sh.fused_gu) {
                HIP_CHECK(hipMalloc(&d_W2, wb));
                HIP_CHECK(hipMemset(d_W2, 0x55, wb));
            }
            HIP_CHECK(hipMalloc(&d_Xq8, bonsai::q8_act_blocks_bytes(sh.K)));
            HIP_CHECK(hipMemset(d_Xq8, 0x11, bonsai::q8_act_blocks_bytes(sh.K)));
            HIP_CHECK(hipMalloc(&d_Y, sh.N * sizeof(float)));

            for (int i = 0; i < 20; ++i) {
                if (sh.fused_gu)
                    bonsai::launch_ptq1_gemv_gate_up_swiglu_sdot4(d_W1, d_W2, d_Xq8, d_Y, sh.N, sh.K);
                else
                    bonsai::launch_ptq1_gemv_sdot4(d_W1, d_Xq8, d_Y, sh.N, sh.K);
            }
            HIP_CHECK(hipDeviceSynchronize());

            const int iters = (sh.N > 50000) ? 10 : 40;
            HIP_CHECK(hipEventRecord(e0));
            for (int i = 0; i < iters; ++i) {
                if (sh.fused_gu)
                    bonsai::launch_ptq1_gemv_gate_up_swiglu_sdot4(d_W1, d_W2, d_Xq8, d_Y, sh.N, sh.K);
                else
                    bonsai::launch_ptq1_gemv_sdot4(d_W1, d_Xq8, d_Y, sh.N, sh.K);
            }
            HIP_CHECK(hipEventRecord(e1));
            HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            double avg_ms = ms / iters;
            double total_bytes = (sh.fused_gu ? 2.0 : 1.0) * (double)wb + (double)sh.N * 4.0;
            double gbps = (total_bytes / (avg_ms * 1e-3)) * 1e-9;
            double pct = (gbps / 96.75) * 100.0;
            std::printf("  %-34s %6.3f ms | %6.2f GB/s (%5.1f%% STREAM)\n", sh.name, avg_ms, gbps, pct);

            HIP_CHECK(hipFree(d_W1));
            if (d_W2) HIP_CHECK(hipFree(d_W2));
            HIP_CHECK(hipFree(d_Xq8));
            HIP_CHECK(hipFree(d_Y));
        }
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
    }

    std::printf("\nPass 2 Gate 2 Kernel Parity: %d/%d PASSED\n", g_pass, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}
