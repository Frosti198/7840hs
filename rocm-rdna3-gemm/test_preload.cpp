// Pure rocBLAS client (knows NOTHING about our custom kernels).
// Used for A/B verification with and without LD_PRELOAD=librocblas_780m_wmma.so.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#define HIP_CHECK(call) do {                                            \
    hipError_t e = (call);                                              \
    if (e != hipSuccess) {                                              \
        fprintf(stderr, "HIP err %s:%d\n", __FILE__, __LINE__); exit(1);\
    }                                                                   \
} while (0)

#define RB_CHECK(call) do {                                             \
    rocblas_status s = (call);                                          \
    if (s != rocblas_status_success) {                                  \
        fprintf(stderr, "rocBLAS err %d %s:%d\n", (int)s, __FILE__, __LINE__); exit(1); \
    }                                                                   \
} while (0)

template <typename Fn>
static double time_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t ev_s, ev_e;
    HIP_CHECK(hipEventCreate(&ev_s));
    HIP_CHECK(hipEventCreate(&ev_e));
    HIP_CHECK(hipEventRecord(ev_s));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(ev_e));
    HIP_CHECK(hipEventSynchronize(ev_e));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev_s, ev_e));
    HIP_CHECK(hipEventDestroy(ev_s));
    HIP_CHECK(hipEventDestroy(ev_e));
    return (double)ms / iters;
}

int main(int argc, char** argv) {
    bool dump_ref = (argc == 3 && std::strcmp(argv[1], "--dump-ref") == 0);
    bool check_ref = (argc == 3 && std::strcmp(argv[1], "--check-ref") == 0);
    const char* ref_path = (dump_ref || check_ref) ? argv[2] : nullptr;

    rocblas_handle rb;
    RB_CHECK(rocblas_create_handle(&rb));

    std::ofstream fout;
    std::ifstream fin;
    if (dump_ref) fout.open(ref_path, std::ios::binary);
    if (check_ref) fin.open(ref_path, std::ios::binary);

    // 1. Non-multiple edge-case test: M=777, N=333, K=1024, alpha=1.5, beta=0.5, f16->f32
    {
        const int M = 777, N = 333, K = 1024;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<_Float16> hA((size_t)M * K), hB((size_t)N * K);
        std::vector<float> hC((size_t)M * N), hD((size_t)M * N);
        for (auto& v : hA) v = (_Float16)dist(rng);
        for (auto& v : hB) v = (_Float16)dist(rng);
        for (auto& v : hC) v = dist(rng);

        _Float16 *dA, *dB; float *dC, *dD;
        HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMalloc(&dC, hC.size() * 4));
        HIP_CHECK(hipMalloc(&dD, hD.size() * 4));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dC, hC.data(), hC.size() * 4, hipMemcpyHostToDevice));

        float alpha = 1.5f, beta = 0.5f;
        RB_CHECK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                 M, N, K, &alpha,
                                 dA, rocblas_datatype_f16_r, K,
                                 dB, rocblas_datatype_f16_r, K,
                                 &beta,
                                 dC, rocblas_datatype_f32_r, M,
                                 dD, rocblas_datatype_f32_r, M,
                                 rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        HIP_CHECK(hipMemcpy(hD.data(), dD, hD.size() * 4, hipMemcpyDeviceToHost));

        if (dump_ref) fout.write(reinterpret_cast<const char*>(hD.data()), hD.size() * 4);
        if (check_ref) {
            std::vector<float> ref(hD.size());
            fin.read(reinterpret_cast<char*>(ref.data()), ref.size() * 4);
            double max_rel = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double e = std::fabs((double)hD[i] - (double)ref[i]) / std::max(1.0, std::fabs((double)ref[i]));
                if (e > max_rel) max_rel = e;
            }
            printf("[TEST 1: f16->f32 777x333x1024 alpha/beta] max_rel=%.3e -> %s\n",
                   max_rel, max_rel < 2e-3 ? "PASS" : "FAIL");
        }
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dC)); HIP_CHECK(hipFree(dD));
    }

    // 2. Strided Batched f16->f16 (batch=4, M=320, N=192, K=512)
    {
        const int B = 4, M = 320, N = 192, K = 512;
        std::mt19937 rng(19);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<_Float16> hA((size_t)B * M * K), hB((size_t)B * N * K), hD((size_t)B * M * N);
        for (auto& v : hA) v = (_Float16)dist(rng);
        for (auto& v : hB) v = (_Float16)dist(rng);

        _Float16 *dA, *dB, *dD;
        HIP_CHECK(hipMalloc(&dA, hA.size() * 2));
        HIP_CHECK(hipMalloc(&dB, hB.size() * 2));
        HIP_CHECK(hipMalloc(&dD, hD.size() * 2));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));

        float alpha = 1.0f, beta = 0.0f;
        RB_CHECK(rocblas_gemm_strided_batched_ex(
            rb, rocblas_operation_transpose, rocblas_operation_none,
            M, N, K, &alpha,
            dA, rocblas_datatype_f16_r, K, (rocblas_stride)M * K,
            dB, rocblas_datatype_f16_r, K, (rocblas_stride)N * K,
            &beta,
            dD, rocblas_datatype_f16_r, M, (rocblas_stride)M * N,
            dD, rocblas_datatype_f16_r, M, (rocblas_stride)M * N,
            B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        HIP_CHECK(hipMemcpy(hD.data(), dD, hD.size() * 2, hipMemcpyDeviceToHost));

        if (dump_ref) fout.write(reinterpret_cast<const char*>(hD.data()), hD.size() * 2);
        if (check_ref) {
            std::vector<_Float16> ref(hD.size());
            fin.read(reinterpret_cast<char*>(ref.data()), ref.size() * 2);
            double max_rel = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                double e = std::fabs((double)hD[i] - (double)ref[i]) / std::max(1.0, std::fabs((double)ref[i]));
                if (e > max_rel) max_rel = e;
            }
            printf("[TEST 2: batched f16->f16 4x320x192x512 ] max_rel=%.3e -> %s\n",
                   max_rel, max_rel < 5e-3 ? "PASS" : "FAIL");
        }
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dD));
    }

    // 3. INT8 -> INT32 non-multiple (M=300, N=260, K=512)
    {
        const int M = 300, N = 260, K = 512;
        std::mt19937 rng(31);
        std::uniform_int_distribution<int> dist(-12, 12);
        std::vector<int8_t> hA((size_t)M * K), hB((size_t)N * K);
        std::vector<int32_t> hD((size_t)M * N);
        for (auto& v : hA) v = (int8_t)dist(rng);
        for (auto& v : hB) v = (int8_t)dist(rng);

        int8_t *dA, *dB; int32_t *dD;
        HIP_CHECK(hipMalloc(&dA, hA.size()));
        HIP_CHECK(hipMalloc(&dB, hB.size()));
        HIP_CHECK(hipMalloc(&dD, hD.size() * 4));
        HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));

        int32_t alpha = 2, beta = 0;
        RB_CHECK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                 M, N, K, &alpha,
                                 dA, rocblas_datatype_i8_r, K,
                                 dB, rocblas_datatype_i8_r, K,
                                 &beta,
                                 dD, rocblas_datatype_i32_r, M,
                                 dD, rocblas_datatype_i32_r, M,
                                 rocblas_datatype_i32_r, rocblas_gemm_algo_standard, 0, 0));
        HIP_CHECK(hipMemcpy(hD.data(), dD, hD.size() * 4, hipMemcpyDeviceToHost));

        if (dump_ref) fout.write(reinterpret_cast<const char*>(hD.data()), hD.size() * 4);
        if (check_ref) {
            std::vector<int32_t> ref(hD.size());
            fin.read(reinterpret_cast<char*>(ref.data()), ref.size() * 4);
            size_t bad = 0;
            for (size_t i = 0; i < ref.size(); ++i) if (hD[i] != ref[i]) ++bad;
            printf("[TEST 3: i8->i32 300x260x512 alpha=2    ] mismatches=%zu -> %s\n",
                   bad, bad == 0 ? "PASS (exact 0)" : "FAIL");
        }
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dD));
    }

    // 4. Speed benchmark via unmodified rocblas_gemm_ex (2048^3 & LLM Prefill 4096x512x4096)
    auto bench_shape = [&](const char* label, int M, int N, int K, int iters) {
        _Float16 *dA, *dB; float *dD;
        HIP_CHECK(hipMalloc(&dA, (size_t)M * K * 2));
        HIP_CHECK(hipMalloc(&dB, (size_t)N * K * 2));
        HIP_CHECK(hipMalloc(&dD, (size_t)M * N * 4));
        HIP_CHECK(hipMemset(dA, 0, (size_t)M * K * 2));
        HIP_CHECK(hipMemset(dB, 0, (size_t)N * K * 2));
        float alpha = 1.0f, beta = 0.0f;
        double ms = time_ms([&]() {
            RB_CHECK(rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none,
                                     M, N, K, &alpha,
                                     dA, rocblas_datatype_f16_r, K,
                                     dB, rocblas_datatype_f16_r, K,
                                     &beta,
                                     dD, rocblas_datatype_f32_r, M,
                                     dD, rocblas_datatype_f32_r, M,
                                     rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        }, 5, iters);
        double tf = (2.0 * (double)M * N * K / (ms * 1e-3)) * 1e-12;
        printf("  %-28s | %7.3f ms | %5.2f TFLOPS\n", label, ms, tf);
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dD));
    };

    printf("--- rocblas_gemm_ex throughput ---\n");
    bench_shape("FP16->FP32 2048x2048x2048", 2048, 2048, 2048, 25);
    bench_shape("FP16->FP32 4096x512x4096",  4096,  512, 4096, 20);

    RB_CHECK(rocblas_destroy_handle(rb));
    return 0;
}
