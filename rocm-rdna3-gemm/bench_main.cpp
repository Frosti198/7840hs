#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels_wmma.hpp"
#include "telemetry.hpp"

#define HIP_CHECK(call) do {                                            \
    hipError_t err = (call);                                            \
    if (err != hipSuccess) {                                            \
        fprintf(stderr, "HIP error %s at %s:%d\n",                      \
                hipGetErrorString(err), __FILE__, __LINE__);            \
        exit(1);                                                        \
    }                                                                   \
} while (0)

#define ROCBLAS_CHECK(call) do {                                        \
    rocblas_status st = (call);                                         \
    if (st != rocblas_status_success) {                                 \
        fprintf(stderr, "rocBLAS error %d at %s:%d\n",                  \
                (int)st, __FILE__, __LINE__);                           \
        exit(1);                                                        \
    }                                                                   \
} while (0)

template <typename Fn>
static double bench_kernel(Fn&& fn, int warmup, int iters, GpuTelemetry& tel, PowerSample& pwr) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    tel.start();
    HIP_CHECK(hipEventRecord(start));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    pwr = tel.stop();

    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    return (double)ms / iters;
}

static void run_dual_issue_bench(GpuTelemetry& tel) {
    printf("\n=== 1. RDNA 3 Wave32 Dual-Issue (VOPD v_dual_fmac_f32 vs v_fmac_f32) ===\n");
    constexpr int BLOCKS = 12 * 32; // 384 blocks -> saturate 12 CUs
    constexpr int THREADS = 256;    // 8 waves/block
    constexpr int ITERS = 100000;
    // 8 FMAs/iter = 16 FLOPs/iter/thread
    const double total_flops = (double)BLOCKS * THREADS * ITERS * 16.0;

    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_out, 64 * sizeof(float)));

    PowerSample p_single, p_dual;
    double ms_single = bench_kernel([&]() {
        hipLaunchKernelGGL(k4_single_issue_fmac, dim3(BLOCKS), dim3(THREADS), 0, 0, d_out, ITERS);
    }, 3, 15, tel, p_single);

    double ms_dual = bench_kernel([&]() {
        hipLaunchKernelGGL(k4_dual_issue_fmac, dim3(BLOCKS), dim3(THREADS), 0, 0, d_out, ITERS);
    }, 3, 15, tel, p_dual);

    double tf_single = (total_flops / (ms_single * 1e-3)) * 1e-12;
    double tf_dual   = (total_flops / (ms_dual   * 1e-3)) * 1e-12;

    printf("  %-26s | %8.3f ms | %6.2f TFLOPS | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
           "Single-Issue v_fmac_f32", ms_single, tf_single,
           p_single.avg_sclk_mhz, p_single.avg_watts,
           p_single.avg_watts > 0 ? (tf_single * 1000.0 / p_single.avg_watts) : 0.0);
    printf("  %-26s | %8.3f ms | %6.2f TFLOPS | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W | Speedup: %.2fx\n",
           "Dual-Issue v_dual_fmac_f32", ms_dual, tf_dual,
           p_dual.avg_sclk_mhz, p_dual.avg_watts,
           p_dual.avg_watts > 0 ? (tf_dual * 1000.0 / p_dual.avg_watts) : 0.0,
           tf_dual / tf_single);

    HIP_CHECK(hipFree(d_out));
}

static void run_fp16_gemm_suite(rocblas_handle rb, GpuTelemetry& tel, int M, int N, int K, int iters, bool verify) {
    printf("\n=== FP16 -> FP32 GEMM (M=%d, N=%d, K=%d, NT layout) ===\n", M, N, K);
    const double flops = 2.0 * (double)M * (double)N * (double)K;

    std::vector<_Float16> hA((size_t)M * K), hB((size_t)N * K);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : hA) v = (_Float16)dist(rng);
    for (auto& v : hB) v = (_Float16)dist(rng);

    _Float16 *dA, *dB;
    float *dC_ref, *dC;
    HIP_CHECK(hipMalloc(&dA, hA.size() * sizeof(_Float16)));
    HIP_CHECK(hipMalloc(&dB, hB.size() * sizeof(_Float16)));
    HIP_CHECK(hipMalloc(&dC_ref, (size_t)M * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&dC, (size_t)M * N * sizeof(float)));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size() * sizeof(_Float16), hipMemcpyHostToDevice));

    const float alpha = 1.0f, beta = 0.0f;
    auto run_rocblas = [&]() {
        ROCBLAS_CHECK(rocblas_gemm_ex(
            rb,
            rocblas_operation_transpose, rocblas_operation_none,
            N, M, K,
            &alpha,
            dB, rocblas_datatype_f16_r, K,
            dA, rocblas_datatype_f16_r, K,
            &beta,
            dC_ref, rocblas_datatype_f32_r, N,
            dC_ref, rocblas_datatype_f32_r, N,
            rocblas_datatype_f32_r,
            rocblas_gemm_algo_standard, 0, 0));
    };

    PowerSample p_rb;
    double ms_rb = bench_kernel(run_rocblas, 5, iters, tel, p_rb);
    double tf_rb = (flops / (ms_rb * 1e-3)) * 1e-12;

    std::vector<float> hRef;
    if (verify) {
        hRef.resize((size_t)M * N);
        HIP_CHECK(hipMemcpy(hRef.data(), dC_ref, hRef.size() * sizeof(float), hipMemcpyDeviceToHost));
    }

    auto check_err = [&](const char* name) {
        if (!verify) return;
        std::vector<float> hOut((size_t)M * N);
        HIP_CHECK(hipMemcpy(hOut.data(), dC, hOut.size() * sizeof(float), hipMemcpyDeviceToHost));
        double max_abs = 0.0, max_rel = 0.0;
        for (size_t i = 0; i < hOut.size(); ++i) {
            double e = std::fabs((double)hOut[i] - (double)hRef[i]);
            if (e > max_abs) max_abs = e;
            double denom = std::max(1.0, std::fabs((double)hRef[i]));
            if (e / denom > max_rel) max_rel = e / denom;
        }
        printf("    [VERIFY %-18s] max_abs=%.3e max_rel=%.3e -> %s\n",
               name, max_abs, max_rel, (max_rel < 2e-3) ? "PASS" : "FAIL");
    };

    printf("  %-22s | %8.3f ms | %6.2f TFLOPS | 100.0%% | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
           "rocBLAS (gemm_ex f16)", ms_rb, tf_rb,
           p_rb.avg_sclk_mhz, p_rb.avg_watts,
           p_rb.avg_watts > 0 ? (tf_rb * 1000.0 / p_rb.avg_watts) : 0.0);

    // K0: Baseline LDS (only for M <= 2048 to keep runtime fast)
    if (M <= 2048 && (M % 32 == 0) && (N % 32 == 0)) {
        PowerSample p;
        double ms = bench_kernel([&]() {
            hipLaunchKernelGGL(k0_lds_fp16, dim3(N / 32, M / 32), dim3(16, 16), 0, 0, dA, dB, dC, M, N, K);
        }, 2, std::max(3, iters / 4), tel, p);
        double tf = (flops / (ms * 1e-3)) * 1e-12;
        printf("  %-22s | %8.3f ms | %6.2f TFLOPS | %5.1f%% | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
               "K0 LDS Tiled (no WMMA)", ms, tf, 100.0 * tf / tf_rb,
               p.avg_sclk_mhz, p.avg_watts, p.avg_watts > 0 ? (tf * 1000.0 / p.avg_watts) : 0.0);
        check_err("K0 LDS");
    }

    // K1: Basic WMMA
    if ((M % 32 == 0) && (N % 32 == 0)) {
        PowerSample p;
        double ms = bench_kernel([&]() {
            hipLaunchKernelGGL(k1_wmma_basic_fp16, dim3(N / 32, M / 32), dim3(128), 0, 0, dA, dB, dC, M, N, K);
        }, 3, iters, tel, p);
        double tf = (flops / (ms * 1e-3)) * 1e-12;
        printf("  %-22s | %8.3f ms | %6.2f TFLOPS | %5.1f%% | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
               "K1 WMMA Basic 32x32", ms, tf, 100.0 * tf / tf_rb,
               p.avg_sclk_mhz, p.avg_watts, p.avg_watts > 0 ? (tf * 1000.0 / p.avg_watts) : 0.0);
        check_err("K1 WMMA Basic");
    }

    // K2: Optimized WMMA 128x128 Double-Buffered (BK=16)
    if ((M % 128 == 0) && (N % 128 == 0)) {
        PowerSample p;
        double ms = bench_kernel([&]() {
            hipLaunchKernelGGL(k2_wmma_opt_fp16, dim3(N / 128, M / 128), dim3(256), 0, 0, dA, dB, dC, M, N, K);
        }, 5, iters, tel, p);
        double tf = (flops / (ms * 1e-3)) * 1e-12;
        printf("  %-22s | %8.3f ms | %6.2f TFLOPS | %5.1f%% | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
               "K2 WMMA 128x128 BK16", ms, tf, 100.0 * tf / tf_rb,
               p.avg_sclk_mhz, p.avg_watts, p.avg_watts > 0 ? (tf * 1000.0 / p.avg_watts) : 0.0);
        check_err("K2 WMMA BK16");
    }

    // K2v2: WMMA 128x128 BK=32, 8 waves (2x4/wave)
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) {
        PowerSample p;
        double ms = bench_kernel([&]() {
            hipLaunchKernelGGL(k2v2_wmma_bk32_2x4_fp16, dim3(N / 128, M / 128), dim3(256), 0, 0, dA, dB, dC, M, N, K);
        }, 5, iters, tel, p);
        double tf = (flops / (ms * 1e-3)) * 1e-12;
        printf("  %-22s | %8.3f ms | %6.2f TFLOPS | %5.1f%% | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
               "K2v2 WMMA BK32 8W 2x4", ms, tf, 100.0 * tf / tf_rb,
               p.avg_sclk_mhz, p.avg_watts, p.avg_watts > 0 ? (tf * 1000.0 / p.avg_watts) : 0.0);
        check_err("K2v2 BK32 8W");
    }

    // K2v3: WMMA 128x128 BK=32, 4 waves (4x4/wave)
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 32 == 0)) {
        PowerSample p;
        double ms = bench_kernel([&]() {
            hipLaunchKernelGGL(k2v3_wmma_bk32_4x4_fp16, dim3(N / 128, M / 128), dim3(128), 0, 0, dA, dB, dC, M, N, K);
        }, 5, iters, tel, p);
        double tf = (flops / (ms * 1e-3)) * 1e-12;
        printf("  %-22s | %8.3f ms | %6.2f TFLOPS | %5.1f%% | %4.0f MHz | %5.2f W | %6.1f GFLOPS/W\n",
               "K2v3 WMMA BK32 4W 4x4", ms, tf, 100.0 * tf / tf_rb,
               p.avg_sclk_mhz, p.avg_watts, p.avg_watts > 0 ? (tf * 1000.0 / p.avg_watts) : 0.0);
        check_err("K2v3 BK32 4W");
    }

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC_ref));
    HIP_CHECK(hipFree(dC));
}

static void run_int8_gemm_suite(rocblas_handle rb, GpuTelemetry& tel, int M, int N, int K, int iters, bool verify) {
    printf("\n=== INT8 -> INT32 GEMM (M=%d, N=%d, K=%d, NT layout) ===\n", M, N, K);
    const double ops = 2.0 * (double)M * (double)N * (double)K;

    std::vector<int8_t> hA((size_t)M * K), hB((size_t)N * K);
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> dist(-16, 16);
    for (auto& v : hA) v = (int8_t)dist(rng);
    for (auto& v : hB) v = (int8_t)dist(rng);

    int8_t *dA, *dB;
    int32_t *dC_ref, *dC;
    HIP_CHECK(hipMalloc(&dA, hA.size()));
    HIP_CHECK(hipMalloc(&dB, hB.size()));
    HIP_CHECK(hipMalloc(&dC_ref, (size_t)M * N * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&dC, (size_t)M * N * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice));

    const int32_t alpha = 1, beta = 0;
    auto run_rocblas = [&]() {
        ROCBLAS_CHECK(rocblas_gemm_ex(
            rb,
            rocblas_operation_transpose, rocblas_operation_none,
            N, M, K,
            &alpha,
            dB, rocblas_datatype_i8_r, K,
            dA, rocblas_datatype_i8_r, K,
            &beta,
            dC_ref, rocblas_datatype_i32_r, N,
            dC_ref, rocblas_datatype_i32_r, N,
            rocblas_datatype_i32_r,
            rocblas_gemm_algo_standard, 0, 0));
    };

    PowerSample p_rb, p_k3;
    double ms_rb = bench_kernel(run_rocblas, 5, iters, tel, p_rb);
    double tops_rb = (ops / (ms_rb * 1e-3)) * 1e-12;

    double ms_k3 = bench_kernel([&]() {
        hipLaunchKernelGGL(k3_wmma_opt_int8, dim3(N / 128, M / 128), dim3(256), 0, 0, dA, dB, dC, M, N, K);
    }, 5, iters, tel, p_k3);
    double tops_k3 = (ops / (ms_k3 * 1e-3)) * 1e-12;

    printf("  %-22s | %8.3f ms | %6.2f TOPS   | 100.0%% | %4.0f MHz | %5.2f W | %6.1f GOPS/W\n",
           "rocBLAS (gemm_ex i8)", ms_rb, tops_rb,
           p_rb.avg_sclk_mhz, p_rb.avg_watts,
           p_rb.avg_watts > 0 ? (tops_rb * 1000.0 / p_rb.avg_watts) : 0.0);
    printf("  %-22s | %8.3f ms | %6.2f TOPS   | %5.1f%% | %4.0f MHz | %5.2f W | %6.1f GOPS/W\n",
           "K3 WMMA INT8 128x128DB", ms_k3, tops_k3, 100.0 * tops_k3 / tops_rb,
           p_k3.avg_sclk_mhz, p_k3.avg_watts,
           p_k3.avg_watts > 0 ? (tops_k3 * 1000.0 / p_k3.avg_watts) : 0.0);

    if (verify) {
        std::vector<int32_t> hRef((size_t)M * N), hOut((size_t)M * N);
        HIP_CHECK(hipMemcpy(hRef.data(), dC_ref, hRef.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOut.data(), dC, hOut.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        size_t mismatches = 0;
        for (size_t i = 0; i < hOut.size(); ++i) {
            if (hOut[i] != hRef[i]) ++mismatches;
        }
        printf("    [VERIFY K3 WMMA INT8     ] mismatches=%zu -> %s\n",
               mismatches, mismatches == 0 ? "PASS (exact 0 errors)" : "FAIL");
    }

    HIP_CHECK(hipFree(dA));
    HIP_CHECK(hipFree(dB));
    HIP_CHECK(hipFree(dC_ref));
    HIP_CHECK(hipFree(dC));
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("GPU: %s (%s) | CUs=%d | WaveSize=%d | LDS=%zu KiB | MaxClk=%d MHz\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.warpSize, prop.sharedMemPerBlock / 1024, prop.clockRate / 1000);

    rocblas_handle rb;
    ROCBLAS_CHECK(rocblas_create_handle(&rb));
    GpuTelemetry tel;

    run_dual_issue_bench(tel);

    // FP16 -> FP32 GEMM
    run_fp16_gemm_suite(rb, tel, 1024, 1024, 1024, 40, true);
    run_fp16_gemm_suite(rb, tel, 2048, 2048, 2048, 25, true);
    run_fp16_gemm_suite(rb, tel, 4096, 4096, 4096, 10, false);
    run_fp16_gemm_suite(rb, tel,  512, 4096, 4096, 20, true); // LLM Prefill shape

    // INT8 -> INT32 GEMM
    run_int8_gemm_suite(rb, tel, 2048, 2048, 2048, 30, true);
    run_int8_gemm_suite(rb, tel, 4096, 4096, 4096, 15, false);
    run_int8_gemm_suite(rb, tel,  512, 4096, 4096, 25, true); // LLM INT8 Prefill shape

    ROCBLAS_CHECK(rocblas_destroy_handle(rb));
    return 0;
}
