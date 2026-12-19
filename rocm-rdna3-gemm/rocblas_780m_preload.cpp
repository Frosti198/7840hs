#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

// Undefine rocBLAS logging macro wrappers so we export the real C symbols
#ifdef rocblas_gemm_ex
#undef rocblas_gemm_ex
#endif
#ifdef rocblas_gemm_strided_batched_ex
#undef rocblas_gemm_strided_batched_ex
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "preload_kernels.hpp"

namespace {

using fn_gemm_ex_t = rocblas_status (*)(
    rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int,
    const void*,
    const void*, rocblas_datatype, rocblas_int,
    const void*, rocblas_datatype, rocblas_int,
    const void*,
    const void*, rocblas_datatype, rocblas_int,
    void*, rocblas_datatype, rocblas_int,
    rocblas_datatype, rocblas_gemm_algo, int32_t, uint32_t);

using fn_gemm_sb_ex_t = rocblas_status (*)(
    rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int,
    const void*,
    const void*, rocblas_datatype, rocblas_int, rocblas_stride,
    const void*, rocblas_datatype, rocblas_int, rocblas_stride,
    const void*,
    const void*, rocblas_datatype, rocblas_int, rocblas_stride,
    void*, rocblas_datatype, rocblas_int, rocblas_stride,
    rocblas_int,
    rocblas_datatype, rocblas_gemm_algo, int32_t, uint32_t);

using fn_get_stream_t       = rocblas_status (*)(rocblas_handle, hipStream_t*);
using fn_get_pointer_mode_t = rocblas_status (*)(rocblas_handle, rocblas_pointer_mode*);

struct ShimState {
    fn_gemm_ex_t          orig_gemm_ex = nullptr;
    fn_gemm_sb_ex_t       orig_gemm_sb_ex = nullptr;
    fn_get_stream_t       orig_get_stream = nullptr;
    fn_get_pointer_mode_t orig_get_pointer_mode = nullptr;
    bool disabled = false;
    bool print_stats = false;
    bool is_gfx1103 = false;

    std::atomic<uint64_t> hits_fp16_f32{0};
    std::atomic<uint64_t> hits_fp16_f16{0};
    std::atomic<uint64_t> hits_int8{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> total_gflops{0};

    void init_once() {
        orig_gemm_ex          = reinterpret_cast<fn_gemm_ex_t>(dlsym(RTLD_NEXT, "rocblas_gemm_ex"));
        orig_gemm_sb_ex       = reinterpret_cast<fn_gemm_sb_ex_t>(dlsym(RTLD_NEXT, "rocblas_gemm_strided_batched_ex"));
        orig_get_stream       = reinterpret_cast<fn_get_stream_t>(dlsym(RTLD_NEXT, "rocblas_get_stream"));
        orig_get_pointer_mode = reinterpret_cast<fn_get_pointer_mode_t>(dlsym(RTLD_NEXT, "rocblas_get_pointer_mode"));

        const char* dis = std::getenv("ROCBLAS_780M_DISABLE");
        disabled = (dis && dis[0] == '1');
        const char* st = std::getenv("ROCBLAS_780M_STATS");
        print_stats = (st && st[0] == '1');

        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            is_gfx1103 = (std::strstr(prop.gcnArchName, "gfx1103") != nullptr);
        }
    }

    ~ShimState() {
        if (print_stats) {
            fprintf(stderr,
                    "[rocblas_780m_wmma] hits: fp16->f32=%llu, fp16->f16=%llu, int8->i32=%llu | "
                    "fallbacks=%llu | intercepted=%.1f GFLOP\n",
                    (unsigned long long)hits_fp16_f32.load(),
                    (unsigned long long)hits_fp16_f16.load(),
                    (unsigned long long)hits_int8.load(),
                    (unsigned long long)fallbacks.load(),
                    (double)total_gflops.load());
        }
    }
};

static ShimState& get_state() {
    static ShimState s;
    static std::once_flag flag;
    std::call_once(flag, [&]() { s.init_once(); });
    return s;
}

static bool try_dispatch_wmma(
    ShimState& st,
    rocblas_handle handle,
    rocblas_operation transA, rocblas_operation transB,
    rocblas_int m, rocblas_int n, rocblas_int k,
    const void* alpha,
    const void* a, rocblas_datatype a_type, rocblas_int lda, rocblas_stride stride_a,
    const void* b, rocblas_datatype b_type, rocblas_int ldb, rocblas_stride stride_b,
    const void* beta,
    const void* c, rocblas_datatype c_type, rocblas_int ldc, rocblas_stride stride_c,
    void* d, rocblas_datatype d_type, rocblas_int ldd, rocblas_stride stride_d,
    rocblas_int batch_count,
    rocblas_datatype compute_type)
{
    if (st.disabled || !st.is_gfx1103) return false;
    if (transA != rocblas_operation_transpose || transB != rocblas_operation_none) return false;
    if (batch_count <= 0 || m < 64 || n < 32 || k < 32 || (k % 32) != 0) return false;
    if (lda != k || ldb != k || ldc < m || ldd < m) return false;
    if (!a || !b || !d || !alpha || !beta) return false;
    if (a_type != b_type) return false;

    // Require host pointer mode for alpha/beta
    if (st.orig_get_pointer_mode) {
        rocblas_pointer_mode pmode = rocblas_pointer_mode_host;
        if (st.orig_get_pointer_mode(handle, &pmode) != rocblas_status_success ||
            pmode != rocblas_pointer_mode_host) {
            return false;
        }
    }

    hipStream_t stream = nullptr;
    if (st.orig_get_stream) {
        st.orig_get_stream(handle, &stream);
    }

    // Column-major (m x n) D = A(k x m)^T * B(k x n)
    // Equivalent to row-major (n x m) D_row = A_row(n x k) * B_row(m x k)^T
    // where A_row = b, B_row = a, M_row = n, N_row = m.
    const int M_row = n;
    const int N_row = m;
    const dim3 grid((N_row + 127) / 128, (M_row + 127) / 128, batch_count);
    const dim3 block(256);

    const uint64_t gflop = (uint64_t)((2.0 * (double)m * (double)n * (double)k * (double)batch_count) * 1e-9);

    if (a_type == rocblas_datatype_f16_r &&
        (compute_type == rocblas_datatype_f32_r || compute_type == rocblas_datatype_f16_r)) {
        const float af = (compute_type == rocblas_datatype_f16_r)
            ? static_cast<float>(*reinterpret_cast<const _Float16*>(alpha))
            : *reinterpret_cast<const float*>(alpha);
        const float bf = (compute_type == rocblas_datatype_f16_r)
            ? static_cast<float>(*reinterpret_cast<const _Float16*>(beta))
            : *reinterpret_cast<const float*>(beta);

        if (d_type == rocblas_datatype_f32_r && (bf == 0.0f || c_type == rocblas_datatype_f32_r)) {
            hipLaunchKernelGGL(
                k2v2_wmma_bk32_general_fp16<float>, grid, block, 0, stream,
                reinterpret_cast<const _Float16*>(b), (int64_t)stride_b,
                reinterpret_cast<const _Float16*>(a), (int64_t)stride_a,
                reinterpret_cast<const float*>(c), (int)ldc, (int64_t)stride_c,
                reinterpret_cast<float*>(d), (int)ldd, (int64_t)stride_d,
                M_row, N_row, (int)k, af, bf);
            st.hits_fp16_f32.fetch_add(1, std::memory_order_relaxed);
            st.total_gflops.fetch_add(gflop, std::memory_order_relaxed);
            return true;
        }

        if (d_type == rocblas_datatype_f16_r && (bf == 0.0f || c_type == rocblas_datatype_f16_r)) {
            hipLaunchKernelGGL(
                k2v2_wmma_bk32_general_fp16<_Float16>, grid, block, 0, stream,
                reinterpret_cast<const _Float16*>(b), (int64_t)stride_b,
                reinterpret_cast<const _Float16*>(a), (int64_t)stride_a,
                reinterpret_cast<const _Float16*>(c), (int)ldc, (int64_t)stride_c,
                reinterpret_cast<_Float16*>(d), (int)ldd, (int64_t)stride_d,
                M_row, N_row, (int)k, af, bf);
            st.hits_fp16_f16.fetch_add(1, std::memory_order_relaxed);
            st.total_gflops.fetch_add(gflop, std::memory_order_relaxed);
            return true;
        }
    }

    if (a_type == rocblas_datatype_i8_r &&
        compute_type == rocblas_datatype_i32_r &&
        d_type == rocblas_datatype_i32_r &&
        (*reinterpret_cast<const int32_t*>(beta) == 0 || c_type == rocblas_datatype_i32_r)) {
        const int32_t ai = *reinterpret_cast<const int32_t*>(alpha);
        const int32_t bi = *reinterpret_cast<const int32_t*>(beta);
        hipLaunchKernelGGL(
            k3_wmma_bk32_general_int8, grid, block, 0, stream,
            reinterpret_cast<const int8_t*>(b), (int64_t)stride_b,
            reinterpret_cast<const int8_t*>(a), (int64_t)stride_a,
            reinterpret_cast<const int32_t*>(c), (int)ldc, (int64_t)stride_c,
            reinterpret_cast<int32_t*>(d), (int)ldd, (int64_t)stride_d,
            M_row, N_row, (int)k, ai, bi);
        st.hits_int8.fetch_add(1, std::memory_order_relaxed);
        st.total_gflops.fetch_add(gflop, std::memory_order_relaxed);
        return true;
    }

    return false;
}

} // namespace

extern "C" __attribute__((visibility("default")))
rocblas_status rocblas_gemm_ex(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       a,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    const void*       b,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    const void*       beta,
    const void*       c,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    void*             d,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    int32_t           solution_index,
    uint32_t          flags)
{
    auto& st = get_state();
    if (try_dispatch_wmma(st, handle, transA, transB, m, n, k, alpha,
                          a, a_type, lda, 0,
                          b, b_type, ldb, 0,
                          beta,
                          c, c_type, ldc, 0,
                          d, d_type, ldd, 0,
                          1, compute_type)) {
        return rocblas_status_success;
    }
    st.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return st.orig_gemm_ex(handle, transA, transB, m, n, k, alpha,
                           a, a_type, lda, b, b_type, ldb, beta,
                           c, c_type, ldc, d, d_type, ldd,
                           compute_type, algo, solution_index, flags);
}

extern "C" __attribute__((visibility("default")))
rocblas_status rocblas_gemm_strided_batched_ex(
    rocblas_handle    handle,
    rocblas_operation transA,
    rocblas_operation transB,
    rocblas_int       m,
    rocblas_int       n,
    rocblas_int       k,
    const void*       alpha,
    const void*       a,
    rocblas_datatype  a_type,
    rocblas_int       lda,
    rocblas_stride    stride_a,
    const void*       b,
    rocblas_datatype  b_type,
    rocblas_int       ldb,
    rocblas_stride    stride_b,
    const void*       beta,
    const void*       c,
    rocblas_datatype  c_type,
    rocblas_int       ldc,
    rocblas_stride    stride_c,
    void*             d,
    rocblas_datatype  d_type,
    rocblas_int       ldd,
    rocblas_stride    stride_d,
    rocblas_int       batch_count,
    rocblas_datatype  compute_type,
    rocblas_gemm_algo algo,
    int32_t           solution_index,
    uint32_t          flags)
{
    auto& st = get_state();
    if (try_dispatch_wmma(st, handle, transA, transB, m, n, k, alpha,
                          a, a_type, lda, stride_a,
                          b, b_type, ldb, stride_b,
                          beta,
                          c, c_type, ldc, stride_c,
                          d, d_type, ldd, stride_d,
                          batch_count, compute_type)) {
        return rocblas_status_success;
    }
    st.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return st.orig_gemm_sb_ex(handle, transA, transB, m, n, k, alpha,
                              a, a_type, lda, stride_a,
                              b, b_type, ldb, stride_b,
                              beta,
                              c, c_type, ldc, stride_c,
                              d, d_type, ldd, stride_d,
                              batch_count, compute_type, algo, solution_index, flags);
}
