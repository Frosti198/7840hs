#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float    __attribute__((ext_vector_type(8)));
using int4_v   = int      __attribute__((ext_vector_type(4)));
using int8_v   = int      __attribute__((ext_vector_type(8)));

// General bounds-checked, batched, alpha/beta FP16 -> (FP32 or FP16) WMMA kernel
// Row-major: D[M, N] = alpha * (A[M, K] * B[N, K]^T) + beta * C[M, N]
// Requires K % 32 == 0, contiguous rows for A (stride K) and B (stride K).
// M and N can be arbitrary positive integers.
template <typename OutT>
__global__ __launch_bounds__(256, 2) void k2v2_wmma_bk32_general_fp16(
    const _Float16* __restrict__ A_base, int64_t stride_a,
    const _Float16* __restrict__ B_base, int64_t stride_b,
    const OutT*     __restrict__ C_base, int ldc, int64_t stride_c,
    OutT*           __restrict__ D_base, int ldd, int64_t stride_d,
    int M, int N, int K,
    float alpha, float beta)
{
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int LDS_STRIDE = 40; // 80B -> 0 bank conflicts on ds_load_b128

    __shared__ alignas(16) _Float16 As[2][BM][LDS_STRIDE];
    __shared__ alignas(16) _Float16 Bs[2][BN][LDS_STRIDE];

    const int bz = blockIdx.z;
    const _Float16* A = A_base + bz * stride_a;
    const _Float16* B = B_base + bz * stride_b;
    const OutT*     C = C_base ? (C_base + bz * stride_c) : nullptr;
    OutT*           D = D_base + bz * stride_d;

    // L2 cache swizzle (8-wide super-columns)
    const int num_bx = gridDim.x;
    const int num_by = gridDim.y;
    const int bid = blockIdx.y * num_bx + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * num_bx;
    const int gid = bid / group_size;
    const int first_m = gid * GROUP_M;
    const int gm = (first_m + GROUP_M <= num_by) ? GROUP_M : (num_by - first_m);
    const int by = first_m + ((bid % group_size) % gm);
    const int bx = (bid % group_size) / gm;

    const int row0 = by * BM;
    const int col0 = bx * BN;

    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy = wid >> 1;     // 0..3
    const int wx = wid & 1;      // 0..1
    const int lr = lane & 15;

    const int g_row = tid >> 2;      // 0..63
    const int g_col = (tid & 3) * 8; // 0, 8, 16, 24

    const int ar0 = row0 + g_row;
    const int ar1 = ar0 + 64;
    const int br0 = col0 + g_row;
    const int br1 = br0 + 64;

    const bool a0_ok = (ar0 < M);
    const bool a1_ok = (ar1 < M);
    const bool b0_ok = (br0 < N);
    const bool b1_ok = (br1 < N);

    const _Float16* A_ptr0 = A + (int64_t)(a0_ok ? ar0 : 0) * K + g_col;
    const _Float16* A_ptr1 = A + (int64_t)(a1_ok ? ar1 : 0) * K + g_col;
    const _Float16* B_ptr0 = B + (int64_t)(b0_ok ? br0 : 0) * K + g_col;
    const _Float16* B_ptr1 = B + (int64_t)(b1_ok ? br1 : 0) * K + g_col;

    const uint4 zero4 = {0u, 0u, 0u, 0u};

    // Prologue: load stage 0
    *reinterpret_cast<uint4*>(&As[0][g_row][g_col])      = a0_ok ? *reinterpret_cast<const uint4*>(A_ptr0) : zero4;
    *reinterpret_cast<uint4*>(&As[0][g_row + 64][g_col]) = a1_ok ? *reinterpret_cast<const uint4*>(A_ptr1) : zero4;
    *reinterpret_cast<uint4*>(&Bs[0][g_row][g_col])      = b0_ok ? *reinterpret_cast<const uint4*>(B_ptr0) : zero4;
    *reinterpret_cast<uint4*>(&Bs[0][g_row + 64][g_col]) = b1_ok ? *reinterpret_cast<const uint4*>(B_ptr1) : zero4;
    A_ptr0 += BK; A_ptr1 += BK;
    B_ptr0 += BK; B_ptr1 += BK;
    __syncthreads();

    float8_t acc[2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int stage = 0;
    const int num_k = K / BK;

    for (int ki = 0; ki < num_k; ++ki) {
        uint4 a0_next, a1_next, b0_next, b1_next;
        if (ki + 1 < num_k) {
            a0_next = a0_ok ? *reinterpret_cast<const uint4*>(A_ptr0) : zero4;
            a1_next = a1_ok ? *reinterpret_cast<const uint4*>(A_ptr1) : zero4;
            b0_next = b0_ok ? *reinterpret_cast<const uint4*>(B_ptr0) : zero4;
            b1_next = b1_ok ? *reinterpret_cast<const uint4*>(B_ptr1) : zero4;
            A_ptr0 += BK; A_ptr1 += BK;
            B_ptr0 += BK; B_ptr1 += BK;
        }

        // ks = 0
        half16_t a0[2], b0[4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const _Float16* p = &As[stage][wy * 32 + m * 16 + lr][0];
            *reinterpret_cast<uint4*>(&a0[m])     = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&a0[m])+1) = *reinterpret_cast<const uint4*>(p + 8);
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const _Float16* p = &Bs[stage][wx * 64 + n * 16 + lr][0];
            *reinterpret_cast<uint4*>(&b0[n])     = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&b0[n])+1) = *reinterpret_cast<const uint4*>(p + 8);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[m], b0[n], acc[m][n]);

        // ks = 1
        half16_t a1[2], b1[4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const _Float16* p = &As[stage][wy * 32 + m * 16 + lr][16];
            *reinterpret_cast<uint4*>(&a1[m])     = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&a1[m])+1) = *reinterpret_cast<const uint4*>(p + 8);
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const _Float16* p = &Bs[stage][wx * 64 + n * 16 + lr][16];
            *reinterpret_cast<uint4*>(&b1[n])     = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&b1[n])+1) = *reinterpret_cast<const uint4*>(p + 8);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1[m], b1[n], acc[m][n]);

        if (ki + 1 < num_k) {
            int next_stage = stage ^ 1;
            *reinterpret_cast<uint4*>(&As[next_stage][g_row][g_col])      = a0_next;
            *reinterpret_cast<uint4*>(&As[next_stage][g_row + 64][g_col]) = a1_next;
            *reinterpret_cast<uint4*>(&Bs[next_stage][g_row][g_col])      = b0_next;
            *reinterpret_cast<uint4*>(&Bs[next_stage][g_row + 64][g_col]) = b1_next;
            __syncthreads();
            stage = next_stage;
        }
    }

    const int half_w = lane >> 4;
    const bool has_beta = (beta != 0.0f) && (C != nullptr);

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int base_r = row0 + wy * 32 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c_col = col0 + wx * 64 + n * 16 + lr;
            if (c_col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = base_r + i * 2;
                    if (r < M) {
                        float val = alpha * acc[m][n][i];
                        if (has_beta) {
                            val += beta * static_cast<float>(C[(int64_t)r * ldc + c_col]);
                        }
                        D[(int64_t)r * ldd + c_col] = static_cast<OutT>(val);
                    }
                }
            }
        }
    }
}

// General bounds-checked, batched, alpha/beta INT8 -> INT32 WMMA kernel
__global__ __launch_bounds__(256, 2) void k3_wmma_bk32_general_int8(
    const int8_t*  __restrict__ A_base, int64_t stride_a,
    const int8_t*  __restrict__ B_base, int64_t stride_b,
    const int32_t* __restrict__ C_base, int ldc, int64_t stride_c,
    int32_t*       __restrict__ D_base, int ldd, int64_t stride_d,
    int M, int N, int K,
    int32_t alpha, int32_t beta)
{
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int LDS_STRIDE = 48; // 32 + 16B = 48B -> 0 bank conflicts

    __shared__ alignas(16) int8_t As[2][BM][LDS_STRIDE];
    __shared__ alignas(16) int8_t Bs[2][BN][LDS_STRIDE];

    const int bz = blockIdx.z;
    const int8_t*  A = A_base + bz * stride_a;
    const int8_t*  B = B_base + bz * stride_b;
    const int32_t* C = C_base ? (C_base + bz * stride_c) : nullptr;
    int32_t*       D = D_base + bz * stride_d;

    const int num_bx = gridDim.x;
    const int num_by = gridDim.y;
    const int bid = blockIdx.y * num_bx + blockIdx.x;
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * num_bx;
    const int gid = bid / group_size;
    const int first_m = gid * GROUP_M;
    const int gm = (first_m + GROUP_M <= num_by) ? GROUP_M : (num_by - first_m);
    const int by = first_m + ((bid % group_size) % gm);
    const int bx = (bid % group_size) / gm;

    const int row0 = by * BM;
    const int col0 = bx * BN;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wy = wid >> 1;
    const int wx = wid & 1;
    const int lr = lane & 15;

    const int g_row = tid >> 1;       // 0..127
    const int g_col = (tid & 1) * 16; // 0 or 16

    const int ar = row0 + g_row;
    const int br = col0 + g_row;
    const bool a_ok = (ar < M);
    const bool b_ok = (br < N);

    const int8_t* A_ptr = A + (int64_t)(a_ok ? ar : 0) * K + g_col;
    const int8_t* B_ptr = B + (int64_t)(b_ok ? br : 0) * K + g_col;
    const uint4 zero4 = {0u, 0u, 0u, 0u};

    *reinterpret_cast<uint4*>(&As[0][g_row][g_col]) = a_ok ? *reinterpret_cast<const uint4*>(A_ptr) : zero4;
    *reinterpret_cast<uint4*>(&Bs[0][g_row][g_col]) = b_ok ? *reinterpret_cast<const uint4*>(B_ptr) : zero4;
    A_ptr += BK;
    B_ptr += BK;
    __syncthreads();

    int8_v acc[2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n] = {0, 0, 0, 0, 0, 0, 0, 0};

    int stage = 0;
    const int num_k = K / BK;

    for (int ki = 0; ki < num_k; ++ki) {
        uint4 a_next, b_next;
        if (ki + 1 < num_k) {
            a_next = a_ok ? *reinterpret_cast<const uint4*>(A_ptr) : zero4;
            b_next = b_ok ? *reinterpret_cast<const uint4*>(B_ptr) : zero4;
            A_ptr += BK;
            B_ptr += BK;
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            int4_v a_frag[2], b_frag[4];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                a_frag[m] = *reinterpret_cast<const int4_v*>(&As[stage][wy * 32 + m * 16 + lr][koff]);
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                b_frag[n] = *reinterpret_cast<const int4_v*>(&Bs[stage][wx * 64 + n * 16 + lr][koff]);

            #pragma unroll
            for (int m = 0; m < 2; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    acc[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[m], true, b_frag[n], acc[m][n], false);
        }

        if (ki + 1 < num_k) {
            int next_stage = stage ^ 1;
            *reinterpret_cast<uint4*>(&As[next_stage][g_row][g_col]) = a_next;
            *reinterpret_cast<uint4*>(&Bs[next_stage][g_row][g_col]) = b_next;
            __syncthreads();
            stage = next_stage;
        }
    }

    const int half_w = lane >> 4;
    const bool has_beta = (beta != 0) && (C != nullptr);

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int base_r = row0 + wy * 32 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c_col = col0 + wx * 64 + n * 16 + lr;
            if (c_col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = base_r + i * 2;
                    if (r < M) {
                        int32_t val = alpha * acc[m][n][i];
                        if (has_beta) val += beta * C[(int64_t)r * ldc + c_col];
                        D[(int64_t)r * ldd + c_col] = val;
                    }
                }
            }
        }
    }
}
