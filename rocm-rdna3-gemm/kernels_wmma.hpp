#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

// RDNA 3 (gfx1103) Wave32 WMMA vector types
using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float    __attribute__((ext_vector_type(8)));
using int4_v   = int      __attribute__((ext_vector_type(4)));
using int8_v   = int      __attribute__((ext_vector_type(8)));

// All GEMM kernels compute: D[M, N] = A[M, K] * B[N, K]^T  (row-major NT layout, standard for LLM linear layers)
// A is [M, K], B is [N, K], D is [M, N].

// ============================================================================
// K0: Baseline LDS Tiled FP16 -> FP32 (No WMMA, scalar FMA)
// 32x32 block tile, 16x16 threads (each thread computes 2x2 outputs)
// ============================================================================
__global__ void k0_lds_fp16(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    float* __restrict__ D,
    int /*M*/, int N, int K)
{
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ _Float16 As[BM][BK + 4];
    __shared__ _Float16 Bs[BN][BK + 4];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx; // 0..255

    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;

    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Each of 256 threads loads 2 elements of A (32*16 = 512) and 2 of B (32*16 = 512)
        int a_r0 = tid / 8;        // 0..31
        int a_c0 = (tid & 7) * 2;  // 0,2,...,14
        As[a_r0][a_c0]     = A[(row0 + a_r0) * K + k0 + a_c0];
        As[a_r0][a_c0 + 1] = A[(row0 + a_r0) * K + k0 + a_c0 + 1];

        Bs[a_r0][a_c0]     = B[(col0 + a_r0) * K + k0 + a_c0];
        Bs[a_r0][a_c0 + 1] = B[(col0 + a_r0) * K + k0 + a_c0 + 1];

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a0 = (float)As[ty * 2 + 0][k];
            float a1 = (float)As[ty * 2 + 1][k];
            float b0 = (float)Bs[tx * 2 + 0][k];
            float b1 = (float)Bs[tx * 2 + 1][k];
            acc[0][0] = __builtin_fmaf(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_fmaf(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_fmaf(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_fmaf(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    int r = row0 + ty * 2;
    int c = col0 + tx * 2;
    D[(r + 0) * N + (c + 0)] = acc[0][0];
    D[(r + 0) * N + (c + 1)] = acc[0][1];
    D[(r + 1) * N + (c + 0)] = acc[1][0];
    D[(r + 1) * N + (c + 1)] = acc[1][1];
}

// ============================================================================
// K1: Basic WMMA 16x16x16 FP16 -> FP32 (1 Wave32 per 16x16 tile, 4 waves/block = 32x32)
// ============================================================================
__global__ void k1_wmma_basic_fp16(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    float* __restrict__ D,
    int /*M*/, int N, int K)
{
    constexpr int BM = 32, BN = 32, BK = 16;
    constexpr int LDS_STRIDE = 24; // 16 + 8 halfs = 48 bytes (bank-conflict-free ds_load_b128)
    __shared__ alignas(16) _Float16 As[BM][LDS_STRIDE];
    __shared__ alignas(16) _Float16 Bs[BN][LDS_STRIDE];

    int tid = threadIdx.x; // 0..127 (4 waves)
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;
    int wy = wid >> 1;     // 0..1
    int wx = wid & 1;      // 0..1

    int row0 = blockIdx.y * BM;
    int col0 = blockIdx.x * BN;

    float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // 128 threads load 32x16 = 512 halfs = 64 uint4 (first 64 threads load A, next 64 load B)
        if (tid < 64) {
            int r = tid >> 1;
            int c8 = (tid & 1) * 8;
            *reinterpret_cast<uint4*>(&As[r][c8]) =
                *reinterpret_cast<const uint4*>(&A[(row0 + r) * K + k0 + c8]);
        } else {
            int t = tid - 64;
            int r = t >> 1;
            int c8 = (t & 1) * 8;
            *reinterpret_cast<uint4*>(&Bs[r][c8]) =
                *reinterpret_cast<const uint4*>(&B[(col0 + r) * K + k0 + c8]);
        }
        __syncthreads();

        int lr = lane & 15;
        half16_t a_frag, b_frag;
        *reinterpret_cast<uint4*>(&a_frag)     = *reinterpret_cast<const uint4*>(&As[wy * 16 + lr][0]);
        *(reinterpret_cast<uint4*>(&a_frag)+1) = *reinterpret_cast<const uint4*>(&As[wy * 16 + lr][8]);
        *reinterpret_cast<uint4*>(&b_frag)     = *reinterpret_cast<const uint4*>(&Bs[wx * 16 + lr][0]);
        *(reinterpret_cast<uint4*>(&b_frag)+1) = *reinterpret_cast<const uint4*>(&Bs[wx * 16 + lr][8]);

        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
        __syncthreads();
    }

    int c_col = col0 + wx * 16 + (lane & 15);
    int half_w = lane >> 4;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c_row = row0 + wy * 16 + i * 2 + half_w;
        D[c_row * N + c_col] = acc[i];
    }
}

// ============================================================================
// K2: Optimized WMMA FP16 -> FP32
// - 128x128 Block Tile, 8 Wave32s (256 threads/block), 4x2 Wave grid
// - Each wave computes 2x4 = 8 WMMA tiles (32x64 per wave -> 64 acc VGPRs)
// - Double-buffered LDS (2 stages x BK=16) overlapping global_load_b128 with WMMA
// - Bank-conflict-free LDS stride (24 halfs = 48B)
// - L2 cache block swizzling (8-wide super-columns)
// ============================================================================
__global__ __launch_bounds__(256, 2) void k2_wmma_opt_fp16(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    float* __restrict__ D,
    int M, int N, int K)
{
    constexpr int BM = 128, BN = 128, BK = 16;
    constexpr int LDS_STRIDE = 24; // 48B per row -> 0 bank conflicts on ds_load_b128

    __shared__ alignas(16) _Float16 As[2][BM][LDS_STRIDE];
    __shared__ alignas(16) _Float16 Bs[2][BN][LDS_STRIDE];

    // L2 cache swizzle (group 8 block rows together to reuse B tiles in L2)
    int num_bx = N / BN;
    int num_by = M / BM;
    int bid = blockIdx.y * num_bx + blockIdx.x;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * num_bx;
    int gid = bid / group_size;
    int first_m = gid * GROUP_M;
    int gm = (first_m + GROUP_M <= num_by) ? GROUP_M : (num_by - first_m);
    int by = first_m + ((bid % group_size) % gm);
    int bx = (bid % group_size) / gm;

    int row0 = by * BM;
    int col0 = bx * BN;

    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;
    int wy = wid >> 1;     // 0..3 (each covers 32 rows = 2 WMMA)
    int wx = wid & 1;      // 0..1 (each covers 64 cols = 4 WMMA)
    int lr = lane & 15;

    // 256 threads load 128x16 = 2048 halfs = 256 uint4 for A and 256 uint4 for B
    // 1 uint4 of A + 1 uint4 of B per thread!
    int g_row = tid >> 1;      // 0..127
    int g_col = (tid & 1) * 8; // 0 or 8

    const _Float16* A_ptr = A + (row0 + g_row) * K + g_col;
    const _Float16* B_ptr = B + (col0 + g_row) * K + g_col;

    // Prologue: load stage 0 into LDS[0]
    *reinterpret_cast<uint4*>(&As[0][g_row][g_col]) = *reinterpret_cast<const uint4*>(A_ptr);
    *reinterpret_cast<uint4*>(&Bs[0][g_row][g_col]) = *reinterpret_cast<const uint4*>(B_ptr);
    A_ptr += BK;
    B_ptr += BK;
    __syncthreads();

    float8_t acc[2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int stage = 0;
    int num_k = K / BK;

    for (int ki = 0; ki < num_k; ++ki) {
        uint4 a_next, b_next;
        if (ki + 1 < num_k) {
            a_next = *reinterpret_cast<const uint4*>(A_ptr);
            b_next = *reinterpret_cast<const uint4*>(B_ptr);
            A_ptr += BK;
            B_ptr += BK;
        }

        half16_t a_frag[2];
        half16_t b_frag[4];

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const _Float16* p = &As[stage][wy * 32 + m * 16 + lr][0];
            *reinterpret_cast<uint4*>(&a_frag[m])     = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&a_frag[m])+1) = *reinterpret_cast<const uint4*>(p + 8);
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const _Float16* p = &Bs[stage][wx * 64 + n * 16 + lr][0];
            *reinterpret_cast<uint4*>(&b_frag[n])     = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&b_frag[n])+1) = *reinterpret_cast<const uint4*>(p + 8);
        }

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag[m], b_frag[n], acc[m][n]);
            }
        }

        if (ki + 1 < num_k) {
            int next_stage = stage ^ 1;
            *reinterpret_cast<uint4*>(&As[next_stage][g_row][g_col]) = a_next;
            *reinterpret_cast<uint4*>(&Bs[next_stage][g_row][g_col]) = b_next;
            __syncthreads();
            stage = next_stage;
        }
    }

    int half_w = lane >> 4;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int base_r = row0 + wy * 32 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c_col = col0 + wx * 64 + n * 16 + lr;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                D[(base_r + i * 2) * N + c_col] = acc[m][n][i];
            }
        }
    }
}

// ============================================================================
// K2v2: High-Throughput WMMA FP16 -> FP32 (BK=32, 8 Waves, 2x4 WMMA/wave, Double-Buffered)
// - Cuts __syncthreads() barriers in half vs K2 (BK=32 -> 2x K-substeps per barrier)
// - Pipelines ks=0 / ks=1 LDS loads with WMMA compute
// - 40 KiB LDS per block (128x40 halfs x 2 matrices x 2 stages), stride=80B (0 bank conflicts)
// ============================================================================
__global__ __launch_bounds__(256, 2) void k2v2_wmma_bk32_2x4_fp16(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    float* __restrict__ D,
    int M, int N, int K)
{
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int LDS_STRIDE = 40; // 32 + 8 halfs = 80B = 20 dwords -> 0 bank conflicts on ds_load_b128

    __shared__ alignas(16) _Float16 As[2][BM][LDS_STRIDE];
    __shared__ alignas(16) _Float16 Bs[2][BN][LDS_STRIDE];

    // L2 cache swizzle (8-wide super-columns)
    int num_bx = N / BN;
    int num_by = M / BM;
    int bid = blockIdx.y * num_bx + blockIdx.x;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * num_bx;
    int gid = bid / group_size;
    int first_m = gid * GROUP_M;
    int gm = (first_m + GROUP_M <= num_by) ? GROUP_M : (num_by - first_m);
    int by = first_m + ((bid % group_size) % gm);
    int bx = (bid % group_size) / gm;

    int row0 = by * BM;
    int col0 = bx * BN;

    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;
    int wy = wid >> 1;     // 0..3
    int wx = wid & 1;      // 0..1
    int lr = lane & 15;

    // 256 threads load 128x32 = 4096 halfs = 512 uint4 for A (2 uint4/thread) and 512 uint4 for B
    int g_row = tid >> 2;        // 0..63
    int g_col = (tid & 3) * 8;   // 0, 8, 16, 24

    const _Float16* A_ptr0 = A + (row0 + g_row)      * K + g_col;
    const _Float16* A_ptr1 = A + (row0 + g_row + 64) * K + g_col;
    const _Float16* B_ptr0 = B + (col0 + g_row)      * K + g_col;
    const _Float16* B_ptr1 = B + (col0 + g_row + 64) * K + g_col;

    // Prologue: stage 0
    *reinterpret_cast<uint4*>(&As[0][g_row][g_col])      = *reinterpret_cast<const uint4*>(A_ptr0);
    *reinterpret_cast<uint4*>(&As[0][g_row + 64][g_col]) = *reinterpret_cast<const uint4*>(A_ptr1);
    *reinterpret_cast<uint4*>(&Bs[0][g_row][g_col])      = *reinterpret_cast<const uint4*>(B_ptr0);
    *reinterpret_cast<uint4*>(&Bs[0][g_row + 64][g_col]) = *reinterpret_cast<const uint4*>(B_ptr1);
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
    int num_k = K / BK;

    for (int ki = 0; ki < num_k; ++ki) {
        uint4 a0_next, a1_next, b0_next, b1_next;
        if (ki + 1 < num_k) {
            a0_next = *reinterpret_cast<const uint4*>(A_ptr0);
            a1_next = *reinterpret_cast<const uint4*>(A_ptr1);
            b0_next = *reinterpret_cast<const uint4*>(B_ptr0);
            b1_next = *reinterpret_cast<const uint4*>(B_ptr1);
            A_ptr0 += BK; A_ptr1 += BK;
            B_ptr0 += BK; B_ptr1 += BK;
        }

        // Load ks=0 fragments from LDS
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

        // Compute ks=0 WMMA
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0[m], b0[n], acc[m][n]);

        // Load ks=1 fragments from LDS (offset +16 halfs)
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

        // Compute ks=1 WMMA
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

    int half_w = lane >> 4;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int base_r = row0 + wy * 32 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c_col = col0 + wx * 64 + n * 16 + lr;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                D[(base_r + i * 2) * N + c_col] = acc[m][n][i];
            }
        }
    }
}

// ============================================================================
// K2v3: High-Arithmetic-Intensity WMMA FP16 -> FP32 (BK=32, 4 Waves, 4x4 WMMA/wave)
// - 128x128 Block Tile, 4 waves (128 threads/block -> 1 wave per SIMD32, 3 blocks/WGP)
// - 4x4 = 16 WMMA per K-substep (32 WMMA per barrier!) -> 2.0 WMMA per LDS fragment
// - Streaming A fragments (1 a_frag reused across 4 b_frags) to minimize VGPR pressure
// ============================================================================
__global__ __launch_bounds__(128, 3) void k2v3_wmma_bk32_4x4_fp16(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    float* __restrict__ D,
    int M, int N, int K)
{
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int LDS_STRIDE = 40; // 80B -> 0 bank conflicts

    __shared__ alignas(16) _Float16 As[2][BM][LDS_STRIDE];
    __shared__ alignas(16) _Float16 Bs[2][BN][LDS_STRIDE];

    int num_bx = N / BN;
    int num_by = M / BM;
    int bid = blockIdx.y * num_bx + blockIdx.x;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * num_bx;
    int gid = bid / group_size;
    int first_m = gid * GROUP_M;
    int gm = (first_m + GROUP_M <= num_by) ? GROUP_M : (num_by - first_m);
    int by = first_m + ((bid % group_size) % gm);
    int bx = (bid % group_size) / gm;

    int row0 = by * BM;
    int col0 = bx * BN;

    int tid = threadIdx.x; // 0..127 (4 waves)
    int wid = tid >> 5;    // 0..3
    int lane = tid & 31;
    int wy = wid >> 1;     // 0..1 (64 rows = 4 WMMA)
    int wx = wid & 1;      // 0..1 (64 cols = 4 WMMA)
    int lr = lane & 15;

    // 128 threads load 128x32 = 512 uint4 (4 uint4 per thread for A, 4 uint4 for B)
    int g_row = tid >> 2;      // 0..31
    int g_col = (tid & 3) * 8; // 0, 8, 16, 24

    const _Float16* A_ptr = A + (row0 + g_row) * K + g_col;
    const _Float16* B_ptr = B + (col0 + g_row) * K + g_col;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        *reinterpret_cast<uint4*>(&As[0][g_row + s * 32][g_col]) = *reinterpret_cast<const uint4*>(A_ptr + s * 32 * K);
        *reinterpret_cast<uint4*>(&Bs[0][g_row + s * 32][g_col]) = *reinterpret_cast<const uint4*>(B_ptr + s * 32 * K);
    }
    A_ptr += BK;
    B_ptr += BK;
    __syncthreads();

    float8_t acc[4][4];
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int stage = 0;
    int num_k = K / BK;

    for (int ki = 0; ki < num_k; ++ki) {
        uint4 a_next[4], b_next[4];
        if (ki + 1 < num_k) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                a_next[s] = *reinterpret_cast<const uint4*>(A_ptr + s * 32 * K);
                b_next[s] = *reinterpret_cast<const uint4*>(B_ptr + s * 32 * K);
            }
            A_ptr += BK;
            B_ptr += BK;
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            half16_t b_frag[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const _Float16* p = &Bs[stage][wx * 64 + n * 16 + lr][koff];
                *reinterpret_cast<uint4*>(&b_frag[n])     = *reinterpret_cast<const uint4*>(p);
                *(reinterpret_cast<uint4*>(&b_frag[n])+1) = *reinterpret_cast<const uint4*>(p + 8);
            }

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                half16_t a_frag;
                const _Float16* p = &As[stage][wy * 64 + m * 16 + lr][koff];
                *reinterpret_cast<uint4*>(&a_frag)     = *reinterpret_cast<const uint4*>(p);
                *(reinterpret_cast<uint4*>(&a_frag)+1) = *reinterpret_cast<const uint4*>(p + 8);

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag[n], acc[m][n]);
                }
            }
        }

        if (ki + 1 < num_k) {
            int next_stage = stage ^ 1;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                *reinterpret_cast<uint4*>(&As[next_stage][g_row + s * 32][g_col]) = a_next[s];
                *reinterpret_cast<uint4*>(&Bs[next_stage][g_row + s * 32][g_col]) = b_next[s];
            }
            __syncthreads();
            stage = next_stage;
        }
    }

    int half_w = lane >> 4;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int base_r = row0 + wy * 64 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c_col = col0 + wx * 64 + n * 16 + lr;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                D[(base_r + i * 2) * N + c_col] = acc[m][n][i];
            }
        }
    }
}

// ============================================================================
// K3: Optimized WMMA INT8 -> INT32 (v_wmma_i32_16x16x16_iu8)
// - 128x128 Block Tile, BK=32 (2x WMMA per K-tile), Double-Buffered LDS
// - Single ds_load_b128 per 16x16 fragment!
// ============================================================================
__global__ __launch_bounds__(256, 2) void k3_wmma_opt_int8(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int32_t* __restrict__ D,
    int M, int N, int K)
{
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int LDS_STRIDE = 48; // 32 + 16 bytes = 48B (bank-conflict-free ds_load_b128)

    __shared__ alignas(16) int8_t As[2][BM][LDS_STRIDE];
    __shared__ alignas(16) int8_t Bs[2][BN][LDS_STRIDE];

    int num_bx = N / BN;
    int num_by = M / BM;
    int bid = blockIdx.y * num_bx + blockIdx.x;
    constexpr int GROUP_M = 8;
    int group_size = GROUP_M * num_bx;
    int gid = bid / group_size;
    int first_m = gid * GROUP_M;
    int gm = (first_m + GROUP_M <= num_by) ? GROUP_M : (num_by - first_m);
    int by = first_m + ((bid % group_size) % gm);
    int bx = (bid % group_size) / gm;

    int row0 = by * BM;
    int col0 = bx * BN;

    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7
    int lane = tid & 31;
    int wy = wid >> 1;     // 0..3
    int wx = wid & 1;      // 0..1
    int lr = lane & 15;

    // 256 threads load 128x32 = 4096 bytes = 256 uint4 for A and 256 uint4 for B
    int g_row = tid >> 1;       // 0..127
    int g_col = (tid & 1) * 16; // 0 or 16

    const int8_t* A_ptr = A + (row0 + g_row) * K + g_col;
    const int8_t* B_ptr = B + (col0 + g_row) * K + g_col;

    *reinterpret_cast<uint4*>(&As[0][g_row][g_col]) = *reinterpret_cast<const uint4*>(A_ptr);
    *reinterpret_cast<uint4*>(&Bs[0][g_row][g_col]) = *reinterpret_cast<const uint4*>(B_ptr);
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
    int num_k = K / BK;

    for (int ki = 0; ki < num_k; ++ki) {
        uint4 a_next, b_next;
        if (ki + 1 < num_k) {
            a_next = *reinterpret_cast<const uint4*>(A_ptr);
            b_next = *reinterpret_cast<const uint4*>(B_ptr);
            A_ptr += BK;
            B_ptr += BK;
        }

        // Two K-substeps of 16 bytes each
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            int4_v a_frag[2];
            int4_v b_frag[4];

            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                a_frag[m] = *reinterpret_cast<const int4_v*>(&As[stage][wy * 32 + m * 16 + lr][koff]);
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                b_frag[n] = *reinterpret_cast<const int4_v*>(&Bs[stage][wx * 64 + n * 16 + lr][koff]);
            }

            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    acc[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[m], true, b_frag[n], acc[m][n], false);
                }
            }
        }

        if (ki + 1 < num_k) {
            int next_stage = stage ^ 1;
            *reinterpret_cast<uint4*>(&As[next_stage][g_row][g_col]) = a_next;
            *reinterpret_cast<uint4*>(&Bs[next_stage][g_row][g_col]) = b_next;
            __syncthreads();
            stage = next_stage;
        }
    }

    int half_w = lane >> 4;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        int base_r = row0 + wy * 32 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c_col = col0 + wx * 64 + n * 16 + lr;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                D[(base_r + i * 2) * N + c_col] = acc[m][n][i];
            }
        }
    }
}

// ============================================================================
// K4: RDNA 3 Wave32 Dual-Issue (VOPD v_dual_fmac_f32) vs Single-Issue Microbench
// ============================================================================
__global__ void k4_single_issue_fmac(float* __restrict__ out, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a0 = 1.000001f + (idx & 7) * 1e-6f;
    float a1 = 1.000002f, a2 = 1.000003f, a3 = 1.000004f;
    float x = 0.999999f, y = 1.000001f;

    // Force single-issue v_fmac_f32 via inline asm (no VOPD pairing)
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "v_fmac_f32 %0, %4, %5\n\t"
            "v_fmac_f32 %1, %4, %5\n\t"
            "v_fmac_f32 %2, %4, %5\n\t"
            "v_fmac_f32 %3, %4, %5\n\t"
            "v_fmac_f32 %0, %5, %4\n\t"
            "v_fmac_f32 %1, %5, %4\n\t"
            "v_fmac_f32 %2, %5, %4\n\t"
            "v_fmac_f32 %3, %5, %4\n\t"
            : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3)
            : "v"(x), "v"(y)
        );
    }
    if (idx < 64) out[idx] = a0 + a1 + a2 + a3;
}

__global__ void k4_dual_issue_fmac(float* __restrict__ out, int iters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Pin VGPRs so VOPD constraints hold:
    // - dstX (even) & dstY (odd): (v0,v1), (v2,v3), (v4,v5), (v6,v7)
    // - src0X & src0Y in different VGPR banks (mod 4): v8 (bank 0) vs v9 (bank 1)
    // - src1X & src1Y in different VGPR banks (mod 4): v10 (bank 2) vs v11 (bank 3)
    register float a0 asm("v0") = 1.000001f + (idx & 7) * 1e-6f;
    register float b0 asm("v1") = 1.000005f;
    register float a1 asm("v2") = 1.000002f;
    register float b1 asm("v3") = 1.000006f;
    register float a2 asm("v4") = 1.000003f;
    register float b2 asm("v5") = 1.000007f;
    register float a3 asm("v6") = 1.000004f;
    register float b3 asm("v7") = 1.000008f;
    register float x0 asm("v8")  = 0.999999f;
    register float x1 asm("v9")  = 0.999998f;
    register float y0 asm("v10") = 1.000001f;
    register float y1 asm("v11") = 1.000002f;

    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "v_dual_fmac_f32 %0, %8, %10 :: v_dual_fmac_f32 %1, %9, %11\n\t"
            "v_dual_fmac_f32 %2, %8, %10 :: v_dual_fmac_f32 %3, %9, %11\n\t"
            "v_dual_fmac_f32 %4, %8, %10 :: v_dual_fmac_f32 %5, %9, %11\n\t"
            "v_dual_fmac_f32 %6, %8, %10 :: v_dual_fmac_f32 %7, %9, %11\n\t"
            : "+v"(a0), "+v"(b0), "+v"(a1), "+v"(b1),
              "+v"(a2), "+v"(b2), "+v"(a3), "+v"(b3)
            : "v"(x0), "v"(x1), "v"(y0), "v"(y1)
        );
    }
    if (idx < 64) out[idx] = a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
}
