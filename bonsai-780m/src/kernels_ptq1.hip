#include "kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace bonsai {

namespace {

using int4_v   = int   __attribute__((ext_vector_type(4)));
using int8_v   = int   __attribute__((ext_vector_type(8)));
using float8_t = float __attribute__((ext_vector_type(8)));

// Convert raw IEEE-754 binary16 stored in uint16_t to float
__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

// One base-3 trit step on 4 packed bytes (split into 16-bit lanes vlo, vhi).
// Returns 4 signed int8_t trits in {-1, 0, +1} packed into a uint32_t.
__device__ __forceinline__ uint32_t ptq1_trit_step_i8x4(uint32_t& vlo, uint32_t& vhi) {
    const uint32_t wlo = vlo * 3u;
    const uint32_t whi = vhi * 3u;
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    // Extract high byte of each 16-bit lane -> 4 unsigned digits in {0, 1, 2}
    const uint32_t raw = __builtin_amdgcn_perm(whi, wlo, 0x07050301u);
    // Exact bytewise (digit - 1) without cross-byte borrow: {0,1,2} -> {0xFF, 0x00, 0x01}
    return ((raw | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// One base-3 trit step returning 4 raw digits in {0, 1, 2} packed as int32_t
// (valid signed int8_t for v_dot4_i32_i8 / __builtin_amdgcn_sdot4; skips -1 bias!)
__device__ __forceinline__ int32_t ptq1_trit_step_u8x4(uint32_t& vlo, uint32_t& vhi) {
    const uint32_t wlo = vlo * 3u;
    const uint32_t whi = vhi * 3u;
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return static_cast<int32_t>(__builtin_amdgcn_perm(whi, wlo, 0x07050301u));
}

// Unpack 4 packed bytes into 16-bit lanes (b0, b1) and (b2, b3)
__device__ __forceinline__ void ptq1_split_lanes(uint32_t packed, uint32_t& vlo, uint32_t& vhi) {
    vlo = (packed & 0x000000FFu) | ((packed & 0x0000FF00u) << 8);
    vhi = ((packed >> 16) & 0x000000FFu) | ((packed >> 8) & 0x00FF0000u);
}

// RDNA 3 native 4x int8 dot product (unsigned {0,1,2} x signed int8 -> int32)
__device__ __forceinline__ int32_t rdna3_dp4a_us(int32_t a_u8x4, int32_t b_i8x4, int32_t c) {
    return __builtin_amdgcn_sudot4(false, a_u8x4, true, b_i8x4, c, false);
}

// Compute dot products of 2 PTQ1_0 blocks (bq0, bq1) with 4 Q8ActBlocks (xb[0..3])
// using RDNA 3 v_dot4_i32_iu8 (__builtin_amdgcn_sudot4) and exact isum correction.
__device__ __forceinline__ void ptq1_sdot4_block_pair(
    const block_ptq1_0* __restrict__ bq0,
    const block_ptq1_0* __restrict__ bq1,
    const Q8ActBlock* __restrict__ xb,
    float& total0,
    float& total1)
{
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(bq0);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(bq1);

    float   acc0 = 0.0f, acc1 = 0.0f;
    int32_t sumi0 = 0,   sumi1 = 0;

    auto fold = [&](int sub) {
        const float   dx = xb[sub].d;
        const int32_t is = xb[sub].isum;
        acc0 = __builtin_fmaf(dx, static_cast<float>(sumi0 - is), acc0);
        acc1 = __builtin_fmaf(dx, static_cast<float>(sumi1 - is), acc1);
        sumi0 = 0;
        sumi1 = 0;
    };

    // Part 1: qs[0..15] -> 4 groups x 5 steps -> elements 0..79
    uint32_t vlo0[4], vhi0[4], vlo1[4], vhi1[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        ptq1_split_lanes(p0[g], vlo0[g], vhi0[g]);
        ptq1_split_lanes(p1[g], vlo1[g], vhi1[g]);
    }

    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int sub = t >> 1;          // 0, 0, 1, 1, 2
        const int off = (t & 1) * 4;     // 0, 4, 0, 4, 0
        const int2 xlo = *reinterpret_cast<const int2*>(&xb[sub].qs[off + 0]);
        const int2 xhi = *reinterpret_cast<const int2*>(&xb[sub].qs[off + 2]);

        sumi0 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo0[0], vhi0[0]), xlo.x, sumi0);
        sumi0 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo0[1], vhi0[1]), xlo.y, sumi0);
        sumi0 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo0[2], vhi0[2]), xhi.x, sumi0);
        sumi0 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo0[3], vhi0[3]), xhi.y, sumi0);

        sumi1 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo1[0], vhi1[0]), xlo.x, sumi1);
        sumi1 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo1[1], vhi1[1]), xlo.y, sumi1);
        sumi1 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo1[2], vhi1[2]), xhi.x, sumi1);
        sumi1 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo1[3], vhi1[3]), xhi.y, sumi1);

        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    // Part 2: qs[16..23] -> 2 groups x 5 steps -> elements 80..119
    ptq1_split_lanes(p0[4], vlo0[0], vhi0[0]);
    ptq1_split_lanes(p0[5], vlo0[1], vhi0[1]);
    ptq1_split_lanes(p1[4], vlo1[0], vhi1[0]);
    ptq1_split_lanes(p1[5], vlo1[1], vhi1[1]);

    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int sub = (t < 2) ? 2 : 3;
        const int off = (t < 2) ? (4 + t * 2) : ((t - 2) * 2);
        const int2 x = *reinterpret_cast<const int2*>(&xb[sub].qs[off]);

        sumi0 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo0[0], vhi0[0]), x.x, sumi0);
        sumi0 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo0[1], vhi0[1]), x.y, sumi0);

        sumi1 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo1[0], vhi1[0]), x.x, sumi1);
        sumi1 = rdna3_dp4a_us(ptq1_trit_step_u8x4(vlo1[1], vhi1[1]), x.y, sumi1);

        if (t == 1) fold(2);
    }

    // Part 3: qh[0..1] + fp16 scale d -> elements 120..127
    const uint32_t w6_0 = p0[6];
    const uint32_t w6_1 = p1[6];
    const int2 xh = *reinterpret_cast<const int2*>(&xb[3].qs[6]);

    {
        uint32_t v = (w6_0 & 0x000000FFu) | ((w6_0 & 0x0000FF00u) << 8);
        uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
        uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
        int32_t q30 = static_cast<int32_t>(__builtin_amdgcn_perm(s1, s0, 0x07050301u));
        sumi0 = rdna3_dp4a_us(q30, xh.x, sumi0);

        uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
        uint32_t s3 = v * 3u;
        int32_t q31 = static_cast<int32_t>(__builtin_amdgcn_perm(s3, s2, 0x07050301u));
        sumi0 = rdna3_dp4a_us(q31, xh.y, sumi0);
    }
    {
        uint32_t v = (w6_1 & 0x000000FFu) | ((w6_1 & 0x0000FF00u) << 8);
        uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
        uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
        int32_t q30 = static_cast<int32_t>(__builtin_amdgcn_perm(s1, s0, 0x07050301u));
        sumi1 = rdna3_dp4a_us(q30, xh.x, sumi1);

        uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
        uint32_t s3 = v * 3u;
        int32_t q31 = static_cast<int32_t>(__builtin_amdgcn_perm(s3, s2, 0x07050301u));
        sumi1 = rdna3_dp4a_us(q31, xh.y, sumi1);
    }

    fold(3);

    total0 = __builtin_fmaf(fp16_bits_to_f32(static_cast<uint16_t>(w6_0 >> 16)), acc0, total0);
    total1 = __builtin_fmaf(fp16_bits_to_f32(static_cast<uint16_t>(w6_1 >> 16)), acc1, total1);
}

// Dot product of 4 signed int8_t trits (in {-1,0,+1}) with float4 x
__device__ __forceinline__ float dot_trit4_f4(uint32_t trits_i8x4, float4 x) {
    const float t0 = static_cast<float>(static_cast<int8_t>(trits_i8x4 & 0xFFu));
    const float t1 = static_cast<float>(static_cast<int8_t>((trits_i8x4 >> 8) & 0xFFu));
    const float t2 = static_cast<float>(static_cast<int8_t>((trits_i8x4 >> 16) & 0xFFu));
    const float t3 = static_cast<float>(static_cast<int8_t>((trits_i8x4 >> 24) & 0xFFu));
    float s = __builtin_fmaf(t0, x.x, 0.0f);
    s = __builtin_fmaf(t1, x.y, s);
    s = __builtin_fmaf(t2, x.z, s);
    s = __builtin_fmaf(t3, x.w, s);
    return s;
}

// ============================================================================
// 1. Reference PTQ1_0 Dequantize Kernel
// ============================================================================
__global__ void k_dequantize_ptq1_0(
    const block_ptq1_0* __restrict__ W,
    float* __restrict__ out,
    int64_t nb)
{
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= nb) return;

    const uint32_t* p = reinterpret_cast<const uint32_t*>(W + ib);
    float* y = out + ib * QK_PTQ1_0;

    const uint32_t w6 = p[6];
    const float d = fp16_bits_to_f32(static_cast<uint16_t>(w6 >> 16));

    // qs[0..15]: 4 groups of 4 bytes -> 5 steps -> elements 16*t + 4*g + b (0..79)
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t vlo, vhi;
        ptq1_split_lanes(p[g], vlo, vhi);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t q = ptq1_trit_step_i8x4(vlo, vhi);
            const int base = t * 16 + g * 4;
            y[base + 0] = static_cast<float>(static_cast<int8_t>(q & 0xFFu)) * d;
            y[base + 1] = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)) * d;
            y[base + 2] = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)) * d;
            y[base + 3] = static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)) * d;
        }
    }

    // qs[16..23]: 2 groups of 4 bytes -> 5 steps -> elements 80 + 8*t + 4*g + b (80..119)
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t vlo, vhi;
        ptq1_split_lanes(p[4 + g], vlo, vhi);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t q = ptq1_trit_step_i8x4(vlo, vhi);
            const int base = 80 + t * 8 + g * 4;
            y[base + 0] = static_cast<float>(static_cast<int8_t>(q & 0xFFu)) * d;
            y[base + 1] = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)) * d;
            y[base + 2] = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)) * d;
            y[base + 3] = static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)) * d;
        }
    }

    // qh[0..1]: 2 bytes -> 4 steps -> elements 120 + 2*t + h (120..127)
    uint32_t vqh = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w = vqh * 3u;
        vqh = w & 0x00FF00FFu;
        const int t0 = static_cast<int>((w >> 8) & 0xFFu) - 1;
        const int t1 = static_cast<int>((w >> 24) & 0xFFu) - 1;
        y[120 + 2 * t + 0] = static_cast<float>(t0) * d;
        y[120 + 2 * t + 1] = static_cast<float>(t1) * d;
    }
}

// ============================================================================
// 2. PTQ1_0 Embedding Row Lookup (token_embd.weight)
// ============================================================================
__global__ void k_ptq1_get_rows(
    const block_ptq1_0* __restrict__ W_embd,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int M, int K)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    const int nblk = K / QK_PTQ1_0;
    const int kb = blockIdx.x * blockDim.x + threadIdx.x;
    if (kb >= nblk) return;

    const int64_t tok = static_cast<int64_t>(token_ids[m]);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(W_embd + tok * nblk + kb);
    float* y = out + static_cast<int64_t>(m) * K + kb * QK_PTQ1_0;

    const uint32_t w6 = p[6];
    const float d = fp16_bits_to_f32(static_cast<uint16_t>(w6 >> 16));

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t vlo, vhi;
        ptq1_split_lanes(p[g], vlo, vhi);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t q = ptq1_trit_step_i8x4(vlo, vhi);
            const int base = t * 16 + g * 4;
            y[base + 0] = static_cast<float>(static_cast<int8_t>(q & 0xFFu)) * d;
            y[base + 1] = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)) * d;
            y[base + 2] = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)) * d;
            y[base + 3] = static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)) * d;
        }
    }

    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t vlo, vhi;
        ptq1_split_lanes(p[4 + g], vlo, vhi);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t q = ptq1_trit_step_i8x4(vlo, vhi);
            const int base = 80 + t * 8 + g * 4;
            y[base + 0] = static_cast<float>(static_cast<int8_t>(q & 0xFFu)) * d;
            y[base + 1] = static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu)) * d;
            y[base + 2] = static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)) * d;
            y[base + 3] = static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu)) * d;
        }
    }

    uint32_t vqh = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w = vqh * 3u;
        vqh = w & 0x00FF00FFu;
        y[120 + 2 * t + 0] = static_cast<float>(static_cast<int>((w >> 8) & 0xFFu) - 1) * d;
        y[120 + 2 * t + 1] = static_cast<float>(static_cast<int>((w >> 24) & 0xFFu) - 1) * d;
    }
}

// ============================================================================
// 3. Fused PTQ1_0 Wave32 GEMV (Decode M=1 and small M < 16)
//    - 4 Wave32s per block (128 threads), 8 lanes per output row (16 rows/block)
//    - All Qwen3.5 K-block counts (40, 48, 136) are exact multiples of 8 -> 100% lane utilization
//    - 4 rows per Wave32 read the same X[kb] -> 4x L1 broadcast reuse of X
//    - Reads block_ptq1_0 directly (7 aligned uint32_t loads / 128 weights)
//    - ZERO intermediate FP16 dequant buffer, ZERO activation quantization error
// ============================================================================
__global__ __launch_bounds__(128, 6) void k_ptq1_gemv_w32(
    const block_ptq1_0* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int tid      = threadIdx.x; // 0..127
    const int row_in_b = tid >> 3;    // 0..15 (16 rows per block)
    const int sub_lane = tid & 7;     // 0..7  (8 lanes per row)

    const int row = blockIdx.x * 16 + row_in_b;
    const int m   = blockIdx.y;
    if (row >= N || m >= M) return;

    const int nblk = K / QK_PTQ1_0;
    const block_ptq1_0* w_row = W + static_cast<int64_t>(row) * nblk;
    const float* x_row = X + static_cast<int64_t>(m) * K;

    float total = 0.0f;

    for (int kb = sub_lane; kb < nblk; kb += 8) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(w_row + kb);
        const float4* xf = reinterpret_cast<const float4*>(x_row + kb * QK_PTQ1_0);

        float acc = 0.0f;

        // qs[0..15]: 4 groups x 5 steps -> xf[4*t + g]
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t vlo, vhi;
            ptq1_split_lanes(p[g], vlo, vhi);
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                acc += dot_trit4_f4(ptq1_trit_step_i8x4(vlo, vhi), xf[t * 4 + g]);
            }
        }

        // qs[16..23]: 2 groups x 5 steps -> xf[20 + 2*t + g]
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint32_t vlo, vhi;
            ptq1_split_lanes(p[4 + g], vlo, vhi);
            #pragma unroll
            for (int t = 0; t < 5; ++t) {
                acc += dot_trit4_f4(ptq1_trit_step_i8x4(vlo, vhi), xf[20 + t * 2 + g]);
            }
        }

        // qh[0..1] + fp16 scale d
        const uint32_t w6 = p[6];
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(w6 >> 16));
        uint32_t vqh = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
        const float4 x30 = xf[30];
        const float4 x31 = xf[31];
        {
            uint32_t s0 = vqh * 3u; vqh = s0 & 0x00FF00FFu;
            uint32_t s1 = vqh * 3u; vqh = s1 & 0x00FF00FFu;
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s0 >> 8)  & 0xFFu) - 1), x30.x, acc);
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s0 >> 24) & 0xFFu) - 1), x30.y, acc);
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s1 >> 8)  & 0xFFu) - 1), x30.z, acc);
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s1 >> 24) & 0xFFu) - 1), x30.w, acc);

            uint32_t s2 = vqh * 3u; vqh = s2 & 0x00FF00FFu;
            uint32_t s3 = vqh * 3u;
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s2 >> 8)  & 0xFFu) - 1), x31.x, acc);
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s2 >> 24) & 0xFFu) - 1), x31.y, acc);
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s3 >> 8)  & 0xFFu) - 1), x31.z, acc);
            acc = __builtin_fmaf(static_cast<float>(static_cast<int>((s3 >> 24) & 0xFFu) - 1), x31.w, acc);
        }

        total = __builtin_fmaf(acc, d, total);
    }

    // 8-lane sub-group butterfly reduction
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        total += __shfl_down(total, offset, 8);
    }

    if (sub_lane == 0) {
        Y[static_cast<int64_t>(m) * N + row] = total;
    }
}

// ============================================================================
// 4. Quantize Activation X[M, K] (FP32) -> int8_t X_q[M, K] + float X_d[M, K/32]
//    1 Wave32 per 32-element group (group-32 symmetric quantization)
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_quantize_x_q8_32(
    const float* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_d,
    int M, int K)
{
    const int ngrp = K / 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31

    const int g = blockIdx.x * 4 + wid;
    const int m = blockIdx.y;
    if (g >= ngrp || m >= M) return;

    const int64_t idx = static_cast<int64_t>(m) * K + g * 32 + lane;
    const float val = X[idx];
    float amax = fabsf(val);

    // Wave32 max reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    }

    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    q = max(-127, min(127, q));

    X_q[idx] = static_cast<int8_t>(q);
    if (lane == 0) {
        X_d[static_cast<int64_t>(m) * ngrp + g] = d;
    }
}

// ============================================================================
// 5. Fused PTQ1_0 RDNA 3 INT8 WMMA GEMM (Prefill M >= 16)
//    - Computes Y[M, N] = X_q[M, K] * W_ptq1[N, K]^T with group-32 X_d & group-128 W_d
//    - Block tile: BM=64, BN=64, BK=128 (1 block_ptq1_0 per K-iteration)
//    - 4 Wave32s (128 threads), 2x2 wave grid, each wave computes 2x2 WMMA tiles (32x32)
//    - Unpacks block_ptq1_0 trits directly into LDS Bs[64][144] on the fly
//    - Feeds __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 (8.07 TOPS peak on gfx1103)
//    - ZERO global-memory FP16 dequant buffer!
// ============================================================================
__global__ __launch_bounds__(128, 2) void k_ptq1_wmma_int8_64x64(
    const block_ptq1_0* __restrict__ W,
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_d,
    float* __restrict__ Y,
    int M, int N, int K)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int LDS_STRIDE = 144; // 128 + 16 bytes -> bank-conflict-free ds_load_b128

    __shared__ alignas(16) int8_t As[BM][LDS_STRIDE];
    __shared__ alignas(16) int8_t Bs[BN][LDS_STRIDE];
    __shared__ alignas(16) float  Ad[BM][4];
    __shared__ alignas(16) float  Bd[BN];

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    const int tid    = threadIdx.x; // 0..127
    const int wid    = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31
    const int wy     = wid >> 1;    // 0..1
    const int wx     = wid & 1;     // 0..1
    const int lr     = lane & 15;   // 0..15
    const int half_w = lane >> 4;   // 0..1

    const int nblk = K / BK;
    const int ngrp = K / 32;

    // 2x2 FP32 output accumulators per wave (32 VGPRs)
    float8_t f_acc[2][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            f_acc[m][n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Thread mapping for loading As and Bs (2 threads per row of 64)
    const int l_row  = tid >> 1; // 0..63
    const int l_half = tid & 1;  // 0 or 1

    const bool a_valid = (row0 + l_row) < M;
    const bool b_valid = (col0 + l_row) < N;

    for (int kb = 0; kb < nblk; ++kb) {
        // ----------------------------------------------------------------
        // A. Load As[64][128] (each thread loads 64 bytes = 4 x uint4)
        // ----------------------------------------------------------------
        const int a_col = l_half * 64;
        if (a_valid) {
            const uint4* src = reinterpret_cast<const uint4*>(
                X_q + static_cast<int64_t>(row0 + l_row) * K + kb * BK + a_col);
            uint4* dst = reinterpret_cast<uint4*>(&As[l_row][a_col]);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&As[l_row][a_col]);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst[0] = z;
            dst[1] = z;
            dst[2] = z;
            dst[3] = z;
        }

        // Load Ad[64][4] (first 64 threads load 1 float4 each)
        if (tid < BM) {
            if (row0 + tid < M) {
                *reinterpret_cast<float4*>(&Ad[tid][0]) =
                    *reinterpret_cast<const float4*>(
                        X_d + static_cast<int64_t>(row0 + tid) * ngrp + kb * 4);
            } else {
                *reinterpret_cast<float4*>(&Ad[tid][0]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }

        // ----------------------------------------------------------------
        // B. Unpack block_ptq1_0 directly into Bs[64][128] + Bd[64]
        //    2 threads per row: l_half==0 unpacks p[0..2], l_half==1 unpacks p[3..6]
        // ----------------------------------------------------------------
        if (b_valid) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(
                W + static_cast<int64_t>(col0 + l_row) * nblk + kb);
            uint32_t* b_row32 = reinterpret_cast<uint32_t*>(&Bs[l_row][0]);

            if (l_half == 0) {
                uint32_t vlo0, vhi0, vlo1, vhi1, vlo2, vhi2;
                ptq1_split_lanes(p[0], vlo0, vhi0);
                ptq1_split_lanes(p[1], vlo1, vhi1);
                ptq1_split_lanes(p[2], vlo2, vhi2);
                #pragma unroll
                for (int t = 0; t < 5; ++t) {
                    const int base = t * 4;
                    b_row32[base + 0] = ptq1_trit_step_i8x4(vlo0, vhi0);
                    b_row32[base + 1] = ptq1_trit_step_i8x4(vlo1, vhi1);
                    b_row32[base + 2] = ptq1_trit_step_i8x4(vlo2, vhi2);
                }
            } else {
                uint32_t vlo3, vhi3, vlo4, vhi4, vlo5, vhi5;
                ptq1_split_lanes(p[3], vlo3, vhi3);
                ptq1_split_lanes(p[4], vlo4, vhi4);
                ptq1_split_lanes(p[5], vlo5, vhi5);
                #pragma unroll
                for (int t = 0; t < 5; ++t) {
                    b_row32[t * 4 + 3]      = ptq1_trit_step_i8x4(vlo3, vhi3);
                    b_row32[20 + t * 2 + 0] = ptq1_trit_step_i8x4(vlo4, vhi4);
                    b_row32[20 + t * 2 + 1] = ptq1_trit_step_i8x4(vlo5, vhi5);
                }
                const uint32_t w6 = p[6];
                Bd[l_row] = fp16_bits_to_f32(static_cast<uint16_t>(w6 >> 16));

                uint32_t vqh = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
                uint32_t s0 = vqh * 3u; vqh = s0 & 0x00FF00FFu;
                uint32_t s1 = vqh * 3u; vqh = s1 & 0x00FF00FFu;
                uint32_t r30 = __builtin_amdgcn_perm(s1, s0, 0x07050301u);
                b_row32[30] = ((r30 | 0x80808080u) - 0x01010101u) ^ 0x80808080u;

                uint32_t s2 = vqh * 3u; vqh = s2 & 0x00FF00FFu;
                uint32_t s3 = vqh * 3u;
                uint32_t r31 = __builtin_amdgcn_perm(s3, s2, 0x07050301u);
                b_row32[31] = ((r31 | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&Bs[l_row][l_half * 64]);
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst[0] = z;
            dst[1] = z;
            dst[2] = z;
            dst[3] = z;
            if (l_half == 1) Bd[l_row] = 0.0f;
        }

        __syncthreads();

        // ----------------------------------------------------------------
        // C. INT8 WMMA Compute: 4 sub-groups of 32 (8 x 16x16x16 WMMAs)
        // ----------------------------------------------------------------
        const float bd0 = Bd[wx * 32 + 0 * 16 + lr];
        const float bd1 = Bd[wx * 32 + 1 * 16 + lr];

        #pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            int8_v i_acc[2][2];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                #pragma unroll
                for (int n = 0; n < 2; ++n)
                    i_acc[m][n] = {0, 0, 0, 0, 0, 0, 0, 0};

            // 2 WMMA K-steps of 16 bytes each -> 32 elements
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int koff = sg * 32 + ks * 16;
                int4_v a_frag[2];
                int4_v b_frag[2];

                a_frag[0] = *reinterpret_cast<const int4_v*>(&As[wy * 32 + 0 * 16 + lr][koff]);
                a_frag[1] = *reinterpret_cast<const int4_v*>(&As[wy * 32 + 1 * 16 + lr][koff]);
                b_frag[0] = *reinterpret_cast<const int4_v*>(&Bs[wx * 32 + 0 * 16 + lr][koff]);
                b_frag[1] = *reinterpret_cast<const int4_v*>(&Bs[wx * 32 + 1 * 16 + lr][koff]);

                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        i_acc[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a_frag[m], true, b_frag[n], i_acc[m][n], false);
                    }
                }
            }

            // Fold int32 partial sums into FP32 accumulators with group-32 Ad * group-128 Bd
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int base_r = wy * 32 + m * 16 + half_w;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float ad = Ad[base_r + i * 2][sg];
                    f_acc[m][0][i] = __builtin_fmaf(static_cast<float>(i_acc[m][0][i]), ad * bd0, f_acc[m][0][i]);
                    f_acc[m][1][i] = __builtin_fmaf(static_cast<float>(i_acc[m][1][i]), ad * bd1, f_acc[m][1][i]);
                }
            }
        }

        __syncthreads();
    }

    // Epilogue: store FP32 outputs with bounds check
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int base_r = row0 + wy * 32 + m * 16 + half_w;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int c_col = col0 + wx * 32 + n * 16 + lr;
            if (c_col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int c_row = base_r + i * 2;
                    if (c_row < M) {
                        Y[static_cast<int64_t>(c_row) * N + c_col] = f_acc[m][n][i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. F32 Small Matmul: Y[M, N] = X[M, K] * W[N, K]^T
//    Used for ssm_alpha.weight & ssm_beta.weight ([48, 5120] F32)
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_f32_matmul_w32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int row = blockIdx.x * 4 + wid;
    const int m   = blockIdx.y;
    if (row >= N || m >= M) return;

    const float* w_row = W + static_cast<int64_t>(row) * K;
    const float* x_row = X + static_cast<int64_t>(m) * K;

    float sum = 0.0f;
    const int k4 = K / 4;
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    for (int i = lane; i < k4; i += 32) {
        const float4 a = w4[i];
        const float4 b = x4[i];
        sum = __builtin_fmaf(a.x, b.x, sum);
        sum = __builtin_fmaf(a.y, b.y, sum);
        sum = __builtin_fmaf(a.z, b.z, sum);
        sum = __builtin_fmaf(a.w, b.w, sum);
    }
    for (int i = k4 * 4 + lane; i < K; i += 32) {
        sum = __builtin_fmaf(w_row[i], x_row[i], sum);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down(sum, offset, 32);
    }

    if (lane == 0) {
        Y[static_cast<int64_t>(m) * N + row] = sum;
    }
}

template <int M>
__global__ __launch_bounds__(128, 4) void k_f32_matmul_w32_multi(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const float4* w4 = reinterpret_cast<const float4*>(W + static_cast<int64_t>(row) * K);
    const int k4 = K / 4;

    float sum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) sum[m] = 0.0f;

    for (int i = lane; i < k4; i += 32) {
        const float4 a = w4[i];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 b = reinterpret_cast<const float4*>(X + static_cast<int64_t>(m) * K)[i];
            sum[m] = __builtin_fmaf(a.x, b.x, sum[m]);
            sum[m] = __builtin_fmaf(a.y, b.y, sum[m]);
            sum[m] = __builtin_fmaf(a.z, b.z, sum[m]);
            sum[m] = __builtin_fmaf(a.w, b.w, sum[m]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int m = 0; m < M; ++m) sum[m] += __shfl_down(sum[m], offset, 32);
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            Y[static_cast<int64_t>(m) * N + row] = sum[m];
        }
    }
}

// ============================================================================
// 7. Pass 2: Max-BW sdot4 PTQ1_0 GEMV (M=1 Decode)
//    - 4 Wave32s/block (128 threads), 8 lanes/sub-group, 2 rows/sub-group -> 32 rows/block
//    - 8 output rows per Wave32 share the exact same Q8ActBlock[kb*4] -> 8x X reuse
//    - Uses v_dot4_i32_i8 (sdot4) with raw {0,1,2} trits + exact isum correction
//    - Optional fused residual_add epilogue
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_ptq1_gemv_sdot4(
    const block_ptq1_0* __restrict__ W,
    const Q8ActBlock* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K,
    const float* __restrict__ residual_add)
{
    const int tid      = threadIdx.x; // 0..127
    const int sg       = tid >> 3;    // 0..15 (16 sub-groups per block)
    const int sub_lane = tid & 7;     // 0..7  (8 lanes per sub-group)

    const int row0 = blockIdx.x * 32 + sg * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has_row1 = (row1 < N);

    const int nblk = K / QK_PTQ1_0;
    const block_ptq1_0* w_row0 = W + static_cast<int64_t>(row0) * nblk;
    const block_ptq1_0* w_row1 = has_row1 ? (W + static_cast<int64_t>(row1) * nblk) : w_row0;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int kb = sub_lane; kb < nblk; kb += 8) {
        ptq1_sdot4_block_pair(w_row0 + kb, w_row1 + kb, X_q8 + kb * 4, total0, total1);
    }

    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        total0 += __shfl_down(total0, offset, 8);
        total1 += __shfl_down(total1, offset, 8);
    }

    if (sub_lane == 0) {
        if (residual_add != nullptr) {
            Y[row0] = residual_add[row0] + total0;
            if (has_row1) Y[row1] = residual_add[row1] + total1;
        } else {
            Y[row0] = total0;
            if (has_row1) Y[row1] = total1;
        }
    }
}

// ============================================================================
// 8. Pass 2: Fused ffn_gate + ffn_up + SwiGLU (silu(gate) * up) sdot4 GEMV
//    - 4 Wave32s/block (128 threads), 8 lanes/row -> 16 rows/block
//    - Each thread computes gate[row] and up[row] sharing X_q8 in VGPRs!
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_ptq1_gemv_gate_up_swiglu_sdot4(
    const block_ptq1_0* __restrict__ W_gate,
    const block_ptq1_0* __restrict__ W_up,
    const Q8ActBlock* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K)
{
    const int tid      = threadIdx.x; // 0..127
    const int sg       = tid >> 3;    // 0..15 (16 rows per block)
    const int sub_lane = tid & 7;     // 0..7

    const int row = blockIdx.x * 16 + sg;
    if (row >= N) return;

    const int nblk = K / QK_PTQ1_0;
    const block_ptq1_0* wg_row = W_gate + static_cast<int64_t>(row) * nblk;
    const block_ptq1_0* wu_row = W_up   + static_cast<int64_t>(row) * nblk;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;

    for (int kb = sub_lane; kb < nblk; kb += 8) {
        ptq1_sdot4_block_pair(wg_row + kb, wu_row + kb, X_q8 + kb * 4, gate_acc, up_acc);
    }

    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        gate_acc += __shfl_down(gate_acc, offset, 8);
        up_acc   += __shfl_down(up_acc,   offset, 8);
    }

    if (sub_lane == 0) {
        const float silu_g = gate_acc / (1.0f + expf(-gate_acc));
        Y[row] = silu_g * up_acc;
    }
}

// ============================================================================
// 9. Standalone Quantize FP32 X[K] -> Q8ActBlock[K/32]
//    1 Wave32 per 32-element block (4 blocks per 128-thread CTA)
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_quantize_q8_act(
    const float* __restrict__ X,
    Q8ActBlock* __restrict__ out_q8,
    int K)
{
    const int ngrp = K / 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int g = blockIdx.x * 4 + wid;
    if (g >= ngrp) return;

    const float val = X[g * 32 + lane];
    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    }

    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(val * id);
    q = max(-127, min(127, q));

    // Pack 4 consecutive lanes into 1 int32 word via wave shuffles
    const uint32_t b0 = static_cast<uint32_t>(q & 0xFF);
    const uint32_t b1 = static_cast<uint32_t>(__shfl_xor(q, 1, 32) & 0xFF);
    const uint32_t b2 = static_cast<uint32_t>(__shfl_xor(q, 2, 32) & 0xFF);
    const uint32_t b3 = static_cast<uint32_t>(__shfl_xor(q, 3, 32) & 0xFF);

    int32_t isum = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        isum += __shfl_xor(isum, offset, 32);
    }

    if ((lane & 3) == 0) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        out_q8[g].qs[lane >> 2] = static_cast<int32_t>(packed);
    }
    if (lane == 0) {
        out_q8[g].d    = d;
        out_q8[g].isum = isum;
    }
}

// ============================================================================
// 10. Pass 3 (MTP): Multi-token (M = 2..4) sdot4 PTQ1_0 GEMV
//     Reads each 28-byte block_ptq1_0 ONCE and dots against M interleaved
//     Q8ActBlock columns (xb_base[sub * M + m] -> m=0,1 share L1 cache line!)
// ============================================================================
template <int M>
__device__ __forceinline__ void ptq1_sdot4_block_multi(
    const block_ptq1_0* __restrict__ bq,
    const Q8ActBlock* __restrict__ xb_base,
    float (&total)[M])
{
    const uint32_t* p = reinterpret_cast<const uint32_t*>(bq);

    float   acc[M];
    int32_t sumi[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { acc[m] = 0.0f; sumi[m] = 0; }

    auto fold = [&](int sub) {
        const Q8ActBlock* xsub = xb_base + sub * M;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float   dx = xsub[m].d;
            const int32_t is = xsub[m].isum;
            acc[m] = __builtin_fmaf(dx, static_cast<float>(sumi[m] - is), acc[m]);
            sumi[m] = 0;
        }
    };

    // Part 1: qs[0..15] -> 4 groups x 5 steps -> elements 0..79
    uint32_t vlo[4], vhi[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) ptq1_split_lanes(p[g], vlo[g], vhi[g]);

    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int sub = t >> 1;
        const int off = (t & 1) * 4;
        const Q8ActBlock* xsub = xb_base + sub * M;
        const int32_t q0 = ptq1_trit_step_u8x4(vlo[0], vhi[0]);
        const int32_t q1 = ptq1_trit_step_u8x4(vlo[1], vhi[1]);
        const int32_t q2 = ptq1_trit_step_u8x4(vlo[2], vhi[2]);
        const int32_t q3 = ptq1_trit_step_u8x4(vlo[3], vhi[3]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int2 xlo = *reinterpret_cast<const int2*>(&xsub[m].qs[off + 0]);
            const int2 xhi = *reinterpret_cast<const int2*>(&xsub[m].qs[off + 2]);
            sumi[m] = rdna3_dp4a_us(q0, xlo.x, sumi[m]);
            sumi[m] = rdna3_dp4a_us(q1, xlo.y, sumi[m]);
            sumi[m] = rdna3_dp4a_us(q2, xhi.x, sumi[m]);
            sumi[m] = rdna3_dp4a_us(q3, xhi.y, sumi[m]);
        }
        if (t == 1) fold(0);
        if (t == 3) fold(1);
    }

    // Part 2: qs[16..23] -> 2 groups x 5 steps -> elements 80..119
    ptq1_split_lanes(p[4], vlo[0], vhi[0]);
    ptq1_split_lanes(p[5], vlo[1], vhi[1]);
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int sub = (t < 2) ? 2 : 3;
        const int off = (t < 2) ? (4 + t * 2) : ((t - 2) * 2);
        const Q8ActBlock* xsub = xb_base + sub * M;
        const int32_t q0 = ptq1_trit_step_u8x4(vlo[0], vhi[0]);
        const int32_t q1 = ptq1_trit_step_u8x4(vlo[1], vhi[1]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int2 x2 = *reinterpret_cast<const int2*>(&xsub[m].qs[off]);
            sumi[m] = rdna3_dp4a_us(q0, x2.x, sumi[m]);
            sumi[m] = rdna3_dp4a_us(q1, x2.y, sumi[m]);
        }
        if (t == 1) fold(2);
    }

    // Part 3: qh[0..1] -> 2 bytes x 4 steps -> elements 120..127 (sub=3, qs[6..7])
    const uint32_t w6 = p[6];
    const Q8ActBlock* xsub3 = xb_base + 3 * M;
    uint32_t v = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
    uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
    uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
    const int32_t qh0 = static_cast<int32_t>(__builtin_amdgcn_perm(s1, s0, 0x07050301u));
    uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
    uint32_t s3 = v * 3u;
    const int32_t qh1 = static_cast<int32_t>(__builtin_amdgcn_perm(s3, s2, 0x07050301u));
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const int2 xh = *reinterpret_cast<const int2*>(&xsub3[m].qs[6]);
        sumi[m] = rdna3_dp4a_us(qh0, xh.x, sumi[m]);
        sumi[m] = rdna3_dp4a_us(qh1, xh.y, sumi[m]);
    }
    fold(3);

    const float dw = fp16_bits_to_f32(static_cast<uint16_t>(w6 >> 16));
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        total[m] = __builtin_fmaf(dw, acc[m], total[m]);
    }
}

template <int M>
__global__ __launch_bounds__(128, (M == 2) ? 16 : 12) void k_ptq1_gemv_sdot4_multi(
    const block_ptq1_0* __restrict__ W,
    const Q8ActBlock* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K,
    const float* __restrict__ residual_add)
{
    const int tid      = threadIdx.x;
    const int sg       = tid >> 3; // 0..15 (16 rows/block, 8 lanes/row)
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 16 + sg;
    if (row >= N) return;

    const int nblk = K / QK_PTQ1_0;
    const block_ptq1_0* w_row = W + static_cast<int64_t>(row) * nblk;

    float total[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) total[m] = 0.0f;

    for (int kb = sub_lane; kb < nblk; kb += 8) {
        ptq1_sdot4_block_multi<M>(w_row + kb, X_q8 + kb * (4 * M), total);
    }

    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int m = 0; m < M; ++m) total[m] += __shfl_down(total[m], offset, 8);
    }

    if (sub_lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int64_t idx = static_cast<int64_t>(m) * N + row;
            Y[idx] = (residual_add != nullptr) ? (residual_add[idx] + total[m]) : total[m];
        }
    }
}

template <int M>
__global__ __launch_bounds__(128, (M == 2) ? 16 : 12) void k_ptq1_gemv_gate_up_swiglu_sdot4_multi(
    const block_ptq1_0* __restrict__ W_gate,
    const block_ptq1_0* __restrict__ W_up,
    const Q8ActBlock* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K)
{
    const int tid      = threadIdx.x;
    const int sg       = tid >> 3; // 16 rows/block, 8 lanes/row
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 16 + sg;
    if (row >= N) return;

    const int nblk = K / QK_PTQ1_0;
    const block_ptq1_0* wg_row = W_gate + static_cast<int64_t>(row) * nblk;
    const block_ptq1_0* wu_row = W_up   + static_cast<int64_t>(row) * nblk;

    // Sequential loops keep VGPRs <= 64 (16 waves/SIMD) while X_q8 stays hot in L0/L1 cache
    float g_acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) g_acc[m] = 0.0f;
    #pragma unroll 1
    for (int kb = sub_lane; kb < nblk; kb += 8) {
        ptq1_sdot4_block_multi<M>(wg_row + kb, X_q8 + kb * (4 * M), g_acc);
    }
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int m = 0; m < M; ++m) g_acc[m] += __shfl_down(g_acc[m], offset, 8);
    }

    float u_acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) u_acc[m] = 0.0f;
    #pragma unroll 1
    for (int kb = sub_lane; kb < nblk; kb += 8) {
        ptq1_sdot4_block_multi<M>(wu_row + kb, X_q8 + kb * (4 * M), u_acc);
    }
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int m = 0; m < M; ++m) u_acc[m] += __shfl_down(u_acc[m], offset, 8);
    }

    if (sub_lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float g = g_acc[m];
            const float silu_g = g / (1.0f + expf(-g));
            Y[static_cast<int64_t>(m) * N + row] = silu_g * u_acc[m];
        }
    }
}

// ============================================================================
// 11. Pass 3 (MTP): Q4_0 sdot4 GEMV (M = 1..4) for blk.64 draft layer
//     sum((nibble - 8) * q) = sdot4(nibble, q) - 8 * isum  (exact in int32!)
//     Reads interleaved Q8ActBlock xb_base[m] = X_q8[kb * M + m]
// ============================================================================
template <int M>
__device__ __forceinline__ void q4_0_sdot4_block_multi(
    const block_q4_0* __restrict__ bq,
    const Q8ActBlock* __restrict__ xb_base,
    float (&total)[M])
{
    const float dw = fp16_bits_to_f32(bq->d);
    // 2-byte aligned loads (sizeof(block_q4_0) == 18)
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(bq->qs);
    const uint32_t b0 = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
    const uint32_t b1 = static_cast<uint32_t>(q16[2]) | (static_cast<uint32_t>(q16[3]) << 16);
    const uint32_t b2 = static_cast<uint32_t>(q16[4]) | (static_cast<uint32_t>(q16[5]) << 16);
    const uint32_t b3 = static_cast<uint32_t>(q16[6]) | (static_cast<uint32_t>(q16[7]) << 16);

    const uint32_t lo0 = b0 & 0x0F0F0F0Fu;
    const uint32_t lo1 = b1 & 0x0F0F0F0Fu;
    const uint32_t lo2 = b2 & 0x0F0F0F0Fu;
    const uint32_t lo3 = b3 & 0x0F0F0F0Fu;
    const uint32_t hi0 = (b0 >> 4) & 0x0F0F0F0Fu;
    const uint32_t hi1 = (b1 >> 4) & 0x0F0F0F0Fu;
    const uint32_t hi2 = (b2 >> 4) & 0x0F0F0F0Fu;
    const uint32_t hi3 = (b3 >> 4) & 0x0F0F0F0Fu;

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const Q8ActBlock& xb = xb_base[m];
        int32_t sumi = 0;
        sumi = rdna3_dp4a_us(lo0, xb.qs[0], sumi);
        sumi = rdna3_dp4a_us(lo1, xb.qs[1], sumi);
        sumi = rdna3_dp4a_us(lo2, xb.qs[2], sumi);
        sumi = rdna3_dp4a_us(lo3, xb.qs[3], sumi);
        sumi = rdna3_dp4a_us(hi0, xb.qs[4], sumi);
        sumi = rdna3_dp4a_us(hi1, xb.qs[5], sumi);
        sumi = rdna3_dp4a_us(hi2, xb.qs[6], sumi);
        sumi = rdna3_dp4a_us(hi3, xb.qs[7], sumi);
        total[m] = __builtin_fmaf(dw * xb.d, static_cast<float>(sumi - 8 * xb.isum), total[m]);
    }
}

template <int M>
__global__ __launch_bounds__(128, 4) void k_q4_0_gemv_sdot4(
    const block_q4_0* __restrict__ W,
    const Q8ActBlock* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K,
    const float* __restrict__ residual_add)
{
    const int tid      = threadIdx.x;
    const int sg       = tid >> 3;
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 16 + sg;
    if (row >= N) return;

    const int nblk = K / QK_Q4_0;
    const block_q4_0* w_row = W + static_cast<int64_t>(row) * nblk;

    float total[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) total[m] = 0.0f;

    for (int kb = sub_lane; kb < nblk; kb += 8) {
        q4_0_sdot4_block_multi<M>(w_row + kb, X_q8 + kb * M, total);
    }

    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int m = 0; m < M; ++m) total[m] += __shfl_down(total[m], offset, 8);
    }

    if (sub_lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int64_t idx = static_cast<int64_t>(m) * N + row;
            Y[idx] = (residual_add != nullptr) ? (residual_add[idx] + total[m]) : total[m];
        }
    }
}

template <int M>
__global__ __launch_bounds__(128, 4) void k_q4_0_gemv_gate_up_swiglu_sdot4(
    const block_q4_0* __restrict__ W_gate,
    const block_q4_0* __restrict__ W_up,
    const Q8ActBlock* __restrict__ X_q8,
    float* __restrict__ Y,
    int N, int K)
{
    const int tid      = threadIdx.x;
    const int sg       = tid >> 3;
    const int sub_lane = tid & 7;
    const int row      = blockIdx.x * 16 + sg;
    if (row >= N) return;

    const int nblk = K / QK_Q4_0;
    const block_q4_0* wg_row = W_gate + static_cast<int64_t>(row) * nblk;
    const block_q4_0* wu_row = W_up   + static_cast<int64_t>(row) * nblk;

    float g_acc[M], u_acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int kb = sub_lane; kb < nblk; kb += 8) {
        q4_0_sdot4_block_multi<M>(wg_row + kb, X_q8 + kb * M, g_acc);
        q4_0_sdot4_block_multi<M>(wu_row + kb, X_q8 + kb * M, u_acc);
    }

    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            g_acc[m] += __shfl_down(g_acc[m], offset, 8);
            u_acc[m] += __shfl_down(u_acc[m], offset, 8);
        }
    }

    if (sub_lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float g = g_acc[m];
            const float silu_g = g / (1.0f + expf(-g));
            Y[static_cast<int64_t>(m) * N + row] = silu_g * u_acc[m];
        }
    }
}

__global__ __launch_bounds__(128, 4) void k_quantize_q8_act_batch(
    const float* __restrict__ X,
    Q8ActBlock* __restrict__ out_q8,
    int M, int K)
{
    const int ngrp = K / 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int m    = blockIdx.y;
    const int g    = blockIdx.x * 4 + wid;
    if (m >= M || g >= ngrp) return;

    const float val = X[static_cast<int64_t>(m) * K + g * 32 + lane];
    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = max(-127, min(127, __float2int_rn(val * id)));

    const uint32_t b0 = static_cast<uint32_t>(q & 0xFF);
    const uint32_t b1 = static_cast<uint32_t>(__shfl_xor(q, 1, 32) & 0xFF);
    const uint32_t b2 = static_cast<uint32_t>(__shfl_xor(q, 2, 32) & 0xFF);
    const uint32_t b3 = static_cast<uint32_t>(__shfl_xor(q, 3, 32) & 0xFF);

    int32_t isum = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) isum += __shfl_xor(isum, offset, 32);

    Q8ActBlock& dst = out_q8[static_cast<int64_t>(g) * M + m];
    if ((lane & 3) == 0) {
        dst.qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst.d    = d;
        dst.isum = isum;
    }
}

} // anonymous namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_dequantize_ptq1_0(
    const block_ptq1_0* W,
    float* out,
    int64_t n_elements,
    hipStream_t stream)
{
    const int64_t nb = n_elements / QK_PTQ1_0;
    const int threads = 128;
    const int blocks  = static_cast<int>((nb + threads - 1) / threads);
    k_dequantize_ptq1_0<<<blocks, threads, 0, stream>>>(W, out, nb);
}

void launch_ptq1_get_rows(
    const block_ptq1_0* W_embd,
    const int32_t* token_ids,
    float* out,
    int M, int K,
    hipStream_t stream)
{
    const int nblk = K / QK_PTQ1_0;
    const int threads = 64;
    dim3 grid((nblk + threads - 1) / threads, M);
    k_ptq1_get_rows<<<grid, threads, 0, stream>>>(W_embd, token_ids, out, M, K);
}

void launch_ptq1_gemv(
    const block_ptq1_0* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    hipStream_t stream)
{
    dim3 grid((N + 15) / 16, M);
    k_ptq1_gemv_w32<<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
}

void launch_ptq1_wmma_gemm(
    const block_ptq1_0* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    void* scratch_q8,
    hipStream_t stream)
{
    if (!scratch_q8) {
        launch_ptq1_gemv(W, X, Y, M, N, K, stream);
        return;
    }

    size_t q_bytes = static_cast<size_t>(M) * static_cast<size_t>(K);
    q_bytes = (q_bytes + 255u) & ~size_t(255u);

    auto* X_q = reinterpret_cast<int8_t*>(scratch_q8);
    auto* X_d = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_q8) + q_bytes);

    // Step 1: Quantize X[M, K] -> X_q (int8) + X_d (group-32 float scales)
    const int ngrp = K / 32;
    dim3 q_grid((ngrp + 3) / 4, M);
    k_quantize_x_q8_32<<<q_grid, 128, 0, stream>>>(X, X_q, X_d, M, K);

    // Step 2: Fused PTQ1_0 INT8 WMMA GEMM (64x64x128 tiles)
    dim3 g_grid((N + 63) / 64, (M + 63) / 64);
    k_ptq1_wmma_int8_64x64<<<g_grid, 128, 0, stream>>>(W, X_q, X_d, Y, M, N, K);
}

void launch_ptq1_matmul(
    const block_ptq1_0* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    void* scratch_q8,
    hipStream_t stream)
{
    if (M >= 16 && scratch_q8 != nullptr) {
        launch_ptq1_wmma_gemm(W, X, Y, M, N, K, scratch_q8, stream);
    } else {
        launch_ptq1_gemv(W, X, Y, M, N, K, stream);
    }
}

void launch_f32_matmul(
    const float* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    hipStream_t stream)
{
    const int blocks = (N + 3) / 4;
    if (M == 2)      k_f32_matmul_w32_multi<2><<<blocks, 128, 0, stream>>>(W, X, Y, N, K);
    else if (M == 3) k_f32_matmul_w32_multi<3><<<blocks, 128, 0, stream>>>(W, X, Y, N, K);
    else if (M == 4) k_f32_matmul_w32_multi<4><<<blocks, 128, 0, stream>>>(W, X, Y, N, K);
    else {
        dim3 grid(blocks, M);
        k_f32_matmul_w32<<<grid, 128, 0, stream>>>(W, X, Y, M, N, K);
    }
}

void launch_ptq1_gemv_sdot4(
    const block_ptq1_0* W,
    const Q8ActBlock* X_q8,
    float* Y,
    int N, int K,
    const float* residual_add,
    hipStream_t stream)
{
    const int blocks = (N + 31) / 32;
    k_ptq1_gemv_sdot4<<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
}

void launch_ptq1_gemv_gate_up_swiglu_sdot4(
    const block_ptq1_0* W_gate,
    const block_ptq1_0* W_up,
    const Q8ActBlock* X_q8,
    float* Y,
    int N, int K,
    hipStream_t stream)
{
    const int blocks = (N + 15) / 16;
    k_ptq1_gemv_gate_up_swiglu_sdot4<<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
}

void launch_quantize_q8_act(
    const float* X,
    Q8ActBlock* out_q8,
    int K,
    hipStream_t stream)
{
    const int ngrp   = K / 32;
    const int blocks = (ngrp + 3) / 4;
    k_quantize_q8_act<<<blocks, 128, 0, stream>>>(X, out_q8, K);
}

void launch_quantize_q8_act_batch(
    const float* X,
    Q8ActBlock* out_q8,
    int M, int K,
    hipStream_t stream)
{
    const int ngrp = K / 32;
    dim3 grid((ngrp + 3) / 4, M);
    k_quantize_q8_act_batch<<<grid, 128, 0, stream>>>(X, out_q8, M, K);
}

void launch_ptq1_gemv_sdot4_multi(
    const block_ptq1_0* W,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    const float* residual_add,
    hipStream_t stream)
{
    if (M == 1) {
        launch_ptq1_gemv_sdot4(W, X_q8, Y, N, K, residual_add, stream);
        return;
    }
    const int blocks = (N + 15) / 16;
    if (M == 2)      k_ptq1_gemv_sdot4_multi<2><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else if (M == 3) k_ptq1_gemv_sdot4_multi<3><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else if (M == 4) k_ptq1_gemv_sdot4_multi<4><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else {
        const int q8_stride = K / 32;
        for (int m = 0; m < M; ++m) {
            launch_ptq1_gemv_sdot4(W, X_q8 + static_cast<int64_t>(m) * q8_stride,
                                   Y + static_cast<int64_t>(m) * N, N, K,
                                   residual_add ? (residual_add + static_cast<int64_t>(m) * N) : nullptr, stream);
        }
    }
}

void launch_ptq1_gemv_gate_up_swiglu_sdot4_multi(
    const block_ptq1_0* W_gate,
    const block_ptq1_0* W_up,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    hipStream_t stream)
{
    if (M == 1) {
        launch_ptq1_gemv_gate_up_swiglu_sdot4(W_gate, W_up, X_q8, Y, N, K, stream);
        return;
    }
    const int blocks = (N + 15) / 16;
    if (M == 2)      k_ptq1_gemv_gate_up_swiglu_sdot4_multi<2><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else if (M == 3) k_ptq1_gemv_gate_up_swiglu_sdot4_multi<3><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else if (M == 4) k_ptq1_gemv_gate_up_swiglu_sdot4_multi<4><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else {
        const int q8_stride = K / 32;
        for (int m = 0; m < M; ++m) {
            launch_ptq1_gemv_gate_up_swiglu_sdot4(W_gate, W_up, X_q8 + static_cast<int64_t>(m) * q8_stride,
                                                   Y + static_cast<int64_t>(m) * N, N, K, stream);
        }
    }
}

void launch_q4_0_gemv_sdot4(
    const block_q4_0* W,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    const float* residual_add,
    hipStream_t stream)
{
    const int blocks = (N + 15) / 16;
    if (M == 1)      k_q4_0_gemv_sdot4<1><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else if (M == 2) k_q4_0_gemv_sdot4<2><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else if (M == 3) k_q4_0_gemv_sdot4<3><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else if (M == 4) k_q4_0_gemv_sdot4<4><<<blocks, 128, 0, stream>>>(W, X_q8, Y, N, K, residual_add);
    else {
        const int q8_stride = K / 32;
        for (int m = 0; m < M; ++m) {
            k_q4_0_gemv_sdot4<1><<<blocks, 128, 0, stream>>>(
                W, X_q8 + static_cast<int64_t>(m) * q8_stride,
                Y + static_cast<int64_t>(m) * N, N, K,
                residual_add ? (residual_add + static_cast<int64_t>(m) * N) : nullptr);
        }
    }
}

void launch_q4_0_gemv_gate_up_swiglu_sdot4(
    const block_q4_0* W_gate,
    const block_q4_0* W_up,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    hipStream_t stream)
{
    const int blocks = (N + 15) / 16;
    if (M == 1)      k_q4_0_gemv_gate_up_swiglu_sdot4<1><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else if (M == 2) k_q4_0_gemv_gate_up_swiglu_sdot4<2><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else if (M == 3) k_q4_0_gemv_gate_up_swiglu_sdot4<3><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else if (M == 4) k_q4_0_gemv_gate_up_swiglu_sdot4<4><<<blocks, 128, 0, stream>>>(W_gate, W_up, X_q8, Y, N, K);
    else {
        const int q8_stride = K / 32;
        for (int m = 0; m < M; ++m) {
            k_q4_0_gemv_gate_up_swiglu_sdot4<1><<<blocks, 128, 0, stream>>>(
                W_gate, W_up, X_q8 + static_cast<int64_t>(m) * q8_stride,
                Y + static_cast<int64_t>(m) * N, N, K);
        }
    }
}

} // namespace bonsai
