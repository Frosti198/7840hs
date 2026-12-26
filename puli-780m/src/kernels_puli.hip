#include "kernels_puli.hpp"
#include <cmath>
#include <cstdio>

// =============================================================================
// Constant memory LUTs
// =============================================================================
__constant__ uint8_t  c_trit_u_lut[243][5]; // unsigned {0, 1, 2} for repack
__constant__ float    c_exp2_lut[256];
__constant__ float    c_exp2_lut_div50[256]; // pre-divided by 50 for exact int8 gain {31,43,56,74}/50
__constant__ float    c_gain_lut[4];
__constant__ uint32_t c_gain_i8[4];          // {31, 43, 56, 74}
__constant__ uint32_t c_gain_bias4[4];       // (128 - g) * 0x01010101u

void puli_init_luts() {
    uint8_t h_trit_u[243][5];
    for (int b = 0; b < 243; ++b) {
        int v = b;
        for (int p = 0; p < 5; ++p) {
            h_trit_u[b][p] = static_cast<uint8_t>(v % 3);
            v /= 3;
        }
    }
    float h_exp2[256], h_exp2_div50[256];
    for (int c = 0; c < 256; ++c) {
        float e = std::exp2((static_cast<float>(c) - 128.0f) / 24.0f);
        h_exp2[c]       = e;
        h_exp2_div50[c] = e * 0.02f;
    }
    float h_gain[4] = {0.62f, 0.86f, 1.12f, 1.48f};
    uint32_t h_gain_i8[4]    = {31u, 43u, 56u, 74u};
    uint32_t h_gain_bias4[4] = {
        (128u - 31u) * 0x01010101u,
        (128u - 43u) * 0x01010101u,
        (128u - 56u) * 0x01010101u,
        (128u - 74u) * 0x01010101u
    };

    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_trit_u_lut),     h_trit_u,     sizeof(h_trit_u));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_exp2_lut),       h_exp2,       sizeof(h_exp2));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_exp2_lut_div50), h_exp2_div50, sizeof(h_exp2_div50));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_gain_lut),       h_gain,       sizeof(h_gain));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_gain_i8),        h_gain_i8,    sizeof(h_gain_i8));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_gain_bias4),     h_gain_bias4, sizeof(h_gain_bias4));
}

// =============================================================================
// RDNA 3 helpers
// =============================================================================
__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = (int)(blockDim.x >> 5);
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = ((int)threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// RDNA 3 native 4x int8 dot product: unsigned {0,1,2} x signed int8 -> int32
__device__ __forceinline__ int32_t rdna3_sudot4(int32_t a_u8x4, int32_t b_i8x4, int32_t c) {
    return __builtin_amdgcn_sudot4(false, a_u8x4, true, b_i8x4, c, false);
}

__device__ __forceinline__ void puli_split_lanes(uint32_t packed, uint32_t& vlo, uint32_t& vhi) {
    vlo = (packed & 0x000000FFu) | ((packed & 0x0000FF00u) << 8);
    vhi = ((packed >> 16) & 0x000000FFu) | ((packed >> 8) & 0x00FF0000u);
}

__device__ __forceinline__ int32_t puli_trit_step_u8x4(uint32_t& vlo, uint32_t& vhi) {
    const uint32_t wlo = vlo * 3u;
    const uint32_t whi = vhi * 3u;
    vlo = wlo & 0x00FF00FFu;
    vhi = whi & 0x00FF00FFu;
    return static_cast<int32_t>(__builtin_amdgcn_perm(whi, wlo, 0x07050301u));
}

// Pass 10: Scale 4 unsigned trits {0,1,2} -> 4 signed int8 {-g, 0, +g} in 2 instructions (0 borrow!)
__device__ __forceinline__ int32_t puli_scale_trits_i8x4(uint32_t t_u8x4, uint32_t g_i8, uint32_t bias4) {
    return static_cast<int32_t>((t_u8x4 * g_i8 + bias4) ^ 0x80808080u);
}

// =============================================================================
// One-time GPU repack: 5-trit/byte q5 + g -> 28-byte PuliBlk128 (mul3 + perm layout!)
// =============================================================================
__global__ void k_repack_ternary_5toblk128(
    const uint8_t* __restrict__ q5,
    const uint8_t* __restrict__ g_in,
    PuliBlk128*    __restrict__ out_blk,
    int M, int K
) {
    uint64_t b128_idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_b128 = (uint64_t)M * (uint64_t)(K >> 7);
    if (b128_idx >= total_b128) return;

    uint64_t base_i = b128_idx << 7;
    auto get_trit = [&](int local_idx) -> uint32_t {
        uint64_t idx = base_i + local_idx;
        return (uint32_t)c_trit_u_lut[q5[idx / 5]][idx % 5];
    };
    auto enc5 = [&](uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) -> uint8_t {
        uint32_t val = t0 * 81u + t1 * 27u + t2 * 9u + t3 * 3u + t4;
        return (uint8_t)((val * 256u + 242u) / 243u);
    };
    auto enc4 = [&](uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) -> uint8_t {
        uint32_t val = t0 * 27u + t1 * 9u + t2 * 3u + t3;
        return (uint8_t)((val * 256u + 80u) / 81u);
    };

    PuliBlk128 blk;
    // w[0..3]: 4 groups x 4 bytes -> elements 0..79 (5 steps of 16 -> sub 0..4)
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t word = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint8_t enc = enc5(
                get_trit(0 * 16 + g * 4 + b),
                get_trit(1 * 16 + g * 4 + b),
                get_trit(2 * 16 + g * 4 + b),
                get_trit(3 * 16 + g * 4 + b),
                get_trit(4 * 16 + g * 4 + b)
            );
            word |= ((uint32_t)enc << (b * 8));
        }
        blk.w[g] = word;
    }

    // w[4..5]: 2 groups x 4 bytes -> elements 80..119 (5 steps of 8)
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t word = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint8_t enc = enc5(
                get_trit(80 + 0 * 8 + g * 4 + b),
                get_trit(80 + 1 * 8 + g * 4 + b),
                get_trit(80 + 2 * 8 + g * 4 + b),
                get_trit(80 + 3 * 8 + g * 4 + b),
                get_trit(80 + 4 * 8 + g * 4 + b)
            );
            word |= ((uint32_t)enc << (b * 8));
        }
        blk.w[4 + g] = word;
    }

    // w[6]: lo16 = 2 bytes of 4 trits -> elements 120..127
    // b0 encodes (120, 122, 124, 126), b1 encodes (121, 123, 125, 127)
    // step0 -> (120,121), step1 -> (122,123) => perm -> (120,121,122,123)
    // step2 -> (124,125), step3 -> (126,127) => perm -> (124,125,126,127)
    uint8_t qh0 = enc4(get_trit(120), get_trit(122), get_trit(124), get_trit(126));
    uint8_t qh1 = enc4(get_trit(121), get_trit(123), get_trit(125), get_trit(127));

    // hi16 = 16-bit gain g16 from g_in[b128_idx * 2 .. +1]
    uint32_t g16 = (uint32_t)g_in[b128_idx * 2] | ((uint32_t)g_in[b128_idx * 2 + 1] << 8);
    blk.w[6] = (uint32_t)qh0 | ((uint32_t)qh1 << 8) | (g16 << 16);

    out_blk[b128_idx] = blk;
}

void puli_repack_ternary_5toblk128(
    const uint8_t* d_q5, const uint8_t* d_g, PuliBlk128* d_blk,
    int M, int K, hipStream_t stream
) {
    uint64_t total_b128 = (uint64_t)M * (uint64_t)(K >> 7);
    uint64_t blocks = (total_b128 + 255) / 256;
    k_repack_ternary_5toblk128<<<(unsigned)blocks, 256, 0, stream>>>(d_q5, d_g, d_blk, M, K);
}

// Helper: dot product of 1 PuliBlk128 (128 weights) with 8 Q8Blk16 (xb[0..7])
__device__ __forceinline__ float puli_dot_blk128(const PuliBlk128& blk, const Q8Blk16* __restrict__ xb) {
    const uint32_t g16 = blk.w[6] >> 16;
    float acc = 0.0f;

    // Part 1: w[0..3] -> 5 steps -> sub 0..4 (elements 0..79)
    uint32_t vlo[4], vhi[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) puli_split_lanes(blk.w[g], vlo[g], vhi[g]);

    #pragma unroll
    for (int sub = 0; sub < 5; ++sub) {
        const Q8Blk16 x = xb[sub];
        int32_t sumi = 0;
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[0], vhi[0]), x.q[0], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[1], vhi[1]), x.q[1], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[2], vhi[2]), x.q[2], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[3], vhi[3]), x.q[3], sumi);
        acc = __builtin_fmaf(c_gain_lut[(g16 >> (sub * 2)) & 3u] * x.d, (float)(sumi - x.isum), acc);
    }

    // Part 2: w[4..5] -> 5 steps -> elements 80..119 (sub 5, sub 6, half of sub 7)
    puli_split_lanes(blk.w[4], vlo[0], vhi[0]);
    puli_split_lanes(blk.w[5], vlo[1], vhi[1]);

    // sub 5 (elements 80..95)
    {
        const Q8Blk16 x = xb[5];
        int32_t sumi = 0;
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[0], vhi[0]), x.q[0], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[1], vhi[1]), x.q[1], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[0], vhi[0]), x.q[2], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[1], vhi[1]), x.q[3], sumi);
        acc = __builtin_fmaf(c_gain_lut[(g16 >> 10) & 3u] * x.d, (float)(sumi - x.isum), acc);
    }
    // sub 6 (elements 96..111)
    {
        const Q8Blk16 x = xb[6];
        int32_t sumi = 0;
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[0], vhi[0]), x.q[0], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[1], vhi[1]), x.q[1], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[0], vhi[0]), x.q[2], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[1], vhi[1]), x.q[3], sumi);
        acc = __builtin_fmaf(c_gain_lut[(g16 >> 12) & 3u] * x.d, (float)(sumi - x.isum), acc);
    }
    // sub 7 (elements 112..119 from w[4..5] step 4 + elements 120..127 from w[6] lo16)
    {
        const Q8Blk16 x = xb[7];
        int32_t sumi = 0;
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[0], vhi[0]), x.q[0], sumi);
        sumi = rdna3_sudot4(puli_trit_step_u8x4(vlo[1], vhi[1]), x.q[1], sumi);

        uint32_t v = (blk.w[6] & 0x000000FFu) | ((blk.w[6] & 0x0000FF00u) << 8);
        uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
        uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
        int32_t q30 = static_cast<int32_t>(__builtin_amdgcn_perm(s1, s0, 0x07050301u));
        sumi = rdna3_sudot4(q30, x.q[2], sumi);

        uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
        uint32_t s3 = v * 3u;
        int32_t q31 = static_cast<int32_t>(__builtin_amdgcn_perm(s3, s2, 0x07050301u));
        sumi = rdna3_sudot4(q31, x.q[3], sumi);

        acc = __builtin_fmaf(c_gain_lut[(g16 >> 14) & 3u] * x.d, (float)(sumi - x.isum), acc);
    }
    return acc;
}

// =============================================================================
// Pass 8: Hybrid Warp-Shuffle + LDS 512-point Fast Walsh-Hadamard Transform
// Stages 0..5 (stride 1..32) run 100% in registers via __shfl_xor (0 LDS, 0 barriers!)
// Only stages 6..8 (stride 64..256) touch LDS -> 4 barriers instead of 10!
// =============================================================================
__device__ __forceinline__ void fwht512_fast(float v0, float v1, float* s, int tid) {
    // Stage 0: stride = 1 (in-thread)
    { float a = v0 + v1; v1 = v0 - v1; v0 = a; }

    // Stages 1..5: stride = 2, 4, 8, 16, 32 (in-warp __shfl_xor)
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float p0 = __shfl_xor(v0, d, 32);
        float p1 = __shfl_xor(v1, d, 32);
        bool hi = (lane & d) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
    }

    s[wid * 64 + lane * 2]     = v0;
    s[wid * 64 + lane * 2 + 1] = v1;
    __syncthreads();

    // Stages 6..8: stride = 64, 128, 256 (3 LDS passes)
    #pragma unroll
    for (int stride = 64; stride < 512; stride <<= 1) {
        int block = tid / stride;
        int off   = tid % stride;
        int i0    = block * (stride << 1) + off;
        int i1    = i0 + stride;
        float a = s[i0];
        float b = s[i1];
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }
    constexpr float INV_SQRT_512 = 0.044194173824159216f;
    s[tid]       *= INV_SQRT_512;
    s[tid + 256] *= INV_SQRT_512;
    __syncthreads();
}

__device__ __forceinline__ void fwht512_lds(float* s, int tid) {
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    float v0 = s[wid * 64 + lane * 2];
    float v1 = s[wid * 64 + lane * 2 + 1];
    __syncthreads();
    fwht512_fast(v0, v1, s, tid);
}

// =============================================================================
// Embedding lookup: 3-bit unpack + FWHT-512 * d + RMSNorm (eps=1e-5)
// =============================================================================
__global__ void k_embed_token(
    const uint8_t* __restrict__ emb_q,
    const __half*  __restrict__ emb_s,
    const __half*  __restrict__ emb_d,
    const int*     __restrict__ token_ptr,
    float* __restrict__ out,
    float rms_eps
) {
    int token_id = token_ptr[0];
    __shared__ float s_blk[512];
    __shared__ float s_red[32];

    const uint8_t* q_row = emb_q + (size_t)token_id * 2496;
    const __half*  s_row = emb_s + (size_t)token_id * 104;

    int tid = threadIdx.x;
    float sum_sq = 0.0f;

    for (int ch = 0; ch < 13; ++ch) {
        int base = ch * 512;
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int local = tid + rep * 256;
            int idx = base + local;
            int grp8 = idx >> 3;
            int sub  = idx & 7;
            const uint8_t* p3 = q_row + grp8 * 3;
            uint32_t packed = (uint32_t)p3[0] | ((uint32_t)p3[1] << 8) | ((uint32_t)p3[2] << 16);
            int qval = (packed >> (sub * 3)) & 7;
            float sc = __half2float(s_row[idx >> 6]);
            s_blk[local] = ((float)qval - 3.5f) * sc;
        }
        __syncthreads();

        fwht512_lds(s_blk, tid);

        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int local = tid + rep * 256;
            int idx = base + local;
            float v = s_blk[local] * __half2float(emb_d[idx]);
            out[idx] = v;
            sum_sq += v * v;
        }
        __syncthreads();
    }

    float total_sq = block_reduce_sum(sum_sq, s_red);
    float inv_rms = rsqrtf(total_sq / 6656.0f + rms_eps);

    for (int idx = tid; idx < 6656; idx += 256) {
        out[idx] *= inv_rms;
    }
}

void puli_embed_token_f32(
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const int* d_token_ptr, float* d_out, float rms_eps, hipStream_t stream
) {
    k_embed_token<<<1, 256, 0, stream>>>(d_emb_q, d_emb_s, d_emb_d, d_token_ptr, d_out, rms_eps);
}

// =============================================================================
// RMSNorm kernels
// =============================================================================
template <bool CENTERED>
__global__ void k_rmsnorm(
    const float* __restrict__ in,
    const hip_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    __shared__ float s_red[32];
    int tid = threadIdx.x;
    int dim4 = dim >> 2;
    const float4* in4  = reinterpret_cast<const float4*>(in);
    float4*       out4 = reinterpret_cast<float4*>(out);
    float ss = 0.0f;
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 v = in4[i];
        ss = __builtin_fmaf(v.x, v.x, __builtin_fmaf(v.y, v.y, __builtin_fmaf(v.z, v.z, __builtin_fmaf(v.w, v.w, ss))));
    }
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / (float)dim + eps);
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 v = in4[i];
        int base = i << 2;
        float w0 = float(w[base + 0]);
        float w1 = float(w[base + 1]);
        float w2 = float(w[base + 2]);
        float w3 = float(w[base + 3]);
        if constexpr (CENTERED) { w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f; }
        out4[i] = make_float4(v.x * inv * w0, v.y * inv * w1, v.z * inv * w2, v.w * inv * w3);
    }
}

void puli_centered_rmsnorm_f32(
    const float* d_in, const hip_bfloat16* d_w, float* d_out, int dim, float eps, hipStream_t stream
) {
    k_rmsnorm<true><<<1, 256, 0, stream>>>(d_in, d_w, d_out, dim, eps);
}

void puli_rmsnorm_f32(
    const float* d_in, const hip_bfloat16* d_w, float* d_out, int dim, float eps, hipStream_t stream
) {
    k_rmsnorm<false><<<1, 256, 0, stream>>>(d_in, d_w, d_out, dim, eps);
}

__global__ void k_centered_rmsnorm_res_add(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const hip_bfloat16* __restrict__ w,
    int dim,
    float eps
) {
    __shared__ float s_red[32];
    int tid = threadIdx.x;
    int dim4 = dim >> 2;
    float4*       x4  = reinterpret_cast<float4*>(x);
    const float4* br4 = reinterpret_cast<const float4*>(branch);
    float ss = 0.0f;
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 v = br4[i];
        ss = __builtin_fmaf(v.x, v.x, __builtin_fmaf(v.y, v.y, __builtin_fmaf(v.z, v.z, __builtin_fmaf(v.w, v.w, ss))));
    }
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / (float)dim + eps);
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 xv = x4[i];
        float4 bv = br4[i];
        int base = i << 2;
        xv.x = __builtin_fmaf(bv.x * inv, 1.0f + float(w[base + 0]), xv.x);
        xv.y = __builtin_fmaf(bv.y * inv, 1.0f + float(w[base + 1]), xv.y);
        xv.z = __builtin_fmaf(bv.z * inv, 1.0f + float(w[base + 2]), xv.z);
        xv.w = __builtin_fmaf(bv.w * inv, 1.0f + float(w[base + 3]), xv.w);
        x4[i] = xv;
    }
}

// Pass 18: Single-pass register-cached B=1 res_add + next RMSNorm (reads branch & x ONCE instead of twice!)
__global__ void k_res_add_and_next_rmsnorm(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const hip_bfloat16* __restrict__ w_post,
    const hip_bfloat16* __restrict__ w_next,
    float* __restrict__ norm_out,
    int dim,
    float post_eps,
    float next_eps
) {
    __shared__ float s_red[32];
    int tid  = threadIdx.x;
    int dim4 = dim >> 2;
    float4*       x4   = reinterpret_cast<float4*>(x);
    const float4* br4  = reinterpret_cast<const float4*>(branch);
    float4*       out4 = reinterpret_cast<float4*>(norm_out);

    float4 b_reg[7];
    float4 x_reg[7];

    float ss_br = 0.0f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int i = tid + k * 256;
        if (i < dim4) {
            float4 v = br4[i];
            b_reg[k] = v;
            ss_br = __builtin_fmaf(v.x, v.x, __builtin_fmaf(v.y, v.y, __builtin_fmaf(v.z, v.z, __builtin_fmaf(v.w, v.w, ss_br))));
        }
    }
    float inv_post = rsqrtf(block_reduce_sum(ss_br, s_red) / (float)dim + post_eps);

    float ss_x = 0.0f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int i = tid + k * 256;
        if (i < dim4) {
            float4 xv = x4[i];
            float4 bv = b_reg[k];
            int base = i << 2;
            xv.x = __builtin_fmaf(bv.x * inv_post, 1.0f + float(w_post[base + 0]), xv.x);
            xv.y = __builtin_fmaf(bv.y * inv_post, 1.0f + float(w_post[base + 1]), xv.y);
            xv.z = __builtin_fmaf(bv.z * inv_post, 1.0f + float(w_post[base + 2]), xv.z);
            xv.w = __builtin_fmaf(bv.w * inv_post, 1.0f + float(w_post[base + 3]), xv.w);
            x_reg[k] = xv;
            x4[i] = xv;
            ss_x = __builtin_fmaf(xv.x, xv.x, __builtin_fmaf(xv.y, xv.y, __builtin_fmaf(xv.z, xv.z, __builtin_fmaf(xv.w, xv.w, ss_x))));
        }
    }
    float inv_next = rsqrtf(block_reduce_sum(ss_x, s_red) / (float)dim + next_eps);

    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int i = tid + k * 256;
        if (i < dim4) {
            float4 xv = x_reg[k];
            int base = i << 2;
            out4[i] = make_float4(
                xv.x * inv_next * (1.0f + float(w_next[base + 0])),
                xv.y * inv_next * (1.0f + float(w_next[base + 1])),
                xv.z * inv_next * (1.0f + float(w_next[base + 2])),
                xv.w * inv_next * (1.0f + float(w_next[base + 3]))
            );
        }
    }
}

void puli_res_add_and_next_rmsnorm_f32(
    float* d_x, const float* d_branch, const hip_bfloat16* d_w_post,
    const hip_bfloat16* d_w_next, float* d_norm_out, int dim,
    float post_eps, float next_eps, hipStream_t stream
) {
    k_res_add_and_next_rmsnorm<<<1, 256, 0, stream>>>(d_x, d_branch, d_w_post, d_w_next, d_norm_out, dim, post_eps, next_eps);
}

// Pass 17: Single-pass register-cached res_add + next RMSNorm (reads branch & x ONCE instead of twice!)
__global__ void k_res_add_and_next_rmsnorm_batch(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const hip_bfloat16* __restrict__ w_post,
    const hip_bfloat16* __restrict__ w_next,
    float* __restrict__ norm_out,
    int dim,
    float post_eps,
    float next_eps
) {
    __shared__ float s_red[32];
    int b    = blockIdx.x;
    int tid  = threadIdx.x;
    int dim4 = dim >> 2;
    float4*       x4   = reinterpret_cast<float4*>(x + (size_t)b * dim);
    const float4* br4  = reinterpret_cast<const float4*>(branch + (size_t)b * dim);
    float4*       out4 = reinterpret_cast<float4*>(norm_out + (size_t)b * dim);

    // dim=6656 -> dim4=1664 -> max 7 float4 per thread (28 VGPRs, 0 spill!)
    float4 b_reg[7];
    float4 x_reg[7];

    float ss_br = 0.0f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int i = tid + k * 256;
        if (i < dim4) {
            float4 v = br4[i];
            b_reg[k] = v;
            ss_br = __builtin_fmaf(v.x, v.x, __builtin_fmaf(v.y, v.y, __builtin_fmaf(v.z, v.z, __builtin_fmaf(v.w, v.w, ss_br))));
        }
    }
    float inv_post = rsqrtf(block_reduce_sum(ss_br, s_red) / (float)dim + post_eps);

    float ss_x = 0.0f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int i = tid + k * 256;
        if (i < dim4) {
            float4 xv = x4[i];
            float4 bv = b_reg[k];
            int base = i << 2;
            xv.x = __builtin_fmaf(bv.x * inv_post, 1.0f + float(w_post[base + 0]), xv.x);
            xv.y = __builtin_fmaf(bv.y * inv_post, 1.0f + float(w_post[base + 1]), xv.y);
            xv.z = __builtin_fmaf(bv.z * inv_post, 1.0f + float(w_post[base + 2]), xv.z);
            xv.w = __builtin_fmaf(bv.w * inv_post, 1.0f + float(w_post[base + 3]), xv.w);
            x_reg[k] = xv;
            x4[i] = xv;
            ss_x = __builtin_fmaf(xv.x, xv.x, __builtin_fmaf(xv.y, xv.y, __builtin_fmaf(xv.z, xv.z, __builtin_fmaf(xv.w, xv.w, ss_x))));
        }
    }
    float inv_next = rsqrtf(block_reduce_sum(ss_x, s_red) / (float)dim + next_eps);

    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int i = tid + k * 256;
        if (i < dim4) {
            float4 xv = x_reg[k];
            int base = i << 2;
            out4[i] = make_float4(
                xv.x * inv_next * (1.0f + float(w_next[base + 0])),
                xv.y * inv_next * (1.0f + float(w_next[base + 1])),
                xv.z * inv_next * (1.0f + float(w_next[base + 2])),
                xv.w * inv_next * (1.0f + float(w_next[base + 3]))
            );
        }
    }
}

void puli_res_add_and_next_rmsnorm_batch_f32(
    float* d_x, const float* d_branch, const hip_bfloat16* d_w_post,
    const hip_bfloat16* d_w_next, float* d_norm_out, int dim, int B,
    float post_eps, float next_eps, hipStream_t stream
) {
    k_res_add_and_next_rmsnorm_batch<<<B, 256, 0, stream>>>(d_x, d_branch, d_w_post, d_w_next, d_norm_out, dim, post_eps, next_eps);
}

void puli_centered_rmsnorm_res_add_f32(
    float* d_x, const float* d_branch, const hip_bfloat16* d_w, int dim, float eps, hipStream_t stream
) {
    k_centered_rmsnorm_res_add<<<1, 256, 0, stream>>>(d_x, d_branch, d_w, dim, eps);
}

// =============================================================================
// Fused x_rot = FWHT_512(x * d_f16) -> fp32 (Pass 8: register-shuffle FWHT)
// =============================================================================
__global__ void k_mul_fwht512_f32(
    const float* __restrict__ x,
    const __half* __restrict__ d,
    float* __restrict__ out
) {
    __shared__ float s[512];
    int base = blockIdx.x * 512;
    int tid  = threadIdx.x;
    int idx  = base + tid * 2;
    float v0 = x[idx]     * __half2float(d[idx]);
    float v1 = x[idx + 1] * __half2float(d[idx + 1]);

    fwht512_fast(v0, v1, s, tid);

    out[base + tid]       = s[tid];
    out[base + tid + 256] = s[tid + 256];
}

void puli_mul_fwht512_f32(
    const float* d_x, const __half* d_d, float* d_out, int dim, hipStream_t stream
) {
    k_mul_fwht512_f32<<<dim / 512, 256, 0, stream>>>(d_x, d_d, d_out);
}

// Pass 13: Non-temporal 128-bit streaming load (compiles to global_load_b128 ..., slc dlc on gfx1103)
// Single-use weight matrices (6.34 GB/tok) bypass GL0/GL1 and stream past 2 MiB L2 so d_q8_ & KV stay hot!
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// =============================================================================
// Pass 13: 8-Warp Parallel Q8 Quantization helper (all 256 threads active, 0 extra barriers!)
// =============================================================================
__device__ __forceinline__ void quantize_s512_to_q8_parallel(
    const float* __restrict__ s,
    Q8Blk16*     __restrict__ out_q8_base,
    int tid
) {
    const int blk_id = tid >> 3;       // 0..31 (32 Q8Blk16 blocks per 512 elements)
    const int sub_id = tid & 7;        // 0..7  (8 threads per 16-element block, 2 elems/thread)
    const float a0 = s[blk_id * 16 + sub_id * 2 + 0];
    const float a1 = s[blk_id * 16 + sub_id * 2 + 1];

    float amax = fmaxf(fabsf(a0), fabsf(a1));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float scale = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q0 = max(-127, min(127, __float2int_rn(a0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(a1 * inv_s)));

    uint32_t p16 = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8);
    uint32_t hi16 = __shfl_xor(p16, 1, 32);

    int32_t isum = q0 + q1;
    isum += __shfl_xor(isum, 4, 32);
    isum += __shfl_xor(isum, 2, 32);
    isum += __shfl_xor(isum, 1, 32);

    Q8Blk16* dst = out_q8_base + blk_id;
    if ((sub_id & 1) == 0) {
        dst->q[sub_id >> 1] = (int32_t)(p16 | (hi16 << 16));
    }
    if (sub_id == 0) {
        dst->d    = scale;
        dst->isum = isum;
    }
}

// =============================================================================
// Fused x_rot = FWHT_512(x * d_f16) -> Q8Blk16[dim/16] (Pass 13: 8-warp parallel quant)
// =============================================================================
__global__ void k_mul_fwht512_q8(
    const float* __restrict__ x,
    const __half* __restrict__ d,
    Q8Blk16*     __restrict__ out_q8
) {
    __shared__ float s[512];
    int base = blockIdx.x * 512;
    int tid  = threadIdx.x; // 0..255
    int idx  = base + tid * 2;
    float v0 = x[idx]     * __half2float(d[idx]);
    float v1 = x[idx + 1] * __half2float(d[idx + 1]);

    fwht512_fast(v0, v1, s, tid);
    quantize_s512_to_q8_parallel(s, out_q8 + blockIdx.x * 32, tid);
}

__global__ void k_mul_fwht512_q8_x4(
    const float*  __restrict__ x,
    const __half* __restrict__ d0,
    const __half* __restrict__ d1,
    const __half* __restrict__ d2,
    const __half* __restrict__ d3,
    Q8Blk16*      __restrict__ out_q8,
    int n_blk16
) {
    __shared__ float s[512];
    const int blk512 = blockIdx.x;
    const int proj   = blockIdx.y; // 0..3
    const int tid    = threadIdx.x;
    const int idx    = blk512 * 512 + tid * 2;
    const __half* dp = (proj == 0) ? d0 : (proj == 1) ? d1 : (proj == 2) ? d2 : d3;

    float v0 = x[idx]     * __half2float(dp[idx]);
    float v1 = x[idx + 1] * __half2float(dp[idx + 1]);

    fwht512_fast(v0, v1, s, tid);
    quantize_s512_to_q8_parallel(s, out_q8 + proj * n_blk16 + blk512 * 32, tid);
}

__global__ void k_mul_fwht512_q8_x2(
    const float*  __restrict__ x,
    const __half* __restrict__ d0,
    const __half* __restrict__ d1,
    Q8Blk16*      __restrict__ out_q8,
    int n_blk16
) {
    __shared__ float s[512];
    const int blk512 = blockIdx.x;
    const int proj   = blockIdx.y; // 0..1
    const int tid    = threadIdx.x;
    const int idx    = blk512 * 512 + tid * 2;
    const __half* dp = (proj == 0) ? d0 : d1;

    float v0 = x[idx]     * __half2float(dp[idx]);
    float v1 = x[idx + 1] * __half2float(dp[idx + 1]);

    fwht512_fast(v0, v1, s, tid);
    quantize_s512_to_q8_parallel(s, out_q8 + proj * n_blk16 + blk512 * 32, tid);
}

void puli_mul_fwht512_q8(
    const float* d_x, const __half* d_d, Q8Blk16* d_q8_out, int dim, hipStream_t stream
) {
    k_mul_fwht512_q8<<<dim / 512, 256, 0, stream>>>(d_x, d_d, d_q8_out);
}

void puli_mul_fwht512_q8_x4(
    const float* d_x,
    const __half* d_d0, const __half* d_d1, const __half* d_d2, const __half* d_d3,
    Q8Blk16* d_q8_out, int dim, hipStream_t stream
) {
    dim3 grid(dim / 512, 4);
    k_mul_fwht512_q8_x4<<<grid, 256, 0, stream>>>(d_x, d_d0, d_d1, d_d2, d_d3, d_q8_out, dim / 16);
}

void puli_mul_fwht512_q8_x2(
    const float* d_x,
    const __half* d_d0, const __half* d_d1,
    Q8Blk16* d_q8_out, int dim, hipStream_t stream
) {
    dim3 grid(dim / 512, 2);
    k_mul_fwht512_q8_x2<<<grid, 256, 0, stream>>>(d_x, d_d0, d_d1, d_q8_out, dim / 16);
}

// Pass 15: Inline 1-cycle float gain lookup (eliminates 16 VMEM global_load_b32 per 128 weights!)
__device__ __forceinline__ float inline_gain_f32(uint32_t idx) {
    float g01 = (idx & 1u) ? 0.86f : 0.62f;
    float g23 = (idx & 1u) ? 1.48f : 1.12f;
    return (idx & 2u) ? g23 : g01;
}

// Pass 15: 1-cycle hardware v_exp_f32 (2^x) avoiding 6-op OCML exp2f wrapper
__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Helper: simultaneous dot product of 2 PuliBlk128 (row0 & row1) sharing ONE load of xb[0..7]!
__device__ __forceinline__ void puli_dot_blk128_x2(
    const PuliBlk128& blk0, const PuliBlk128& blk1,
    const Q8Blk16* __restrict__ xb,
    float& out0, float& out1
) {
    const uint32_t g16_0 = blk0.w[6] >> 16;
    const uint32_t g16_1 = blk1.w[6] >> 16;
    float acc0 = 0.0f, acc1 = 0.0f;

    uint32_t vlo0[4], vhi0[4], vlo1[4], vhi1[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        puli_split_lanes(blk0.w[g], vlo0[g], vhi0[g]);
        puli_split_lanes(blk1.w[g], vlo1[g], vhi1[g]);
    }

    #pragma unroll
    for (int sub = 0; sub < 5; ++sub) {
        const Q8Blk16 x = xb[sub];
        int32_t s0 = 0, s1 = 0;
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[0], vhi0[0]), x.q[0], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[1], vhi0[1]), x.q[1], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[2], vhi0[2]), x.q[2], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[3], vhi0[3]), x.q[3], s0);

        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[0], vhi1[0]), x.q[0], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[1], vhi1[1]), x.q[1], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[2], vhi1[2]), x.q[2], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[3], vhi1[3]), x.q[3], s1);

        acc0 = __builtin_fmaf(inline_gain_f32((g16_0 >> (sub * 2)) & 3u) * x.d, (float)(s0 - x.isum), acc0);
        acc1 = __builtin_fmaf(inline_gain_f32((g16_1 >> (sub * 2)) & 3u) * x.d, (float)(s1 - x.isum), acc1);
    }

    puli_split_lanes(blk0.w[4], vlo0[0], vhi0[0]);
    puli_split_lanes(blk0.w[5], vlo0[1], vhi0[1]);
    puli_split_lanes(blk1.w[4], vlo1[0], vhi1[0]);
    puli_split_lanes(blk1.w[5], vlo1[1], vhi1[1]);

    #pragma unroll
    for (int sub = 5; sub <= 6; ++sub) {
        const Q8Blk16 x = xb[sub];
        int32_t s0 = 0, s1 = 0;
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[0], vhi0[0]), x.q[0], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[1], vhi0[1]), x.q[1], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[0], vhi0[0]), x.q[2], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[1], vhi0[1]), x.q[3], s0);

        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[0], vhi1[0]), x.q[0], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[1], vhi1[1]), x.q[1], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[0], vhi1[0]), x.q[2], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[1], vhi1[1]), x.q[3], s1);

        acc0 = __builtin_fmaf(inline_gain_f32((g16_0 >> (sub * 2)) & 3u) * x.d, (float)(s0 - x.isum), acc0);
        acc1 = __builtin_fmaf(inline_gain_f32((g16_1 >> (sub * 2)) & 3u) * x.d, (float)(s1 - x.isum), acc1);
    }
    {
        const Q8Blk16 x = xb[7];
        int32_t s0 = 0, s1 = 0;
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[0], vhi0[0]), x.q[0], s0);
        s0 = rdna3_sudot4(puli_trit_step_u8x4(vlo0[1], vhi0[1]), x.q[1], s0);
        {
            uint32_t v = (blk0.w[6] & 0x000000FFu) | ((blk0.w[6] & 0x0000FF00u) << 8);
            uint32_t t0 = v * 3u; v = t0 & 0x00FF00FFu;
            uint32_t t1 = v * 3u; v = t1 & 0x00FF00FFu;
            s0 = rdna3_sudot4((int32_t)__builtin_amdgcn_perm(t1, t0, 0x07050301u), x.q[2], s0);
            uint32_t t2 = v * 3u; v = t2 & 0x00FF00FFu;
            uint32_t t3 = v * 3u;
            s0 = rdna3_sudot4((int32_t)__builtin_amdgcn_perm(t3, t2, 0x07050301u), x.q[3], s0);
        }

        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[0], vhi1[0]), x.q[0], s1);
        s1 = rdna3_sudot4(puli_trit_step_u8x4(vlo1[1], vhi1[1]), x.q[1], s1);
        {
            uint32_t v = (blk1.w[6] & 0x000000FFu) | ((blk1.w[6] & 0x0000FF00u) << 8);
            uint32_t t0 = v * 3u; v = t0 & 0x00FF00FFu;
            uint32_t t1 = v * 3u; v = t1 & 0x00FF00FFu;
            s1 = rdna3_sudot4((int32_t)__builtin_amdgcn_perm(t1, t0, 0x07050301u), x.q[2], s1);
            uint32_t t2 = v * 3u; v = t2 & 0x00FF00FFu;
            uint32_t t3 = v * 3u;
            s1 = rdna3_sudot4((int32_t)__builtin_amdgcn_perm(t3, t2, 0x07050301u), x.q[3], s1);
        }

        acc0 = __builtin_fmaf(inline_gain_f32((g16_0 >> 14) & 3u) * x.d, (float)(s0 - x.isum), acc0);
        acc1 = __builtin_fmaf(inline_gain_f32((g16_1 >> 14) & 3u) * x.d, (float)(s1 - x.isum), acc1);
    }
    out0 = acc0;
    out1 = acc1;
}

// =============================================================================
// Pass 15: Double-Buffered RDNA 3 sudot4 Ternary GEMV (hides DRAM latency behind dot loop!)
// =============================================================================
template <bool FUSED_SILU>
__global__ void k_gemv_ternary_sdot4(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk16*    __restrict__ x_q8,
    float*            __restrict__ y,
    int M, int K
) {
    __shared__ uint4 s_blk[2][8][2][56]; // 28 KiB LDS (2 WGs/CU, 0 __syncthreads!)

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    if (row0 >= M) return;
    const int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;

    const int n_blk128 = K >> 7;
    const PuliBlk128* b_0 = blk_arr + (size_t)row0 * n_blk128;
    const PuliBlk128* b_1 = blk_arr + (size_t)row1 * n_blk128;
    const uint8_t*    s_0 = s + (size_t)row0 * n_blk128;
    const uint8_t*    s_1 = s + (size_t)row1 * n_blk128;

    {
        int cnt0  = (n_blk128 < 32) ? n_blk128 : 32;
        int n_v40 = (cnt0 * 7) >> 2;
        const uint4* src0 = reinterpret_cast<const uint4*>(b_0);
        const uint4* src1 = reinterpret_cast<const uint4*>(b_1);
        uint4 a0 = make_uint4(0,0,0,0), a1 = make_uint4(0,0,0,0);
        uint4 c0 = make_uint4(0,0,0,0), c1 = make_uint4(0,0,0,0);
        if (lane < n_v40)      { a0 = nt_load_u4(src0 + lane);      a1 = nt_load_u4(src1 + lane); }
        if (lane + 32 < n_v40) { c0 = nt_load_u4(src0 + lane + 32); c1 = nt_load_u4(src1 + lane + 32); }
        if (lane < n_v40)      { s_blk[0][wid][0][lane]      = a0;  s_blk[0][wid][1][lane]      = a1; }
        if (lane + 32 < n_v40) { s_blk[0][wid][0][lane + 32] = c0;  s_blk[0][wid][1][lane + 32] = c1; }
        __builtin_amdgcn_wave_barrier();
    }

    float total0 = 0.0f;
    float total1 = 0.0f;

    int buf = 0;
    for (int t0 = 0; t0 < n_blk128; t0 += 32, buf ^= 1) {
        const int next_t0 = t0 + 32;
        const int next_cnt = (next_t0 < n_blk128) ? ((n_blk128 - next_t0 < 32) ? (n_blk128 - next_t0) : 32) : 0;
        const int next_nv4 = (next_cnt * 7) >> 2;
        uint4 p0a = make_uint4(0,0,0,0), p1a = make_uint4(0,0,0,0);
        uint4 p0b = make_uint4(0,0,0,0), p1b = make_uint4(0,0,0,0);

        if (next_cnt > 0) {
            const uint4* src0 = reinterpret_cast<const uint4*>(b_0 + next_t0);
            const uint4* src1 = reinterpret_cast<const uint4*>(b_1 + next_t0);
            if (lane < next_nv4)      { p0a = nt_load_u4(src0 + lane);      p1a = nt_load_u4(src1 + lane); }
            if (lane + 32 < next_nv4) { p0b = nt_load_u4(src0 + lane + 32); p1b = nt_load_u4(src1 + lane + 32); }
        }

        const int cnt = (n_blk128 - t0 < 32) ? (n_blk128 - t0) : 32;
        if (lane < cnt) {
            const PuliBlk128* s_b0 = reinterpret_cast<const PuliBlk128*>(s_blk[buf][wid][0]);
            const PuliBlk128* s_b1 = reinterpret_cast<const PuliBlk128*>(s_blk[buf][wid][1]);
            const int b128 = t0 + lane;
            const Q8Blk16* xb = x_q8 + (b128 << 3);
            float d0, d1;
            puli_dot_blk128_x2(s_b0[lane], s_b1[lane], xb, d0, d1);
            total0 = __builtin_fmaf(d0, fast_exp2f(__builtin_fmaf((float)s_0[b128], 1.0f / 24.0f, -128.0f / 24.0f)), total0);
            total1 = __builtin_fmaf(d1, fast_exp2f(__builtin_fmaf((float)s_1[b128], 1.0f / 24.0f, -128.0f / 24.0f)), total1);
        }

        if (next_cnt > 0) {
            const int nbuf = buf ^ 1;
            if (lane < next_nv4)      { s_blk[nbuf][wid][0][lane]      = p0a; s_blk[nbuf][wid][1][lane]      = p1a; }
            if (lane + 32 < next_nv4) { s_blk[nbuf][wid][0][lane + 32] = p0b; s_blk[nbuf][wid][1][lane + 32] = p1b; }
            __builtin_amdgcn_wave_barrier();
        }
    }

    total0 = warp_reduce_sum(total0);
    total1 = warp_reduce_sum(total1);
    if (lane == 0) {
        float v0 = total0 * __half2float(r[row0]);
        if constexpr (FUSED_SILU) {
            float g0 = y[row0];
            y[row0] = (g0 / (1.0f + expf(-g0))) * v0;
        } else {
            y[row0] = v0;
        }
        if (row1 != row0) {
            float v1 = total1 * __half2float(r[row1]);
            if constexpr (FUSED_SILU) {
                float g1 = y[row1];
                y[row1] = (g1 / (1.0f + expf(-g1))) * v1;
            } else {
                y[row1] = v1;
            }
        }
    }
}

void puli_gemv_ternary_sdot4(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, hipStream_t stream
) {
    int blocks = (M + 15) / 16;
    k_gemv_ternary_sdot4<false><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K);
}

void puli_gemv_ternary_sdot4_silu_mul(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_gate_inout, int M, int K, hipStream_t stream
) {
    int blocks = (M + 15) / 16;
    k_gemv_ternary_sdot4<true><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_gate_inout, M, K);
}

// =============================================================================
// Ultra-fast RDNA 3 sudot4 4-bit Quad GEMV (0-LDS, 2 rows/warp = 16 rows/block!)
// Used for k_proj, v_proj, and 672 MB lm_head!
// =============================================================================
__device__ __forceinline__ int32_t unpack_nibbles_4(uint32_t w16) {
    return (int32_t)(((w16      ) & 0x0Fu) |
                    (((w16 >>  4) & 0x0Fu) << 8) |
                    (((w16 >>  8) & 0x0Fu) << 16) |
                    (((w16 >> 12) & 0x0Fu) << 24));
}

// =============================================================================
// Pass 15: 100% Contiguous 16B-Stride Quad4 GEMV (0 LDS, Occ=16 even at 4 rows/warp!)
// =============================================================================
template <int ROWS_PER_WARP>
__global__ void k_gemv_quad4_sdot4(
    const uint8_t* __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 8 + wid) * ROWS_PER_WARP;
    if (row_base >= M) return;

    const int n_blocks64 = K >> 6;
    const int n_half64   = K >> 5;
    const uint4*  q_v4[ROWS_PER_WARP];
    const __half* s_r[ROWS_PER_WARP];
    float total[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int rr = (row_base + r < M) ? (row_base + r) : row_base;
        q_v4[r]  = reinterpret_cast<const uint4*>(q + (size_t)rr * (K >> 1));
        s_r[r]   = s + (size_t)rr * n_blocks64;
        total[r] = 0.0f;
    }

    for (int hb = lane; hb < n_half64; hb += 32) {
        uint4 wv[ROWS_PER_WARP];
        float sc[ROWS_PER_WARP];
        float acc[ROWS_PER_WARP];
        const int blk64 = hb >> 1;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wv[r]  = nt_load_u4(q_v4[r] + hb);
            sc[r]  = __half2float(s_r[r][blk64]);
            acc[r] = 0.0f;
        }

        const int base_b16 = hb << 1;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const Q8Blk16 xb = x_q8[base_b16 + sub];
            const int32_t xe0 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[1], (uint32_t)xb.q[0], 0x06040200u);
            const int32_t xo0 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[1], (uint32_t)xb.q[0], 0x07050301u);
            const int32_t xe1 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[3], (uint32_t)xb.q[2], 0x06040200u);
            const int32_t xo1 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[3], (uint32_t)xb.q[2], 0x07050301u);
            const float bias = 7.5f * (float)xb.isum;

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint32_t p_lo = (sub == 0) ? wv[r].x : wv[r].z;
                const uint32_t p_hi = (sub == 0) ? wv[r].y : wv[r].w;
                int32_t sr = 0;
                sr = rdna3_sudot4((int32_t)( p_lo       & 0x0F0F0F0Fu), xe0, sr);
                sr = rdna3_sudot4((int32_t)((p_lo >> 4) & 0x0F0F0F0Fu), xo0, sr);
                sr = rdna3_sudot4((int32_t)( p_hi       & 0x0F0F0F0Fu), xe1, sr);
                sr = rdna3_sudot4((int32_t)((p_hi >> 4) & 0x0F0F0F0Fu), xo1, sr);
                acc[r] = __builtin_fmaf(xb.d, (float)sr - bias, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            total[r] = __builtin_fmaf(acc[r], sc[r], total[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        total[r] = warp_reduce_sum(total[r]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (row_base + r < M) y[row_base + r] = total[r];
        }
    }
}

void puli_gemv_quad4_sdot4(
    const uint8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8, float* d_y,
    int M, int K, hipStream_t stream
) {
    if (M >= 4096) {
        int blocks = (M + 31) / 32;
        k_gemv_quad4_sdot4<4><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K);
    } else {
        int blocks = (M + 15) / 16;
        k_gemv_quad4_sdot4<2><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K);
    }
}

// Pass 21: Indexed-row Quad4 GEMV over Puli's already-loaded lm_head (0 extra weight VRAM!)
template <int ROWS_PER_WARP>
__global__ void k_gemv_quad4_sdot4_indexed(
    const uint8_t* __restrict__ q,
    const __half*  __restrict__ s,
    const int32_t* __restrict__ row_ids,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M_short, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 8 + wid) * ROWS_PER_WARP;
    if (row_base >= M_short) return;

    const int n_blocks64 = K >> 6;
    const int n_half64   = K >> 5;
    const uint4*  q_v4[ROWS_PER_WARP];
    const __half* s_r[ROWS_PER_WARP];
    float total[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int idx = (row_base + r < M_short) ? (row_base + r) : row_base;
        int rr  = row_ids[idx];
        q_v4[r]  = reinterpret_cast<const uint4*>(q + (size_t)rr * (K >> 1));
        s_r[r]   = s + (size_t)rr * n_blocks64;
        total[r] = 0.0f;
    }

    for (int hb = lane; hb < n_half64; hb += 32) {
        uint4 wv[ROWS_PER_WARP];
        float sc[ROWS_PER_WARP];
        float acc[ROWS_PER_WARP];
        const int blk64 = hb >> 1;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wv[r]  = nt_load_u4(q_v4[r] + hb);
            sc[r]  = __half2float(s_r[r][blk64]);
            acc[r] = 0.0f;
        }

        const int base_b16 = hb << 1;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const Q8Blk16 xb = x_q8[base_b16 + sub];
            const int32_t xe0 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[1], (uint32_t)xb.q[0], 0x06040200u);
            const int32_t xo0 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[1], (uint32_t)xb.q[0], 0x07050301u);
            const int32_t xe1 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[3], (uint32_t)xb.q[2], 0x06040200u);
            const int32_t xo1 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[3], (uint32_t)xb.q[2], 0x07050301u);
            const float bias = 7.5f * (float)xb.isum;

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint32_t p_lo = (sub == 0) ? wv[r].x : wv[r].z;
                const uint32_t p_hi = (sub == 0) ? wv[r].y : wv[r].w;
                int32_t sr = 0;
                sr = rdna3_sudot4((int32_t)( p_lo       & 0x0F0F0F0Fu), xe0, sr);
                sr = rdna3_sudot4((int32_t)((p_lo >> 4) & 0x0F0F0F0Fu), xo0, sr);
                sr = rdna3_sudot4((int32_t)( p_hi       & 0x0F0F0F0Fu), xe1, sr);
                sr = rdna3_sudot4((int32_t)((p_hi >> 4) & 0x0F0F0F0Fu), xo1, sr);
                acc[r] = __builtin_fmaf(xb.d, (float)sr - bias, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            total[r] = __builtin_fmaf(acc[r], sc[r], total[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        total[r] = warp_reduce_sum(total[r]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (row_base + r < M_short) y[row_base + r] = total[r];
        }
    }
}

void puli_gemv_quad4_sdot4_indexed(
    const uint8_t* d_q, const __half* d_s, const int32_t* d_row_ids,
    const Q8Blk16* d_x_q8, float* d_y, int M_short, int K, hipStream_t stream
) {
    if (M_short >= 4096) {
        int blocks = (M_short + 31) / 32;
        k_gemv_quad4_sdot4_indexed<4><<<blocks, 256, 0, stream>>>(d_q, d_s, d_row_ids, d_x_q8, d_y, M_short, K);
    } else {
        int blocks = (M_short + 15) / 16;
        k_gemv_quad4_sdot4_indexed<2><<<blocks, 256, 0, stream>>>(d_q, d_s, d_row_ids, d_x_q8, d_y, M_short, K);
    }
}

// =============================================================================
// Pass 9: Vectorized RDNA 3 sudot4 Int8 GEMV (18 protected v_proj layers, 2 rows/warp)
// =============================================================================
__global__ void k_gemv_int8_sdot4(
    const int8_t*  __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    if (row0 >= M) return;
    const int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;

    const int n_blocks64 = K >> 6;
    const uint4*  q0_v4 = reinterpret_cast<const uint4*>(q + (size_t)row0 * K);
    const uint4*  q1_v4 = reinterpret_cast<const uint4*>(q + (size_t)row1 * K);
    const __half* s0_r  = s + (size_t)row0 * n_blocks64;
    const __half* s1_r  = s + (size_t)row1 * n_blocks64;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int blk = lane; blk < n_blocks64; blk += 32) {
        const float sc0 = __half2float(s0_r[blk]);
        const float sc1 = __half2float(s1_r[blk]);
        const int base_b16 = blk << 2;
        float acc0 = 0.0f, acc1 = 0.0f;

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint4 w0 = nt_load_u4(q0_v4 + base_b16 + sub);
            const uint4 w1 = nt_load_u4(q1_v4 + base_b16 + sub);
            const Q8Blk16 xb = x_q8[base_b16 + sub];
            int32_t d0 = 0, d1 = 0;
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.x, true, xb.q[0], d0, false);
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.y, true, xb.q[1], d0, false);
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.z, true, xb.q[2], d0, false);
            d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0.w, true, xb.q[3], d0, false);

            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.x, true, xb.q[0], d1, false);
            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.y, true, xb.q[1], d1, false);
            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.z, true, xb.q[2], d1, false);
            d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1.w, true, xb.q[3], d1, false);

            acc0 = __builtin_fmaf(xb.d, (float)d0, acc0);
            acc1 = __builtin_fmaf(xb.d, (float)d1, acc1);
        }
        total0 = __builtin_fmaf(acc0, sc0, total0);
        total1 = __builtin_fmaf(acc1, sc1, total1);
    }

    total0 = warp_reduce_sum(total0);
    total1 = warp_reduce_sum(total1);
    if (lane == 0) {
        y[row0] = total0;
        if (row1 != row0) y[row1] = total1;
    }
}

void puli_gemv_int8_sdot4(
    const int8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8, float* d_y,
    int M, int K, hipStream_t stream
) {
    int blocks = (M + 15) / 16;
    k_gemv_int8_sdot4<<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K);
}

// =============================================================================
// QK-Norm + qk_scale_factor(3.87) + conditional NeoX RoPE + KV Cache write
// Supports O(1) H2O eviction (4 attention sinks + heavy-hitters + recent bonus)
// =============================================================================
__global__ void k_qk_norm_rope_kv_write(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    float*  __restrict__ h2o_scores,
    const int* __restrict__ pos_ptr,
    int cache_cap,
    int use_rope,
    float qk_scale,
    float rms_eps
) {
    __shared__ float s_red[32];
    __shared__ int   s_slot;
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ptr[0];

    float* vec = (h < 32) ? (q + h * 128) : (k + (h - 32) * 128);
    float x0 = vec[tid];
    float x1 = vec[tid + 64];

    float ss = x0 * x0 + x1 * x1;
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / 128.0f + rms_eps);
    if (h < 32) inv *= qk_scale;

    x0 *= inv;
    x1 *= inv;

    if (use_rope) {
        float freq = 1.0f / powf(500000.0f, (float)(tid * 2) / 128.0f);
        float ang  = (float)pos * freq;
        float cs, sn;
        sincosf(ang, &sn, &cs);
        float y0 = x0 * cs - x1 * sn;
        float y1 = x1 * cs + x0 * sn;
        x0 = y0;
        x1 = y1;
    }

    vec[tid]      = x0;
    vec[tid + 64] = x1;

    if (h >= 32) {
        int kv_h = h - 32;
        if (tid == 0) {
            int slot = pos % cache_cap;
            if (h2o_scores != nullptr) {
                if (pos < cache_cap) {
                    slot = pos;
                } else {
                    // Evict lowest-score slot outside the 4 attention sinks [0..3]
                    int best = 4;
                    float min_s = h2o_scores[4];
                    for (int s_i = 5; s_i < cache_cap; ++s_i) {
                        float sc = h2o_scores[s_i];
                        if (sc < min_s) { min_s = sc; best = s_i; }
                    }
                    slot = best;
                }
                if (kv_h == 0) {
                    h2o_scores[slot] = 1.0f; // recency bonus for newly inserted token
                }
            }
            s_slot = slot;
        }
        __syncthreads();
        int slot = s_slot;
        size_t off = ((size_t)slot * 2 + kv_h) * 128;
        k_cache[off + tid]      = __float2half(x0);
        k_cache[off + tid + 64] = __float2half(x1);
        const float* v_vec = v + kv_h * 128;
        v_cache[off + tid]      = __float2half(v_vec[tid]);
        v_cache[off + tid + 64] = __float2half(v_vec[tid + 64]);
    }
}

void puli_qk_norm_rope_kv_write(
    float* d_q, float* d_k, const float* d_v,
    __half* d_k_cache, __half* d_v_cache, float* d_h2o_scores,
    const int* d_pos_ptr, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream
) {
    k_qk_norm_rope_kv_write<<<34, 64, 0, stream>>>(
        d_q, d_k, d_v, d_k_cache, d_v_cache, d_h2o_scores,
        d_pos_ptr, cache_cap, use_rope, qk_scale, rms_eps
    );
}

// =============================================================================
// Pass 11: 16-Q-Head GQA Split-K=8 FlashDecoding (1 KV read per KV-head = 4x less KV BW!)
// =============================================================================
__global__ void k_gqa_attn_decode_splitk(
    const float*  __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float*        __restrict__ h2o_scores,
    float*        __restrict__ split_o,
    float*        __restrict__ split_ml,
    const int*    __restrict__ pos_ptr,
    int cache_cap,
    int sliding_win
) {
    constexpr int TILE_T = 32;
    __shared__ __half s_k[TILE_T][128];
    __shared__ __half s_v[TILE_T][128];

    const int tid      = threadIdx.x;       // 0..255 (8 warps = 16 Q-heads = 1 full KV-head)
    const int wid      = tid >> 5;          // 0..7
    const int lane     = tid & 31;          // 0..31 (4 elems/lane -> 128 head_dim)
    const int kvh      = blockIdx.x;        // 0..1
    const int split_id = blockIdx.y;        // 0..PULI_ATTN_SPLITS-1
    const int qh0      = kvh * 16 + wid * 2;
    const int qh1      = qh0 + 1;

    const int pos = pos_ptr[0];
    int start_t = 0;
    int end_t   = pos;
    if (h2o_scores != nullptr) {
        start_t = 0;
        end_t   = (pos < cache_cap) ? pos : (cache_cap - 1);
    } else if (sliding_win > 0 && pos >= sliding_win) {
        start_t = pos - sliding_win + 1;
    }

    const int total_len = end_t - start_t + 1;
    const int n_tiles   = (total_len + TILE_T - 1) / TILE_T;
    const int tps       = (n_tiles + PULI_ATTN_SPLITS - 1) / PULI_ATTN_SPLITS;
    const int my_start  = start_t + split_id * tps * TILE_T;
    int my_end          = my_start + tps * TILE_T - 1;
    if (my_end > end_t) my_end = end_t;

    const int ml_idx0 = (qh0 * PULI_ATTN_SPLITS + split_id) * 2;
    const int ml_idx1 = (qh1 * PULI_ATTN_SPLITS + split_id) * 2;
    if (my_start > end_t) {
        if (lane == 0) {
            split_ml[ml_idx0 + 0] = -1e30f;
            split_ml[ml_idx0 + 1] = 0.0f;
            split_ml[ml_idx1 + 0] = -1e30f;
            split_ml[ml_idx1 + 1] = 0.0f;
        }
        return;
    }

    constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    float4 qv0 = reinterpret_cast<const float4*>(q + qh0 * 128)[lane];
    qv0.x *= ATTN_SCALE_LOG2E; qv0.y *= ATTN_SCALE_LOG2E;
    qv0.z *= ATTN_SCALE_LOG2E; qv0.w *= ATTN_SCALE_LOG2E;

    float4 qv1 = reinterpret_cast<const float4*>(q + qh1 * 128)[lane];
    qv1.x *= ATTN_SCALE_LOG2E; qv1.y *= ATTN_SCALE_LOG2E;
    qv1.z *= ATTN_SCALE_LOG2E; qv1.w *= ATTN_SCALE_LOG2E;

    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float4 acc_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_max1 = -1e30f, l_sum1 = 0.0f;
    float4 acc_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int ld_t_base = tid >> 4;         // 0..15
    const int ld_c      = tid & 15;         // 0..15 (16 x uint4 = 128 __half)

    for (int t0 = my_start; t0 <= my_end; t0 += TILE_T) {
        int tile_len = my_end - t0 + 1;
        if (tile_len > TILE_T) tile_len = TILE_T;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int dt = ld_t_base + pass * 16;
            if (dt < tile_len) {
                int t    = t0 + dt;
                int slot = (h2o_scores != nullptr) ? t : (t % cache_cap);
                size_t off = ((size_t)slot * 2 + kvh) * 128;
                reinterpret_cast<uint4*>(s_k[dt])[ld_c] = reinterpret_cast<const uint4*>(k_cache + off)[ld_c];
                reinterpret_cast<uint4*>(s_v[dt])[ld_c] = reinterpret_cast<const uint4*>(v_cache + off)[ld_c];
            }
        }
        __syncthreads();

        for (int dt = 0; dt < tile_len; ++dt) {
            const __half2* kh2 = reinterpret_cast<const __half2*>(&s_k[dt][lane * 4]);
            float2 k01 = __half22float2(kh2[0]);
            float2 k23 = __half22float2(kh2[1]);

            float dot0 = __builtin_fmaf(qv0.x, k01.x, __builtin_fmaf(qv0.y, k01.y,
                         __builtin_fmaf(qv0.z, k23.x, qv0.w * k23.y)));
            float dot1 = __builtin_fmaf(qv1.x, k01.x, __builtin_fmaf(qv1.y, k01.y,
                         __builtin_fmaf(qv1.z, k23.x, qv1.w * k23.y)));

            float score0 = warp_reduce_sum(dot0);
            float score1 = warp_reduce_sum(dot1);

            float new_max0 = fmaxf(m_max0, score0);
            float alpha0   = fast_exp2f(m_max0 - new_max0);
            float p0       = fast_exp2f(score0 - new_max0);

            float new_max1 = fmaxf(m_max1, score1);
            float alpha1   = fast_exp2f(m_max1 - new_max1);
            float p1       = fast_exp2f(score1 - new_max1);

            const __half2* vh2 = reinterpret_cast<const __half2*>(&s_v[dt][lane * 4]);
            float2 v01 = __half22float2(vh2[0]);
            float2 v23 = __half22float2(vh2[1]);

            l_sum0   = __builtin_fmaf(l_sum0, alpha0, p0);
            acc_v0.x = __builtin_fmaf(p0, v01.x, acc_v0.x * alpha0);
            acc_v0.y = __builtin_fmaf(p0, v01.y, acc_v0.y * alpha0);
            acc_v0.z = __builtin_fmaf(p0, v23.x, acc_v0.z * alpha0);
            acc_v0.w = __builtin_fmaf(p0, v23.y, acc_v0.w * alpha0);
            m_max0   = new_max0;

            l_sum1   = __builtin_fmaf(l_sum1, alpha1, p1);
            acc_v1.x = __builtin_fmaf(p1, v01.x, acc_v1.x * alpha1);
            acc_v1.y = __builtin_fmaf(p1, v01.y, acc_v1.y * alpha1);
            acc_v1.z = __builtin_fmaf(p1, v23.x, acc_v1.z * alpha1);
            acc_v1.w = __builtin_fmaf(p1, v23.y, acc_v1.w * alpha1);
            m_max1   = new_max1;

            if (h2o_scores != nullptr && qh0 == 0 && lane == 0) {
                int slot = t0 + dt;
                h2o_scores[slot] = h2o_scores[slot] * 0.992f + p0;
            }
        }
        __syncthreads();
    }

    reinterpret_cast<float4*>(split_o + (size_t)(qh0 * PULI_ATTN_SPLITS + split_id) * 128)[lane] = acc_v0;
    reinterpret_cast<float4*>(split_o + (size_t)(qh1 * PULI_ATTN_SPLITS + split_id) * 128)[lane] = acc_v1;
    if (lane == 0) {
        split_ml[ml_idx0 + 0] = m_max0;
        split_ml[ml_idx0 + 1] = l_sum0;
        split_ml[ml_idx1 + 0] = m_max1;
        split_ml[ml_idx1 + 1] = l_sum1;
    }
}

__global__ void k_gqa_attn_decode_splitk_reduce(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    const float* __restrict__ gate,
    float*       __restrict__ out
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh   = blockIdx.x * 8 + wid;

    float m[PULI_ATTN_SPLITS], l[PULI_ATTN_SPLITS];
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < PULI_ATTN_SPLITS; ++s) {
        int idx = (qh * PULI_ATTN_SPLITS + s) * 2;
        m[s] = split_ml[idx + 0];
        l[s] = split_ml[idx + 1];
        if (l[s] > 0.0f && m[s] > m_max) m_max = m[s];
    }

    float l_tot = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < PULI_ATTN_SPLITS; ++s) {
        if (l[s] > 0.0f) {
            float w = exp2f(m[s] - m_max);
            l_tot = __builtin_fmaf(w, l[s], l_tot);
            float4 ov = reinterpret_cast<const float4*>(split_o + (size_t)(qh * PULI_ATTN_SPLITS + s) * 128)[lane];
            acc.x = __builtin_fmaf(w, ov.x, acc.x);
            acc.y = __builtin_fmaf(w, ov.y, acc.y);
            acc.z = __builtin_fmaf(w, ov.z, acc.z);
            acc.w = __builtin_fmaf(w, ov.w, acc.w);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4 gv = reinterpret_cast<const float4*>(gate + qh * 128)[lane];
    float4 res;
    res.x = (acc.x * inv_l) / (1.0f + expf(-gv.x));
    res.y = (acc.y * inv_l) / (1.0f + expf(-gv.y));
    res.z = (acc.z * inv_l) / (1.0f + expf(-gv.z));
    res.w = (acc.w * inv_l) / (1.0f + expf(-gv.w));
    reinterpret_cast<float4*>(out + qh * 128)[lane] = res;
}

void puli_gqa_attn_decode_gated(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_h2o_scores, const float* d_gate, float* d_out,
    float* d_split_o, float* d_split_ml,
    const int* d_pos_ptr, int cache_cap, int sliding_win, hipStream_t stream
) {
    dim3 grid(2, PULI_ATTN_SPLITS);
    k_gqa_attn_decode_splitk<<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_h2o_scores, d_split_o, d_split_ml,
        d_pos_ptr, cache_cap, sliding_win
    );
    k_gqa_attn_decode_splitk_reduce<<<4, 256, 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_out
    );
}

// =============================================================================
// Pass 11: 2-Stage GPU Top-K / Top-P Sampler (K <= 64, 4-byte D2H instead of 808 KB!)
// =============================================================================
__device__ __forceinline__ void warp_reduce_max_idx(float& v, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(v, off, 32);
        int   oi = __shfl_xor(idx, off, 32);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

__global__ void k_sample_topk_stage1(
    const float* __restrict__ logits,
    int vocab,
    int top_k,
    float* __restrict__ stage_vals,
    int*   __restrict__ stage_ids
) {
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * 256;

    float bv[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    int   bi[4] = { 0, 0, 0, 0 };
    int   min_slot = 0;
    float min_val  = -1e30f;

    for (int i = blockIdx.x * 256 + tid; i < vocab; i += stride) {
        float v = logits[i];
        if (v > min_val) {
            bv[min_slot] = v;
            bi[min_slot] = i;
            min_slot = 0;
            min_val = bv[0];
            if (bv[1] < min_val) { min_val = bv[1]; min_slot = 1; }
            if (bv[2] < min_val) { min_val = bv[2]; min_slot = 2; }
            if (bv[3] < min_val) { min_val = bv[3]; min_slot = 3; }
        }
    }

    __shared__ float s_v[1024];
    __shared__ int   s_i[1024];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        s_v[tid * 4 + c] = bv[c];
        s_i[tid * 4 + c] = bi[c];
    }
    __syncthreads();

    float* out_v = stage_vals + blockIdx.x * top_k;
    int*   out_i = stage_ids  + blockIdx.x * top_k;

    for (int pick = 0; pick < top_k; ++pick) {
        int base = tid * 4;
        float lv = s_v[base];
        int   li = base;
        #pragma unroll
        for (int c = 1; c < 4; ++c) {
            float cv = s_v[base + c];
            if (cv > lv) { lv = cv; li = base + c; }
        }
        warp_reduce_max_idx(lv, li);
        if (lane == 0) { s_wv[wid] = lv; s_wi[wid] = li; }
        __syncthreads();

        if (tid == 0) {
            float gv = s_wv[0];
            int   gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            out_v[pick] = gv;
            out_i[pick] = s_i[gi];
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }
}

__global__ void k_sample_topk_stage2(
    const float* __restrict__ stage_vals,
    const int*   __restrict__ stage_ids,
    int n_cand,
    int top_k,
    float temperature,
    float top_p,
    float out_mult,
    float softcap,
    float rand_u,
    int* __restrict__ out_tok
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_v[PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K];
    __shared__ int   s_i[PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ float top_v[PULI_SAMPLE_MAX_K];
    __shared__ int   top_i[PULI_SAMPLE_MAX_K];

    for (int i = tid; i < n_cand; i += 256) {
        s_v[i] = stage_vals[i];
        s_i[i] = stage_ids[i];
    }
    __syncthreads();

    for (int pick = 0; pick < top_k; ++pick) {
        float lv = -1e30f;
        int   li = 0;
        for (int i = tid; i < n_cand; i += 256) {
            float cv = s_v[i];
            if (cv > lv) { lv = cv; li = i; }
        }
        warp_reduce_max_idx(lv, li);
        if (lane == 0) { s_wv[wid] = lv; s_wi[wid] = li; }
        __syncthreads();

        if (tid == 0) {
            float gv = s_wv[0];
            int   gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            top_v[pick] = gv;
            top_i[pick] = s_i[gi];
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }

    __shared__ float probs[PULI_SAMPLE_MAX_K];
    if (tid == 0) {
        const float scale_cap = out_mult / softcap;
        const float inv_temp  = 1.0f / temperature;
        float max_l = tanhf(top_v[0] * scale_cap) * softcap;
        float sum = 0.0f;
        for (int i = 0; i < top_k; ++i) {
            float sc = tanhf(top_v[i] * scale_cap) * softcap;
            float p  = expf((sc - max_l) * inv_temp);
            probs[i] = p;
            sum += p;
        }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float cum = 0.0f;
        int   cut = top_k;
        for (int i = 0; i < top_k; ++i) {
            probs[i] *= inv_sum;
            cum += probs[i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
        float r   = rand_u * cum;
        float acc = 0.0f;
        int chosen = top_i[0];
        for (int i = 0; i < cut; ++i) {
            acc += probs[i];
            if (r <= acc) { chosen = top_i[i]; break; }
        }
        out_tok[0] = chosen;
    }
}

void puli_sample_topk_topp_f32(
    const float* d_logits, int vocab_size, int top_k,
    float temperature, float top_p, float out_mult, float softcap, float rand_u,
    float* d_stage_vals, int* d_stage_ids, int* d_out_tok, hipStream_t stream
) {
    k_sample_topk_stage1<<<PULI_SAMPLE_BLOCKS, 256, 0, stream>>>(
        d_logits, vocab_size, top_k, d_stage_vals, d_stage_ids
    );
    k_sample_topk_stage2<<<1, 256, 0, stream>>>(
        d_stage_vals, d_stage_ids, PULI_SAMPLE_BLOCKS * top_k, top_k,
        temperature, top_p, out_mult, softcap, rand_u, d_out_tok
    );
}

__global__ void k_extract_topk_stage2(
    const float* __restrict__ stage_vals,
    const int*   __restrict__ stage_ids,
    int n_cand,
    int top_k,
    float out_mult,
    float softcap,
    float* __restrict__ out_vals,
    int*   __restrict__ out_ids
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_v[PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K];
    __shared__ int   s_i[PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K];
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];

    for (int i = tid; i < n_cand; i += 256) {
        s_v[i] = stage_vals[i];
        s_i[i] = stage_ids[i];
    }
    __syncthreads();

    const float scale_cap = out_mult / softcap;
    for (int pick = 0; pick < top_k; ++pick) {
        float lv = -1e30f;
        int   li = 0;
        for (int i = tid; i < n_cand; i += 256) {
            float cv = s_v[i];
            if (cv > lv) { lv = cv; li = i; }
        }
        warp_reduce_max_idx(lv, li);
        if (lane == 0) { s_wv[wid] = lv; s_wi[wid] = li; }
        __syncthreads();

        if (tid == 0) {
            float gv = s_wv[0];
            int   gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv) { gv = s_wv[w]; gi = s_wi[w]; }
            }
            out_vals[pick] = tanhf(gv * scale_cap) * softcap;
            out_ids[pick]  = s_i[gi];
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }
}

void puli_extract_topk_batch_f32(
    const float* d_logits, int vocab_size, int B, int top_k,
    float out_mult, float softcap,
    float* d_stage_vals, int* d_stage_ids,
    float* d_out_vals, int* d_out_ids, hipStream_t stream
) {
    for (int b = 0; b < B; ++b) {
        const float* row = d_logits + (size_t)b * vocab_size;
        k_sample_topk_stage1<<<PULI_SAMPLE_BLOCKS, 256, 0, stream>>>(
            row, vocab_size, top_k, d_stage_vals, d_stage_ids
        );
        k_extract_topk_stage2<<<1, 256, 0, stream>>>(
            d_stage_vals, d_stage_ids, PULI_SAMPLE_BLOCKS * top_k, top_k,
            out_mult, softcap, d_out_vals + (size_t)b * top_k, d_out_ids + (size_t)b * top_k
        );
    }
}

// =============================================================================
// Fused SiLU(gate) * up
// =============================================================================
__global__ void k_silu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

void puli_silu_mul_f32(
    const float* d_gate, const float* d_up, float* d_out, int dim, hipStream_t stream
) {
    k_silu_mul<<<(dim + 255) / 256, 256, 0, stream>>>(d_gate, d_up, d_out, dim);
}

// =============================================================================
// Pass 14: 12-Block All-CU GPU Argmax over vocab_size (202048)
// =============================================================================
__global__ void k_argmax_stage1(
    const float* __restrict__ logits, int n,
    float* __restrict__ stage_vals, int* __restrict__ stage_ids
) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int stride = gridDim.x * 256;

    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    warp_reduce_max_idx(best_v, best_i);
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();

    if (tid == 0) {
        float gv = s_v[0];
        int   gi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv) { gv = s_v[w]; gi = s_i[w]; }
        }
        stage_vals[blockIdx.x] = gv;
        stage_ids[blockIdx.x]  = gi;
    }
}

__global__ void k_argmax_stage2(
    const float* __restrict__ stage_vals, const int* __restrict__ stage_ids,
    int n_blocks, int* __restrict__ out_idx
) {
    const int lane = threadIdx.x;
    float v = (lane < n_blocks) ? stage_vals[lane] : -1e30f;
    int   i = (lane < n_blocks) ? stage_ids[lane]  : 0;
    warp_reduce_max_idx(v, i);
    if (lane == 0) out_idx[0] = i;
}

void puli_argmax_f32(
    const float* d_logits, int vocab_size, int* d_argmax,
    float* d_stage_vals, int* d_stage_ids, hipStream_t stream
) {
    k_argmax_stage1<<<PULI_SAMPLE_BLOCKS, 256, 0, stream>>>(d_logits, vocab_size, d_stage_vals, d_stage_ids);
    k_argmax_stage2<<<1, 32, 0, stream>>>(d_stage_vals, d_stage_ids, PULI_SAMPLE_BLOCKS, d_argmax);
}

// =============================================================================
// Pass 14: Per-Head Symmetric INT8 KV Cache Kernels (1.97x less VRAM & 2x less KV BW)
// =============================================================================
__device__ __forceinline__ float block_reduce_max_64(float v, float* s_red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    return fmaxf(s_red[0], s_red[1]);
}

__global__ void k_qk_norm_rope_kv_write_i8(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
    __half* __restrict__ k_scale, __half* __restrict__ v_scale,
    const int* __restrict__ pos_ptr, int cache_cap, int use_rope,
    float qk_scale, float rms_eps
) {
    __shared__ float s_red[32];
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos_ptr[0];

    float* vec = (h < 32) ? (q + h * 128) : (k + (h - 32) * 128);
    float x0 = vec[tid];
    float x1 = vec[tid + 64];

    float total = block_reduce_sum(x0 * x0 + x1 * x1, s_red);
    float inv = rsqrtf(total / 128.0f + rms_eps);
    if (h < 32) inv *= qk_scale;
    x0 *= inv;
    x1 *= inv;

    if (use_rope) {
        float freq = 1.0f / powf(500000.0f, (float)(tid * 2) / 128.0f);
        float ang  = (float)pos * freq;
        float cs, sn;
        sincosf(ang, &sn, &cs);
        float y0 = x0 * cs - x1 * sn;
        float y1 = x1 * cs + x0 * sn;
        x0 = y0; x1 = y1;
    }
    vec[tid]      = x0;
    vec[tid + 64] = x1;

    if (h >= 32) {
        int kv_h = h - 32;
        int slot = pos % cache_cap;
        size_t sc_idx = (size_t)slot * 2 + kv_h;
        size_t off = sc_idx * 128;

        float k_amax = block_reduce_max_64(fmaxf(fabsf(x0), fabsf(x1)), s_red);
        float k_inv  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        if (tid == 0) k_scale[sc_idx] = __float2half(k_amax * (1.0f / 127.0f));
        k_cache[off + tid]      = (int8_t)max(-127, min(127, __float2int_rn(x0 * k_inv)));
        k_cache[off + tid + 64] = (int8_t)max(-127, min(127, __float2int_rn(x1 * k_inv)));

        const float* v_vec = v + kv_h * 128;
        float v0 = v_vec[tid], v1 = v_vec[tid + 64];
        float v_amax = block_reduce_max_64(fmaxf(fabsf(v0), fabsf(v1)), s_red);
        float v_inv  = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (tid == 0) v_scale[sc_idx] = __float2half(v_amax * (1.0f / 127.0f));
        v_cache[off + tid]      = (int8_t)max(-127, min(127, __float2int_rn(v0 * v_inv)));
        v_cache[off + tid + 64] = (int8_t)max(-127, min(127, __float2int_rn(v1 * v_inv)));
    }
}

void puli_qk_norm_rope_kv_write_i8(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache, int8_t* d_v_cache,
    __half* d_k_scale, __half* d_v_scale,
    const int* d_pos_ptr, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream
) {
    k_qk_norm_rope_kv_write_i8<<<34, 64, 0, stream>>>(
        d_q, d_k, d_v, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        d_pos_ptr, cache_cap, use_rope, qk_scale, rms_eps
    );
}

__global__ void k_gqa_attn_decode_splitk_i8(
    const float*  __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    float*        __restrict__ split_o,
    float*        __restrict__ split_ml,
    const int*    __restrict__ pos_ptr,
    int cache_cap,
    int sliding_win
) {
    constexpr int TILE_T = 32;
    __shared__ int8_t s_k[TILE_T][128]; // 4 KiB
    __shared__ int8_t s_v[TILE_T][128]; // 4 KiB
    __shared__ float  s_ks[TILE_T];
    __shared__ float  s_vs[TILE_T];

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int kvh      = blockIdx.x;
    const int split_id = blockIdx.y;
    const int qh0      = kvh * 16 + wid * 2;
    const int qh1      = qh0 + 1;

    const int pos = pos_ptr[0];
    int start_t = (sliding_win > 0 && pos >= sliding_win) ? (pos - sliding_win + 1) : 0;
    const int end_t = pos;

    const int total_len = end_t - start_t + 1;
    const int n_tiles   = (total_len + TILE_T - 1) / TILE_T;
    const int tps       = (n_tiles + PULI_ATTN_SPLITS - 1) / PULI_ATTN_SPLITS;
    const int my_start  = start_t + split_id * tps * TILE_T;
    int my_end          = my_start + tps * TILE_T - 1;
    if (my_end > end_t) my_end = end_t;

    const int ml_idx0 = (qh0 * PULI_ATTN_SPLITS + split_id) * 2;
    const int ml_idx1 = (qh1 * PULI_ATTN_SPLITS + split_id) * 2;
    if (my_start > end_t) {
        if (lane == 0) {
            split_ml[ml_idx0 + 0] = -1e30f; split_ml[ml_idx0 + 1] = 0.0f;
            split_ml[ml_idx1 + 0] = -1e30f; split_ml[ml_idx1 + 1] = 0.0f;
        }
        return;
    }

    constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    float4 qv0 = reinterpret_cast<const float4*>(q + qh0 * 128)[lane];
    qv0.x *= ATTN_SCALE_LOG2E; qv0.y *= ATTN_SCALE_LOG2E; qv0.z *= ATTN_SCALE_LOG2E; qv0.w *= ATTN_SCALE_LOG2E;
    float4 qv1 = reinterpret_cast<const float4*>(q + qh1 * 128)[lane];
    qv1.x *= ATTN_SCALE_LOG2E; qv1.y *= ATTN_SCALE_LOG2E; qv1.z *= ATTN_SCALE_LOG2E; qv1.w *= ATTN_SCALE_LOG2E;

    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float4 acc_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_max1 = -1e30f, l_sum1 = 0.0f;
    float4 acc_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int ld_t = tid >> 3;
    const int ld_c = tid & 7;

    for (int t0 = my_start; t0 <= my_end; t0 += TILE_T) {
        int tile_len = my_end - t0 + 1;
        if (tile_len > TILE_T) tile_len = TILE_T;

        if (ld_t < tile_len) {
            int slot = t0 + ld_t;
            if (slot >= cache_cap) slot -= cache_cap;
            size_t sc_idx = (size_t)slot * 2 + kvh;
            size_t off = sc_idx * 128;
            reinterpret_cast<uint4*>(s_k[ld_t])[ld_c] = reinterpret_cast<const uint4*>(k_cache + off)[ld_c];
            reinterpret_cast<uint4*>(s_v[ld_t])[ld_c] = reinterpret_cast<const uint4*>(v_cache + off)[ld_c];
            if (ld_c == 0) {
                s_ks[ld_t] = __half2float(k_scale[sc_idx]);
                s_vs[ld_t] = __half2float(v_scale[sc_idx]);
            }
        }
        __syncthreads();

        for (int dt = 0; dt < tile_len; ++dt) {
            const uint32_t k4 = *reinterpret_cast<const uint32_t*>(&s_k[dt][lane * 4]);
            const float ks = s_ks[dt];
            float k0 = (float)(int8_t)(k4);
            float k1 = (float)(int8_t)(k4 >> 8);
            float k2 = (float)(int8_t)(k4 >> 16);
            float k3 = (float)(int8_t)(k4 >> 24);

            float dot0 = __builtin_fmaf(qv0.x, k0, __builtin_fmaf(qv0.y, k1, __builtin_fmaf(qv0.z, k2, qv0.w * k3))) * ks;
            float dot1 = __builtin_fmaf(qv1.x, k0, __builtin_fmaf(qv1.y, k1, __builtin_fmaf(qv1.z, k2, qv1.w * k3))) * ks;

            float score0 = warp_reduce_sum(dot0);
            float score1 = warp_reduce_sum(dot1);

            float new_max0 = fmaxf(m_max0, score0);
            float alpha0   = fast_exp2f(m_max0 - new_max0);
            float p0       = fast_exp2f(score0 - new_max0);

            float new_max1 = fmaxf(m_max1, score1);
            float alpha1   = fast_exp2f(m_max1 - new_max1);
            float p1       = fast_exp2f(score1 - new_max1);

            const uint32_t v4 = *reinterpret_cast<const uint32_t*>(&s_v[dt][lane * 4]);
            float vs = s_vs[dt];
            float p0v = p0 * vs, p1v = p1 * vs;
            float v0 = (float)(int8_t)(v4);
            float v1 = (float)(int8_t)(v4 >> 8);
            float v2 = (float)(int8_t)(v4 >> 16);
            float v3 = (float)(int8_t)(v4 >> 24);

            l_sum0   = __builtin_fmaf(l_sum0, alpha0, p0);
            acc_v0.x = __builtin_fmaf(p0v, v0, acc_v0.x * alpha0);
            acc_v0.y = __builtin_fmaf(p0v, v1, acc_v0.y * alpha0);
            acc_v0.z = __builtin_fmaf(p0v, v2, acc_v0.z * alpha0);
            acc_v0.w = __builtin_fmaf(p0v, v3, acc_v0.w * alpha0);
            m_max0   = new_max0;

            l_sum1   = __builtin_fmaf(l_sum1, alpha1, p1);
            acc_v1.x = __builtin_fmaf(p1v, v0, acc_v1.x * alpha1);
            acc_v1.y = __builtin_fmaf(p1v, v1, acc_v1.y * alpha1);
            acc_v1.z = __builtin_fmaf(p1v, v2, acc_v1.z * alpha1);
            acc_v1.w = __builtin_fmaf(p1v, v3, acc_v1.w * alpha1);
            m_max1   = new_max1;
        }
        __syncthreads();
    }

    reinterpret_cast<float4*>(split_o + (size_t)(qh0 * PULI_ATTN_SPLITS + split_id) * 128)[lane] = acc_v0;
    reinterpret_cast<float4*>(split_o + (size_t)(qh1 * PULI_ATTN_SPLITS + split_id) * 128)[lane] = acc_v1;
    if (lane == 0) {
        split_ml[ml_idx0 + 0] = m_max0; split_ml[ml_idx0 + 1] = l_sum0;
        split_ml[ml_idx1 + 0] = m_max1; split_ml[ml_idx1 + 1] = l_sum1;
    }
}

void puli_gqa_attn_decode_gated_i8(
    const float* d_q, const int8_t* d_k_cache, const int8_t* d_v_cache,
    const __half* d_k_scale, const __half* d_v_scale,
    const float* d_gate, float* d_out, float* d_split_o, float* d_split_ml,
    const int* d_pos_ptr, int cache_cap, int sliding_win, hipStream_t stream
) {
    dim3 grid(2, PULI_ATTN_SPLITS);
    k_gqa_attn_decode_splitk_i8<<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        d_split_o, d_split_ml, d_pos_ptr, cache_cap, sliding_win
    );
    k_gqa_attn_decode_splitk_reduce<<<4, 256, 0, stream>>>(
        d_split_o, d_split_ml, d_gate, d_out
    );
}

// =============================================================================
// Pass 4: Batched kernels (1 <= B <= 16) — read weights ONCE for all B tokens!
// =============================================================================
__global__ void k_embed_tokens_batch(
    const uint8_t* __restrict__ emb_q,
    const __half*  __restrict__ emb_s,
    const __half*  __restrict__ emb_d,
    const int*     __restrict__ tokens,
    float*         __restrict__ out,
    float rms_eps
) {
    int b = blockIdx.x;
    int token_id = tokens[b];
    float* out_b = out + (size_t)b * 6656;

    __shared__ float s_blk[512];
    __shared__ float s_red[32];

    const uint8_t* q_row = emb_q + (size_t)token_id * 2496;
    const __half*  s_row = emb_s + (size_t)token_id * 104;

    int tid = threadIdx.x;
    float sum_sq = 0.0f;

    for (int ch = 0; ch < 13; ++ch) {
        int base = ch * 512;
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int local = tid + rep * 256;
            int idx = base + local;
            int grp8 = idx >> 3;
            int sub  = idx & 7;
            const uint8_t* p3 = q_row + grp8 * 3;
            uint32_t packed = (uint32_t)p3[0] | ((uint32_t)p3[1] << 8) | ((uint32_t)p3[2] << 16);
            int qval = (packed >> (sub * 3)) & 7;
            float sc = __half2float(s_row[idx >> 6]);
            s_blk[local] = ((float)qval - 3.5f) * sc;
        }
        __syncthreads();
        fwht512_lds(s_blk, tid);
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int local = tid + rep * 256;
            int idx = base + local;
            float v = s_blk[local] * __half2float(emb_d[idx]);
            out_b[idx] = v;
            sum_sq += v * v;
        }
        __syncthreads();
    }

    if (rms_eps >= 0.0f) {
        float total_sq = block_reduce_sum(sum_sq, s_red);
        float inv_rms = rsqrtf(total_sq / 6656.0f + rms_eps);
        for (int idx = tid; idx < 6656; idx += 256) out_b[idx] *= inv_rms;
    }
}

void puli_embed_tokens_batch_f32(
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const int* d_tokens, int B, float* d_out, float rms_eps, hipStream_t stream
) {
    k_embed_tokens_batch<<<B, 256, 0, stream>>>(d_emb_q, d_emb_s, d_emb_d, d_tokens, d_out, rms_eps);
}

void puli_embed_tokens_batch_raw_f32(
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const int* d_tokens, int B, float* d_out, hipStream_t stream
) {
    k_embed_tokens_batch<<<B, 256, 0, stream>>>(d_emb_q, d_emb_s, d_emb_d, d_tokens, d_out, -1.0f);
}

template <bool CENTERED>
__global__ void k_rmsnorm_batch(
    const float* __restrict__ in, const hip_bfloat16* __restrict__ w,
    float* __restrict__ out, int dim, float eps
) {
    int b = blockIdx.x;
    const float* in_b = in + (size_t)b * dim;
    float* out_b = out + (size_t)b * dim;
    __shared__ float s_red[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) { float v = in_b[i]; ss += v * v; }
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        float wf = float(w[i]);
        if constexpr (CENTERED) wf += 1.0f;
        out_b[i] = in_b[i] * inv * wf;
    }
}

void puli_centered_rmsnorm_batch_f32(
    const float* d_in, const hip_bfloat16* d_w, float* d_out, int dim, int B, float eps, hipStream_t stream
) {
    k_rmsnorm_batch<true><<<B, 256, 0, stream>>>(d_in, d_w, d_out, dim, eps);
}

void puli_rmsnorm_batch_f32(
    const float* d_in, const hip_bfloat16* d_w, float* d_out, int dim, int B, float eps, hipStream_t stream
) {
    k_rmsnorm_batch<false><<<B, 256, 0, stream>>>(d_in, d_w, d_out, dim, eps);
}

__global__ void k_centered_rmsnorm_res_add_batch(
    float* __restrict__ x, const float* __restrict__ branch,
    const hip_bfloat16* __restrict__ w, int dim, float eps
) {
    int b = blockIdx.x;
    float* x_b = x + (size_t)b * dim;
    const float* br_b = branch + (size_t)b * dim;
    __shared__ float s_red[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) { float v = br_b[i]; ss += v * v; }
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        x_b[i] += br_b[i] * inv * (1.0f + float(w[i]));
    }
}

void puli_centered_rmsnorm_res_add_batch_f32(
    float* d_x, const float* d_branch, const hip_bfloat16* d_w, int dim, int B, float eps, hipStream_t stream
) {
    k_centered_rmsnorm_res_add_batch<<<B, 256, 0, stream>>>(d_x, d_branch, d_w, dim, eps);
}

template <bool COL_MAJOR>
__global__ void k_mul_fwht512_q8_batch(
    const float* __restrict__ x, const __half* __restrict__ d,
    Q8Blk16* __restrict__ out_q8, int dim, int B
) {
    __shared__ float s[512];
    int ch = blockIdx.x;
    int b  = blockIdx.y;
    int base = ch * 512;
    int tid  = threadIdx.x;
    const float* xb = x + (size_t)b * dim;
    int idx = base + tid * 2;
    float v0 = xb[idx]     * __half2float(d[idx]);
    float v1 = xb[idx + 1] * __half2float(d[idx + 1]);
    fwht512_fast(v0, v1, s, tid);
    if (tid < 32) {
        const float* p = s + tid * 16;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(p[i]));
        float scale = amax / 127.0f;
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        Q8Blk16 blk;
        blk.d = scale;
        int32_t isum = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t packed = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int qi = __float2int_rn(p[g * 4 + j] * inv_s);
                qi = max(-127, min(127, qi));
                isum += qi;
                packed |= ((uint32_t)(uint8_t)(int8_t)qi << (j * 8));
            }
            blk.q[g] = (int32_t)packed;
        }
        blk.isum = isum;
        if constexpr (COL_MAJOR) {
            // [n_blk16][B] layout for 100% coalesced WMMA16 loads across tokens!
            out_q8[(size_t)(ch * 32 + tid) * B + b] = blk;
        } else {
            // [B][n_blk16] layout for Quad4 LDS & B<=6 sdot4
            out_q8[(size_t)b * (dim >> 4) + ch * 32 + tid] = blk;
        }
    }
}

void puli_mul_fwht512_q8_batch(
    const float* d_x, const __half* d_d, Q8Blk16* d_q8_out, int dim, int B, hipStream_t stream, bool col_major
) {
    dim3 grid(dim / 512, B);
    if (col_major) {
        k_mul_fwht512_q8_batch<true><<<grid, 256, 0, stream>>>(d_x, d_d, d_q8_out, dim, B);
    } else {
        k_mul_fwht512_q8_batch<false><<<grid, 256, 0, stream>>>(d_x, d_d, d_q8_out, dim, B);
    }
}

// Pass 10: Fused FWHT-512 -> Q8Blk128[n_blk128][B] col-major (4 warps x 32 lanes = 128 parallel threads!)
__global__ void k_mul_fwht512_q8_128_batch(
    const float* __restrict__ x, const __half* __restrict__ d,
    Q8Blk128* __restrict__ out_q8, int dim, int B
) {
    __shared__ float s[512];
    const int ch   = blockIdx.x;
    const int b    = blockIdx.y;
    const int base = ch * 512;
    const int tid  = threadIdx.x;
    const float* xb = x + (size_t)b * dim;
    int idx = base + tid * 2;
    float v0 = xb[idx]     * __half2float(d[idx]);
    float v1 = xb[idx + 1] * __half2float(d[idx + 1]);
    fwht512_fast(v0, v1, s, tid);

    // 4 warps (wid 0..3) quantize the 4 x 128-element blocks in parallel (4 elems/lane!)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (wid < 4) {
        const float* p = s + wid * 128 + lane * 4;
        float f0 = p[0], f1 = p[1], f2 = p[2], f3 = p[3];
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        float scale = amax / 127.0f;
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s)));
        int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s)));
        int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s)));
        uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)       |
                          ((uint32_t)(uint8_t)(int8_t)q1 << 8)  |
                          ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                          ((uint32_t)(uint8_t)(int8_t)q3 << 24);

        Q8Blk128* dst = &out_q8[(size_t)(ch * 4 + wid) * B + b];
        dst->q[lane] = (int32_t)packed;
        if (lane == 0) dst->d = scale;
    }
}

void puli_mul_fwht512_q8_128_batch(
    const float* d_x, const __half* d_d, Q8Blk128* d_q8_out, int dim, int B, hipStream_t stream
) {
    dim3 grid(dim / 512, B);
    k_mul_fwht512_q8_128_batch<<<grid, 256, 0, stream>>>(d_x, d_d, d_q8_out, dim, B);
}

// Pass 17: Fused 2-projection FWHT-512 -> Q8Blk128 (reads d_norm_ ONCE for q+attn_gate and mlp_gate+mlp_up!)
__global__ void k_mul_fwht512_q8_128_batch_x2(
    const float* __restrict__ x,
    const __half* __restrict__ d0,
    const __half* __restrict__ d1,
    Q8Blk128* __restrict__ out0,
    Q8Blk128* __restrict__ out1,
    int dim, int B
) {
    __shared__ float s[512];
    const int ch   = blockIdx.x;
    const int b    = blockIdx.y;
    const int base = ch * 512;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float2 xv = reinterpret_cast<const float2*>(x + (size_t)b * dim + base)[tid];

    auto do_proj = [&](const __half* d, Q8Blk128* out_q8) {
        const float2 dv = __half22float2(reinterpret_cast<const __half2*>(d + base)[tid]);
        fwht512_fast(xv.x * dv.x, xv.y * dv.y, s, tid);
        if (wid < 4) {
            const float* p = s + wid * 128 + lane * 4;
            float f0 = p[0], f1 = p[1], f2 = p[2], f3 = p[3];
            float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            float scale = amax / 127.0f;
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s)));
            int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s)));
            int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s)));
            int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s)));
            uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)       |
                              ((uint32_t)(uint8_t)(int8_t)q1 << 8)  |
                              ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
                              ((uint32_t)(uint8_t)(int8_t)q3 << 24);
            Q8Blk128* dst = &out_q8[(size_t)(ch * 4 + wid) * B + b];
            dst->q[lane] = (int32_t)packed;
            if (lane == 0) dst->d = scale;
        }
        __syncthreads();
    };

    do_proj(d0, out0);
    do_proj(d1, out1);
}

void puli_mul_fwht512_q8_128_batch_x2(
    const float* d_x, const __half* d_d0, const __half* d_d1,
    Q8Blk128* d_q8_out0, Q8Blk128* d_q8_out1, int dim, int B, hipStream_t stream
) {
    dim3 grid(dim / 512, B);
    k_mul_fwht512_q8_128_batch_x2<<<grid, 256, 0, stream>>>(d_x, d_d0, d_d1, d_q8_out0, d_q8_out1, dim, B);
}

__global__ void k_mul_fwht512_f32_batch(
    const float* __restrict__ x, const __half* __restrict__ d,
    float* __restrict__ out, int dim
) {
    __shared__ float s[512];
    int ch = blockIdx.x;
    int b  = blockIdx.y;
    int base = ch * 512;
    int tid  = threadIdx.x;
    const float* xb = x + (size_t)b * dim;
    float* ob = out + (size_t)b * dim;
    int idx = base + tid * 2;
    float v0 = xb[idx]     * __half2float(d[idx]);
    float v1 = xb[idx + 1] * __half2float(d[idx + 1]);
    fwht512_fast(v0, v1, s, tid);
    ob[base + tid]       = s[tid];
    ob[base + tid + 256] = s[tid + 256];
}

void puli_mul_fwht512_f32_batch(
    const float* d_x, const __half* d_d, float* d_out, int dim, int B, hipStream_t stream
) {
    dim3 grid(dim / 512, B);
    k_mul_fwht512_f32_batch<<<grid, 256, 0, stream>>>(d_x, d_d, d_out, dim);
}

// =============================================================================
// Pass 6: Hybrid Batched Ternary GEMM:
//   - B == 1:     k_gemv_ternary_sdot4 (0-LDS, 2 rows/warp -> 11.1-11.8 tok/s)
//   - 2 <= B <= 6: k_gemm_ternary_sdot4_batch (0-LDS, optimal for small verify)
//   - B >= 7:     k_gemm_ternary_wmma16 (RDNA 3 16x16x16 IU8 WMMA, 8-warp split-K,
//                 0 VGPR spill -> +64% faster prefill: 22.2 -> 36.5 tok/s!)
// =============================================================================
typedef int32_t wmma_v4i __attribute__((ext_vector_type(4)));
typedef int32_t wmma_v8i __attribute__((ext_vector_type(8)));

// Pass 21: Double-Buffered Trit-Once-Decoded Small-Batch Verify Ternary GEMM (2 <= B <= 6)
// Reads PuliBlk128 weights ONCE via coalesced non-temporal uint4 into 14 KiB LDS (0 __syncthreads!),
// decodes each 16-trit sub-block ONCE into registers, and dots all B tokens via RDNA 3 sudot4!
// Pass 21: 2-Row/Warp Zero-Barrier Double-Buffered Col-Major Ternary Verify GEMM (B_CONST = 2..4)
// Exact extension of Pass 15/19 81ms k_gemv_ternary_sdot4: 2 rows/warp halves x_q8 L2 traffic!
template <int B_CONST, bool FUSED_SILU>
__global__ void k_gemm_ternary_sdot4_fixed(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk16*    __restrict__ x_q8, // [n_blk16][B_CONST] col-major!
    float*            __restrict__ y,
    int M, int K
) {
    __shared__ uint4 s_blk[2][8][2][56]; // 28 KiB LDS (2 WGs/CU, 0 __syncthreads!)

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    if (row0 >= M) return;
    const int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;

    const int n_blk128 = K >> 7;
    const PuliBlk128* b_0 = blk_arr + (size_t)row0 * n_blk128;
    const PuliBlk128* b_1 = blk_arr + (size_t)row1 * n_blk128;
    const uint8_t*    s_0 = s + (size_t)row0 * n_blk128;
    const uint8_t*    s_1 = s + (size_t)row1 * n_blk128;

    {
        int cnt0  = (n_blk128 < 32) ? n_blk128 : 32;
        int n_v40 = (cnt0 * 7) >> 2;
        const uint4* src0 = reinterpret_cast<const uint4*>(b_0);
        const uint4* src1 = reinterpret_cast<const uint4*>(b_1);
        uint4 a0 = make_uint4(0,0,0,0), a1 = make_uint4(0,0,0,0);
        uint4 c0 = make_uint4(0,0,0,0), c1 = make_uint4(0,0,0,0);
        if (lane < n_v40)      { a0 = nt_load_u4(src0 + lane);      a1 = nt_load_u4(src1 + lane); }
        if (lane + 32 < n_v40) { c0 = nt_load_u4(src0 + lane + 32); c1 = nt_load_u4(src1 + lane + 32); }
        if (lane < n_v40)      { s_blk[0][wid][0][lane]      = a0;  s_blk[0][wid][1][lane]      = a1; }
        if (lane + 32 < n_v40) { s_blk[0][wid][0][lane + 32] = c0;  s_blk[0][wid][1][lane + 32] = c1; }
        __builtin_amdgcn_wave_barrier();
    }

    float total0[B_CONST], total1[B_CONST];
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) { total0[b] = 0.0f; total1[b] = 0.0f; }

    int buf = 0;
    for (int t0 = 0; t0 < n_blk128; t0 += 32, buf ^= 1) {
        const int next_t0  = t0 + 32;
        const int next_cnt = (next_t0 < n_blk128) ? ((n_blk128 - next_t0 < 32) ? (n_blk128 - next_t0) : 32) : 0;
        const int next_nv4 = (next_cnt * 7) >> 2;
        uint4 p0a = make_uint4(0,0,0,0), p1a = make_uint4(0,0,0,0);
        uint4 p0b = make_uint4(0,0,0,0), p1b = make_uint4(0,0,0,0);

        if (next_cnt > 0) {
            const uint4* src0 = reinterpret_cast<const uint4*>(b_0 + next_t0);
            const uint4* src1 = reinterpret_cast<const uint4*>(b_1 + next_t0);
            if (lane < next_nv4)      { p0a = nt_load_u4(src0 + lane);      p1a = nt_load_u4(src1 + lane); }
            if (lane + 32 < next_nv4) { p0b = nt_load_u4(src0 + lane + 32); p1b = nt_load_u4(src1 + lane + 32); }
        }

        const int cnt = (n_blk128 - t0 < 32) ? (n_blk128 - t0) : 32;
        if (lane < cnt) {
            const PuliBlk128 blk0 = reinterpret_cast<const PuliBlk128*>(s_blk[buf][wid][0])[lane];
            const PuliBlk128 blk1 = reinterpret_cast<const PuliBlk128*>(s_blk[buf][wid][1])[lane];
            const int b128 = t0 + lane;
            const int base_b16 = b128 << 3;
            const uint32_t g16_0 = blk0.w[6] >> 16;
            const uint32_t g16_1 = blk1.w[6] >> 16;

            float acc0[B_CONST], acc1[B_CONST];
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

            auto dot_sub_x2 = [&](int sub,
                                  int32_t a0, int32_t a1, int32_t a2, int32_t a3,
                                  int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
                const float g0 = inline_gain_f32((g16_0 >> (sub * 2)) & 3u);
                const float g1 = inline_gain_f32((g16_1 >> (sub * 2)) & 3u);
                const Q8Blk16* xb = x_q8 + (size_t)(base_b16 + sub) * B_CONST;
                #pragma unroll
                for (int b = 0; b < B_CONST; ++b) {
                    const Q8Blk16 x = xb[b];
                    int32_t s0 = 0, s1 = 0;
                    s0 = rdna3_sudot4(a0, x.q[0], s0); s0 = rdna3_sudot4(a1, x.q[1], s0);
                    s0 = rdna3_sudot4(a2, x.q[2], s0); s0 = rdna3_sudot4(a3, x.q[3], s0);
                    s1 = rdna3_sudot4(c0, x.q[0], s1); s1 = rdna3_sudot4(c1, x.q[1], s1);
                    s1 = rdna3_sudot4(c2, x.q[2], s1); s1 = rdna3_sudot4(c3, x.q[3], s1);
                    acc0[b] = __builtin_fmaf(g0 * x.d, (float)(s0 - x.isum), acc0[b]);
                    acc1[b] = __builtin_fmaf(g1 * x.d, (float)(s1 - x.isum), acc1[b]);
                }
            };

            uint32_t vlo0[4], vhi0[4], vlo1[4], vhi1[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                puli_split_lanes(blk0.w[g], vlo0[g], vhi0[g]);
                puli_split_lanes(blk1.w[g], vlo1[g], vhi1[g]);
            }
            #pragma nounroll
            for (int sub = 0; sub < 5; ++sub) {
                dot_sub_x2(sub,
                    puli_trit_step_u8x4(vlo0[0], vhi0[0]), puli_trit_step_u8x4(vlo0[1], vhi0[1]),
                    puli_trit_step_u8x4(vlo0[2], vhi0[2]), puli_trit_step_u8x4(vlo0[3], vhi0[3]),
                    puli_trit_step_u8x4(vlo1[0], vhi1[0]), puli_trit_step_u8x4(vlo1[1], vhi1[1]),
                    puli_trit_step_u8x4(vlo1[2], vhi1[2]), puli_trit_step_u8x4(vlo1[3], vhi1[3]));
            }
            puli_split_lanes(blk0.w[4], vlo0[0], vhi0[0]); puli_split_lanes(blk0.w[5], vlo0[1], vhi0[1]);
            puli_split_lanes(blk1.w[4], vlo1[0], vhi1[0]); puli_split_lanes(blk1.w[5], vlo1[1], vhi1[1]);
            #pragma unroll
            for (int sub = 5; sub <= 6; ++sub) {
                dot_sub_x2(sub,
                    puli_trit_step_u8x4(vlo0[0], vhi0[0]), puli_trit_step_u8x4(vlo0[1], vhi0[1]),
                    puli_trit_step_u8x4(vlo0[0], vhi0[0]), puli_trit_step_u8x4(vlo0[1], vhi0[1]),
                    puli_trit_step_u8x4(vlo1[0], vhi1[0]), puli_trit_step_u8x4(vlo1[1], vhi1[1]),
                    puli_trit_step_u8x4(vlo1[0], vhi1[0]), puli_trit_step_u8x4(vlo1[1], vhi1[1]));
            }
            {
                int32_t a0 = puli_trit_step_u8x4(vlo0[0], vhi0[0]);
                int32_t a1 = puli_trit_step_u8x4(vlo0[1], vhi0[1]);
                uint32_t v = (blk0.w[6] & 0x000000FFu) | ((blk0.w[6] & 0x0000FF00u) << 8);
                uint32_t t0w = v * 3u; v = t0w & 0x00FF00FFu;
                uint32_t t1w = v * 3u; v = t1w & 0x00FF00FFu;
                int32_t a2 = (int32_t)__builtin_amdgcn_perm(t1w, t0w, 0x07050301u);
                uint32_t t2w = v * 3u; v = t2w & 0x00FF00FFu;
                uint32_t t3w = v * 3u;
                int32_t a3 = (int32_t)__builtin_amdgcn_perm(t3w, t2w, 0x07050301u);

                int32_t c0 = puli_trit_step_u8x4(vlo1[0], vhi1[0]);
                int32_t c1 = puli_trit_step_u8x4(vlo1[1], vhi1[1]);
                v = (blk1.w[6] & 0x000000FFu) | ((blk1.w[6] & 0x0000FF00u) << 8);
                t0w = v * 3u; v = t0w & 0x00FF00FFu;
                t1w = v * 3u; v = t1w & 0x00FF00FFu;
                int32_t c2 = (int32_t)__builtin_amdgcn_perm(t1w, t0w, 0x07050301u);
                t2w = v * 3u; v = t2w & 0x00FF00FFu;
                t3w = v * 3u;
                int32_t c3 = (int32_t)__builtin_amdgcn_perm(t3w, t2w, 0x07050301u);
                dot_sub_x2(7, a0, a1, a2, a3, c0, c1, c2, c3);
            }

            const float sc0 = fast_exp2f(__builtin_fmaf((float)s_0[b128], 1.0f / 24.0f, -128.0f / 24.0f));
            const float sc1 = fast_exp2f(__builtin_fmaf((float)s_1[b128], 1.0f / 24.0f, -128.0f / 24.0f));
            #pragma unroll
            for (int b = 0; b < B_CONST; ++b) {
                total0[b] = __builtin_fmaf(acc0[b], sc0, total0[b]);
                total1[b] = __builtin_fmaf(acc1[b], sc1, total1[b]);
            }
        }

        if (next_cnt > 0) {
            const int nbuf = buf ^ 1;
            if (lane < next_nv4)      { s_blk[nbuf][wid][0][lane]      = p0a; s_blk[nbuf][wid][1][lane]      = p1a; }
            if (lane + 32 < next_nv4) { s_blk[nbuf][wid][0][lane + 32] = p0b; s_blk[nbuf][wid][1][lane + 32] = p1b; }
            __builtin_amdgcn_wave_barrier();
        }
    }

    const float rr0 = __half2float(r[row0]);
    const float rr1 = __half2float(r[row1]);
    #pragma unroll
    for (int b = 0; b < B_CONST; ++b) {
        float v0 = warp_reduce_sum(total0[b]);
        float v1 = warp_reduce_sum(total1[b]);
        if (lane == 0) {
            float val0 = v0 * rr0;
            size_t idx0 = (size_t)b * M + row0;
            if constexpr (FUSED_SILU) { float g = y[idx0]; y[idx0] = (g / (1.0f + expf(-g))) * val0; }
            else                      { y[idx0] = val0; }
            if (row1 != row0) {
                float val1 = v1 * rr1;
                size_t idx1 = (size_t)b * M + row1;
                if constexpr (FUSED_SILU) { float g = y[idx1]; y[idx1] = (g / (1.0f + expf(-g))) * val1; }
                else                      { y[idx1] = val1; }
            }
        }
    }
}

template <int MAX_B, bool FUSED_SILU>
__global__ void k_gemm_ternary_sdot4_batch(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk16*    __restrict__ x_q8,
    float*            __restrict__ y,
    int M, int K, int B
) {
    __shared__ uint4 s_blk[2][8][56]; // 14 KiB LDS (4 WGs/CU, 0 __syncthreads!)

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int n_blk16  = K >> 4;
    const int n_blk128 = K >> 7;
    const PuliBlk128* b_row = blk_arr + (size_t)row * n_blk128;
    const uint8_t*    s_row = s + (size_t)row * n_blk128;

    // Prefetch first 32 PuliBlk128 (56 uint4) into buf 0
    {
        int cnt0  = (n_blk128 < 32) ? n_blk128 : 32;
        int n_v40 = (cnt0 * 7) >> 2;
        const uint4* src0 = reinterpret_cast<const uint4*>(b_row);
        uint4 a0 = make_uint4(0, 0, 0, 0), c0 = make_uint4(0, 0, 0, 0);
        if (lane < n_v40)      a0 = nt_load_u4(src0 + lane);
        if (lane + 32 < n_v40) c0 = nt_load_u4(src0 + lane + 32);
        if (lane < n_v40)      s_blk[0][wid][lane]      = a0;
        if (lane + 32 < n_v40) s_blk[0][wid][lane + 32] = c0;
        __builtin_amdgcn_wave_barrier();
    }

    float total[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) total[b] = 0.0f;

    int buf = 0;
    for (int t0 = 0; t0 < n_blk128; t0 += 32, buf ^= 1) {
        const int next_t0  = t0 + 32;
        const int next_cnt = (next_t0 < n_blk128) ? ((n_blk128 - next_t0 < 32) ? (n_blk128 - next_t0) : 32) : 0;
        const int next_nv4 = (next_cnt * 7) >> 2;
        uint4 p0a = make_uint4(0, 0, 0, 0), p0b = make_uint4(0, 0, 0, 0);

        if (next_cnt > 0) {
            const uint4* src = reinterpret_cast<const uint4*>(b_row + next_t0);
            if (lane < next_nv4)      p0a = nt_load_u4(src + lane);
            if (lane + 32 < next_nv4) p0b = nt_load_u4(src + lane + 32);
        }

        const int cnt = (n_blk128 - t0 < 32) ? (n_blk128 - t0) : 32;
        if (lane < cnt) {
            const PuliBlk128 blk = reinterpret_cast<const PuliBlk128*>(s_blk[buf][wid])[lane];
            const int b128 = t0 + lane;
            const int base_b16 = b128 << 3;
            const uint32_t g16 = blk.w[6] >> 16;
            const float sc = fast_exp2f(__builtin_fmaf((float)s_row[b128], 1.0f / 24.0f, -128.0f / 24.0f));

            float acc[MAX_B];
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

            auto dot_sub_all = [&](int sub, int32_t tw0, int32_t tw1, int32_t tw2, int32_t tw3) {
                const float g_val = inline_gain_f32((g16 >> (sub * 2)) & 3u);
                const int xb_idx = base_b16 + sub;
                for (int b = 0; b < B; ++b) {
                    const Q8Blk16 x = x_q8[(size_t)b * n_blk16 + xb_idx];
                    int32_t sd = 0;
                    sd = rdna3_sudot4(tw0, x.q[0], sd);
                    sd = rdna3_sudot4(tw1, x.q[1], sd);
                    sd = rdna3_sudot4(tw2, x.q[2], sd);
                    sd = rdna3_sudot4(tw3, x.q[3], sd);
                    acc[b] = __builtin_fmaf(g_val * x.d, (float)(sd - x.isum), acc[b]);
                }
            };

            uint32_t vlo[4], vhi[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) puli_split_lanes(blk.w[g], vlo[g], vhi[g]);

            #pragma nounroll
            for (int sub = 0; sub < 5; ++sub) {
                int32_t tw0 = puli_trit_step_u8x4(vlo[0], vhi[0]);
                int32_t tw1 = puli_trit_step_u8x4(vlo[1], vhi[1]);
                int32_t tw2 = puli_trit_step_u8x4(vlo[2], vhi[2]);
                int32_t tw3 = puli_trit_step_u8x4(vlo[3], vhi[3]);
                dot_sub_all(sub, tw0, tw1, tw2, tw3);
            }

            puli_split_lanes(blk.w[4], vlo[0], vhi[0]);
            puli_split_lanes(blk.w[5], vlo[1], vhi[1]);
            #pragma unroll
            for (int sub = 5; sub <= 6; ++sub) {
                int32_t tw0 = puli_trit_step_u8x4(vlo[0], vhi[0]);
                int32_t tw1 = puli_trit_step_u8x4(vlo[1], vhi[1]);
                int32_t tw2 = puli_trit_step_u8x4(vlo[0], vhi[0]);
                int32_t tw3 = puli_trit_step_u8x4(vlo[1], vhi[1]);
                dot_sub_all(sub, tw0, tw1, tw2, tw3);
            }
            {
                int32_t tw0 = puli_trit_step_u8x4(vlo[0], vhi[0]);
                int32_t tw1 = puli_trit_step_u8x4(vlo[1], vhi[1]);
                uint32_t v = (blk.w[6] & 0x000000FFu) | ((blk.w[6] & 0x0000FF00u) << 8);
                uint32_t t0w = v * 3u; v = t0w & 0x00FF00FFu;
                uint32_t t1w = v * 3u; v = t1w & 0x00FF00FFu;
                int32_t tw2 = (int32_t)__builtin_amdgcn_perm(t1w, t0w, 0x07050301u);
                uint32_t t2w = v * 3u; v = t2w & 0x00FF00FFu;
                uint32_t t3w = v * 3u;
                int32_t tw3 = (int32_t)__builtin_amdgcn_perm(t3w, t2w, 0x07050301u);
                dot_sub_all(7, tw0, tw1, tw2, tw3);
            }

            for (int b = 0; b < B; ++b) {
                total[b] = __builtin_fmaf(acc[b], sc, total[b]);
            }
        }

        if (next_cnt > 0) {
            const int nbuf = buf ^ 1;
            if (lane < next_nv4)      s_blk[nbuf][wid][lane]      = p0a;
            if (lane + 32 < next_nv4) s_blk[nbuf][wid][lane + 32] = p0b;
            __builtin_amdgcn_wave_barrier();
        }
    }

    const float rr = __half2float(r[row]);
    for (int b = 0; b < B; ++b) {
        float v = warp_reduce_sum(total[b]);
        if (lane == 0) {
            float val = v * rr;
            size_t idx = (size_t)b * M + row;
            if constexpr (FUSED_SILU) {
                float g = y[idx];
                y[idx] = (g / (1.0f + expf(-g))) * val;
            } else {
                y[idx] = val;
            }
        }
    }
}

// =============================================================================
// Pass 9: split-M RDNA 3 WMMA16 (128 rows/block = 8 warps x 16 rows)
// - All 8 warps share ONE cooperative LDS load of x_q8 (8x less x_q8 traffic!)
// - Warp-private coalesced uint4 weight loads (4 b128 = 112 B = 7x uint4/row)
// - ZERO smem.out reduction (each warp owns its 16 rows and writes directly!)
// =============================================================================
template <int NT, bool FUSED_SILU>
__global__ void k_gemm_ternary_wmma16(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk16*    __restrict__ x_q8, // [n_blk16][B] col-major
    float*            __restrict__ y,
    int M, int K, int B
) {
    constexpr int NT16 = NT * 16;
    __shared__ uint4   s_w[8][16][7];    // 14 KiB: 8 warps x 16 rows x 4 PuliBlk128 (112 B)
    __shared__ uint8_t s_sc[8][16][4];   // 512 B:  8 warps x 16 rows x 4 scales
    __shared__ Q8Blk16 s_x[8][NT16];     // 3..12 KiB: shared across all 8 warps!

    const int tid      = threadIdx.x;    // 0..255
    const int wid      = tid >> 5;       // 0..7
    const int lane     = tid & 31;       // 0..31
    const int lane16   = lane & 15;      // 0..15
    const int hi       = lane >> 4;      // 0 or 1
    const int row_base = (blockIdx.x * 8 + wid) * 16;
    const bool warp_active = (row_base < M);

    const int n_blk128 = K >> 7;
    const int ld_r     = lane >> 3;      // 0..3 (4 rows per pass)
    const int ld_c     = lane & 7;       // 0..7 (0..6 uint4 = 112 B)

    float total[NT][8];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) total[nt][i] = 0.0f;
    }
    const wmma_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    constexpr int total_x = 8 * NT16;

    // All Puli K (4096, 6656, 19968) have n_blk128 % 4 == 0 (32, 52, 156)!
    for (int t0 = 0; t0 < n_blk128; t0 += 4) {
        // 1. Warp-private coalesced uint4 load of 4 PuliBlk128 for this warp's 16 rows (0 barriers!)
        if (warp_active) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int rl = pass * 4 + ld_r;
                int rg = row_base + rl;
                if (rg >= M) rg = M - 1;
                if (ld_c < 7) {
                    const uint4* src_v4 = reinterpret_cast<const uint4*>(blk_arr + (size_t)rg * n_blk128 + t0);
                    s_w[wid][rl][ld_c] = nt_load_u4(src_v4 + ld_c);
                }
                if (ld_c < 4) {
                    s_sc[wid][rl][ld_c] = s[(size_t)rg * n_blk128 + t0 + ld_c];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }

        // 2. Process 4 b128 blocks, sharing cooperative s_x load across all 8 warps!
        for (int kb = 0; kb < 4; ++kb) {
            const int base_b16 = (t0 + kb) << 3;
            for (int idx = tid; idx < total_x; idx += 256) {
                int sub = idx / NT16;
                int tok = idx - sub * NT16;
                if (tok < B) {
                    s_x[sub][tok] = x_q8[(size_t)(base_b16 + sub) * B + tok];
                } else {
                    s_x[sub][tok].q[0] = 0; s_x[sub][tok].q[1] = 0;
                    s_x[sub][tok].q[2] = 0; s_x[sub][tok].q[3] = 0;
                    s_x[sub][tok].d = 0.0f; s_x[sub][tok].isum = 0;
                }
            }
            __syncthreads();

            if (warp_active) {
                const uint32_t* bw = reinterpret_cast<const uint32_t*>(s_w[wid][lane16]) + kb * 7;
                const uint32_t w6  = bw[6];
                const uint32_t g16 = w6 >> 16;
                const float sc_lane = c_exp2_lut[s_sc[wid][lane16][kb]];

                auto do_sub = [&](int sub, int32_t t0w, int32_t t1w, int32_t t2w, int32_t t3w, float g_lane) {
                    wmma_v4i a_frag = {t0w, t1w, t2w, t3w};
                    const float gs_lane = g_lane * sc_lane;
                    float gs[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        gs[i] = __shfl(gs_lane, i * 2 + hi, 32);
                    }
                    const Q8Blk16* sx_sub = s_x[sub];
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const Q8Blk16 xb = sx_sub[nt * 16 + lane16];
                        wmma_v4i b_frag = {xb.q[0], xb.q[1], xb.q[2], xb.q[3]};
                        wmma_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_frag, true, b_frag, zero8, false);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            total[nt][i] = __builtin_fmaf(gs[i] * xb.d, (float)(d[i] - xb.isum), total[nt][i]);
                        }
                    }
                };

                uint32_t vlo[4], vhi[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) puli_split_lanes(bw[g], vlo[g], vhi[g]);

                #pragma nounroll
                for (int sub = 0; sub < 5; ++sub) {
                    int32_t t0w = puli_trit_step_u8x4(vlo[0], vhi[0]);
                    int32_t t1w = puli_trit_step_u8x4(vlo[1], vhi[1]);
                    int32_t t2w = puli_trit_step_u8x4(vlo[2], vhi[2]);
                    int32_t t3w = puli_trit_step_u8x4(vlo[3], vhi[3]);
                    do_sub(sub, t0w, t1w, t2w, t3w, c_gain_lut[(g16 >> (sub * 2)) & 3u]);
                }

                puli_split_lanes(bw[4], vlo[0], vhi[0]);
                puli_split_lanes(bw[5], vlo[1], vhi[1]);
                #pragma nounroll
                for (int sub = 5; sub <= 6; ++sub) {
                    int32_t t0w = puli_trit_step_u8x4(vlo[0], vhi[0]);
                    int32_t t1w = puli_trit_step_u8x4(vlo[1], vhi[1]);
                    int32_t t2w = puli_trit_step_u8x4(vlo[0], vhi[0]);
                    int32_t t3w = puli_trit_step_u8x4(vlo[1], vhi[1]);
                    do_sub(sub, t0w, t1w, t2w, t3w, c_gain_lut[(g16 >> (sub * 2)) & 3u]);
                }
                {
                    int32_t t0w = puli_trit_step_u8x4(vlo[0], vhi[0]);
                    int32_t t1w = puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t v = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
                    uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
                    uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
                    int32_t t2w = static_cast<int32_t>(__builtin_amdgcn_perm(s1, s0, 0x07050301u));
                    uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
                    uint32_t s3 = v * 3u;
                    int32_t t3w = static_cast<int32_t>(__builtin_amdgcn_perm(s3, s2, 0x07050301u));
                    do_sub(7, t0w, t1w, t2w, t3w, c_gain_lut[(g16 >> 14) & 3u]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Direct output write (0 LDS reduction, 0 extra barriers!)
    if (warp_active) {
        float rr[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i * 2 + hi;
            rr[i] = (row < M) ? __half2float(r[row]) : 0.0f;
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tok = nt * 16 + lane16;
            if (tok < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = row_base + i * 2 + hi;
                    if (row < M) {
                        float val = total[nt][i] * rr[i];
                        size_t idx = (size_t)tok * M + row;
                        if constexpr (FUSED_SILU) {
                            float g = y[idx];
                            y[idx] = (g / (1.0f + expf(-g))) * val;
                        } else {
                            y[idx] = val;
                        }
                    }
                }
            }
        }
    }
}

template <bool FUSED_SILU>
static void dispatch_gemm_ternary_batch(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B == 1) {
        if constexpr (FUSED_SILU) puli_gemv_ternary_sdot4_silu_mul(d_blk, d_s, d_r, d_x_q8, d_y, M, K, stream);
        else                      puli_gemv_ternary_sdot4(d_blk, d_s, d_r, d_x_q8, d_y, M, K, stream);
        return;
    }
    if (B == 2) {
        int blocks = (M + 15) / 16;
        k_gemm_ternary_sdot4_fixed<2, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K);
        return;
    }
    if (B == 3) {
        int blocks = (M + 15) / 16;
        k_gemm_ternary_sdot4_fixed<3, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K);
        return;
    }
    if (B == 4) {
        int blocks = (M + 15) / 16;
        k_gemm_ternary_sdot4_fixed<4, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K);
        return;
    }
    if (B <= 6) {
        int blocks = (M + 7) / 8;
        k_gemm_ternary_sdot4_batch<6, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
        return;
    }
    int blocks = (M + 127) / 128;
    if (B <= 16) {
        k_gemm_ternary_wmma16<1, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    } else if (B <= 32) {
        k_gemm_ternary_wmma16<2, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    } else if (B <= 48) {
        k_gemm_ternary_wmma16<3, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_ternary_wmma16<4, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    }
}

// =============================================================================
// Pass 10: Exact int8-Gain 8-Step Hardware int32-Accumulated split-M WMMA16!
// - Gain {0.62, 0.86, 1.12, 1.48} == {31, 43, 56, 74} / 50 (0.000% error!)
// - All 8 subs accumulate in hardware int32 wmma_v8i d_acc[NT]
// - 8x fewer v_cvt_f32_i32 / v_mul_f32 / v_fma_f32 / ds_bpermute, 0 v_sub_nc_u32!
// =============================================================================
template <int NT, bool FUSED_SILU>
__global__ void k_gemm_ternary_wmma128(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk128*   __restrict__ x_q8, // [n_blk128][B] col-major
    float*            __restrict__ y,
    int M, int K, int B
) {
    constexpr int NT16 = NT * 16;
    __shared__ uint4    s_w[8][16][7];    // 14 KiB: 8 warps x 16 rows x 4 PuliBlk128
    __shared__ uint8_t  s_sc[8][16][4];   // 512 B
    __shared__ Q8Blk128 s_x[NT16];        // 8.25 KiB for B=64 (31% less LDS!)

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int lane16   = lane & 15;
    const int hi       = lane >> 4;
    const int row_base = (blockIdx.x * 8 + wid) * 16;
    const bool warp_active = (row_base < M);

    const int n_blk128 = K >> 7;
    const int ld_r     = lane >> 3;
    const int ld_c     = lane & 7;

    float total[NT][8];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) total[nt][i] = 0.0f;
    }
    constexpr int total_u32 = NT16 * 33;
    const int valid_u32     = B * 33;

    for (int t0 = 0; t0 < n_blk128; t0 += 4) {
        if (warp_active) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int rl = pass * 4 + ld_r;
                int rg = row_base + rl;
                if (rg >= M) rg = M - 1;
                if (ld_c < 7) {
                    const uint4* src_v4 = reinterpret_cast<const uint4*>(blk_arr + (size_t)rg * n_blk128 + t0);
                    s_w[wid][rl][ld_c] = nt_load_u4(src_v4 + ld_c);
                }
                if (ld_c < 4) {
                    s_sc[wid][rl][ld_c] = s[(size_t)rg * n_blk128 + t0 + ld_c];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }

        for (int kb = 0; kb < 4; ++kb) {
            const uint32_t* gx_u32 = reinterpret_cast<const uint32_t*>(x_q8 + (size_t)(t0 + kb) * B);
            uint32_t*       sx_u32 = reinterpret_cast<uint32_t*>(s_x);
            for (int idx = tid; idx < total_u32; idx += 256) {
                sx_u32[idx] = (idx < valid_u32) ? gx_u32[idx] : 0u;
            }
            __syncthreads();

            if (warp_active) {
                const uint32_t* bw = reinterpret_cast<const uint32_t*>(s_w[wid][lane16]) + kb * 7;
                const uint32_t w6  = bw[6];
                const uint32_t g16 = w6 >> 16;

                wmma_v8i d_acc[NT];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    d_acc[nt] = {0, 0, 0, 0, 0, 0, 0, 0};
                }

                auto do_sub = [&](int sub, uint32_t t0w, uint32_t t1w, uint32_t t2w, uint32_t t3w) {
                    uint32_t gidx = (g16 >> (sub * 2)) & 3u;
                    uint32_t gi   = (0x4A382B1Fu >> (gidx * 8u)) & 0xFFu;
                    uint32_t b4   = (0x80u - gi) * 0x01010101u;
                    wmma_v4i a_frag = {
                        puli_scale_trits_i8x4(t0w, gi, b4),
                        puli_scale_trits_i8x4(t1w, gi, b4),
                        puli_scale_trits_i8x4(t2w, gi, b4),
                        puli_scale_trits_i8x4(t3w, gi, b4)
                    };
                    const int q_off = sub * 4;
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int32_t* xq = &s_x[nt * 16 + lane16].q[q_off];
                        wmma_v4i b_frag = {xq[0], xq[1], xq[2], xq[3]};
                        d_acc[nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, d_acc[nt], false);
                    }
                };

                uint32_t vlo[4], vhi[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) puli_split_lanes(bw[g], vlo[g], vhi[g]);

                #pragma nounroll
                for (int sub = 0; sub < 5; ++sub) {
                    uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t t2w = (uint32_t)puli_trit_step_u8x4(vlo[2], vhi[2]);
                    uint32_t t3w = (uint32_t)puli_trit_step_u8x4(vlo[3], vhi[3]);
                    do_sub(sub, t0w, t1w, t2w, t3w);
                }

                puli_split_lanes(bw[4], vlo[0], vhi[0]);
                puli_split_lanes(bw[5], vlo[1], vhi[1]);
                #pragma nounroll
                for (int sub = 5; sub <= 6; ++sub) {
                    uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t t2w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t3w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    do_sub(sub, t0w, t1w, t2w, t3w);
                }
                {
                    uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t v = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
                    uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
                    uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
                    uint32_t t2w = __builtin_amdgcn_perm(s1, s0, 0x07050301u);
                    uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
                    uint32_t s3 = v * 3u;
                    uint32_t t3w = __builtin_amdgcn_perm(s3, s2, 0x07050301u);
                    do_sub(7, t0w, t1w, t2w, t3w);
                }

                // ONLY ONE FP32 scale & accumulate per 128 elements (8x less epilogue!)
                const float sc_lane = fast_exp2f(__builtin_fmaf((float)s_sc[wid][lane16][kb], 1.0f / 24.0f, -128.0f / 24.0f)) * 0.02f;
                float sc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sc[i] = __shfl(sc_lane, i * 2 + hi, 32);
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float xd = s_x[nt * 16 + lane16].d;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        total[nt][i] = __builtin_fmaf(sc[i] * xd, (float)d_acc[nt][i], total[nt][i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (warp_active) {
        float rr[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i * 2 + hi;
            rr[i] = (row < M) ? __half2float(r[row]) : 0.0f;
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tok = nt * 16 + lane16;
            if (tok < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = row_base + i * 2 + hi;
                    if (row < M) {
                        float val = total[nt][i] * rr[i];
                        size_t idx = (size_t)tok * M + row;
                        if constexpr (FUSED_SILU) {
                            float g = y[idx];
                            y[idx] = (g / (1.0f + expf(-g))) * val;
                        } else {
                            y[idx] = val;
                        }
                    }
                }
            }
        }
    }
}

// =============================================================================
// Pass 15: 4x2 Warp-Tiled B=128 Ternary WMMA128
// - Inline gain (0 VMEM loads/drains!)
// - Vectorized uint4 SoA s_xq[8][128] (16B-aligned ds_load_b128, 0 serialized scalar loads!)
// - Shared trit unpack across n_wid=0 (sub 0..4) & n_wid=1 (sub 5..7) -> 2x fewer VALU ops!
// =============================================================================
template <bool FUSED_SILU>
__global__ void k_gemm_ternary_wmma128_4x2(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk128*   __restrict__ x_q8,
    float*            __restrict__ y,
    int M, int K, int B
) {
    constexpr int NT = 4;
    __shared__ uint4    s_w[4][16][7];    // 7 KiB
    __shared__ uint8_t  s_sc[4][16][4];   // 256 B
    __shared__ uint4    s_xq[8][128];     // 16 KiB (16B-aligned -> single ds_load_b128!)
    __shared__ float    s_xd[128];        // 512 B
    __shared__ wmma_v4i s_a[4][8][16];    // 8 KiB (total 31.75 KiB -> 2 WGs/CU!)

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int m_wid    = wid >> 1;
    const int n_wid    = wid & 1;
    const int lane     = tid & 31;
    const int lane16   = lane & 15;
    const int hi       = lane >> 4;
    const int row_base = (blockIdx.x * 4 + m_wid) * 16;
    const bool warp_active = (row_base < M);

    const int n_blk128 = K >> 7;
    const int ld_r     = lane >> 3;
    const int ld_c     = lane & 7;

    float total[NT][8];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) total[nt][i] = 0.0f;
    }

    const int x_tok  = tid >> 1;
    const int x_half = tid & 1;

    for (int t0 = 0; t0 < n_blk128; t0 += 4) {
        if (warp_active) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int rl = (n_wid * 2 + p) * 4 + ld_r;
                int rg = row_base + rl;
                if (rg >= M) rg = M - 1;
                if (ld_c < 7) {
                    const uint4* src_v4 = reinterpret_cast<const uint4*>(blk_arr + (size_t)rg * n_blk128 + t0);
                    s_w[m_wid][rl][ld_c] = nt_load_u4(src_v4 + ld_c);
                }
                if (ld_c < 4) {
                    s_sc[m_wid][rl][ld_c] = s[(size_t)rg * n_blk128 + t0 + ld_c];
                }
            }
        }
        __syncthreads();

        for (int kb = 0; kb < 4; ++kb) {
            if (x_tok < B) {
                const Q8Blk128* src_x = x_q8 + (size_t)(t0 + kb) * B + x_tok;
                const uint4* qv = reinterpret_cast<const uint4*>(src_x->q);
                uint4 v0 = qv[x_half * 4 + 0];
                uint4 v1 = qv[x_half * 4 + 1];
                uint4 v2 = qv[x_half * 4 + 2];
                uint4 v3 = qv[x_half * 4 + 3];
                s_xq[x_half * 4 + 0][x_tok] = v0;
                s_xq[x_half * 4 + 1][x_tok] = v1;
                s_xq[x_half * 4 + 2][x_tok] = v2;
                s_xq[x_half * 4 + 3][x_tok] = v3;
                if (x_half == 0) s_xd[x_tok] = src_x->d;
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                s_xq[x_half * 4 + 0][x_tok] = z;
                s_xq[x_half * 4 + 1][x_tok] = z;
                s_xq[x_half * 4 + 2][x_tok] = z;
                s_xq[x_half * 4 + 3][x_tok] = z;
                if (x_half == 0) s_xd[x_tok] = 0.0f;
            }

            if (warp_active && hi == 0) {
                const uint32_t* bw = reinterpret_cast<const uint32_t*>(s_w[m_wid][lane16]) + kb * 7;
                const uint32_t w6  = bw[6];
                const uint32_t g16 = w6 >> 16;

                auto store_a = [&](int sub, uint32_t t0w, uint32_t t1w, uint32_t t2w, uint32_t t3w) {
                    uint32_t gidx = (g16 >> (sub * 2)) & 3u;
                    uint32_t gi   = (0x4A382B1Fu >> (gidx * 8u)) & 0xFFu;
                    uint32_t b4   = (0x80u - gi) * 0x01010101u;
                    s_a[m_wid][sub][lane16] = {
                        puli_scale_trits_i8x4(t0w, gi, b4),
                        puli_scale_trits_i8x4(t1w, gi, b4),
                        puli_scale_trits_i8x4(t2w, gi, b4),
                        puli_scale_trits_i8x4(t3w, gi, b4)
                    };
                };

                if (n_wid == 0) {
                    uint32_t vlo[4], vhi[4];
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) puli_split_lanes(bw[g], vlo[g], vhi[g]);
                    #pragma unroll
                    for (int sub = 0; sub < 5; ++sub) {
                        uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                        uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                        uint32_t t2w = (uint32_t)puli_trit_step_u8x4(vlo[2], vhi[2]);
                        uint32_t t3w = (uint32_t)puli_trit_step_u8x4(vlo[3], vhi[3]);
                        store_a(sub, t0w, t1w, t2w, t3w);
                    }
                } else {
                    uint32_t vlo[2], vhi[2];
                    puli_split_lanes(bw[4], vlo[0], vhi[0]);
                    puli_split_lanes(bw[5], vlo[1], vhi[1]);
                    #pragma unroll
                    for (int sub = 5; sub <= 6; ++sub) {
                        uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                        uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                        uint32_t t2w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                        uint32_t t3w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                        store_a(sub, t0w, t1w, t2w, t3w);
                    }
                    {
                        uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                        uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                        uint32_t v = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
                        uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
                        uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
                        uint32_t t2w = __builtin_amdgcn_perm(s1, s0, 0x07050301u);
                        uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
                        uint32_t s3 = v * 3u;
                        uint32_t t3w = __builtin_amdgcn_perm(s3, s2, 0x07050301u);
                        store_a(7, t0w, t1w, t2w, t3w);
                    }
                }
            }
            __syncthreads();

            if (warp_active) {
                wmma_v8i d_acc[NT];
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) d_acc[nt] = {0, 0, 0, 0, 0, 0, 0, 0};

                const int x_base = n_wid * 64 + lane16;
                #pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    wmma_v4i a_frag = s_a[m_wid][sub][lane16];
                    uint4 b0 = s_xq[sub][x_base + 0];
                    uint4 b1 = s_xq[sub][x_base + 16];
                    uint4 b2 = s_xq[sub][x_base + 32];
                    uint4 b3 = s_xq[sub][x_base + 48];
                    wmma_v4i bf0 = {(int32_t)b0.x, (int32_t)b0.y, (int32_t)b0.z, (int32_t)b0.w};
                    wmma_v4i bf1 = {(int32_t)b1.x, (int32_t)b1.y, (int32_t)b1.z, (int32_t)b1.w};
                    wmma_v4i bf2 = {(int32_t)b2.x, (int32_t)b2.y, (int32_t)b2.z, (int32_t)b2.w};
                    wmma_v4i bf3 = {(int32_t)b3.x, (int32_t)b3.y, (int32_t)b3.z, (int32_t)b3.w};
                    d_acc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, bf0, d_acc[0], false);
                    d_acc[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, bf1, d_acc[1], false);
                    d_acc[2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, bf2, d_acc[2], false);
                    d_acc[3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, bf3, d_acc[3], false);
                }

                const float sc_lane = fast_exp2f(__builtin_fmaf((float)s_sc[m_wid][lane16][kb], 1.0f / 24.0f, -128.0f / 24.0f)) * 0.02f;
                float sc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) sc[i] = __shfl(sc_lane, i * 2 + hi, 32);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float xd = s_xd[x_base + nt * 16];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        total[nt][i] = __builtin_fmaf(sc[i] * xd, (float)d_acc[nt][i], total[nt][i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (warp_active) {
        float rr[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i * 2 + hi;
            rr[i] = (row < M) ? __half2float(r[row]) : 0.0f;
        }
        const int tok_base = n_wid * 64;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tok = tok_base + nt * 16 + lane16;
            if (tok < B) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = row_base + i * 2 + hi;
                    if (row < M) {
                        float val = total[nt][i] * rr[i];
                        size_t idx = (size_t)tok * M + row;
                        if constexpr (FUSED_SILU) {
                            float g = y[idx];
                            y[idx] = (g / (1.0f + expf(-g))) * val;
                        } else {
                            y[idx] = val;
                        }
                    }
                }
            }
        }
    }
}

// Pass 21: Contiguous 28-Lane Row-Streaming WMMA128 Verify Kernel (2 <= B <= 16)
// - Steps t0 += 16 (448 B = 28 contiguous uint4 per row -> 100% single-row DRAM burst, 0 4-row scatter!)
// - 4 warps/block (64 rows/block -> 0 12-CU tail on M=4096), 31.1 KiB LDS (2 WGs/CU), SoA ds_load_b128!
template <bool FUSED_SILU>
__global__ void k_gemm_ternary_wmma128_verify(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk128*   __restrict__ x_q8, // [n_blk128][B] col-major
    float*            __restrict__ y,
    int M, int K, int B
) {
    __shared__ uint4   s_w[4][16][28];   // 28 KiB: 4 warps x 16 rows x 16 PuliBlk128 (448 B contiguous/row!)
    __shared__ uint8_t s_sc[4][16][16];  // 1 KiB
    __shared__ uint4   s_xq[8][16];      // 2 KiB SoA [sub][tok] -> single ds_load_b128!
    __shared__ float   s_xd[16];         // 64 B (total 31.1 KiB -> 2 WGs/CU!)

    const int tid      = threadIdx.x;    // 0..127 (4 warps)
    const int wid      = tid >> 5;       // 0..3
    const int lane     = tid & 31;       // 0..31
    const int lane16   = lane & 15;
    const int hi       = lane >> 4;
    const int row_base = (blockIdx.x * 4 + wid) * 16;
    const bool warp_active = (row_base < M);
    const int n_blk128 = K >> 7;

    float total[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) total[i] = 0.0f;

    for (int t0 = 0; t0 < n_blk128; t0 += 16) {
        const int cnt = (n_blk128 - t0 < 16) ? (n_blk128 - t0) : 16;
        const int nv4 = (cnt * 7) >> 2;

        // 1. Contiguous single-row 448B uint4 streaming load (28/32 lanes in ONE row!)
        if (warp_active) {
            #pragma unroll 4
            for (int rl = 0; rl < 16; ++rl) {
                int rg = row_base + rl;
                if (rg >= M) rg = M - 1;
                if (lane < nv4) {
                    const uint4* src_v4 = reinterpret_cast<const uint4*>(blk_arr + (size_t)rg * n_blk128 + t0);
                    s_w[wid][rl][lane] = nt_load_u4(src_v4 + lane);
                }
                if (lane < cnt) {
                    s_sc[wid][rl][lane] = s[(size_t)rg * n_blk128 + t0 + lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }

        // 2. Process all `cnt` (16) blocks using shared SoA s_xq
        for (int kb = 0; kb < cnt; ++kb) {
            // 128 threads = 16 tokens x 8 subs (1 uint4 per thread!)
            const int tok = tid & 15;
            const int sub = tid >> 4; // 0..7
            if (tok < B) {
                const Q8Blk128& xb = x_q8[(size_t)(t0 + kb) * B + tok];
                s_xq[sub][tok] = reinterpret_cast<const uint4*>(xb.q)[sub];
                if (sub == 0) s_xd[tok] = xb.d;
            } else {
                s_xq[sub][tok] = make_uint4(0, 0, 0, 0);
                if (sub == 0) s_xd[tok] = 0.0f;
            }
            __syncthreads();

            if (warp_active) {
                const uint32_t* bw = reinterpret_cast<const uint32_t*>(s_w[wid][lane16]) + kb * 7;
                const uint32_t w6  = bw[6];
                const uint32_t g16 = w6 >> 16;

                wmma_v8i d_acc = {0, 0, 0, 0, 0, 0, 0, 0};

                auto do_sub = [&](int sidx, uint32_t t0w, uint32_t t1w, uint32_t t2w, uint32_t t3w) {
                    uint32_t gidx = (g16 >> (sidx * 2)) & 3u;
                    uint32_t gi   = (0x4A382B1Fu >> (gidx * 8u)) & 0xFFu;
                    uint32_t b4   = (0x80u - gi) * 0x01010101u;
                    wmma_v4i a_frag = {
                        puli_scale_trits_i8x4(t0w, gi, b4),
                        puli_scale_trits_i8x4(t1w, gi, b4),
                        puli_scale_trits_i8x4(t2w, gi, b4),
                        puli_scale_trits_i8x4(t3w, gi, b4)
                    };
                    uint4 xv = s_xq[sidx][lane16];
                    wmma_v4i b_frag = {(int32_t)xv.x, (int32_t)xv.y, (int32_t)xv.z, (int32_t)xv.w};
                    d_acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, d_acc, false);
                };

                uint32_t vlo[4], vhi[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) puli_split_lanes(bw[g], vlo[g], vhi[g]);

                #pragma nounroll
                for (int sidx = 0; sidx < 5; ++sidx) {
                    uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t t2w = (uint32_t)puli_trit_step_u8x4(vlo[2], vhi[2]);
                    uint32_t t3w = (uint32_t)puli_trit_step_u8x4(vlo[3], vhi[3]);
                    do_sub(sidx, t0w, t1w, t2w, t3w);
                }

                puli_split_lanes(bw[4], vlo[0], vhi[0]);
                puli_split_lanes(bw[5], vlo[1], vhi[1]);
                #pragma nounroll
                for (int sidx = 5; sidx <= 6; ++sidx) {
                    uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t t2w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t3w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    do_sub(sidx, t0w, t1w, t2w, t3w);
                }
                {
                    uint32_t t0w = (uint32_t)puli_trit_step_u8x4(vlo[0], vhi[0]);
                    uint32_t t1w = (uint32_t)puli_trit_step_u8x4(vlo[1], vhi[1]);
                    uint32_t v = (w6 & 0x000000FFu) | ((w6 & 0x0000FF00u) << 8);
                    uint32_t s0 = v * 3u; v = s0 & 0x00FF00FFu;
                    uint32_t s1 = v * 3u; v = s1 & 0x00FF00FFu;
                    uint32_t t2w = __builtin_amdgcn_perm(s1, s0, 0x07050301u);
                    uint32_t s2 = v * 3u; v = s2 & 0x00FF00FFu;
                    uint32_t s3 = v * 3u;
                    uint32_t t3w = __builtin_amdgcn_perm(s3, s2, 0x07050301u);
                    do_sub(7, t0w, t1w, t2w, t3w);
                }

                const float sc_lane = fast_exp2f(__builtin_fmaf((float)s_sc[wid][lane16][kb], 1.0f / 24.0f, -128.0f / 24.0f)) * 0.02f;
                const float xd = s_xd[lane16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sci = __shfl(sc_lane, i * 2 + hi, 32);
                    total[i] = __builtin_fmaf(sci * xd, (float)d_acc[i], total[i]);
                }
            }
            __syncthreads();
        }
    }

    if (warp_active && lane16 < B) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i * 2 + hi;
            if (row < M) {
                float val = total[i] * __half2float(r[row]);
                size_t idx = (size_t)lane16 * M + row;
                if constexpr (FUSED_SILU) {
                    float g = y[idx];
                    y[idx] = (g / (1.0f + expf(-g))) * val;
                } else {
                    y[idx] = val;
                }
            }
        }
    }
}

template <bool FUSED_SILU>
static void dispatch_gemm_ternary_wmma128(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk128* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B > 64) {
        int blocks = (M + 63) / 64;
        k_gemm_ternary_wmma128_4x2<FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
        return;
    }
    if (B <= 16) {
        int blocks = (M + 127) / 128;
        k_gemm_ternary_wmma128<1, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
        return;
    }
    int blocks = (M + 127) / 128;
    if (B <= 32) {
        k_gemm_ternary_wmma128<2, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    } else if (B <= 48) {
        k_gemm_ternary_wmma128<3, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_ternary_wmma128<4, FUSED_SILU><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    }
}

void puli_gemm_ternary_wmma128_batch(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk128* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
) {
    dispatch_gemm_ternary_wmma128<false>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B, stream);
}

void puli_gemm_ternary_wmma128_batch_silu_mul(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk128* d_x_q8, float* d_gate_inout, int M, int K, int B, hipStream_t stream
) {
    dispatch_gemm_ternary_wmma128<true>(d_blk, d_s, d_r, d_x_q8, d_gate_inout, M, K, B, stream);
}

void puli_gemm_ternary_sdot4_batch(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
) {
    dispatch_gemm_ternary_batch<false>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B, stream);
}

void puli_gemm_ternary_sdot4_batch_silu_mul(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_gate_inout, int M, int K, int B, hipStream_t stream
) {
    dispatch_gemm_ternary_batch<true>(d_blk, d_s, d_r, d_x_q8, d_gate_inout, M, K, B, stream);
}

// Pass 21: Coalesced 16B-stride 0-LDS Batched Quad4 GEMM (2 <= B <= 7, reads 682 MiB lm_head ONCE!)
template <int MAX_B>
__global__ void k_gemm_quad4_sdot4_batch_lds(
    const uint8_t* __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    if (row0 >= M) return;
    const int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;

    const int n_blk16    = K >> 4;
    const int n_blocks64 = K >> 6;
    const int n_half64   = K >> 5;
    const uint4*  q0_v4 = reinterpret_cast<const uint4*>(q + (size_t)row0 * (K >> 1));
    const uint4*  q1_v4 = reinterpret_cast<const uint4*>(q + (size_t)row1 * (K >> 1));
    const __half* s0_r  = s + (size_t)row0 * n_blocks64;
    const __half* s1_r  = s + (size_t)row1 * n_blocks64;

    float total0[MAX_B], total1[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) { total0[b] = 0.0f; total1[b] = 0.0f; }

    for (int hb = lane; hb < n_half64; hb += 32) {
        const uint4 wv0 = nt_load_u4(q0_v4 + hb);
        const uint4 wv1 = nt_load_u4(q1_v4 + hb);
        const int blk64 = hb >> 1;
        const float sc0 = __half2float(s0_r[blk64]);
        const float sc1 = __half2float(s1_r[blk64]);

        float acc0[MAX_B], acc1[MAX_B];
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

        const int base_b16 = hb << 1;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t p0_lo = (sub == 0) ? wv0.x : wv0.z;
            const uint32_t p0_hi = (sub == 0) ? wv0.y : wv0.w;
            const uint32_t p1_lo = (sub == 0) ? wv1.x : wv1.z;
            const uint32_t p1_hi = (sub == 0) ? wv1.y : wv1.w;

            const int32_t w0e0 = (int32_t)( p0_lo       & 0x0F0F0F0Fu);
            const int32_t w0o0 = (int32_t)((p0_lo >> 4) & 0x0F0F0F0Fu);
            const int32_t w0e1 = (int32_t)( p0_hi       & 0x0F0F0F0Fu);
            const int32_t w0o1 = (int32_t)((p0_hi >> 4) & 0x0F0F0F0Fu);

            const int32_t w1e0 = (int32_t)( p1_lo       & 0x0F0F0F0Fu);
            const int32_t w1o0 = (int32_t)((p1_lo >> 4) & 0x0F0F0F0Fu);
            const int32_t w1e1 = (int32_t)( p1_hi       & 0x0F0F0F0Fu);
            const int32_t w1o1 = (int32_t)((p1_hi >> 4) & 0x0F0F0F0Fu);

            for (int b = 0; b < B; ++b) {
                const Q8Blk16 xb = x_q8[(size_t)b * n_blk16 + base_b16 + sub];
                const int32_t xe0 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[1], (uint32_t)xb.q[0], 0x06040200u);
                const int32_t xo0 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[1], (uint32_t)xb.q[0], 0x07050301u);
                const int32_t xe1 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[3], (uint32_t)xb.q[2], 0x06040200u);
                const int32_t xo1 = (int32_t)__builtin_amdgcn_perm((uint32_t)xb.q[3], (uint32_t)xb.q[2], 0x07050301u);
                const float bias = 7.5f * (float)xb.isum;

                int32_t s0 = 0, s1 = 0;
                s0 = rdna3_sudot4(w0e0, xe0, s0);
                s0 = rdna3_sudot4(w0o0, xo0, s0);
                s0 = rdna3_sudot4(w0e1, xe1, s0);
                s0 = rdna3_sudot4(w0o1, xo1, s0);

                s1 = rdna3_sudot4(w1e0, xe0, s1);
                s1 = rdna3_sudot4(w1o0, xo0, s1);
                s1 = rdna3_sudot4(w1e1, xe1, s1);
                s1 = rdna3_sudot4(w1o1, xo1, s1);

                acc0[b] = __builtin_fmaf(xb.d, (float)s0 - bias, acc0[b]);
                acc1[b] = __builtin_fmaf(xb.d, (float)s1 - bias, acc1[b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            total0[b] = __builtin_fmaf(acc0[b], sc0, total0[b]);
            total1[b] = __builtin_fmaf(acc1[b], sc1, total1[b]);
        }
    }

    for (int b = 0; b < B; ++b) {
        float v0 = warp_reduce_sum(total0[b]);
        float v1 = warp_reduce_sum(total1[b]);
        if (lane == 0) {
            y[(size_t)b * M + row0] = v0;
            if (row1 != row0) y[(size_t)b * M + row1] = v1;
        }
    }
}

// Pass 16: Single-launch 16M x 128N (1x8 warps) RDNA 3 IU8 WMMA16 Batched Quad4 GEMM
// Reads each weight block64 ONCE across up to 128 tokens (vs 8x in chunk=16 sdot4), 12.6 KiB LDS -> 4 WGs/CU!
__global__ void k_gemm_quad4_wmma(
    const uint8_t* __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K, int B
) {
    __shared__ uint4 s_q4[16][2];      // 512 B
    __shared__ float s_sc[16];         // 64 B
    __shared__ uint4 s_xq[4][128];     // 8 KiB (16B-aligned ds_load_b128)
    __shared__ float s_xd[4][128];     // 2 KiB
    __shared__ float s_xbias[4][128];  // 2 KiB

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;     // 0..7 (each warp handles 16 tokens)
    const int lane     = tid & 31;
    const int hi       = lane >> 4;    // 0..1
    const int lane16   = lane & 15;    // 0..15
    const int row_base = blockIdx.x * 16;
    const int tok_base = wid * 16;
    const int tok      = tok_base + lane16;

    const int n_blk16    = K >> 4;
    const int n_blocks64 = K >> 6;

    float total[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) total[i] = 0.0f;

    for (int blk = 0; blk < n_blocks64; ++blk) {
        if (tid < 32) {
            int r = tid >> 1;
            int c = tid & 1;
            int row = row_base + r;
            s_q4[r][c] = (row < M)
                ? reinterpret_cast<const uint4*>(q + (size_t)row * (K >> 1))[blk * 2 + c]
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 16) {
            int row = row_base + tid;
            s_sc[tid] = (row < M) ? __half2float(s[(size_t)row * n_blocks64 + blk]) : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 256 + tid;
            int t   = idx >> 2;
            int sub = idx & 3;
            if (t < B) {
                const Q8Blk16 xb = x_q8[(size_t)t * n_blk16 + (blk << 2) + sub];
                s_xq[sub][t]    = make_uint4((uint32_t)xb.q[0], (uint32_t)xb.q[1], (uint32_t)xb.q[2], (uint32_t)xb.q[3]);
                s_xd[sub][t]    = xb.d;
                s_xbias[sub][t] = 7.5f * (float)xb.isum;
            } else {
                s_xq[sub][t]    = make_uint4(0, 0, 0, 0);
                s_xd[sub][t]    = 0.0f;
                s_xbias[sub][t] = 0.0f;
            }
        }
        __syncthreads();

        if (tok_base < B) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(s_q4[lane16]);
            float sc_lane = s_sc[lane16];
            float sc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) sc[i] = __shfl(sc_lane, i * 2 + hi, 32);

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t p_lo = w[sub * 2 + 0];
                const uint32_t p_hi = w[sub * 2 + 1];
                wmma_v4i a_frag = {
                    unpack_nibbles_4(p_lo & 0xFFFFu),
                    unpack_nibbles_4(p_lo >> 16),
                    unpack_nibbles_4(p_hi & 0xFFFFu),
                    unpack_nibbles_4(p_hi >> 16)
                };
                uint4 bx = s_xq[sub][tok];
                wmma_v4i b_frag = {(int32_t)bx.x, (int32_t)bx.y, (int32_t)bx.z, (int32_t)bx.w};
                wmma_v8i d_acc  = {0, 0, 0, 0, 0, 0, 0, 0};
                d_acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_frag, true, b_frag, d_acc, false);

                const float xd   = s_xd[sub][tok];
                const float bias = s_xbias[sub][tok];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = __builtin_fmaf(xd, (float)d_acc[i] - bias, acc[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                total[i] = __builtin_fmaf(acc[i], sc[i], total[i]);
            }
        }
        __syncthreads();
    }

    if (tok < B) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i * 2 + hi;
            if (row < M) y[(size_t)tok * M + row] = total[i];
        }
    }
}

void puli_gemm_quad4_sdot4_batch(
    const uint8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8,
    float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B == 1) {
        puli_gemv_quad4_sdot4(d_q, d_s, d_x_q8, d_y, M, K, stream);
        return;
    }
    int blocks = (M + 15) / 16;
    if (B >= 8) {
        int done = 0;
        while (done < B) {
            int chunk = B - done;
            if (chunk > 128) chunk = 128;
            const Q8Blk16* x_off = d_x_q8 + (size_t)done * (K >> 4);
            float*         y_off = d_y    + (size_t)done * M;
            k_gemm_quad4_wmma<<<blocks, 256, 0, stream>>>(d_q, d_s, x_off, y_off, M, K, chunk);
            done += chunk;
        }
        return;
    }
    if (B <= 4) {
        k_gemm_quad4_sdot4_batch_lds<4><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_quad4_sdot4_batch_lds<8><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K, B);
    }
}

// Pass 9: LDS-tiled Batched Int8 GEMM via RDNA 3 sudot4 (reads weights ONCE per 16 tokens instead of 64x!)
template <int MAX_B>
__global__ void k_gemm_int8_sdot4_batch_lds(
    const int8_t*  __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K, int B
) {
    __shared__ Q8Blk16 s_x[MAX_B][128];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    const int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;

    const int n_blk16    = K >> 4;
    const int n_blocks64 = K >> 6;
    const uint4*  q0_v4 = (row0 < M) ? reinterpret_cast<const uint4*>(q + (size_t)row0 * K) : nullptr;
    const uint4*  q1_v4 = (row0 < M) ? reinterpret_cast<const uint4*>(q + (size_t)row1 * K) : nullptr;
    const __half* s0_r  = (row0 < M) ? (s + (size_t)row0 * n_blocks64) : nullptr;
    const __half* s1_r  = (row0 < M) ? (s + (size_t)row1 * n_blocks64) : nullptr;

    float total0[MAX_B], total1[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) { total0[b] = 0.0f; total1[b] = 0.0f; }

    for (int t0 = 0; t0 < n_blocks64; t0 += 32) {
        int b16_base = t0 << 2;
        int b16_lim  = n_blk16 - b16_base;
        if (tid < 128 && tid < b16_lim) {
            for (int b = 0; b < B; ++b) {
                s_x[b][tid] = x_q8[(size_t)b * n_blk16 + b16_base + tid];
            }
        }
        __syncthreads();

        int blk = t0 + lane;
        if (row0 < M && blk < n_blocks64) {
            const float sc0 = __half2float(s0_r[blk]);
            const float sc1 = __half2float(s1_r[blk]);
            const int base_b16 = blk << 2;
            const uint4 w0[4] = { q0_v4[base_b16 + 0], q0_v4[base_b16 + 1], q0_v4[base_b16 + 2], q0_v4[base_b16 + 3] };
            const uint4 w1[4] = { q1_v4[base_b16 + 0], q1_v4[base_b16 + 1], q1_v4[base_b16 + 2], q1_v4[base_b16 + 3] };
            const int l_off = lane << 2;

            for (int b = 0; b < B; ++b) {
                const Q8Blk16* xb_row = &s_x[b][l_off];
                float acc0 = 0.0f, acc1 = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const Q8Blk16 xb = xb_row[sub];
                    int32_t d0 = 0, d1 = 0;
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0[sub].x, true, xb.q[0], d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0[sub].y, true, xb.q[1], d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0[sub].z, true, xb.q[2], d0, false);
                    d0 = __builtin_amdgcn_sudot4(true, (int32_t)w0[sub].w, true, xb.q[3], d0, false);

                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1[sub].x, true, xb.q[0], d1, false);
                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1[sub].y, true, xb.q[1], d1, false);
                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1[sub].z, true, xb.q[2], d1, false);
                    d1 = __builtin_amdgcn_sudot4(true, (int32_t)w1[sub].w, true, xb.q[3], d1, false);

                    acc0 = __builtin_fmaf(xb.d, (float)d0, acc0);
                    acc1 = __builtin_fmaf(xb.d, (float)d1, acc1);
                }
                total0[b] = __builtin_fmaf(acc0, sc0, total0[b]);
                total1[b] = __builtin_fmaf(acc1, sc1, total1[b]);
            }
        }
        __syncthreads();
    }

    if (row0 < M) {
        for (int b = 0; b < B; ++b) {
            float v0 = warp_reduce_sum(total0[b]);
            float v1 = warp_reduce_sum(total1[b]);
            if (lane == 0) {
                y[(size_t)b * M + row0] = v0;
                if (row1 != row0) y[(size_t)b * M + row1] = v1;
            }
        }
    }
}

// Pass 16: Single-launch 16M x 128N (1x8 warps) RDNA 3 IU8 WMMA16 Batched Int8 GEMM (11 KiB LDS -> 4 WGs/CU!)
__global__ void k_gemm_int8_wmma(
    const int8_t*  __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K, int B
) {
    __shared__ uint4 s_i8[16][4];   // 1 KiB
    __shared__ float s_sc[16];      // 64 B
    __shared__ uint4 s_xq[4][128];  // 8 KiB
    __shared__ float s_xd[4][128];  // 2 KiB

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int hi       = lane >> 4;
    const int lane16   = lane & 15;
    const int row_base = blockIdx.x * 16;
    const int tok_base = wid * 16;
    const int tok      = tok_base + lane16;

    const int n_blk16    = K >> 4;
    const int n_blocks64 = K >> 6;

    float total[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) total[i] = 0.0f;

    for (int blk = 0; blk < n_blocks64; ++blk) {
        if (tid < 64) {
            int r = tid >> 2;
            int c = tid & 3;
            int row = row_base + r;
            s_i8[r][c] = (row < M)
                ? reinterpret_cast<const uint4*>(q + (size_t)row * K)[(blk << 2) + c]
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 16) {
            int row = row_base + tid;
            s_sc[tid] = (row < M) ? __half2float(s[(size_t)row * n_blocks64 + blk]) : 0.0f;
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 256 + tid;
            int t   = idx >> 2;
            int sub = idx & 3;
            if (t < B) {
                const Q8Blk16 xb = x_q8[(size_t)t * n_blk16 + (blk << 2) + sub];
                s_xq[sub][t] = make_uint4((uint32_t)xb.q[0], (uint32_t)xb.q[1], (uint32_t)xb.q[2], (uint32_t)xb.q[3]);
                s_xd[sub][t] = xb.d;
            } else {
                s_xq[sub][t] = make_uint4(0, 0, 0, 0);
                s_xd[sub][t] = 0.0f;
            }
        }
        __syncthreads();

        if (tok_base < B) {
            float sc_lane = s_sc[lane16];
            float sc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) sc[i] = __shfl(sc_lane, i * 2 + hi, 32);

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 ax = s_i8[lane16][sub];
                uint4 bx = s_xq[sub][tok];
                wmma_v4i a_frag = {(int32_t)ax.x, (int32_t)ax.y, (int32_t)ax.z, (int32_t)ax.w};
                wmma_v4i b_frag = {(int32_t)bx.x, (int32_t)bx.y, (int32_t)bx.z, (int32_t)bx.w};
                wmma_v8i d_acc  = {0, 0, 0, 0, 0, 0, 0, 0};
                d_acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, d_acc, false);

                const float xd = s_xd[sub][tok];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = __builtin_fmaf(xd, (float)d_acc[i], acc[i]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                total[i] = __builtin_fmaf(acc[i], sc[i], total[i]);
            }
        }
        __syncthreads();
    }

    if (tok < B) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i * 2 + hi;
            if (row < M) y[(size_t)tok * M + row] = total[i];
        }
    }
}

void puli_gemm_int8_sdot4_batch(
    const int8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8,
    float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B == 1) {
        puli_gemv_int8_sdot4(d_q, d_s, d_x_q8, d_y, M, K, stream);
        return;
    }
    int blocks = (M + 15) / 16;
    if (B >= 8) {
        int done = 0;
        while (done < B) {
            int chunk = B - done;
            if (chunk > 128) chunk = 128;
            const Q8Blk16* x_off = d_x_q8 + (size_t)done * (K >> 4);
            float*         y_off = d_y    + (size_t)done * M;
            k_gemm_int8_wmma<<<blocks, 256, 0, stream>>>(d_q, d_s, x_off, y_off, M, K, chunk);
            done += chunk;
        }
        return;
    }
    if (B <= 4) {
        k_gemm_int8_sdot4_batch_lds<4><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_int8_sdot4_batch_lds<8><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K, B);
    }
}

__global__ void k_qk_norm_rope_kv_write_batch(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache, float* __restrict__ h2o_scores,
    int pos_base, int cache_cap, int use_rope, float qk_scale, float rms_eps,
    const int* __restrict__ pos_ptr
) {
    __shared__ float s_red[32];
    int h   = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (pos_ptr) pos_base = pos_ptr[0];
    int pos = pos_base + b;

    float* vec = (h < 32) ? (q + (size_t)b * 4096 + h * 128) : (k + (size_t)b * 256 + (h - 32) * 128);
    float x0 = vec[tid];
    float x1 = vec[tid + 64];
    float ss = x0 * x0 + x1 * x1;
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / 128.0f + rms_eps);
    if (h < 32) inv *= qk_scale;
    x0 *= inv;
    x1 *= inv;

    if (use_rope) {
        float freq = 1.0f / powf(500000.0f, (float)(tid * 2) / 128.0f);
        float ang  = (float)pos * freq;
        float cs, sn;
        sincosf(ang, &sn, &cs);
        float y0 = x0 * cs - x1 * sn;
        float y1 = x1 * cs + x0 * sn;
        x0 = y0;
        x1 = y1;
    }

    vec[tid]      = x0;
    vec[tid + 64] = x1;

    if (h >= 32) {
        int kv_h = h - 32;
        int slot = pos % cache_cap;
        if (h2o_scores != nullptr && pos >= cache_cap) {
            // In batched mode beyond cache_cap, ring-overwrite non-sink slots [4..cache_cap-1]
            slot = 4 + ((pos - 4) % (cache_cap - 4));
        }
        if (h2o_scores != nullptr && kv_h == 0 && tid == 0) {
            h2o_scores[slot] = 1.0f;
        }
        size_t off = ((size_t)slot * 2 + kv_h) * 128;
        k_cache[off + tid]      = __float2half(x0);
        k_cache[off + tid + 64] = __float2half(x1);
        const float* v_vec = v + (size_t)b * 256 + kv_h * 128;
        v_cache[off + tid]      = __float2half(v_vec[tid]);
        v_cache[off + tid + 64] = __float2half(v_vec[tid + 64]);
    }
}

void puli_qk_norm_rope_kv_write_batch(
    float* d_q, float* d_k, const float* d_v,
    __half* d_k_cache, __half* d_v_cache, float* d_h2o_scores,
    int pos_base, int B, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream,
    const int* d_pos_ptr
) {
    dim3 grid(34, B);
    k_qk_norm_rope_kv_write_batch<<<grid, 64, 0, stream>>>(
        d_q, d_k, d_v, d_k_cache, d_v_cache, d_h2o_scores,
        pos_base, cache_cap, use_rope, qk_scale, rms_eps, d_pos_ptr
    );
}

__global__ void k_qk_norm_rope_kv_write_batch_i8(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    int8_t* __restrict__ k_cache, int8_t* __restrict__ v_cache,
    __half* __restrict__ k_scale, __half* __restrict__ v_scale,
    int pos_base, int cache_cap, int use_rope, float qk_scale, float rms_eps,
    const int* __restrict__ pos_ptr
) {
    __shared__ float s_red[32];
    int h   = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    if (pos_ptr) pos_base = pos_ptr[0];
    int pos = pos_base + b;

    float* vec = (h < 32) ? (q + (size_t)b * 4096 + h * 128) : (k + (size_t)b * 256 + (h - 32) * 128);
    float x0 = vec[tid];
    float x1 = vec[tid + 64];
    float total = block_reduce_sum(x0 * x0 + x1 * x1, s_red);
    float inv = rsqrtf(total / 128.0f + rms_eps);
    if (h < 32) inv *= qk_scale;
    x0 *= inv; x1 *= inv;

    if (use_rope) {
        float freq = 1.0f / powf(500000.0f, (float)(tid * 2) / 128.0f);
        float ang  = (float)pos * freq;
        float cs, sn;
        sincosf(ang, &sn, &cs);
        float y0 = x0 * cs - x1 * sn;
        float y1 = x1 * cs + x0 * sn;
        x0 = y0; x1 = y1;
    }
    vec[tid]      = x0;
    vec[tid + 64] = x1;

    if (h >= 32) {
        int kv_h = h - 32;
        int slot = pos % cache_cap;
        size_t sc_idx = (size_t)slot * 2 + kv_h;
        size_t off = sc_idx * 128;

        float k_amax = block_reduce_max_64(fmaxf(fabsf(x0), fabsf(x1)), s_red);
        float k_inv  = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        if (tid == 0) k_scale[sc_idx] = __float2half(k_amax * (1.0f / 127.0f));
        k_cache[off + tid]      = (int8_t)max(-127, min(127, __float2int_rn(x0 * k_inv)));
        k_cache[off + tid + 64] = (int8_t)max(-127, min(127, __float2int_rn(x1 * k_inv)));

        const float* v_vec = v + (size_t)b * 256 + kv_h * 128;
        float v0 = v_vec[tid], v1 = v_vec[tid + 64];
        float v_amax = block_reduce_max_64(fmaxf(fabsf(v0), fabsf(v1)), s_red);
        float v_inv  = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (tid == 0) v_scale[sc_idx] = __float2half(v_amax * (1.0f / 127.0f));
        v_cache[off + tid]      = (int8_t)max(-127, min(127, __float2int_rn(v0 * v_inv)));
        v_cache[off + tid + 64] = (int8_t)max(-127, min(127, __float2int_rn(v1 * v_inv)));
    }
}

void puli_qk_norm_rope_kv_write_batch_i8(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache, int8_t* d_v_cache,
    __half* d_k_scale, __half* d_v_scale,
    int pos_base, int B, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream,
    const int* d_pos_ptr
) {
    dim3 grid(34, B);
    k_qk_norm_rope_kv_write_batch_i8<<<grid, 64, 0, stream>>>(
        d_q, d_k, d_v, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        pos_base, cache_cap, use_rope, qk_scale, rms_eps, d_pos_ptr
    );
}

typedef _Float16 wmma_v16h __attribute__((ext_vector_type(16)));
typedef float    wmma_v8f  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float halfwarp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ __launch_bounds__(256, 2) void k_gqa_attn_causal_batch_wmma_gated_i8(
    const float*  __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    const float*  __restrict__ gate,
    float*        __restrict__ out,
    int pos_base, int B, int cache_cap, int sliding_win,
    const int* __restrict__ pos_ptr
) {
    constexpr int TILE_T = 16;
    __shared__ __half s_k[TILE_T][128];
    __shared__ __half s_v[TILE_T][136];
    __shared__ __half s_p[8][16][16];

    if (pos_ptr) pos_base = pos_ptr[0];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane16 = lane & 15;
    const int hi     = lane >> 4;
    const int kvh    = blockIdx.x;
    const int b_base = blockIdx.y * 8;
    const int b      = b_base + wid;
    const bool active = (b < B);

    const int pos = pos_base + b;
    int start_t = (sliding_win > 0 && pos >= sliding_win) ? (pos - sliding_win + 1) : 0;
    const int b_last  = min(b_base + 7, B - 1);
    const int blk_end = pos_base + b_last;
    int blk_start     = (sliding_win > 0 && pos_base + b_base >= sliding_win) ? (pos_base + b_base - sliding_win + 1) : 0;

    constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    wmma_v16h q_reg[8];
    if (active) {
        const float* q_ptr = q + (size_t)b * 4096 + (kvh * 16 + lane16) * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const float4* q4 = reinterpret_cast<const float4*>(q_ptr + ks * 16);
            float4 v0 = q4[0], v1 = q4[1], v2 = q4[2], v3 = q4[3];
            q_reg[ks][0]  = (_Float16)(v0.x * ATTN_SCALE_LOG2E); q_reg[ks][1]  = (_Float16)(v0.y * ATTN_SCALE_LOG2E);
            q_reg[ks][2]  = (_Float16)(v0.z * ATTN_SCALE_LOG2E); q_reg[ks][3]  = (_Float16)(v0.w * ATTN_SCALE_LOG2E);
            q_reg[ks][4]  = (_Float16)(v1.x * ATTN_SCALE_LOG2E); q_reg[ks][5]  = (_Float16)(v1.y * ATTN_SCALE_LOG2E);
            q_reg[ks][6]  = (_Float16)(v1.z * ATTN_SCALE_LOG2E); q_reg[ks][7]  = (_Float16)(v1.w * ATTN_SCALE_LOG2E);
            q_reg[ks][8]  = (_Float16)(v2.x * ATTN_SCALE_LOG2E); q_reg[ks][9]  = (_Float16)(v2.y * ATTN_SCALE_LOG2E);
            q_reg[ks][10] = (_Float16)(v2.z * ATTN_SCALE_LOG2E); q_reg[ks][11] = (_Float16)(v2.w * ATTN_SCALE_LOG2E);
            q_reg[ks][12] = (_Float16)(v3.x * ATTN_SCALE_LOG2E); q_reg[ks][13] = (_Float16)(v3.y * ATTN_SCALE_LOG2E);
            q_reg[ks][14] = (_Float16)(v3.z * ATTN_SCALE_LOG2E); q_reg[ks][15] = (_Float16)(v3.w * ATTN_SCALE_LOG2E);
        }
    }

    float m_max[8], l_sum[8];
    wmma_v8f o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f; l_sum[i] = 0.0f;
        o_acc[i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int ld_t = tid >> 4;
    const int ld_c = tid & 15;

    for (int t0 = blk_start; t0 <= blk_end; t0 += TILE_T) {
        int tile_len = blk_end - t0 + 1;
        if (tile_len > TILE_T) tile_len = TILE_T;

        if (ld_t < tile_len) {
            int slot = (t0 + ld_t) % cache_cap;
            size_t sc_idx = (size_t)slot * 2 + kvh;
            size_t off = sc_idx * 128 + ld_c * 8;
            float ks = __half2float(k_scale[sc_idx]);
            float vs = __half2float(v_scale[sc_idx]);
            const int8_t* kp = k_cache + off;
            const int8_t* vp = v_cache + off;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[ld_t][ld_c * 8 + j] = __float2half((float)kp[j] * ks);
                s_v[ld_t][ld_c * 8 + j] = __float2half((float)vp[j] * vs);
            }
        } else {
            reinterpret_cast<uint4*>(s_k[ld_t])[ld_c] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_v[ld_t])[ld_c] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (active && t0 <= pos && (t0 + tile_len - 1) >= start_t) {
            wmma_v8f s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const _Float16* k_ptr = reinterpret_cast<const _Float16*>(&s_k[lane16][ks * 16]);
                wmma_v16h b_frag;
                #pragma unroll
                for (int j = 0; j < 16; ++j) b_frag[j] = k_ptr[j];
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, s_acc);
            }

            const int t_cur = t0 + lane16;
            const bool valid_t = (lane16 < tile_len) && (t_cur >= start_t) && (t_cur <= pos);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sc = valid_t ? s_acc[i] : -1e30f;
                float tm = halfwarp_reduce_max(sc);
                float new_m = fmaxf(m_max[i], tm);
                float alpha = exp2f(m_max[i] - new_m);
                float p     = valid_t ? exp2f(sc - new_m) : 0.0f;
                float tl    = halfwarp_reduce_sum(p);
                l_sum[i] = __builtin_fmaf(l_sum[i], alpha, tl);
                m_max[i] = new_m;
                #pragma unroll
                for (int ds = 0; ds < 8; ++ds) o_acc[ds][i] *= alpha;
                s_p[wid][i * 2 + hi][lane16] = __float2half(p);
            }
            __builtin_amdgcn_wave_barrier();

            wmma_v16h p_frag;
            const _Float16* p_ptr = reinterpret_cast<const _Float16*>(s_p[wid][lane16]);
            #pragma unroll
            for (int j = 0; j < 16; ++j) p_frag[j] = p_ptr[j];
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                wmma_v16h v_frag;
                const int d_col = ds * 16 + lane16;
                #pragma unroll
                for (int j = 0; j < 16; ++j) v_frag[j] = static_cast<_Float16>(s_v[j][d_col]);
                o_acc[ds] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[ds]);
            }
        }
        __syncthreads();
    }

    if (active) {
        const size_t base_b = (size_t)b * 4096;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qh = kvh * 16 + i * 2 + hi;
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            const size_t row_off = base_b + (size_t)qh * 128;
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                const int d = ds * 16 + lane16;
                const float g = gate[row_off + d];
                out[row_off + d] = (o_acc[ds][i] * inv_l) / (1.0f + expf(-g));
            }
        }
    }
}

void puli_gqa_attn_causal_batch_gated_i8(
    const float* d_q, const int8_t* d_k_cache, const int8_t* d_v_cache,
    const __half* d_k_scale, const __half* d_v_scale,
    const float* d_gate, float* d_out,
    int pos_base, int B, int cache_cap, int sliding_win, hipStream_t stream,
    const int* d_pos_ptr
) {
    dim3 grid(2, (B + 7) / 8);
    k_gqa_attn_causal_batch_wmma_gated_i8<<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        d_gate, d_out, pos_base, B, cache_cap, sliding_win, d_pos_ptr
    );
}

// =============================================================================
// Pass 12: FlashAttention-2 Q-Tiled RDNA 3 FP16 WMMA Prefill
// - Grid: dim3(2, (B + 7) / 8), 256 threads = 8 warps (1 warp = 1 query token x 16 Q-heads!)
// - 8 warps share 1 load of s_k[16][128] & s_v[16][136] -> 16x fewer KV DRAM reads!
// - Q @ K^T and P @ V run on hardware RDNA 3 FP16 WMMA (v_wmma_f32_16x16x16_f16_w32)
// =============================================================================

__global__ __launch_bounds__(256, 2) void k_gqa_attn_causal_batch_wmma_gated(
    const float*  __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float*  __restrict__ gate,
    float*        __restrict__ out,
    int pos_base, int B, int cache_cap, int sliding_win,
    const int* __restrict__ pos_ptr
) {
    constexpr int TILE_T = 16;
    __shared__ __half s_k[TILE_T][128];
    __shared__ __half s_v[TILE_T][136]; // +8 pad -> 0 LDS bank conflicts on column read
    __shared__ __half s_p[8][16][16];   // 4 KiB: per-warp P[16 Q-heads x 16 KV-tokens]

    if (pos_ptr) pos_base = pos_ptr[0];

    const int tid    = threadIdx.x;     // 0..255 (8 warps)
    const int wid    = tid >> 5;        // 0..7 (query token offset within block)
    const int lane   = tid & 31;        // 0..31
    const int lane16 = lane & 15;       // 0..15
    const int hi     = lane >> 4;       // 0..1
    const int kvh    = blockIdx.x;      // 0..1
    const int b_base = blockIdx.y * 8;
    const int b      = b_base + wid;
    const bool active = (b < B);

    const int pos = pos_base + b;
    int start_t = 0;
    if (sliding_win > 0 && pos >= sliding_win) {
        start_t = pos - sliding_win + 1;
    }

    // Block-wide KV range covering all active tokens [b_base .. min(b_base+7, B-1)]
    const int b_last    = min(b_base + 7, B - 1);
    const int blk_end   = pos_base + b_last;
    int blk_start       = 0;
    if (sliding_win > 0 && pos_base + b_base >= sliding_win) {
        blk_start = pos_base + b_base - sliding_win + 1;
    }

    constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;

    // Load Q[16 Q-heads x 128] for this warp's token b into FP16 WMMA registers
    wmma_v16h q_reg[8];
    if (active) {
        const float* q_ptr = q + (size_t)b * 4096 + (kvh * 16 + lane16) * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const float4* q4 = reinterpret_cast<const float4*>(q_ptr + ks * 16);
            float4 v0 = q4[0], v1 = q4[1], v2 = q4[2], v3 = q4[3];
            q_reg[ks][0]  = (_Float16)(v0.x * ATTN_SCALE_LOG2E);
            q_reg[ks][1]  = (_Float16)(v0.y * ATTN_SCALE_LOG2E);
            q_reg[ks][2]  = (_Float16)(v0.z * ATTN_SCALE_LOG2E);
            q_reg[ks][3]  = (_Float16)(v0.w * ATTN_SCALE_LOG2E);
            q_reg[ks][4]  = (_Float16)(v1.x * ATTN_SCALE_LOG2E);
            q_reg[ks][5]  = (_Float16)(v1.y * ATTN_SCALE_LOG2E);
            q_reg[ks][6]  = (_Float16)(v1.z * ATTN_SCALE_LOG2E);
            q_reg[ks][7]  = (_Float16)(v1.w * ATTN_SCALE_LOG2E);
            q_reg[ks][8]  = (_Float16)(v2.x * ATTN_SCALE_LOG2E);
            q_reg[ks][9]  = (_Float16)(v2.y * ATTN_SCALE_LOG2E);
            q_reg[ks][10] = (_Float16)(v2.z * ATTN_SCALE_LOG2E);
            q_reg[ks][11] = (_Float16)(v2.w * ATTN_SCALE_LOG2E);
            q_reg[ks][12] = (_Float16)(v3.x * ATTN_SCALE_LOG2E);
            q_reg[ks][13] = (_Float16)(v3.y * ATTN_SCALE_LOG2E);
            q_reg[ks][14] = (_Float16)(v3.z * ATTN_SCALE_LOG2E);
            q_reg[ks][15] = (_Float16)(v3.w * ATTN_SCALE_LOG2E);
        }
    }

    float m_max[8], l_sum[8];
    wmma_v8f o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int ld_t = tid >> 4; // 0..15 (16 KV tokens loaded in 1 single pass by 256 threads!)
    const int ld_c = tid & 15; // 0..15 (16 x uint4 = 128 __half)

    for (int t0 = blk_start; t0 <= blk_end; t0 += TILE_T) {
        int tile_len = blk_end - t0 + 1;
        if (tile_len > TILE_T) tile_len = TILE_T;

        if (ld_t < tile_len) {
            int t = t0 + ld_t;
            int slot = t % cache_cap;
            size_t off = ((size_t)slot * 2 + kvh) * 128;
            reinterpret_cast<uint4*>(s_k[ld_t])[ld_c] = reinterpret_cast<const uint4*>(k_cache + off)[ld_c];
            reinterpret_cast<uint4*>(s_v[ld_t])[ld_c] = reinterpret_cast<const uint4*>(v_cache + off)[ld_c];
        } else {
            reinterpret_cast<uint4*>(s_k[ld_t])[ld_c] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_v[ld_t])[ld_c] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (active && t0 <= pos && (t0 + tile_len - 1) >= start_t) {
            // 1. S[16 Q-heads x 16 KV-tokens] = Q_b[16x128] @ K_tile[16x128]^T via FP16 WMMA
            wmma_v8f s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const _Float16* k_ptr = reinterpret_cast<const _Float16*>(&s_k[lane16][ks * 16]);
                wmma_v16h b_frag;
                #pragma unroll
                for (int j = 0; j < 16; ++j) b_frag[j] = k_ptr[j];
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, s_acc);
            }

            // 2. Causal/sliding mask + online softmax across 16 KV tokens (pure half-warp shuffles!)
            const int t_cur = t0 + lane16;
            const bool valid_t = (lane16 < tile_len) && (t_cur >= start_t) && (t_cur <= pos);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sc = valid_t ? s_acc[i] : -1e30f;
                float tm = halfwarp_reduce_max(sc);
                float new_m = fmaxf(m_max[i], tm);
                float alpha = exp2f(m_max[i] - new_m);
                float p     = valid_t ? exp2f(sc - new_m) : 0.0f;
                float tl    = halfwarp_reduce_sum(p);

                l_sum[i] = __builtin_fmaf(l_sum[i], alpha, tl);
                m_max[i] = new_m;

                #pragma unroll
                for (int ds = 0; ds < 8; ++ds) {
                    o_acc[ds][i] *= alpha;
                }
                s_p[wid][i * 2 + hi][lane16] = __float2half(p);
            }
            __builtin_amdgcn_wave_barrier();

            // 3. O[16 Q-heads x 128] += P[16x16] @ V_tile[16x128] via FP16 WMMA
            wmma_v16h p_frag;
            const _Float16* p_ptr = reinterpret_cast<const _Float16*>(s_p[wid][lane16]);
            #pragma unroll
            for (int j = 0; j < 16; ++j) p_frag[j] = p_ptr[j];

            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                wmma_v16h v_frag;
                const int d_col = ds * 16 + lane16;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    v_frag[j] = static_cast<_Float16>(s_v[j][d_col]);
                }
                o_acc[ds] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[ds]);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l_sum and multiply by sigmoid(gate)
    if (active) {
        const size_t base_b = (size_t)b * 4096;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qh = kvh * 16 + i * 2 + hi;
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            const size_t row_off = base_b + (size_t)qh * 128;
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                const int d = ds * 16 + lane16;
                const float g = gate[row_off + d];
                out[row_off + d] = (o_acc[ds][i] * inv_l) / (1.0f + expf(-g));
            }
        }
    }
}

__global__ void k_gqa_attn_causal_batch_gated(
    const float*  __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float*        __restrict__ h2o_scores,
    const float*  __restrict__ gate,
    float*        __restrict__ out,
    int pos_base, int cache_cap, int sliding_win,
    const int* __restrict__ pos_ptr
) {
    constexpr int TILE_T = 32;
    __shared__ __half s_k[TILE_T][128];
    __shared__ __half s_v[TILE_T][128];

    if (pos_ptr) pos_base = pos_ptr[0];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qh   = blockIdx.x * 8 + wid;
    const int b    = blockIdx.y;
    const int kvh  = qh >> 4;
    const int pos  = pos_base + b;

    int start_t = 0;
    int end_t   = pos;
    if (h2o_scores != nullptr) {
        start_t = 0;
        end_t   = (pos < cache_cap) ? pos : (cache_cap - 1);
    } else if (sliding_win > 0 && pos >= sliding_win) {
        start_t = pos - sliding_win + 1;
    }

    constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
    const size_t q_base = (size_t)b * 4096 + qh * 128;
    float4 qv = reinterpret_cast<const float4*>(q + q_base)[lane];
    qv.x *= ATTN_SCALE_LOG2E;
    qv.y *= ATTN_SCALE_LOG2E;
    qv.z *= ATTN_SCALE_LOG2E;
    qv.w *= ATTN_SCALE_LOG2E;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int ld_t_base = tid >> 4;
    const int ld_c      = tid & 15;

    for (int t0 = start_t; t0 <= end_t; t0 += TILE_T) {
        int tile_len = end_t - t0 + 1;
        if (tile_len > TILE_T) tile_len = TILE_T;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int dt = ld_t_base + pass * 16;
            if (dt < tile_len) {
                int t    = t0 + dt;
                int slot = (h2o_scores != nullptr) ? t : (t % cache_cap);
                size_t off = ((size_t)slot * 2 + kvh) * 128;
                reinterpret_cast<uint4*>(s_k[dt])[ld_c] = reinterpret_cast<const uint4*>(k_cache + off)[ld_c];
                reinterpret_cast<uint4*>(s_v[dt])[ld_c] = reinterpret_cast<const uint4*>(v_cache + off)[ld_c];
            }
        }
        __syncthreads();

        for (int dt = 0; dt < tile_len; ++dt) {
            const __half2* kh2 = reinterpret_cast<const __half2*>(&s_k[dt][lane * 4]);
            float2 k01 = __half22float2(kh2[0]);
            float2 k23 = __half22float2(kh2[1]);
            float dot = __builtin_fmaf(qv.x, k01.x, __builtin_fmaf(qv.y, k01.y,
                        __builtin_fmaf(qv.z, k23.x, qv.w * k23.y)));
            float score = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, score);
            float alpha   = exp2f(m_max - new_max);
            float p       = exp2f(score - new_max);

            const __half2* vh2 = reinterpret_cast<const __half2*>(&s_v[dt][lane * 4]);
            float2 v01 = __half22float2(vh2[0]);
            float2 v23 = __half22float2(vh2[1]);

            l_sum   = __builtin_fmaf(l_sum, alpha, p);
            acc_v.x = __builtin_fmaf(p, v01.x, acc_v.x * alpha);
            acc_v.y = __builtin_fmaf(p, v01.y, acc_v.y * alpha);
            acc_v.z = __builtin_fmaf(p, v23.x, acc_v.z * alpha);
            acc_v.w = __builtin_fmaf(p, v23.y, acc_v.w * alpha);
            m_max   = new_max;
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 gv = reinterpret_cast<const float4*>(gate + q_base)[lane];
    float4 res;
    res.x = (acc_v.x * inv_l) / (1.0f + expf(-gv.x));
    res.y = (acc_v.y * inv_l) / (1.0f + expf(-gv.y));
    res.z = (acc_v.z * inv_l) / (1.0f + expf(-gv.z));
    res.w = (acc_v.w * inv_l) / (1.0f + expf(-gv.w));
    reinterpret_cast<float4*>(out + q_base)[lane] = res;
}

void puli_gqa_attn_causal_batch_gated(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_h2o_scores, const float* d_gate, float* d_out,
    int pos_base, int B, int cache_cap, int sliding_win, hipStream_t stream,
    const int* d_pos_ptr
) {
    if (d_h2o_scores == nullptr && B >= 4) {
        dim3 grid(2, (B + 7) / 8);
        k_gqa_attn_causal_batch_wmma_gated<<<grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_gate, d_out,
            pos_base, B, cache_cap, sliding_win, d_pos_ptr
        );
        return;
    }
    dim3 grid(4, B);
    k_gqa_attn_causal_batch_gated<<<grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_h2o_scores, d_gate, d_out,
        pos_base, cache_cap, sliding_win, d_pos_ptr
    );
}

__global__ void k_argmax_batch(const float* __restrict__ logits, int n, int* __restrict__ out_idx) {
    int b = blockIdx.x;
    const float* lb = logits + (size_t)b * n;
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];

    int tid = threadIdx.x;
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = lb[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    int lane = tid & 31;
    int wid  = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor(best_v, offset, 32);
        int   oi = __shfl_xor(best_i, offset, 32);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nw = (int)(blockDim.x >> 5);
        best_v = (lane < nw) ? s_val[lane] : -1e30f;
        best_i = (lane < nw) ? s_idx[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor(best_v, offset, 32);
            int   oi = __shfl_xor(best_i, offset, 32);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_idx[b] = best_i;
    }
}

void puli_argmax_batch_f32(const float* d_logits, int vocab_size, int B, int* d_argmax, hipStream_t stream) {
    k_argmax_batch<<<B, 512, 0, stream>>>(d_logits, vocab_size, d_argmax);
}
