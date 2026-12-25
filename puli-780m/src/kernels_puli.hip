#include "kernels_puli.hpp"
#include <cmath>
#include <cstdio>

// =============================================================================
// Constant memory LUTs
// =============================================================================
__constant__ uint8_t c_trit_u_lut[243][5]; // unsigned {0, 1, 2} for repack
__constant__ float   c_exp2_lut[256];
__constant__ float   c_gain_lut[4];

void puli_init_luts() {
    uint8_t h_trit_u[243][5];
    for (int b = 0; b < 243; ++b) {
        int v = b;
        for (int p = 0; p < 5; ++p) {
            h_trit_u[b][p] = static_cast<uint8_t>(v % 3);
            v /= 3;
        }
    }
    float h_exp2[256];
    for (int c = 0; c < 256; ++c) {
        h_exp2[c] = std::exp2((static_cast<float>(c) - 128.0f) / 24.0f);
    }
    float h_gain[4] = {0.62f, 0.86f, 1.12f, 1.48f};

    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_trit_u_lut), h_trit_u, sizeof(h_trit_u));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_exp2_lut),   h_exp2,   sizeof(h_exp2));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(c_gain_lut),   h_gain,   sizeof(h_gain));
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
// In-LDS 512-point Fast Walsh-Hadamard Transform (exact match to had(512))
// =============================================================================
__device__ __forceinline__ void fwht512_lds(float* s, int tid) {
    #pragma unroll
    for (int stride = 1; stride < 512; stride <<= 1) {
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
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = in[i];
        ss += v * v;
    }
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        float wf = float(w[i]);
        if constexpr (CENTERED) wf += 1.0f;
        out[i] = in[i] * inv * wf;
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
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = branch[i];
        ss += v * v;
    }
    float total = block_reduce_sum(ss, s_red);
    float inv = rsqrtf(total / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        x[i] += branch[i] * inv * (1.0f + float(w[i]));
    }
}

void puli_centered_rmsnorm_res_add_f32(
    float* d_x, const float* d_branch, const hip_bfloat16* d_w, int dim, float eps, hipStream_t stream
) {
    k_centered_rmsnorm_res_add<<<1, 256, 0, stream>>>(d_x, d_branch, d_w, dim, eps);
}

// =============================================================================
// Fused x_rot = FWHT_512(x * d_f16) -> fp32
// =============================================================================
__global__ void k_mul_fwht512_f32(
    const float* __restrict__ x,
    const __half* __restrict__ d,
    float* __restrict__ out
) {
    __shared__ float s[512];
    int base = blockIdx.x * 512;
    int tid  = threadIdx.x;
    s[tid]       = x[base + tid]       * __half2float(d[base + tid]);
    s[tid + 256] = x[base + tid + 256] * __half2float(d[base + tid + 256]);
    __syncthreads();

    fwht512_lds(s, tid);

    out[base + tid]       = s[tid];
    out[base + tid + 256] = s[tid + 256];
}

void puli_mul_fwht512_f32(
    const float* d_x, const __half* d_d, float* d_out, int dim, hipStream_t stream
) {
    k_mul_fwht512_f32<<<dim / 512, 256, 0, stream>>>(d_x, d_d, d_out);
}

// =============================================================================
// Fused x_rot = FWHT_512(x * d_f16) -> Q8Blk16[dim/16] (32 blocks per 512 chunk!)
// =============================================================================
__global__ void k_mul_fwht512_q8(
    const float* __restrict__ x,
    const __half* __restrict__ d,
    Q8Blk16*     __restrict__ out_q8
) {
    __shared__ float s[512];
    int base = blockIdx.x * 512;
    int tid  = threadIdx.x; // 0..255
    s[tid]       = x[base + tid]       * __half2float(d[base + tid]);
    s[tid + 256] = x[base + tid + 256] * __half2float(d[base + tid + 256]);
    __syncthreads();

    fwht512_lds(s, tid);

    // First 32 threads each quantize one 16-element block (32 * 16 = 512)
    if (tid < 32) {
        const float* p = s + tid * 16;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(p[i]));
        }
        float scale = amax / 127.0f;
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        Q8Blk16 blk;
        blk.d = scale;
        int32_t isum = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t packed = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int qi = __float2int_rn(p[g * 4 + b] * inv_s);
                qi = max(-127, min(127, qi));
                isum += qi;
                packed |= ((uint32_t)(uint8_t)(int8_t)qi << (b * 8));
            }
            blk.q[g] = (int32_t)packed;
        }
        blk.isum = isum;
        out_q8[blockIdx.x * 32 + tid] = blk;
    }
}

void puli_mul_fwht512_q8(
    const float* d_x, const __half* d_d, Q8Blk16* d_q8_out, int dim, hipStream_t stream
) {
    k_mul_fwht512_q8<<<dim / 512, 256, 0, stream>>>(d_x, d_d, d_q8_out);
}

// =============================================================================
// Ultra-fast RDNA 3 sudot4 Ternary GEMV (Pass 5A: 28-byte PuliBlk128, 0-LDS, 2 rows/warp)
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

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int b128 = lane; b128 < n_blk128; b128 += 32) {
        const Q8Blk16* xb = x_q8 + (b128 << 3);
        const PuliBlk128 blk0 = b_0[b128];
        const PuliBlk128 blk1 = b_1[b128];
        total0 = __builtin_fmaf(puli_dot_blk128(blk0, xb), c_exp2_lut[s_0[b128]], total0);
        total1 = __builtin_fmaf(puli_dot_blk128(blk1, xb), c_exp2_lut[s_1[b128]], total1);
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

__global__ void k_gemv_quad4_sdot4(
    const uint8_t* __restrict__ q,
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
    const uint4*  q0_v4 = reinterpret_cast<const uint4*>(q + (size_t)row0 * (K >> 1));
    const uint4*  q1_v4 = reinterpret_cast<const uint4*>(q + (size_t)row1 * (K >> 1));
    const __half* s0_r  = s + (size_t)row0 * n_blocks64;
    const __half* s1_r  = s + (size_t)row1 * n_blocks64;

    float total0 = 0.0f;
    float total1 = 0.0f;

    // Each 64-weight block = 32 bytes = 2x uint4 = 4x Q8Blk16
    for (int blk = lane; blk < n_blocks64; blk += 32) {
        const uint4 a0 = q0_v4[blk * 2 + 0];
        const uint4 b0 = q0_v4[blk * 2 + 1];
        const uint4 a1 = q1_v4[blk * 2 + 0];
        const uint4 b1 = q1_v4[blk * 2 + 1];

        const float sc0 = __half2float(s0_r[blk]);
        const float sc1 = __half2float(s1_r[blk]);

        const uint32_t w0[8] = { a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w };
        const uint32_t w1[8] = { a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w };

        float acc0 = 0.0f, acc1 = 0.0f;
        const int base_b16 = blk << 2;

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const Q8Blk16 xb = x_q8[base_b16 + sub];
            const uint32_t p0_lo = w0[sub * 2 + 0];
            const uint32_t p0_hi = w0[sub * 2 + 1];
            const uint32_t p1_lo = w1[sub * 2 + 0];
            const uint32_t p1_hi = w1[sub * 2 + 1];

            int32_t s0 = 0, s1 = 0;
            s0 = rdna3_sudot4(unpack_nibbles_4(p0_lo & 0xFFFFu), xb.q[0], s0);
            s0 = rdna3_sudot4(unpack_nibbles_4(p0_lo >> 16),     xb.q[1], s0);
            s0 = rdna3_sudot4(unpack_nibbles_4(p0_hi & 0xFFFFu), xb.q[2], s0);
            s0 = rdna3_sudot4(unpack_nibbles_4(p0_hi >> 16),     xb.q[3], s0);

            s1 = rdna3_sudot4(unpack_nibbles_4(p1_lo & 0xFFFFu), xb.q[0], s1);
            s1 = rdna3_sudot4(unpack_nibbles_4(p1_lo >> 16),     xb.q[1], s1);
            s1 = rdna3_sudot4(unpack_nibbles_4(p1_hi & 0xFFFFu), xb.q[2], s1);
            s1 = rdna3_sudot4(unpack_nibbles_4(p1_hi >> 16),     xb.q[3], s1);

            const float bias = 7.5f * (float)xb.isum;
            acc0 = __builtin_fmaf(xb.d, (float)s0 - bias, acc0);
            acc1 = __builtin_fmaf(xb.d, (float)s1 - bias, acc1);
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

void puli_gemv_quad4_sdot4(
    const uint8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8, float* d_y,
    int M, int K, hipStream_t stream
) {
    int blocks = (M + 15) / 16;
    k_gemv_quad4_sdot4<<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K);
}

// =============================================================================
// Int8 GEMV (18 protected v_proj layers)
// =============================================================================
__global__ void k_gemv_int8(
    const int8_t* __restrict__ q,
    const __half* __restrict__ s,
    const float*  __restrict__ x_rot,
    float*        __restrict__ y,
    int M, int K
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int8_t* q_row = q + (size_t)row * K;
    const __half* s_row = s + (size_t)row * (K >> 6);

    float acc = 0.0f;
    int n_blocks64 = K >> 6;
    for (int blk = 0; blk < n_blocks64; ++blk) {
        float sc = __half2float(s_row[blk]);
        int col0 = blk * 64 + lane;
        int col1 = col0 + 32;
        acc += ((float)q_row[col0] * x_rot[col0] + (float)q_row[col1] * x_rot[col1]) * sc;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void puli_gemv_int8_f32(
    const int8_t* d_q, const __half* d_s, const float* d_x_rot, float* d_y,
    int M, int K, hipStream_t stream
) {
    int blocks = (M + 3) / 4;
    k_gemv_int8<<<blocks, 128, 0, stream>>>(d_q, d_s, d_x_rot, d_y, M, K);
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
// GQA 32:2 Attention Decode + Sigmoid Gate Multiply (+ O(1) H2O score decay/update)
// =============================================================================
__global__ void k_gqa_attn_decode_gated(
    const float*  __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float*        __restrict__ h2o_scores,
    const float*  __restrict__ gate,
    float*        __restrict__ out,
    const int*    __restrict__ pos_ptr,
    int cache_cap,
    int sliding_win
) {
    __shared__ float s_red[32];
    int qh  = blockIdx.x;
    int tid = threadIdx.x;
    int kvh = qh >> 4;

    int pos = pos_ptr[0];
    int start_t = 0;
    int end_t   = pos;
    if (h2o_scores != nullptr) {
        // Attend over all populated slots [0 .. min(pos, cache_cap - 1)] in O(1)!
        start_t = 0;
        end_t   = (pos < cache_cap) ? pos : (cache_cap - 1);
    } else if (sliding_win > 0 && pos >= sliding_win) {
        start_t = pos - sliding_win + 1;
    }

    constexpr float ATTN_SCALE = 0.08838834764831845f;
    float q_val = q[qh * 128 + tid] * ATTN_SCALE;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_v = 0.0f;

    for (int t = start_t; t <= end_t; ++t) {
        int slot = (h2o_scores != nullptr) ? t : (t % cache_cap);
        size_t off = ((size_t)slot * 2 + kvh) * 128;
        float k_val = __half2float(k_cache[off + tid]);
        float score = block_reduce_sum(q_val * k_val, s_red);

        float new_max = fmaxf(m_max, score);
        float alpha   = expf(m_max - new_max);
        float p       = expf(score - new_max);

        l_sum = l_sum * alpha + p;
        acc_v = acc_v * alpha + p * __half2float(v_cache[off + tid]);
        m_max = new_max;

        // Lightweight H2O importance tracking (head 0, lane 0 updates decayed score)
        if (h2o_scores != nullptr && qh == 0 && tid == 0) {
            h2o_scores[slot] = h2o_scores[slot] * 0.992f + p;
        }
    }

    float attn_val = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
    int out_idx = qh * 128 + tid;
    float g_val = gate[out_idx];
    float sig   = 1.0f / (1.0f + expf(-g_val));
    out[out_idx] = attn_val * sig;
}

void puli_gqa_attn_decode_gated(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_h2o_scores, const float* d_gate, float* d_out,
    const int* d_pos_ptr, int cache_cap, int sliding_win, hipStream_t stream
) {
    k_gqa_attn_decode_gated<<<32, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_h2o_scores, d_gate, d_out,
        d_pos_ptr, cache_cap, sliding_win
    );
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
// Fast GPU Argmax over vocab_size (202048)
// =============================================================================
__global__ void k_argmax(const float* __restrict__ logits, int n, int* __restrict__ out_idx) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];

    int tid = threadIdx.x;
    float best_v = -1e30f;
    int   best_i = 0;

    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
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
        if (lane == 0) out_idx[0] = best_i;
    }
}

void puli_argmax_f32(const float* d_logits, int vocab_size, int* d_argmax, hipStream_t stream) {
    k_argmax<<<1, 512, 0, stream>>>(d_logits, vocab_size, d_argmax);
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
    s[tid]       = xb[base + tid]       * __half2float(d[base + tid]);
    s[tid + 256] = xb[base + tid + 256] * __half2float(d[base + tid + 256]);
    __syncthreads();
    fwht512_lds(s, tid);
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
        // [B][n_blk16] layout for contiguous 8-block LDS loads per token
        out_q8[(size_t)b * (dim >> 4) + ch * 32 + tid] = blk;
    }
}

void puli_mul_fwht512_q8_batch(
    const float* d_x, const __half* d_d, Q8Blk16* d_q8_out, int dim, int B, hipStream_t stream
) {
    dim3 grid(dim / 512, B);
    k_mul_fwht512_q8_batch<<<grid, 256, 0, stream>>>(d_x, d_d, d_q8_out, dim, B);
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
    s[tid]       = xb[base + tid]       * __half2float(d[base + tid]);
    s[tid + 256] = xb[base + tid + 256] * __half2float(d[base + tid + 256]);
    __syncthreads();
    fwht512_lds(s, tid);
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

template <int MAX_B>
__global__ void k_gemm_ternary_sdot4_batch(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk16*    __restrict__ x_q8,
    float*            __restrict__ y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int n_blk16  = K >> 4;
    const int n_blk128 = K >> 7;
    const PuliBlk128* b_row = blk_arr + (size_t)row * n_blk128;
    const uint8_t*    s_row = s + (size_t)row * n_blk128;

    float total[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) total[b] = 0.0f;

    for (int b128 = lane; b128 < n_blk128; b128 += 32) {
        const PuliBlk128 blk = b_row[b128];
        const float sc = c_exp2_lut[s_row[b128]];
        const int base_b16 = b128 << 3;
        for (int b = 0; b < B; ++b) {
            const Q8Blk16* xb = x_q8 + (size_t)b * n_blk16 + base_b16;
            total[b] = __builtin_fmaf(puli_dot_blk128(blk, xb), sc, total[b]);
        }
    }

    const float rr = __half2float(r[row]);
    for (int b = 0; b < B; ++b) {
        float v = warp_reduce_sum(total[b]);
        if (lane == 0) y[(size_t)b * M + row] = v * rr;
    }
}

template <int NT>
__global__ void k_gemm_ternary_wmma16(
    const PuliBlk128* __restrict__ blk_arr,
    const uint8_t*    __restrict__ s,
    const __half*     __restrict__ r,
    const Q8Blk16*    __restrict__ x_q8,
    float*            __restrict__ y,
    int M, int K, int B
) {
    // Coalesced LDS staging for 16 rows x 8 b128 blocks (3.5 KiB LDS -> 100% coalesced DRAM reads!)
    __shared__ uint32_t s_blk_u32[16][56];
    __shared__ uint8_t  s_sc[16][8];

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;   // 0..7 (8 warps process 8 b128 blocks per tile)
    const int lane     = tid & 31;
    const int lane16   = lane & 15;  // 0..15 (row offset for A, token idx within 16-tile for B)
    const int hi       = lane >> 4;  // 0 or 1
    const int row_base = blockIdx.x * 16;
    if (row_base >= M) return;

    const int n_blk16  = K >> 4;
    const int n_blk128 = K >> 7;

    const int r_ld     = tid >> 4;
    const int c_ld     = tid & 15;
    const int row_ld   = (row_base + r_ld < M) ? (row_base + r_ld) : (M - 1);
    const uint32_t* g_row_u32 = reinterpret_cast<const uint32_t*>(blk_arr + (size_t)row_ld * n_blk128);
    const uint8_t*  g_row_s   = s + (size_t)row_ld * n_blk128;

    float total[NT][8];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) total[nt][i] = 0.0f;
    }
    const wmma_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t0 = 0; t0 < n_blk128; t0 += 8) {
        int cnt = n_blk128 - t0;
        if (cnt > 8) cnt = 8;
        int n_u32 = cnt * 7;
        const uint32_t* src_u32 = g_row_u32 + (size_t)t0 * 7;
        #pragma unroll
        for (int off = c_ld; off < 56; off += 16) {
            s_blk_u32[r_ld][off] = (off < n_u32) ? src_u32[off] : 0u;
        }
        if (c_ld < cnt) {
            s_sc[r_ld][c_ld] = g_row_s[t0 + c_ld];
        }
        __syncthreads();

        if (wid < cnt) {
            const int b128 = t0 + wid;
            const uint32_t* bw = &s_blk_u32[lane16][wid * 7];
            const uint32_t w6  = bw[6];
            const uint32_t g16 = w6 >> 16;
            const int base_b16 = b128 << 3;

            float acc[NT][8];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] = 0.0f;
            }

            auto do_sub = [&](int sub, int32_t t0w, int32_t t1w, int32_t t2w, int32_t t3w, float g_lane) {
                wmma_v4i a_frag = {t0w, t1w, t2w, t3w};
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int tok = nt * 16 + lane16;
                    wmma_v4i b_frag = {0, 0, 0, 0};
                    float xd = 0.0f;
                    int32_t xisum = 0;
                    if (tok < B) {
                        const Q8Blk16 xb = x_q8[(size_t)tok * n_blk16 + base_b16 + sub];
                        b_frag[0] = xb.q[0];
                        b_frag[1] = xb.q[1];
                        b_frag[2] = xb.q[2];
                        b_frag[3] = xb.q[3];
                        xd = xb.d;
                        xisum = xb.isum;
                    }
                    wmma_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a_frag, true, b_frag, zero8, false);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float gi = __shfl(g_lane, i * 2 + hi, 32);
                        acc[nt][i] = __builtin_fmaf(gi * xd, (float)(d[i] - xisum), acc[nt][i]);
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

            const float sc_lane = c_exp2_lut[s_sc[lane16][wid]];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sci = __shfl(sc_lane, i * 2 + hi, 32);
                    total[nt][i] = __builtin_fmaf(acc[nt][i], sci, total[nt][i]);
                }
            }
        }
        __syncthreads();
    }

    __shared__ float s_out[8][16][16];
    int out_r = tid >> 4;
    int out_c = tid & 15;
    for (int nt = 0; nt < NT; ++nt) {
        int tok = nt * 16 + lane16;
        if (tok < B) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_out[wid][i * 2 + hi][lane16] = total[nt][i];
            }
        }
        __syncthreads();

        int out_b = nt * 16 + out_c;
        if (out_b < B && row_base + out_r < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_out[w][out_r][out_c];
            y[(size_t)out_b * M + row_base + out_r] = sum * __half2float(r[row_base + out_r]);
        }
        __syncthreads();
    }
}

void puli_gemm_ternary_sdot4_batch(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B == 1) {
        puli_gemv_ternary_sdot4(d_blk, d_s, d_r, d_x_q8, d_y, M, K, stream);
        return;
    }
    if (B <= 6) {
        int blocks = (M + 7) / 8;
        k_gemm_ternary_sdot4_batch<6><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
        return;
    }
    int blocks = (M + 15) / 16;
    if (B <= 16) {
        k_gemm_ternary_wmma16<1><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_ternary_wmma16<2><<<blocks, 256, 0, stream>>>(d_blk, d_s, d_r, d_x_q8, d_y, M, K, B);
    }
}

// LDS-tiled 16-row/block Batched Quad4 GEMM (3 KiB/token in LDS, 16x less x_q8 L2 traffic!)
template <int MAX_B>
__global__ void k_gemm_quad4_sdot4_batch_lds(
    const uint8_t* __restrict__ q,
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
    const uint4*  q0_v4 = (row0 < M) ? reinterpret_cast<const uint4*>(q + (size_t)row0 * (K >> 1)) : nullptr;
    const uint4*  q1_v4 = (row0 < M) ? reinterpret_cast<const uint4*>(q + (size_t)row1 * (K >> 1)) : nullptr;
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
            const uint4 a0 = q0_v4[blk * 2 + 0];
            const uint4 b0 = q0_v4[blk * 2 + 1];
            const uint4 a1 = q1_v4[blk * 2 + 0];
            const uint4 b1 = q1_v4[blk * 2 + 1];
            const float sc0 = __half2float(s0_r[blk]);
            const float sc1 = __half2float(s1_r[blk]);
            const uint32_t w0[8] = { a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w };
            const uint32_t w1[8] = { a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w };
            const int l_off = lane << 2;

            for (int b = 0; b < B; ++b) {
                const Q8Blk16* xb_row = &s_x[b][l_off];
                float acc0 = 0.0f, acc1 = 0.0f;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const Q8Blk16 xb = xb_row[sub];
                    const uint32_t p0_lo = w0[sub * 2 + 0];
                    const uint32_t p0_hi = w0[sub * 2 + 1];
                    const uint32_t p1_lo = w1[sub * 2 + 0];
                    const uint32_t p1_hi = w1[sub * 2 + 1];

                    int32_t s0 = 0, s1 = 0;
                    s0 = rdna3_sudot4(unpack_nibbles_4(p0_lo & 0xFFFFu), xb.q[0], s0);
                    s0 = rdna3_sudot4(unpack_nibbles_4(p0_lo >> 16),     xb.q[1], s0);
                    s0 = rdna3_sudot4(unpack_nibbles_4(p0_hi & 0xFFFFu), xb.q[2], s0);
                    s0 = rdna3_sudot4(unpack_nibbles_4(p0_hi >> 16),     xb.q[3], s0);

                    s1 = rdna3_sudot4(unpack_nibbles_4(p1_lo & 0xFFFFu), xb.q[0], s1);
                    s1 = rdna3_sudot4(unpack_nibbles_4(p1_lo >> 16),     xb.q[1], s1);
                    s1 = rdna3_sudot4(unpack_nibbles_4(p1_hi & 0xFFFFu), xb.q[2], s1);
                    s1 = rdna3_sudot4(unpack_nibbles_4(p1_hi >> 16),     xb.q[3], s1);

                    const float bias = 7.5f * (float)xb.isum;
                    acc0 = __builtin_fmaf(xb.d, (float)s0 - bias, acc0);
                    acc1 = __builtin_fmaf(xb.d, (float)s1 - bias, acc1);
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

void puli_gemm_quad4_sdot4_batch(
    const uint8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8,
    float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B == 1) {
        puli_gemv_quad4_sdot4(d_q, d_s, d_x_q8, d_y, M, K, stream);
        return;
    }
    int blocks = (M + 15) / 16;
    int done = 0;
    while (done < B) {
        int chunk = B - done;
        if (chunk > 16) chunk = 16;
        const Q8Blk16* x_off = d_x_q8 + (size_t)done * (K >> 4);
        float*         y_off = d_y    + (size_t)done * M;
        if (chunk <= 4) {
            k_gemm_quad4_sdot4_batch_lds<4><<<blocks, 256, 0, stream>>>(d_q, d_s, x_off, y_off, M, K, chunk);
        } else if (chunk <= 8) {
            k_gemm_quad4_sdot4_batch_lds<8><<<blocks, 256, 0, stream>>>(d_q, d_s, x_off, y_off, M, K, chunk);
        } else {
            k_gemm_quad4_sdot4_batch_lds<16><<<blocks, 256, 0, stream>>>(d_q, d_s, x_off, y_off, M, K, chunk);
        }
        done += chunk;
    }
}

__global__ void k_gemm_int8_batch(
    const int8_t* __restrict__ q, const __half* __restrict__ s,
    const float* __restrict__ x_rot, float* __restrict__ y, int M, int K
) {
    int b    = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= M) return;

    const float* xb = x_rot + (size_t)b * K;
    const int8_t* q_row = q + (size_t)row * K;
    const __half* s_row = s + (size_t)row * (K >> 6);

    float acc = 0.0f;
    int n_blocks64 = K >> 6;
    for (int blk = 0; blk < n_blocks64; ++blk) {
        float sc = __half2float(s_row[blk]);
        int col0 = blk * 64 + lane;
        int col1 = col0 + 32;
        acc += ((float)q_row[col0] * xb[col0] + (float)q_row[col1] * xb[col1]) * sc;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)b * M + row] = acc;
}

void puli_gemm_int8_batch_f32(
    const int8_t* d_q, const __half* d_s, const float* d_x_rot,
    float* d_y, int M, int K, int B, hipStream_t stream
) {
    dim3 grid((M + 3) / 4, B);
    k_gemm_int8_batch<<<grid, 128, 0, stream>>>(d_q, d_s, d_x_rot, d_y, M, K);
}

__global__ void k_qk_norm_rope_kv_write_batch(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache, float* __restrict__ h2o_scores,
    int pos_base, int cache_cap, int use_rope, float qk_scale, float rms_eps
) {
    __shared__ float s_red[32];
    int h   = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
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
    float qk_scale, float rms_eps, hipStream_t stream
) {
    dim3 grid(34, B);
    k_qk_norm_rope_kv_write_batch<<<grid, 64, 0, stream>>>(
        d_q, d_k, d_v, d_k_cache, d_v_cache, d_h2o_scores,
        pos_base, cache_cap, use_rope, qk_scale, rms_eps
    );
}

__global__ void k_gqa_attn_causal_batch_gated(
    const float*  __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float*        __restrict__ h2o_scores,
    const float*  __restrict__ gate,
    float*        __restrict__ out,
    int pos_base, int cache_cap, int sliding_win
) {
    __shared__ float s_red[32];
    int qh  = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int kvh = qh >> 4;
    int pos = pos_base + b;

    int start_t = 0;
    int end_t   = pos;
    if (h2o_scores != nullptr) {
        start_t = 0;
        end_t   = (pos < cache_cap) ? pos : (cache_cap - 1);
    } else if (sliding_win > 0 && pos >= sliding_win) {
        start_t = pos - sliding_win + 1;
    }

    constexpr float ATTN_SCALE = 0.08838834764831845f;
    float q_val = q[(size_t)b * 4096 + qh * 128 + tid] * ATTN_SCALE;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_v = 0.0f;

    for (int t = start_t; t <= end_t; ++t) {
        int slot = (h2o_scores != nullptr) ? t : (t % cache_cap);
        size_t off = ((size_t)slot * 2 + kvh) * 128;
        float k_val = __half2float(k_cache[off + tid]);
        float score = block_reduce_sum(q_val * k_val, s_red);

        float new_max = fmaxf(m_max, score);
        float alpha   = expf(m_max - new_max);
        float p       = expf(score - new_max);

        l_sum = l_sum * alpha + p;
        acc_v = acc_v * alpha + p * __half2float(v_cache[off + tid]);
        m_max = new_max;
    }

    float attn_val = (l_sum > 0.0f) ? (acc_v / l_sum) : 0.0f;
    size_t out_idx = (size_t)b * 4096 + qh * 128 + tid;
    float g_val = gate[out_idx];
    out[out_idx] = attn_val * (1.0f / (1.0f + expf(-g_val)));
}

void puli_gqa_attn_causal_batch_gated(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_h2o_scores, const float* d_gate, float* d_out,
    int pos_base, int B, int cache_cap, int sliding_win, hipStream_t stream
) {
    dim3 grid(32, B);
    k_gqa_attn_causal_batch_gated<<<grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_h2o_scores, d_gate, d_out,
        pos_base, cache_cap, sliding_win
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
