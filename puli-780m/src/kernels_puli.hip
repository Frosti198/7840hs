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

// =============================================================================
// One-time GPU repack: 5-trit/byte -> 2-bit bit-interleaved uint32_t (16 trits/word)
// Bit layout in uint32_t w for 16 trits t[0..15] in {0,1,2}:
//   group g (0..3) at bit shift (g*2) of each byte b (0..3):
//     t[g*4 + b] placed at bit (b*8 + g*2)
// Extraction in GEMV:
//   g0 = (w     ) & 0x03030303u  -> 4 trits t[0..3]  in 4 bytes!
//   g1 = (w >> 2) & 0x03030303u  -> 4 trits t[4..7]  in 4 bytes!
//   g2 = (w >> 4) & 0x03030303u  -> 4 trits t[8..11] in 4 bytes!
//   g3 = (w >> 6) & 0x03030303u  -> 4 trits t[12..15] in 4 bytes!
// =============================================================================
__global__ void k_repack_ternary_5to2(
    const uint8_t* __restrict__ q5,
    uint32_t*      __restrict__ q2,
    int M, int K
) {
    uint64_t blk16 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_blk16 = (uint64_t)M * (uint64_t)(K >> 4);
    if (blk16 >= total_blk16) return;

    uint64_t base_i = blk16 << 4;
    uint32_t w = 0;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint64_t idx = base_i + g * 4 + b;
            uint8_t byte_val = q5[idx / 5];
            uint32_t tr = c_trit_u_lut[byte_val][idx % 5];
            w |= (tr << (b * 8 + g * 2));
        }
    }
    q2[blk16] = w;
}

void puli_repack_ternary_5to2(
    const uint8_t* d_q5, uint32_t* d_q2, int M, int K, hipStream_t stream
) {
    uint64_t total_blk16 = (uint64_t)M * (uint64_t)(K >> 4);
    uint64_t blocks = (total_blk16 + 255) / 256;
    k_repack_ternary_5to2<<<(unsigned)blocks, 256, 0, stream>>>(d_q5, d_q2, M, K);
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
// Ultra-fast RDNA 3 sudot4 Ternary GEMV (Pass 3: 0-LDS, 2 rows/warp = 16 rows/block!)
// x_q8 (10-30 KiB) stays hot in RDNA 3 L1/L2 cache; 0 LDS unlocks max CU occupancy!
// =============================================================================
__global__ void k_gemv_ternary_sdot4(
    const uint32_t* __restrict__ q2,
    const uint8_t*  __restrict__ s,
    const uint8_t*  __restrict__ g,
    const __half*   __restrict__ r,
    const Q8Blk16*  __restrict__ x_q8,
    float*          __restrict__ y,
    int M, int K
) {
    const int wid  = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31
    const int row0 = (blockIdx.x * 8 + wid) * 2;
    if (row0 >= M) return;
    const int row1 = (row0 + 1 < M) ? (row0 + 1) : row0;

    const int n_blk16  = K >> 4;
    const int n_blk128 = K >> 7;
    const int n_blk64  = K >> 6;

    const uint4*    q2_0 = reinterpret_cast<const uint4*>(q2 + (size_t)row0 * n_blk16);
    const uint4*    q2_1 = reinterpret_cast<const uint4*>(q2 + (size_t)row1 * n_blk16);
    const uint8_t*  s_0  = s + (size_t)row0 * n_blk128;
    const uint8_t*  s_1  = s + (size_t)row1 * n_blk128;
    const uint16_t* g_0  = reinterpret_cast<const uint16_t*>(g + (size_t)row0 * n_blk64);
    const uint16_t* g_1  = reinterpret_cast<const uint16_t*>(g + (size_t)row1 * n_blk64);

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (int b128 = lane; b128 < n_blk128; b128 += 32) {
        const uint4 w0_lo = q2_0[b128 * 2 + 0];
        const uint4 w0_hi = q2_0[b128 * 2 + 1];
        const uint4 w1_lo = q2_1[b128 * 2 + 0];
        const uint4 w1_hi = q2_1[b128 * 2 + 1];

        const float sc0   = c_exp2_lut[s_0[b128]];
        const float sc1   = c_exp2_lut[s_1[b128]];
        const uint32_t g16_0 = (uint32_t)g_0[b128];
        const uint32_t g16_1 = (uint32_t)g_1[b128];

        const uint32_t words0[8] = { w0_lo.x, w0_lo.y, w0_lo.z, w0_lo.w, w0_hi.x, w0_hi.y, w0_hi.z, w0_hi.w };
        const uint32_t words1[8] = { w1_lo.x, w1_lo.y, w1_lo.z, w1_lo.w, w1_hi.x, w1_hi.y, w1_hi.z, w1_hi.w };

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const int base_b16 = b128 << 3;

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const Q8Blk16 xb = x_q8[base_b16 + sub];
            const uint32_t u0 = words0[sub];
            const uint32_t u1 = words1[sub];

            int32_t s0 = 0, s1 = 0;
            s0 = rdna3_sudot4((int32_t)((u0     ) & 0x03030303u), xb.q[0], s0);
            s0 = rdna3_sudot4((int32_t)((u0 >> 2) & 0x03030303u), xb.q[1], s0);
            s0 = rdna3_sudot4((int32_t)((u0 >> 4) & 0x03030303u), xb.q[2], s0);
            s0 = rdna3_sudot4((int32_t)((u0 >> 6) & 0x03030303u), xb.q[3], s0);

            s1 = rdna3_sudot4((int32_t)((u1     ) & 0x03030303u), xb.q[0], s1);
            s1 = rdna3_sudot4((int32_t)((u1 >> 2) & 0x03030303u), xb.q[1], s1);
            s1 = rdna3_sudot4((int32_t)((u1 >> 4) & 0x03030303u), xb.q[2], s1);
            s1 = rdna3_sudot4((int32_t)((u1 >> 6) & 0x03030303u), xb.q[3], s1);

            acc0 = __builtin_fmaf(c_gain_lut[(g16_0 >> (sub * 2)) & 3u] * xb.d, (float)(s0 - xb.isum), acc0);
            acc1 = __builtin_fmaf(c_gain_lut[(g16_1 >> (sub * 2)) & 3u] * xb.d, (float)(s1 - xb.isum), acc1);
        }
        total0 = __builtin_fmaf(acc0, sc0, total0);
        total1 = __builtin_fmaf(acc1, sc1, total1);
    }

    total0 = warp_reduce_sum(total0);
    total1 = warp_reduce_sum(total1);
    if (lane == 0) {
        y[row0] = total0 * __half2float(r[row0]);
        if (row1 != row0) y[row1] = total1 * __half2float(r[row1]);
    }
}

void puli_gemv_ternary_sdot4(
    const uint32_t* d_q2, const uint8_t* d_s, const uint8_t* d_g, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, hipStream_t stream
) {
    int blocks = (M + 15) / 16;
    k_gemv_ternary_sdot4<<<blocks, 256, 0, stream>>>(d_q2, d_s, d_g, d_r, d_x_q8, d_y, M, K);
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

    float total_sq = block_reduce_sum(sum_sq, s_red);
    float inv_rms = rsqrtf(total_sq / 6656.0f + rms_eps);
    for (int idx = tid; idx < 6656; idx += 256) out_b[idx] *= inv_rms;
}

void puli_embed_tokens_batch_f32(
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const int* d_tokens, int B, float* d_out, float rms_eps, hipStream_t stream
) {
    k_embed_tokens_batch<<<B, 256, 0, stream>>>(d_emb_q, d_emb_s, d_emb_d, d_tokens, d_out, rms_eps);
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
    Q8Blk16* __restrict__ out_q8, int dim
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
        out_q8[(size_t)b * (dim >> 4) + ch * 32 + tid] = blk;
    }
}

void puli_mul_fwht512_q8_batch(
    const float* d_x, const __half* d_d, Q8Blk16* d_q8_out, int dim, int B, hipStream_t stream
) {
    dim3 grid(dim / 512, B);
    k_mul_fwht512_q8_batch<<<grid, 256, 0, stream>>>(d_x, d_d, d_q8_out, dim);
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

// Batched Ternary GEMM: reads each weight ONCE for all B tokens! (B <= 16)
template <int MAX_B>
__global__ void k_gemm_ternary_sdot4_batch(
    const uint32_t* __restrict__ q2,
    const uint8_t*  __restrict__ s,
    const uint8_t*  __restrict__ g,
    const __half*   __restrict__ r,
    const Q8Blk16*  __restrict__ x_q8,
    float*          __restrict__ y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int n_blk16  = K >> 4;
    const int n_blk128 = K >> 7;
    const int n_blk64  = K >> 6;

    const uint4*    q2_v4 = reinterpret_cast<const uint4*>(q2 + (size_t)row * n_blk16);
    const uint8_t*  s_row = s + (size_t)row * n_blk128;
    const uint16_t* g_u16 = reinterpret_cast<const uint16_t*>(g + (size_t)row * n_blk64);

    float total[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) total[b] = 0.0f;

    for (int b128 = lane; b128 < n_blk128; b128 += 32) {
        const uint4 w_lo = q2_v4[b128 * 2 + 0];
        const uint4 w_hi = q2_v4[b128 * 2 + 1];
        const float sc   = c_exp2_lut[s_row[b128]];
        const uint32_t g16 = (uint32_t)g_u16[b128];

        const uint32_t words[8] = {
            w_lo.x, w_lo.y, w_lo.z, w_lo.w,
            w_hi.x, w_hi.y, w_hi.z, w_hi.w
        };
        const int base_b16 = b128 << 3;

        for (int b = 0; b < B; ++b) {
            const Q8Blk16* xb_row = x_q8 + (size_t)b * n_blk16 + base_b16;
            float acc = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const uint32_t u = words[sub];
                const Q8Blk16 xb = xb_row[sub];
                int32_t sumi = 0;
                sumi = rdna3_sudot4((int32_t)((u     ) & 0x03030303u), xb.q[0], sumi);
                sumi = rdna3_sudot4((int32_t)((u >> 2) & 0x03030303u), xb.q[1], sumi);
                sumi = rdna3_sudot4((int32_t)((u >> 4) & 0x03030303u), xb.q[2], sumi);
                sumi = rdna3_sudot4((int32_t)((u >> 6) & 0x03030303u), xb.q[3], sumi);
                acc = __builtin_fmaf(c_gain_lut[(g16 >> (sub * 2)) & 3u] * xb.d, (float)(sumi - xb.isum), acc);
            }
            total[b] = __builtin_fmaf(acc, sc, total[b]);
        }
    }

    const float rr = __half2float(r[row]);
    for (int b = 0; b < B; ++b) {
        float v = warp_reduce_sum(total[b]);
        if (lane == 0) y[(size_t)b * M + row] = v * rr;
    }
}

void puli_gemm_ternary_sdot4_batch(
    const uint32_t* d_q2, const uint8_t* d_s, const uint8_t* d_g, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
) {
    if (B == 1) {
        puli_gemv_ternary_sdot4(d_q2, d_s, d_g, d_r, d_x_q8, d_y, M, K, stream);
        return;
    }
    int blocks = (M + 7) / 8;
    if (B <= 4) {
        k_gemm_ternary_sdot4_batch<4><<<blocks, 256, 0, stream>>>(d_q2, d_s, d_g, d_r, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_ternary_sdot4_batch<PULI_MAX_BATCH><<<blocks, 256, 0, stream>>>(d_q2, d_s, d_g, d_r, d_x_q8, d_y, M, K, B);
    }
}

template <int MAX_B>
__global__ void k_gemm_quad4_sdot4_batch(
    const uint8_t* __restrict__ q,
    const __half*  __restrict__ s,
    const Q8Blk16* __restrict__ x_q8,
    float*         __restrict__ y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int n_blk16    = K >> 4;
    const int n_blocks64 = K >> 6;
    const uint4*  q_v4 = reinterpret_cast<const uint4*>(q + (size_t)row * (K >> 1));
    const __half* s_r  = s + (size_t)row * n_blocks64;

    float total[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) total[b] = 0.0f;

    for (int blk = lane; blk < n_blocks64; blk += 32) {
        const uint4 a0 = q_v4[blk * 2 + 0];
        const uint4 b0 = q_v4[blk * 2 + 1];
        const float sc = __half2float(s_r[blk]);
        const uint32_t w[8] = { a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w };
        const int base_b16 = blk << 2;

        for (int b = 0; b < B; ++b) {
            const Q8Blk16* xb_row = x_q8 + (size_t)b * n_blk16 + base_b16;
            float acc = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const Q8Blk16 xb = xb_row[sub];
                const uint32_t p_lo = w[sub * 2 + 0];
                const uint32_t p_hi = w[sub * 2 + 1];
                int32_t sumi = 0;
                sumi = rdna3_sudot4(unpack_nibbles_4(p_lo & 0xFFFFu), xb.q[0], sumi);
                sumi = rdna3_sudot4(unpack_nibbles_4(p_lo >> 16),     xb.q[1], sumi);
                sumi = rdna3_sudot4(unpack_nibbles_4(p_hi & 0xFFFFu), xb.q[2], sumi);
                sumi = rdna3_sudot4(unpack_nibbles_4(p_hi >> 16),     xb.q[3], sumi);
                acc = __builtin_fmaf(xb.d, (float)sumi - 7.5f * (float)xb.isum, acc);
            }
            total[b] = __builtin_fmaf(acc, sc, total[b]);
        }
    }

    for (int b = 0; b < B; ++b) {
        float v = warp_reduce_sum(total[b]);
        if (lane == 0) y[(size_t)b * M + row] = v;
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
    int blocks = (M + 7) / 8;
    if (B <= 4) {
        k_gemm_quad4_sdot4_batch<4><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K, B);
    } else {
        k_gemm_quad4_sdot4_batch<PULI_MAX_BATCH><<<blocks, 256, 0, stream>>>(d_q, d_s, d_x_q8, d_y, M, K, B);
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
