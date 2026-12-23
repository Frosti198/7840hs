#include "dflash2.hpp"
#include <cmath>

__device__ __forceinline__ float df_warp_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float df_bf16_to_f32(hip_bfloat16 v) {
    return static_cast<float>(v);
}

// =============================================================================
// 1. One-time BF16 -> Quad4 (group 64, bias -7.5) quantizer
// =============================================================================
__global__ void k_quantize_bf16_to_quad4(
    const hip_bfloat16* __restrict__ bf16,
    uint8_t*            __restrict__ out_q,
    __half*             __restrict__ out_s,
    int M, int K
) {
    uint64_t blk = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_blks = (uint64_t)M * (uint64_t)(K >> 6);
    if (blk >= total_blks) return;

    const hip_bfloat16* src = bf16 + (blk << 6);
    float w[64];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        float v = df_bf16_to_f32(src[i]);
        w[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    __half sc_h = __float2half(amax / 7.5f);
    float sc = __half2float(sc_h);
    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out_s[blk] = sc_h;

    uint8_t* dst = out_q + (blk << 5);
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q0 = __float2int_rn(w[i * 2 + 0] * inv_s + 7.5f);
        int q1 = __float2int_rn(w[i * 2 + 1] * inv_s + 7.5f);
        q0 = max(0, min(15, q0));
        q1 = max(0, min(15, q1));
        dst[i] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

void dflash_quantize_bf16_to_quad4(
    const hip_bfloat16* d_bf16, uint8_t* d_q, __half* d_s,
    int M, int K, hipStream_t stream
) {
    uint64_t total_blks = (uint64_t)M * (uint64_t)(K >> 6);
    int blocks = static_cast<int>((total_blks + 255) / 256);
    k_quantize_bf16_to_quad4<<<blocks, 256, 0, stream>>>(d_bf16, d_q, d_s, M, K);
}

// =============================================================================
// 2. Plain FP32 -> Q8Blk16[B, K/16] activation quantizer (for RDNA3 sudot4)
// =============================================================================
__global__ void k_quantize_f32_to_q8_batch(
    const float* __restrict__ x,
    Q8Blk16*     __restrict__ out_q8,
    int K, int B
) {
    int n_blk16 = K >> 4;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y;
    if (blk >= n_blk16) return;

    const float* p = x + (size_t)b * K + (blk << 4);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(p[i]));
    float scale = amax / 127.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    Q8Blk16 q;
    q.d = scale;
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
        q.q[g] = (int32_t)packed;
    }
    q.isum = isum;
    // [B][n_blk16] layout matching LDS-tiled puli_gemm_quad4_sdot4_batch!
    out_q8[(size_t)b * n_blk16 + blk] = q;
}

void dflash_quantize_f32_to_q8_batch(
    const float* d_x, Q8Blk16* d_q8, int K, int B, hipStream_t stream
) {
    int n_blk16 = K >> 4;
    dim3 grid((n_blk16 + 255) / 256, B);
    k_quantize_f32_to_q8_batch<<<grid, 256, 0, stream>>>(d_x, d_q8, K, B);
}

// =============================================================================
// 3. Grouped Dynamic Causal Convolution (kernel_size=2, group_size=16)
// =============================================================================
__global__ void k_grouped_dyn_conv(
    const float*        __restrict__ x,
    const float*        __restrict__ dyn,
    const hip_bfloat16* __restrict__ base,
    float*              __restrict__ out,
    int phase
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= DFlash2Config::HIDDEN) return;

    int g = c >> 4; // group_size = 16
    const float* dyn_t = dyn + (size_t)t * DFlash2Config::CONV_PROJ_M;
    int base_off0 = (phase * 2 + 0) * DFlash2Config::HIDDEN + c;
    int base_off1 = (phase * 2 + 1) * DFlash2Config::HIDDEN + c;
    int dyn_off0  = (phase * 2 + 0) * DFlash2Config::CONV_GROUPS + g;
    int dyn_off1  = (phase * 2 + 1) * DFlash2Config::CONV_GROUPS + g;

    float k0 = df_bf16_to_f32(base[base_off0]) + dyn_t[dyn_off0];
    float val = k0 * x[(size_t)t * DFlash2Config::HIDDEN + c];
    if (t > 0) {
        float k1 = df_bf16_to_f32(base[base_off1]) + dyn_t[dyn_off1];
        val = __builtin_fmaf(k1, x[(size_t)(t - 1) * DFlash2Config::HIDDEN + c], val);
    }
    out[(size_t)t * DFlash2Config::HIDDEN + c] = val;
}

void dflash_grouped_dyn_conv_f32(
    const float* d_x, const float* d_dyn, const hip_bfloat16* d_base,
    float* d_out, int L, int phase, hipStream_t stream
) {
    dim3 grid((DFlash2Config::HIDDEN + 255) / 256, L);
    k_grouped_dyn_conv<<<grid, 256, 0, stream>>>(d_x, d_dyn, d_base, d_out, phase);
}

// =============================================================================
// 4. Residual Add
// =============================================================================
__global__ void k_res_add_f32(float* __restrict__ x, const float* __restrict__ add, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += add[i];
}

void dflash_res_add_f32(float* d_x, const float* d_add, int n, hipStream_t stream) {
    k_res_add_f32<<<(n + 255) / 256, 256, 0, stream>>>(d_x, d_add, n);
}

// =============================================================================
// 5. Context K-Norm + NeoX RoPE + Rotating KV Cache Write (8 KV heads, dim 128)
// =============================================================================
__global__ void k_ctx_k_norm_rope_kv_write(
    const float*        __restrict__ k_in,
    const float*        __restrict__ v_in,
    const hip_bfloat16* __restrict__ k_norm,
    __half*             __restrict__ k_cache,
    __half*             __restrict__ v_cache,
    int offset, int cache_cap, float rms_eps, float rope_theta
) {
    int h   = blockIdx.x; // 0..7
    int s   = blockIdx.y; // 0..S-1
    int tid = threadIdx.x; // 0..63 (handles tid and tid+64)

    const float* kr = k_in + (size_t)s * DFlash2Config::KV_DIM + h * 128;
    const float* vr = v_in + (size_t)s * DFlash2Config::KV_DIM + h * 128;

    float k0 = kr[tid];
    float k1 = kr[tid + 64];

    // 64-thread reduction (2 warps)
    __shared__ float smem[2];
    float ss = k0 * k0 + k1 * k1;
    ss = df_warp_reduce_sum(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    float total_ss = smem[0] + smem[1];
    float inv_rms = rsqrtf(total_ss / 128.0f + rms_eps);

    k0 = k0 * inv_rms * df_bf16_to_f32(k_norm[tid]);
    k1 = k1 * inv_rms * df_bf16_to_f32(k_norm[tid + 64]);

    int pos = offset + s;
    float freq = 1.0f / powf(rope_theta, (2.0f * (float)tid) / 128.0f);
    float ang  = (float)pos * freq;
    float cs   = cosf(ang);
    float sn   = sinf(ang);

    float rk0 = k0 * cs - k1 * sn;
    float rk1 = k1 * cs + k0 * sn;

    int slot = pos % cache_cap;
    __half* kc = k_cache + (size_t)slot * DFlash2Config::KV_DIM + h * 128;
    __half* vc = v_cache + (size_t)slot * DFlash2Config::KV_DIM + h * 128;

    kc[tid]      = __float2half(rk0);
    kc[tid + 64] = __float2half(rk1);
    vc[tid]      = __float2half(vr[tid]);
    vc[tid + 64] = __float2half(vr[tid + 64]);
}

void dflash_ctx_k_norm_rope_kv_write(
    const float* d_k_in, const float* d_v_in, const hip_bfloat16* d_k_norm,
    __half* d_k_cache, __half* d_v_cache,
    int offset, int S, int cache_cap, float rms_eps, float rope_theta, hipStream_t stream
) {
    dim3 grid(DFlash2Config::NUM_KV, S);
    k_ctx_k_norm_rope_kv_write<<<grid, 64, 0, stream>>>(
        d_k_in, d_v_in, d_k_norm, d_k_cache, d_v_cache, offset, cache_cap, rms_eps, rope_theta
    );
}

// =============================================================================
// 6. Proposed Block QK-Norm + NeoX RoPE (in-place for 32 Q heads + 8 K heads)
// =============================================================================
__global__ void k_prop_qk_norm_rope(
    float*              __restrict__ q,
    float*              __restrict__ k,
    const hip_bfloat16* __restrict__ q_norm,
    const hip_bfloat16* __restrict__ k_norm,
    int offset, float rms_eps, float rope_theta
) {
    int blk = blockIdx.x; // 0..31 = Q, 32..39 = K
    int l   = blockIdx.y; // 0..L-1
    int tid = threadIdx.x; // 0..63

    bool is_q = (blk < DFlash2Config::NUM_HEADS);
    int h = is_q ? blk : (blk - DFlash2Config::NUM_HEADS);
    float* ptr = is_q
        ? (q + (size_t)l * DFlash2Config::Q_DIM  + h * 128)
        : (k + (size_t)l * DFlash2Config::KV_DIM + h * 128);
    const hip_bfloat16* nw = is_q ? q_norm : k_norm;

    float v0 = ptr[tid];
    float v1 = ptr[tid + 64];

    __shared__ float smem[2];
    float ss = df_warp_reduce_sum(v0 * v0 + v1 * v1);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    float inv_rms = rsqrtf((smem[0] + smem[1]) / 128.0f + rms_eps);

    v0 = v0 * inv_rms * df_bf16_to_f32(nw[tid]);
    v1 = v1 * inv_rms * df_bf16_to_f32(nw[tid + 64]);

    int pos = offset + l;
    float freq = 1.0f / powf(rope_theta, (2.0f * (float)tid) / 128.0f);
    float ang  = (float)pos * freq;
    float cs   = cosf(ang);
    float sn   = sinf(ang);

    ptr[tid]      = v0 * cs - v1 * sn;
    ptr[tid + 64] = v1 * cs + v0 * sn;
}

void dflash_prop_qk_norm_rope(
    float* d_q, float* d_k,
    const hip_bfloat16* d_q_norm, const hip_bfloat16* d_k_norm,
    int offset, int L, float rms_eps, float rope_theta, hipStream_t stream
) {
    dim3 grid(DFlash2Config::NUM_HEADS + DFlash2Config::NUM_KV, L);
    k_prop_qk_norm_rope<<<grid, 64, 0, stream>>>(
        d_q, d_k, d_q_norm, d_k_norm, offset, rms_eps, rope_theta
    );
}

// =============================================================================
// 7. GQA 32:8 Bidirectional Draft Block + Sliding Window Context Attention
//    1 warp (32 threads) per (head, q_idx), 4 dims/lane, 0-LDS online softmax
// =============================================================================
__global__ void k_gqa_attn_block_f32(
    const float*  __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float*  __restrict__ prop_k,
    const float*  __restrict__ prop_v,
    float*        __restrict__ out,
    int total_ctx, int cache_cap, int sliding_win, int L
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx  = blockIdx.x * 8 + wid;
    int total_tasks = DFlash2Config::NUM_HEADS * L;
    if (idx >= total_tasks) return;

    int q_idx = idx / DFlash2Config::NUM_HEADS;
    int h     = idx % DFlash2Config::NUM_HEADS;
    int kv_h  = h >> 2; // 32:8 GQA

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float* q_ptr = q + (size_t)q_idx * DFlash2Config::Q_DIM + h * 128;

    float q0 = q_ptr[lane];
    float q1 = q_ptr[lane + 32];
    float q2 = q_ptr[lane + 64];
    float q3 = q_ptr[lane + 96];

    float m = -1e30f;
    float denom = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // 1. Attend to cached context within sliding window
    int ctx_len = (total_ctx < cache_cap) ? total_ctx : cache_cap;
    int p_min_cache = total_ctx - ctx_len;
    int p_min_win   = total_ctx + q_idx - (sliding_win - 1);
    int p_start     = (p_min_cache > p_min_win) ? p_min_cache : p_min_win;

    for (int p = p_start; p < total_ctx; ++p) {
        int slot = p % cache_cap;
        const __half* kc = k_cache + (size_t)slot * DFlash2Config::KV_DIM + kv_h * 128;
        const __half* vc = v_cache + (size_t)slot * DFlash2Config::KV_DIM + kv_h * 128;

        float dot = q0 * __half2float(kc[lane])
                  + q1 * __half2float(kc[lane + 32])
                  + q2 * __half2float(kc[lane + 64])
                  + q3 * __half2float(kc[lane + 96]);
        float score = df_warp_reduce_sum(dot) * scale;

        float new_m = fmaxf(m, score);
        float exp_old = __expf(m - new_m);
        float exp_cur = __expf(score - new_m);
        denom = denom * exp_old + exp_cur;
        a0 = a0 * exp_old + exp_cur * __half2float(vc[lane]);
        a1 = a1 * exp_old + exp_cur * __half2float(vc[lane + 32]);
        a2 = a2 * exp_old + exp_cur * __half2float(vc[lane + 64]);
        a3 = a3 * exp_old + exp_cur * __half2float(vc[lane + 96]);
        m = new_m;
    }

    // 2. Attend bidirectionally to all L tokens in the draft block
    for (int j = 0; j < L; ++j) {
        const float* pk = prop_k + (size_t)j * DFlash2Config::KV_DIM + kv_h * 128;
        const float* pv = prop_v + (size_t)j * DFlash2Config::KV_DIM + kv_h * 128;

        float dot = q0 * pk[lane]
                  + q1 * pk[lane + 32]
                  + q2 * pk[lane + 64]
                  + q3 * pk[lane + 96];
        float score = df_warp_reduce_sum(dot) * scale;

        float new_m = fmaxf(m, score);
        float exp_old = __expf(m - new_m);
        float exp_cur = __expf(score - new_m);
        denom = denom * exp_old + exp_cur;
        a0 = a0 * exp_old + exp_cur * pv[lane];
        a1 = a1 * exp_old + exp_cur * pv[lane + 32];
        a2 = a2 * exp_old + exp_cur * pv[lane + 64];
        a3 = a3 * exp_old + exp_cur * pv[lane + 96];
        m = new_m;
    }

    float inv_d = 1.0f / denom;
    float* o_ptr = out + (size_t)q_idx * DFlash2Config::Q_DIM + h * 128;
    o_ptr[lane]      = a0 * inv_d;
    o_ptr[lane + 32] = a1 * inv_d;
    o_ptr[lane + 64] = a2 * inv_d;
    o_ptr[lane + 96] = a3 * inv_d;
}

void dflash_gqa_attn_block_f32(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    const float* d_prop_k, const float* d_prop_v, float* d_out,
    int total_ctx, int cache_cap, int sliding_win, int L, hipStream_t stream
) {
    int total_tasks = DFlash2Config::NUM_HEADS * L;
    int blocks = (total_tasks + 7) / 8;
    k_gqa_attn_block_f32<<<blocks, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_prop_k, d_prop_v, d_out,
        total_ctx, cache_cap, sliding_win, L
    );
}

// =============================================================================
// 8. Fused Softcap + Top-16 Extraction per Position (1-pass over vocab!)
//    64 threads/block -> each thread keeps local top-16 -> merge in LDS
// =============================================================================
__global__ void k_softcap_topk16_f32(
    const float* __restrict__ logits,
    int vocab, float out_mult, float softcap,
    int*   __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    int b   = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    const float* row = logits + (size_t)b * vocab;

    float best_v[16];
    int   best_i[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        best_v[k] = -1e30f;
        best_i[k] = 0;
    }
    int min_slot = 0;
    float min_val = -1e30f;

    for (int i = tid; i < vocab; i += 64) {
        float v = row[i];
        if (v > min_val) {
            best_v[min_slot] = v;
            best_i[min_slot] = i;
            // Recompute min_slot
            min_slot = 0;
            min_val = best_v[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) {
                if (best_v[k] < min_val) {
                    min_val = best_v[k];
                    min_slot = k;
                }
            }
        }
    }

    __shared__ float s_v[64 * 16];
    __shared__ int   s_i[64 * 16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        s_v[tid * 16 + k] = best_v[k];
        s_i[tid * 16 + k] = best_i[k];
    }
    __syncthreads();

    // Iteratively extract global top-16 from 1024 candidates in LDS
    __shared__ float s_rv[64];
    __shared__ int   s_ri[64];
    float scale_cap = out_mult / softcap;

    for (int pick = 0; pick < 16; ++pick) {
        float lv = -1e30f;
        int   li = 0;
        int   base = tid * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float cv = s_v[base + k];
            if (cv > lv) {
                lv = cv;
                li = base + k;
            }
        }
        s_rv[tid] = lv;
        s_ri[tid] = li;
        __syncthreads();

        if (tid == 0) {
            float gv = -1e30f;
            int   gi = 0;
            for (int t = 0; t < 64; ++t) {
                if (s_rv[t] > gv) {
                    gv = s_rv[t];
                    gi = s_ri[t];
                }
            }
            out_ids[b * 16 + pick]  = s_i[gi];
            out_vals[b * 16 + pick] = tanhf(gv * scale_cap) * softcap;
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }
}

void dflash_softcap_topk16_f32(
    const float* d_logits, int vocab, int B, float out_mult, float softcap,
    int* d_topk_ids, float* d_topk_vals, hipStream_t stream
) {
    k_softcap_topk16_f32<<<B, 64, 0, stream>>>(
        d_logits, vocab, out_mult, softcap, d_topk_ids, d_topk_vals
    );
}
