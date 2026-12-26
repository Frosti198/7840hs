#include "eagle_drafter.hpp"
#include <cmath>

__device__ __forceinline__ float eagle_warp_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ void k_eagle_rmsnorm_fp16w(
    const float* __restrict__ in, const __half* __restrict__ w,
    float* __restrict__ out, int dim, float eps
) {
    __shared__ float s_red[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = in[i];
        ss = __builtin_fmaf(v, v, ss);
    }
    ss = eagle_warp_sum(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (int)(blockDim.x >> 5)) ? s_red[tid] : 0.0f;
        v = eagle_warp_sum(v);
        if (tid == 0) s_red[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out[i] = in[i] * inv * __half2float(w[i]);
    }
}

void eagle_rmsnorm_fp16w_f32(
    const float* d_in, const __half* d_w, float* d_out, int dim, float eps, hipStream_t stream
) {
    k_eagle_rmsnorm_fp16w<<<1, 256, 0, stream>>>(d_in, d_w, d_out, dim, eps);
}

// 10 blocks (8 Q heads + 2 K heads): per-head RMSNorm + interleaved RoPE (matches apply_rope in Python!) + KV write
__global__ void k_eagle_qk_norm_rope_kv_write(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int pos, int cache_cap, float rms_eps, float rope_theta
) {
    int b    = blockIdx.x; // 0..7 = Q heads, 8..9 = K heads
    int lane = threadIdx.x; // 0..63 (pairs 2*lane, 2*lane+1)
    bool is_q = (b < EagleConfig::NUM_HEADS);
    int h = is_q ? b : (b - EagleConfig::NUM_HEADS);
    float* ptr = is_q ? (q + h * 128) : (k + h * 128);
    const __half* nw = is_q ? q_norm : k_norm;

    __shared__ float s_buf[128];
    __shared__ float s_w[2];
    float x0 = ptr[lane * 2 + 0];
    float x1 = ptr[lane * 2 + 1];
    float ss = x0 * x0 + x1 * x1;
    ss = eagle_warp_sum(ss);
    if ((lane & 31) == 0) s_w[lane >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1]) / 128.0f + rms_eps);

    x0 = x0 * inv * __half2float(nw[lane * 2 + 0]);
    x1 = x1 * inv * __half2float(nw[lane * 2 + 1]);

    // Interleaved RoPE: matches PyTorch x[..., 0::2], x[..., 1::2]!
    float freq = powf(rope_theta, -(float)(lane * 2) / 128.0f);
    float ang  = (float)pos * freq;
    float cs   = cosf(ang);
    float sn   = sinf(ang);
    float r0   = x0 * cs - x1 * sn;
    float r1   = x0 * sn + x1 * cs;

    ptr[lane * 2 + 0] = r0;
    ptr[lane * 2 + 1] = r1;

    if (!is_q) {
        int slot = pos % cache_cap;
        size_t off = (size_t)slot * EagleConfig::KV_DIM + h * 128;
        k_cache[off + lane * 2 + 0] = __float2half(r0);
        k_cache[off + lane * 2 + 1] = __float2half(r1);
        v_cache[off + lane * 2 + 0] = __float2half(v[h * 128 + lane * 2 + 0]);
        v_cache[off + lane * 2 + 1] = __float2half(v[h * 128 + lane * 2 + 1]);
    }
    (void)s_buf;
}

void eagle_qk_norm_rope_kv_write_f32(
    float* d_q, float* d_k, const float* d_v,
    const __half* d_q_norm, const __half* d_k_norm,
    __half* d_k_cache, __half* d_v_cache,
    int pos, int cache_cap, float rms_eps, float rope_theta, hipStream_t stream
) {
    k_eagle_qk_norm_rope_kv_write<<<EagleConfig::NUM_HEADS + EagleConfig::NUM_KV, 64, 0, stream>>>(
        d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache, d_v_cache, pos, cache_cap, rms_eps, rope_theta
    );
}

// 8 blocks (1 wave32 per Q head, 4 elems/lane -> 128 head_dim): fast online-softmax GQA 8:2 decode!
__global__ void k_eagle_gqa_attn_decode(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int total_len, int cache_cap
) {
    int qh   = blockIdx.x;
    int kvh  = qh >> 2; // 8 Q heads / 2 KV heads = 4
    int lane = threadIdx.x; // 0..31

    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    float4 qv = reinterpret_cast<const float4*>(q + qh * 128)[lane];
    qv.x *= SCALE; qv.y *= SCALE; qv.z *= SCALE; qv.w *= SCALE;

    int start = (total_len > cache_cap) ? (total_len - cache_cap) : 0;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int t = start; t < total_len; ++t) {
        int slot = t % cache_cap;
        size_t off = (size_t)slot * EagleConfig::KV_DIM + kvh * 128 + lane * 4;
        const __half2* kh2 = reinterpret_cast<const __half2*>(k_cache + off);
        float2 k01 = __half22float2(kh2[0]);
        float2 k23 = __half22float2(kh2[1]);
        float dot = __builtin_fmaf(qv.x, k01.x, __builtin_fmaf(qv.y, k01.y, __builtin_fmaf(qv.z, k23.x, qv.w * k23.y)));
        float score = eagle_warp_sum(dot);

        float new_max = fmaxf(m_max, score);
        float alpha   = expf(m_max - new_max);
        float p       = expf(score - new_max);

        const __half2* vh2 = reinterpret_cast<const __half2*>(v_cache + off);
        float2 v01 = __half22float2(vh2[0]);
        float2 v23 = __half22float2(vh2[1]);

        l_sum = __builtin_fmaf(l_sum, alpha, p);
        acc.x = __builtin_fmaf(p, v01.x, acc.x * alpha);
        acc.y = __builtin_fmaf(p, v01.y, acc.y * alpha);
        acc.z = __builtin_fmaf(p, v23.x, acc.z * alpha);
        acc.w = __builtin_fmaf(p, v23.y, acc.w * alpha);
        m_max = new_max;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    reinterpret_cast<float4*>(out + qh * 128)[lane] = acc;
}

void eagle_gqa_attn_decode_f32(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_out, int total_len, int cache_cap, hipStream_t stream
) {
    k_eagle_gqa_attn_decode<<<EagleConfig::NUM_HEADS, 32, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, d_out, total_len, cache_cap
    );
}

__global__ void k_eagle_res_add(float* __restrict__ x, const float* __restrict__ add, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += add[i];
}

void eagle_res_add_f32(float* d_x, const float* d_add, int n, hipStream_t stream) {
    k_eagle_res_add<<<(n + 255) / 256, 256, 0, stream>>>(d_x, d_add, n);
}

__device__ __forceinline__ void top2_merge(float& v1, int& i1, float& v2, float ov1, int oi1, float ov2) {
    if (ov1 > v1) {
        v2 = fmaxf(v1, ov2);
        v1 = ov1;
        i1 = oi1;
    } else if (ov1 > v2) {
        v2 = ov1;
    }
}

__global__ void k_eagle_top2_stage1(
    const float* __restrict__ logits, int n,
    float* __restrict__ out_v1, int* __restrict__ out_i1, float* __restrict__ out_v2
) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int wid    = tid >> 5;
    const int stride = gridDim.x * 256;

    float v1 = -1e30f, v2 = -1e30f;
    int   i1 = 0;
    for (int i = blockIdx.x * 256 + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > v1) { v2 = v1; v1 = v; i1 = i; }
        else if (v > v2) { v2 = v; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov1 = __shfl_xor(v1, off, 32);
        int   oi1 = __shfl_xor(i1, off, 32);
        float ov2 = __shfl_xor(v2, off, 32);
        top2_merge(v1, i1, v2, ov1, oi1, ov2);
    }
    __shared__ float s1[8], s2[8];
    __shared__ int   si[8];
    if (lane == 0) { s1[wid] = v1; si[wid] = i1; s2[wid] = v2; }
    __syncthreads();
    if (tid == 0) {
        float gv1 = s1[0], gv2 = s2[0];
        int   gi1 = si[0];
        for (int w = 1; w < 8; ++w) top2_merge(gv1, gi1, gv2, s1[w], si[w], s2[w]);
        out_v1[blockIdx.x] = gv1;
        out_i1[blockIdx.x] = gi1;
        out_v2[blockIdx.x] = gv2;
    }
}

__global__ void k_eagle_top2_stage2(
    const float* __restrict__ in_v1, const int* __restrict__ in_i1, const float* __restrict__ in_v2,
    int n_blocks, float out_mult, float softcap, int* __restrict__ out_id, float* __restrict__ out_margin
) {
    if (threadIdx.x != 0) return;
    float gv1 = in_v1[0], gv2 = in_v2[0];
    int   gi1 = in_i1[0];
    for (int b = 1; b < n_blocks; ++b) top2_merge(gv1, gi1, gv2, in_v1[b], in_i1[b], in_v2[b]);
    float sc1 = tanhf(gv1 * (out_mult / softcap)) * softcap;
    float sc2 = tanhf(gv2 * (out_mult / softcap)) * softcap;
    out_id[0]     = gi1;
    out_margin[0] = sc1 - sc2;
}

void eagle_argmax_margin_f32(
    const float* d_logits, int n, float out_mult, float softcap,
    float* d_s1, int* d_i1, float* d_s2,
    int* d_out_id, float* d_out_margin, hipStream_t stream
) {
    k_eagle_top2_stage1<<<PULI_SAMPLE_BLOCKS, 256, 0, stream>>>(d_logits, n, d_s1, d_i1, d_s2);
    k_eagle_top2_stage2<<<1, 32, 0, stream>>>(d_s1, d_i1, d_s2, PULI_SAMPLE_BLOCKS, out_mult, softcap, d_out_id, d_out_margin);
}
