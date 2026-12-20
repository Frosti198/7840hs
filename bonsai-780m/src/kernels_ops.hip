#include "kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace bonsai {

namespace {

// Wave32 sum reduction
__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

// Block sum reduction for up to 256 threads (8 Wave32s)
__device__ __forceinline__ float block_sum_256(float v, float* s_wave) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int nwaves = blockDim.x >> 5;

    v = wave32_sum(v);
    if (lane == 0) s_wave[wid] = v;
    __syncthreads();

    float total = (tid < nwaves) ? s_wave[tid] : 0.0f;
    if (wid == 0) {
        total = wave32_sum(total);
        if (lane == 0) s_wave[0] = total;
    }
    __syncthreads();
    const float res = s_wave[0];
    __syncthreads();
    return res;
}

// In-place 1024-point normalized Sylvester Walsh-Hadamard transform in LDS (512 threads)
__device__ __forceinline__ void fwht_1024_lds(float* s, int tid) {
    #pragma unroll
    for (int stage = 0; stage < 10; ++stage) {
        const int half_len = 1 << stage;
        const int group    = tid >> stage;
        const int offset   = tid & (half_len - 1);
        const int i0       = (group << (stage + 1)) + offset;
        const int i1       = i0 + half_len;
        const float a      = s[i0];
        const float b      = s[i1];
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }
}

// Quantize 1024 floats in LDS s[1024] (multiplied by scale = 1/32) -> 32 Q8ActBlocks
// using 512 threads (16 Wave32s; each wave quantizes 2 groups of 32 elements).
// blk_stride = 1 for M=1 contiguous layout, blk_stride = M for interleaved [g * M + m] layout.
__device__ __forceinline__ void quantize_lds_1024_to_q8(
    const float* s,
    float scale,
    Q8ActBlock* out_q8_blk,
    int tid,
    int blk_stride = 1)
{
    const int wid  = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int g = wid * 2 + p; // 0..31
        const float val = s[g * 32 + lane] * scale;

        float amax = fabsf(val);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
        }

        const float d  = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t q = __float2int_rn(val * id);
        q = max(-127, min(127, q));

        const uint32_t b0 = static_cast<uint32_t>(q & 0xFF);
        const uint32_t b1 = static_cast<uint32_t>(__shfl_xor(q, 1, 32) & 0xFF);
        const uint32_t b2 = static_cast<uint32_t>(__shfl_xor(q, 2, 32) & 0xFF);
        const uint32_t b3 = static_cast<uint32_t>(__shfl_xor(q, 3, 32) & 0xFF);

        int32_t isum = q;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            isum += __shfl_xor(isum, offset, 32);
        }

        Q8ActBlock& dst = out_q8_blk[g * blk_stride];
        if ((lane & 3) == 0) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            dst.qs[lane >> 2] = static_cast<int32_t>(packed);
        }
        if (lane == 0) {
            dst.d    = d;
            dst.isum = isum;
        }
    }
}

// ============================================================================
// 1. Prism Hadamard Kernels (block_size = 1024, scale = 1/32)
// ============================================================================
__global__ __launch_bounds__(512, 2) void k_hadamard_forward_1024(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ out,
    int M, int K)
{
    __shared__ float s[1024];

    const int blk = blockIdx.x; // 0 .. K/1024 - 1
    const int m   = blockIdx.y; // 0 .. M - 1
    if (m >= M) return;

    const int tid  = threadIdx.x; // 0..511
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;
    const int64_t row_off = static_cast<int64_t>(m) * K;

    float v0 = x[row_off + col0];
    float v1 = x[row_off + col1];
    if (signs != nullptr) {
        v0 *= signs[col0];
        v1 *= signs[col1];
    }
    s[tid]       = v0;
    s[tid + 512] = v1;
    __syncthreads();

    fwht_1024_lds(s, tid);

    constexpr float inv_sqrt_1024 = 0.03125f; // 1 / 32
    out[row_off + col0] = s[tid]       * inv_sqrt_1024;
    out[row_off + col1] = s[tid + 512] * inv_sqrt_1024;
}

__global__ __launch_bounds__(512, 2) void k_hadamard_inverse_1024(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ out,
    int M, int K)
{
    __shared__ float s[1024];

    const int blk = blockIdx.x;
    const int m   = blockIdx.y;
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;
    const int64_t row_off = static_cast<int64_t>(m) * K;

    s[tid]       = x[row_off + col0];
    s[tid + 512] = x[row_off + col1];
    __syncthreads();

    fwht_1024_lds(s, tid);

    constexpr float inv_sqrt_1024 = 0.03125f;
    float o0 = s[tid]       * inv_sqrt_1024;
    float o1 = s[tid + 512] * inv_sqrt_1024;
    if (signs != nullptr) {
        o0 *= signs[col0];
        o1 *= signs[col1];
    }
    out[row_off + col0] = o0;
    out[row_off + col1] = o1;
}

__global__ __launch_bounds__(512, 2) void k_hadamard_forward_gdn_grouped_1024(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ out,
    int M, int hd, int nk, int rep)
{
    __shared__ float s[1024];

    const int K   = hd * nk * rep;
    const int blk = blockIdx.x;
    const int m   = blockIdx.y;
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;
    const int64_t row_off = static_cast<int64_t>(m) * K;

    auto map_src_col = [hd, nk, rep](int dst_col) -> int {
        const int d     = dst_col % hd;
        const int dst_h = dst_col / hd;
        const int ik    = dst_h / rep;
        const int ir    = dst_h % rep;
        const int src_h = ik + nk * ir;
        return d + hd * src_h;
    };

    float v0 = x[row_off + map_src_col(col0)];
    float v1 = x[row_off + map_src_col(col1)];
    if (signs != nullptr) {
        v0 *= signs[col0];
        v1 *= signs[col1];
    }
    s[tid]       = v0;
    s[tid + 512] = v1;
    __syncthreads();

    fwht_1024_lds(s, tid);

    constexpr float inv_sqrt_1024 = 0.03125f;
    out[row_off + col0] = s[tid]       * inv_sqrt_1024;
    out[row_off + col1] = s[tid + 512] * inv_sqrt_1024;
}

// ============================================================================
// 2. RMSNorm, Add, SwiGLU
// ============================================================================
__global__ __launch_bounds__(256, 4) void k_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int M, int D, float eps)
{
    __shared__ float s_wave[8];
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const float* x_row = x + static_cast<int64_t>(m) * D;
    float* o_row       = out + static_cast<int64_t>(m) * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }

    const float total_sq = block_sum_256(sum_sq, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(D) + eps);

    for (int i = tid; i < D; i += blockDim.x) {
        o_row[i] = x_row[i] * inv_rms * weight[i];
    }
}

__global__ void k_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void k_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        const float silu_g = g / (1.0f + expf(-g));
        out[idx] = silu_g * up[idx];
    }
}

// ============================================================================
// 3. Full Attention: Q+gate split + Q-RMSNorm + partial NeoX RoPE
// ============================================================================
__global__ __launch_bounds__(256, 4) void k_q_gate_split_norm_rope(
    const float* __restrict__ q_gate_in,
    const float* __restrict__ q_norm_w,
    float* __restrict__ Q_out,
    float* __restrict__ gate_out,
    int M, int n_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta, float eps)
{
    __shared__ float s_wave[8];
    __shared__ float s_q[256];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x; // 0 .. head_dim - 1
    if (h >= n_head || m >= M || d >= head_dim) return;

    const int64_t in_base  = (static_cast<int64_t>(m) * n_head + h) * (2 * head_dim);
    const int64_t out_base = (static_cast<int64_t>(m) * n_head + h) * head_dim;

    const float q_val = q_gate_in[in_base + d];
    gate_out[out_base + d] = q_gate_in[in_base + head_dim + d];

    const float total_sq = block_sum_256(q_val * q_val, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    s_q[d] = q_val * inv_rms * q_norm_w[d];
    __syncthreads();

    const int half_rot = rope_dim >> 1;
    if (d < half_rot) {
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos_offset + m) * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);
        const float x0    = s_q[d];
        const float x1    = s_q[d + half_rot];
        Q_out[out_base + d]            = x0 * c - x1 * s;
        Q_out[out_base + d + half_rot] = x0 * s + x1 * c;
    } else if (d >= rope_dim) {
        Q_out[out_base + d] = s_q[d];
    }
}

// ============================================================================
// 4. Full Attention: K-RMSNorm + partial NeoX RoPE + FP16 KV cache write
// ============================================================================
__global__ __launch_bounds__(256, 4) void k_k_norm_rope_kv_write(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ K_cache,
    uint16_t* __restrict__ V_cache,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta, float eps)
{
    __shared__ float s_wave[8];
    __shared__ float s_k[256];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_head || m >= M || d >= head_dim) return;

    const int64_t in_base    = (static_cast<int64_t>(m) * n_kv_head + h) * head_dim;
    const int64_t cache_base = (static_cast<int64_t>(pos_offset + m) * n_kv_head + h) * head_dim;

    // Write V directly to FP16 cache
    const __half v_h = __float2half(V_in[in_base + d]);
    V_cache[cache_base + d] = *reinterpret_cast<const uint16_t*>(&v_h);

    // K-RMSNorm
    const float k_val    = K_in[in_base + d];
    const float total_sq = block_sum_256(k_val * k_val, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    s_k[d] = k_val * inv_rms * k_norm_w[d];
    __syncthreads();

    // Partial NeoX RoPE + write K to FP16 cache
    const int half_rot = rope_dim >> 1;
    if (d < half_rot) {
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos_offset + m) * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);
        const float x0    = s_k[d];
        const float x1    = s_k[d + half_rot];
        const __half k0   = __float2half(x0 * c - x1 * s);
        const __half k1   = __float2half(x0 * s + x1 * c);
        K_cache[cache_base + d]            = *reinterpret_cast<const uint16_t*>(&k0);
        K_cache[cache_base + d + half_rot] = *reinterpret_cast<const uint16_t*>(&k1);
    } else if (d >= rope_dim) {
        const __half kd = __float2half(s_k[d]);
        K_cache[cache_base + d] = *reinterpret_cast<const uint16_t*>(&kd);
    }
}

// ============================================================================
// 5. Full Attention: Causal GQA Online-Softmax Attention + Sigmoid Gate
// ============================================================================
__global__ __launch_bounds__(256, 2) void k_gqa_attention_gated(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ out,
    int M, int pos_offset,
    int n_head, int n_kv_head, int head_dim,
    float scale)
{
    __shared__ float s_wave[8];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_head || m >= M || d >= head_dim) return;

    const int kv_h    = h / (n_head / n_kv_head);
    const int seq_len = pos_offset + m + 1;

    const int64_t q_off = (static_cast<int64_t>(m) * n_head + h) * head_dim + d;
    const float q_d = Q[q_off] * scale;

    const int64_t kv_stride = static_cast<int64_t>(n_kv_head) * head_dim;
    const uint16_t* k_ptr = K_cache + static_cast<int64_t>(kv_h) * head_dim + d;
    const uint16_t* v_ptr = V_cache + static_cast<int64_t>(kv_h) * head_dim + d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const uint16_t kb = k_ptr[static_cast<int64_t>(t) * kv_stride];
        const uint16_t vb = v_ptr[static_cast<int64_t>(t) * kv_stride];
        const float k_d   = __half2float(*reinterpret_cast<const __half*>(&kb));
        const float v_d   = __half2float(*reinterpret_cast<const __half*>(&vb));

        const float score = block_sum_256(q_d * k_d, s_wave);
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        o_acc = o_acc * alpha + p * v_d;
        m_max = m_new;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    if (gate != nullptr) {
        const float g = gate[q_off];
        res *= 1.0f / (1.0f + expf(-g));
    }
    out[q_off] = res;
}

// ============================================================================
// 6. Gated DeltaNet: Causal Depthwise Conv1D (k=4) + SiLU + State Update
// ============================================================================
__global__ __launch_bounds__(256, 4) void k_ssm_conv1d_silu_k4(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    int M, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
    float s0 = conv_state[static_cast<int64_t>(0) * conv_dim + c];
    float s1 = conv_state[static_cast<int64_t>(1) * conv_dim + c];
    float s2 = conv_state[static_cast<int64_t>(2) * conv_dim + c];

    for (int m = 0; m < M; ++m) {
        const int64_t idx = static_cast<int64_t>(m) * conv_dim + c;
        const float x = qkv_in[idx];
        float y = __builtin_fmaf(s0, w.x, 0.0f);
        y = __builtin_fmaf(s1, w.y, y);
        y = __builtin_fmaf(s2, w.z, y);
        y = __builtin_fmaf(x,  w.w, y);
        qkv_out[idx] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[static_cast<int64_t>(0) * conv_dim + c] = s0;
    conv_state[static_cast<int64_t>(1) * conv_dim + c] = s1;
    conv_state[static_cast<int64_t>(2) * conv_dim + c] = s2;
}

__global__ __launch_bounds__(256, 4) void k_ssm_conv1d_silu_verify_k4(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt0,
    float* __restrict__ conv_ckpt1,
    float* __restrict__ conv_ckpt2,
    float* __restrict__ qkv_out,
    int M, int conv_dim)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + static_cast<int64_t>(c) * 4);
    float s0 = conv_state[static_cast<int64_t>(0) * conv_dim + c];
    float s1 = conv_state[static_cast<int64_t>(1) * conv_dim + c];
    float s2 = conv_state[static_cast<int64_t>(2) * conv_dim + c];

    for (int m = 0; m < M; ++m) {
        const int64_t idx = static_cast<int64_t>(m) * conv_dim + c;
        const float x = qkv_in[idx];
        float y = __builtin_fmaf(s0, w.x, 0.0f);
        y = __builtin_fmaf(s1, w.y, y);
        y = __builtin_fmaf(s2, w.z, y);
        y = __builtin_fmaf(x,  w.w, y);
        qkv_out[idx] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = x;

        float* dst = (m == M - 1) ? conv_state
                   : ((m == 0) ? conv_ckpt0 : ((m == 1) ? conv_ckpt1 : conv_ckpt2));
        if (dst != nullptr) {
            dst[static_cast<int64_t>(0) * conv_dim + c] = s0;
            dst[static_cast<int64_t>(1) * conv_dim + c] = s1;
            dst[static_cast<int64_t>(2) * conv_dim + c] = s2;
        }
    }
}

// ============================================================================
// 7. Gated DeltaNet: Fused L2-Norm + Recurrence + Gated RMSNorm
//    - 1 block of 128 threads (hd=128) per V-head (48 blocks total)
//    - State S stored transposed as S[hv][k][v] so all 128 threads access
//      contiguous memory across v = 0..127 (100% coalesced, L2-resident!)
// ============================================================================
__global__ __launch_bounds__(128, 2) void k_gated_delta_net(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm_w,
    float* __restrict__ state,
    float* __restrict__ out,
    int M, int hd, int num_k_heads, int num_v_heads, float eps)
{
    __shared__ float s_wave[4];
    __shared__ float sq[128];
    __shared__ float sk[128];

    const int hv = blockIdx.x;  // 0 .. num_v_heads - 1 (48)
    const int v  = threadIdx.x; // 0 .. hd - 1 (128)
    if (hv >= num_v_heads || v >= hd) return;

    const int hk       = hv % num_k_heads; // tiled repeat mapping
    const int key_dim  = num_k_heads * hd;
    const int val_dim  = num_v_heads * hd;
    const int conv_dim = 2 * key_dim + val_dim;

    const float dt_b   = ssm_dt_bias[hv];
    const float a_val  = ssm_a[hv];
    const float norm_w = ssm_norm_w[v];
    const float q_scale = rsqrtf(static_cast<float>(hd));

    float* S_head = state + static_cast<int64_t>(hv) * hd * hd;

    for (int m = 0; m < M; ++m) {
        const float* qkv_m = qkv_conv + static_cast<int64_t>(m) * conv_dim;
        const float q_raw  = qkv_m[hk * hd + v];
        const float k_raw  = qkv_m[key_dim + hk * hd + v];
        const float v_val  = qkv_m[2 * key_dim + hv * hd + v];

        // L2 norm on Q and K heads
        const float q_sq = block_sum_256(q_raw * q_raw, s_wave);
        const float k_sq = block_sum_256(k_raw * k_raw, s_wave);
        sq[v] = q_raw * rsqrtf(q_sq + eps) * q_scale;
        sk[v] = k_raw * rsqrtf(k_sq + eps);
        __syncthreads();

        // Gates: beta = sigmoid(beta_raw), g = ssm_a * softplus(alpha_raw + dt_bias)
        const int64_t g_idx = static_cast<int64_t>(m) * num_v_heads + hv;
        const float beta    = 1.0f / (1.0f + expf(-beta_raw[g_idx]));
        const float a_in    = alpha_raw[g_idx] + dt_b;
        const float sp      = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        const float decay   = expf(a_val * sp);

        // Pass 1: kv_mem[v] = sum_k (S[k][v] * decay) * k[k]
        float kv_mem = 0.0f;
        for (int k = 0; k < hd; ++k) {
            const float s_kv = S_head[k * hd + v] * decay;
            kv_mem = __builtin_fmaf(s_kv, sk[k], kv_mem);
        }

        const float delta = (v_val - kv_mem) * beta;

        // Pass 2: S[k][v] = S[k][v] * decay + k[k] * delta; o[v] = sum_k S[k][v] * q[k]
        float o_v = 0.0f;
        for (int k = 0; k < hd; ++k) {
            const float s_kv = __builtin_fmaf(sk[k], delta, S_head[k * hd + v] * decay);
            S_head[k * hd + v] = s_kv;
            o_v = __builtin_fmaf(s_kv, sq[k], o_v);
        }

        // Gated RMSNorm: RMSNorm(o, ssm_norm_w, eps) * silu(z)
        const float o_sq    = block_sum_256(o_v * o_v, s_wave);
        const float inv_rms = rsqrtf(o_sq / static_cast<float>(hd) + eps);
        const int64_t o_idx = static_cast<int64_t>(m) * val_dim + hv * hd + v;
        const float z_val   = z[o_idx];
        const float silu_z  = z_val / (1.0f + expf(-z_val));
        out[o_idx] = o_v * inv_rms * norm_w * silu_z;
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 2) void k_gated_delta_net_verify(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm_w,
    float* __restrict__ state,
    float* __restrict__ ssm_ckpt0,
    float* __restrict__ ssm_ckpt1,
    float* __restrict__ ssm_ckpt2,
    float* __restrict__ out,
    int M, int hd, int num_k_heads, int num_v_heads, float eps)
{
    __shared__ float s_wave[4];
    __shared__ float sq[128];
    __shared__ float sk[128];

    const int hv = blockIdx.x;  // 0 .. num_v_heads - 1 (48)
    const int v  = threadIdx.x; // 0 .. hd - 1 (128)
    if (hv >= num_v_heads || v >= hd) return;

    const int hk       = hv % num_k_heads;
    const int key_dim  = num_k_heads * hd;
    const int val_dim  = num_v_heads * hd;
    const int conv_dim = 2 * key_dim + val_dim;

    const float dt_b    = ssm_dt_bias[hv];
    const float a_val   = ssm_a[hv];
    const float norm_w  = ssm_norm_w[v];
    const float q_scale = rsqrtf(static_cast<float>(hd));

    const int64_t head_off = static_cast<int64_t>(hv) * hd * hd;
    float* S_state = state + head_off;
    float* S_c0    = ssm_ckpt0 ? (ssm_ckpt0 + head_off) : S_state;
    float* S_c1    = ssm_ckpt1 ? (ssm_ckpt1 + head_off) : S_state;
    float* S_c2    = ssm_ckpt2 ? (ssm_ckpt2 + head_off) : S_state;

    for (int m = 0; m < M; ++m) {
        const float* S_in = (m == 0) ? S_state : ((m == 1) ? S_c0 : ((m == 2) ? S_c1 : S_c2));
        float* S_out      = (m == M - 1) ? S_state : ((m == 0) ? S_c0 : ((m == 1) ? S_c1 : S_c2));

        const float* qkv_m = qkv_conv + static_cast<int64_t>(m) * conv_dim;
        const float q_raw  = qkv_m[hk * hd + v];
        const float k_raw  = qkv_m[key_dim + hk * hd + v];
        const float v_val  = qkv_m[2 * key_dim + hv * hd + v];

        // L2 norm on Q and K heads
        const float q_sq = block_sum_256(q_raw * q_raw, s_wave);
        const float k_sq = block_sum_256(k_raw * k_raw, s_wave);
        sq[v] = q_raw * rsqrtf(q_sq + eps) * q_scale;
        sk[v] = k_raw * rsqrtf(k_sq + eps);
        __syncthreads();

        // Gates: beta = sigmoid(beta_raw), g = ssm_a * softplus(alpha_raw + dt_bias)
        const int64_t g_idx = static_cast<int64_t>(m) * num_v_heads + hv;
        const float beta    = 1.0f / (1.0f + expf(-beta_raw[g_idx]));
        const float a_in    = alpha_raw[g_idx] + dt_b;
        const float sp      = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        const float decay   = expf(a_val * sp);

        // Pass 1: kv_mem[v] = sum_k (S_in[k][v] * decay) * k[k]
        float kv_mem = 0.0f;
        for (int k = 0; k < hd; ++k) {
            const float s_kv = S_in[k * hd + v] * decay;
            kv_mem = __builtin_fmaf(s_kv, sk[k], kv_mem);
        }

        const float delta = (v_val - kv_mem) * beta;

        // Pass 2: S_out[k][v] = S_in[k][v] * decay + k[k] * delta; o[v] = sum_k S_out[k][v] * q[k]
        float o_v = 0.0f;
        for (int k = 0; k < hd; ++k) {
            const float s_kv = __builtin_fmaf(sk[k], delta, S_in[k * hd + v] * decay);
            S_out[k * hd + v] = s_kv;
            o_v = __builtin_fmaf(s_kv, sq[k], o_v);
        }

        // Gated RMSNorm: RMSNorm(o, ssm_norm_w, eps) * silu(z)
        const float o_sq    = block_sum_256(o_v * o_v, s_wave);
        const float inv_rms = rsqrtf(o_sq / static_cast<float>(hd) + eps);
        const int64_t o_idx = static_cast<int64_t>(m) * val_dim + hv * hd + v;
        const float z_val   = z[o_idx];
        const float silu_z  = z_val / (1.0f + expf(-z_val));
        out[o_idx] = o_v * inv_rms * norm_w * silu_z;
        __syncthreads();
    }
}

// ============================================================================
// 8. Fast GPU Argmax (single-block 256-thread reduction over n_vocab)
// ============================================================================
__global__ __launch_bounds__(256, 1) void k_argmax(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    int n)
{
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float   best_val = -1e38f;
    int32_t best_idx = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    // Wave32 argmax reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float   ov = __shfl_down(best_val, offset, 32);
        const int32_t oi = __shfl_down(best_idx, offset, 32);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    if (lane == 0) {
        s_val[wid] = best_val;
        s_idx[wid] = best_idx;
    }
    __syncthreads();

    if (wid == 0) {
        best_val = (lane < 8) ? s_val[lane] : -1e38f;
        best_idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float   ov = __shfl_down(best_val, offset, 32);
            const int32_t oi = __shfl_down(best_idx, offset, 32);
            if (ov > best_val || (ov == best_val && oi < best_idx)) {
                best_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            *out_idx = best_idx;
        }
    }
}

// ============================================================================
// 9. Pass 2: Fused M=1 Norm/Hadamard -> Q8ActBlock & Static HIP Graph d_pos Ops
// ============================================================================

__global__ __launch_bounds__(512, 2) void k_rmsnorm_hadamard_q8_1024(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ signs,
    float* __restrict__ norm_out,
    Q8ActBlock* __restrict__ q8_out,
    int D, float eps)
{
    __shared__ float s[1024];
    __shared__ float s_wave[16];

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int lane = tid & 31;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 512) {
        const float v = x[i];
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }

    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        float t = (lane < 16) ? s_wave[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    const int nblk = D / 1024;
    for (int blk = 0; blk < nblk; ++blk) {
        const int col0 = blk * 1024 + tid;
        const int col1 = col0 + 512;

        float n0 = x[col0] * inv_rms * weight[col0];
        float n1 = x[col1] * inv_rms * weight[col1];
        if (norm_out != nullptr) {
            norm_out[col0] = n0;
            norm_out[col1] = n1;
        }
        if (signs != nullptr) {
            n0 *= signs[col0];
            n1 *= signs[col1];
        }
        s[tid]       = n0;
        s[tid + 512] = n1;
        __syncthreads();

        fwht_1024_lds(s, tid);
        quantize_lds_1024_to_q8(s, 0.03125f, q8_out + blk * 32, tid);
        __syncthreads();
    }
}

__global__ __launch_bounds__(512, 2) void k_hadamard_q8_1024(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    Q8ActBlock* __restrict__ q8_out)
{
    __shared__ float s[1024];

    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;

    float v0 = x[col0];
    float v1 = x[col1];
    if (signs != nullptr) {
        v0 *= signs[col0];
        v1 *= signs[col1];
    }
    s[tid]       = v0;
    s[tid + 512] = v1;
    __syncthreads();

    fwht_1024_lds(s, tid);
    quantize_lds_1024_to_q8(s, 0.03125f, q8_out + blk * 32, tid);
}

__global__ __launch_bounds__(512, 2) void k_hadamard_gdn_grouped_q8_1024(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    Q8ActBlock* __restrict__ q8_out,
    int hd, int nk, int rep)
{
    __shared__ float s[1024];

    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;

    auto map_src_col = [hd, nk, rep](int dst_col) -> int {
        const int d     = dst_col % hd;
        const int dst_h = dst_col / hd;
        const int ik    = dst_h / rep;
        const int ir    = dst_h % rep;
        const int src_h = ik + nk * ir;
        return d + hd * src_h;
    };

    float v0 = x[map_src_col(col0)];
    float v1 = x[map_src_col(col1)];
    if (signs != nullptr) {
        v0 *= signs[col0];
        v1 *= signs[col1];
    }
    s[tid]       = v0;
    s[tid + 512] = v1;
    __syncthreads();

    fwht_1024_lds(s, tid);
    quantize_lds_1024_to_q8(s, 0.03125f, q8_out + blk * 32, tid);
}

// Batch (M >= 1) fused RMSNorm -> optional norm_out -> Hadamard(1024) -> interleaved Q8ActBlock [g * M + m]
__global__ __launch_bounds__(512, 2) void k_rmsnorm_hadamard_q8_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ signs,
    float* __restrict__ norm_out,
    Q8ActBlock* __restrict__ q8_out,
    int M, int D, float eps)
{
    __shared__ float s_wave[16];
    __shared__ float s[1024];

    const int m    = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<int64_t>(m) * D;
    float* nm       = norm_out ? (norm_out + static_cast<int64_t>(m) * D) : nullptr;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 512) {
        const float v = xm[i];
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 16) ? s_wave[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    const int nblk = D / 1024;
    for (int blk = 0; blk < nblk; ++blk) {
        const int col0 = blk * 1024 + tid;
        const int col1 = col0 + 512;
        float n0 = xm[col0] * inv_rms * weight[col0];
        float n1 = xm[col1] * inv_rms * weight[col1];
        if (nm != nullptr) { nm[col0] = n0; nm[col1] = n1; }
        if (signs != nullptr) { n0 *= signs[col0]; n1 *= signs[col1]; }
        s[tid]       = n0;
        s[tid + 512] = n1;
        __syncthreads();
        fwht_1024_lds(s, tid);
        quantize_lds_1024_to_q8(s, 0.03125f, q8_out + static_cast<int64_t>(blk * 32) * M + m, tid, M);
        __syncthreads();
    }
}

__global__ __launch_bounds__(512, 2) void k_hadamard_q8_1024_batch(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    Q8ActBlock* __restrict__ q8_out,
    int M, int K)
{
    __shared__ float s[1024];
    const int blk  = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;
    const float* xm = x + static_cast<int64_t>(m) * K;
    float v0 = xm[col0];
    float v1 = xm[col1];
    if (signs != nullptr) { v0 *= signs[col0]; v1 *= signs[col1]; }
    s[tid]       = v0;
    s[tid + 512] = v1;
    __syncthreads();
    fwht_1024_lds(s, tid);
    quantize_lds_1024_to_q8(s, 0.03125f, q8_out + static_cast<int64_t>(blk * 32) * M + m, tid, M);
}

__global__ __launch_bounds__(512, 2) void k_hadamard_gdn_grouped_q8_1024_batch(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    Q8ActBlock* __restrict__ q8_out,
    int M, int hd, int nk, int rep)
{
    __shared__ float s[1024];
    const int blk = blockIdx.x;
    const int m   = blockIdx.y;
    if (m >= M) return;
    const int K    = hd * nk * rep;
    const int tid  = threadIdx.x;
    const int col0 = blk * 1024 + tid;
    const int col1 = col0 + 512;
    const float* xm = x + static_cast<int64_t>(m) * K;
    auto map_src_col = [hd, nk, rep](int dst_col) -> int {
        const int d     = dst_col % hd;
        const int dst_h = dst_col / hd;
        const int ik    = dst_h / rep;
        const int ir    = dst_h % rep;
        const int src_h = ik + nk * ir;
        return d + hd * src_h;
    };
    float v0 = xm[map_src_col(col0)];
    float v1 = xm[map_src_col(col1)];
    if (signs != nullptr) { v0 *= signs[col0]; v1 *= signs[col1]; }
    s[tid]       = v0;
    s[tid + 512] = v1;
    __syncthreads();
    fwht_1024_lds(s, tid);
    quantize_lds_1024_to_q8(s, 0.03125f, q8_out + static_cast<int64_t>(blk * 32) * M + m, tid, M);
}

// MTP blk.64 RMSNorm -> interleaved Q8ActBlock [(q8_col_offset + g) * M + m] (no Hadamard, for Q4_0 matmuls)
__global__ __launch_bounds__(512, 2) void k_rmsnorm_q8_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    Q8ActBlock* __restrict__ q8_out,
    int M, int D, int q8_col_offset, float eps)
{
    __shared__ float s_wave[16];
    __shared__ float s[1024];
    const int m    = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<int64_t>(m) * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 512) {
        const float v = xm[i];
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0) s_wave[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 16) ? s_wave[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) s_wave[0] = rsqrtf(t / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    const int nblk = D / 1024;
    for (int blk = 0; blk < nblk; ++blk) {
        const int col0 = blk * 1024 + tid;
        const int col1 = col0 + 512;
        s[tid]       = xm[col0] * inv_rms * weight[col0];
        s[tid + 512] = xm[col1] * inv_rms * weight[col1];
        __syncthreads();
        quantize_lds_1024_to_q8(s, 1.0f, q8_out + static_cast<int64_t>(q8_col_offset + blk * 32) * M + m, tid, M);
        __syncthreads();
    }
}

__global__ void k_set_pos(int32_t* d_pos, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos = val;
}

__global__ void k_inc_pos(int32_t* d_pos, int32_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos += delta;
}

__global__ __launch_bounds__(256, 4) void k_q_gate_split_norm_rope_dpos(
    const float* __restrict__ q_gate_in,
    const float* __restrict__ q_norm_w,
    float* __restrict__ Q_out,
    float* __restrict__ gate_out,
    int M, int n_head, int head_dim, int rope_dim,
    const int32_t* __restrict__ d_pos, int pos_bias, float rope_theta, float eps)
{
    __shared__ float s_wave[8];
    __shared__ float s_q[256];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_head || m >= M || d >= head_dim) return;

    const int pos_offset = *d_pos + pos_bias;
    const int64_t in_base  = (static_cast<int64_t>(m) * n_head + h) * (2 * head_dim);
    const int64_t out_base = (static_cast<int64_t>(m) * n_head + h) * head_dim;

    const float q_val = q_gate_in[in_base + d];
    gate_out[out_base + d] = q_gate_in[in_base + head_dim + d];

    const float total_sq = block_sum_256(q_val * q_val, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    s_q[d] = q_val * inv_rms * q_norm_w[d];
    __syncthreads();

    const int half_rot = rope_dim >> 1;
    if (d < half_rot) {
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos_offset + m) * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);
        const float x0    = s_q[d];
        const float x1    = s_q[d + half_rot];
        Q_out[out_base + d]            = x0 * c - x1 * s;
        Q_out[out_base + d + half_rot] = x0 * s + x1 * c;
    } else if (d >= rope_dim) {
        Q_out[out_base + d] = s_q[d];
    }
}

__global__ __launch_bounds__(256, 4) void k_k_norm_rope_kv_write_dpos(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ K_cache,
    uint16_t* __restrict__ V_cache,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* __restrict__ d_pos, int pos_bias, float rope_theta, float eps)
{
    __shared__ float s_wave[8];
    __shared__ float s_k[256];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_head || m >= M || d >= head_dim) return;

    const int pos_offset = *d_pos + pos_bias;
    const int64_t in_base    = (static_cast<int64_t>(m) * n_kv_head + h) * head_dim;
    const int64_t cache_base = (static_cast<int64_t>(pos_offset + m) * n_kv_head + h) * head_dim;

    const __half v_h = __float2half(V_in[in_base + d]);
    V_cache[cache_base + d] = *reinterpret_cast<const uint16_t*>(&v_h);

    const float k_val    = K_in[in_base + d];
    const float total_sq = block_sum_256(k_val * k_val, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    s_k[d] = k_val * inv_rms * k_norm_w[d];
    __syncthreads();

    const int half_rot = rope_dim >> 1;
    if (d < half_rot) {
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos_offset + m) * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);
        const float x0    = s_k[d];
        const float x1    = s_k[d + half_rot];
        const __half k0   = __float2half(x0 * c - x1 * s);
        const __half k1   = __float2half(x0 * s + x1 * c);
        K_cache[cache_base + d]            = *reinterpret_cast<const uint16_t*>(&k0);
        K_cache[cache_base + d + half_rot] = *reinterpret_cast<const uint16_t*>(&k1);
    } else if (d >= rope_dim) {
        const __half kd = __float2half(s_k[d]);
        K_cache[cache_base + d] = *reinterpret_cast<const uint16_t*>(&kd);
    }
}

__global__ __launch_bounds__(256, 2) void k_gqa_attention_gated_dpos(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ out,
    int M, const int32_t* __restrict__ d_pos, int pos_bias,
    int n_head, int n_kv_head, int head_dim,
    float scale)
{
    __shared__ float s_wave[8];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_head || m >= M || d >= head_dim) return;

    const int pos_offset = *d_pos + pos_bias;
    const int kv_h       = h / (n_head / n_kv_head);
    const int seq_len    = pos_offset + m + 1;

    const int64_t q_off = (static_cast<int64_t>(m) * n_head + h) * head_dim + d;
    const float q_d = Q[q_off] * scale;

    const int64_t kv_stride = static_cast<int64_t>(n_kv_head) * head_dim;
    const uint16_t* k_ptr = K_cache + static_cast<int64_t>(kv_h) * head_dim + d;
    const uint16_t* v_ptr = V_cache + static_cast<int64_t>(kv_h) * head_dim + d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const uint16_t kb = k_ptr[static_cast<int64_t>(t) * kv_stride];
        const uint16_t vb = v_ptr[static_cast<int64_t>(t) * kv_stride];
        const float k_d   = __half2float(*reinterpret_cast<const __half*>(&kb));
        const float v_d   = __half2float(*reinterpret_cast<const __half*>(&vb));

        const float score = block_sum_256(q_d * k_d, s_wave);
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        o_acc = o_acc * alpha + p * v_d;
        m_max = m_new;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    if (gate != nullptr) {
        const float g = gate[q_off];
        res *= 1.0f / (1.0f + expf(-g));
    }
    out[q_off] = res;
}

// ============================================================================
// 10. Pass 5: Q8_0 KV-Cache (group-32 Wave32 int8 + FP16 scale)
// ============================================================================
__device__ __forceinline__ void wave32_store_q8(
    float val, int8_t* __restrict__ q_dst, uint16_t* __restrict__ sc_dst,
    int64_t elem_off, int lane)
{
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    q = max(-127, min(127, q));
    q_dst[elem_off] = static_cast<int8_t>(q);
    if (lane == 0) {
        const __half dh = __float2half(d);
        sc_dst[elem_off >> 5] = *reinterpret_cast<const uint16_t*>(&dh);
    }
}

__global__ __launch_bounds__(256, 4) void k_k_norm_rope_kv_write_q8(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ k_norm_w,
    int8_t* __restrict__ K_q8, uint16_t* __restrict__ K_sc,
    int8_t* __restrict__ V_q8, uint16_t* __restrict__ V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, const int32_t* __restrict__ d_pos, int pos_bias,
    float rope_theta, float eps)
{
    __shared__ float s_wave[8];
    __shared__ float s_k[256];
    __shared__ float s_kr[256];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_head || m >= M || d >= head_dim) return;

    const int p0 = (d_pos != nullptr) ? (*d_pos + pos_bias) : pos_offset;
    const int64_t in_base    = (static_cast<int64_t>(m) * n_kv_head + h) * head_dim;
    const int64_t cache_base = (static_cast<int64_t>(p0 + m) * n_kv_head + h) * head_dim;
    const int lane = d & 31;

    // Quantize & store V directly to Q8_0 cache
    wave32_store_q8(V_in[in_base + d], V_q8, V_sc, cache_base + d, lane);

    // K-RMSNorm
    const float k_val    = K_in[in_base + d];
    const float total_sq = block_sum_256(k_val * k_val, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    s_k[d] = k_val * inv_rms * k_norm_w[d];
    __syncthreads();

    // Partial NeoX RoPE into s_kr
    const int half_rot = rope_dim >> 1;
    if (d < half_rot) {
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(p0 + m) * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);
        const float x0    = s_k[d];
        const float x1    = s_k[d + half_rot];
        s_kr[d]            = x0 * c - x1 * s;
        s_kr[d + half_rot] = x0 * s + x1 * c;
    } else if (d >= rope_dim) {
        s_kr[d] = s_k[d];
    }
    __syncthreads();

    // Quantize & store rotated K to Q8_0 cache
    wave32_store_q8(s_kr[d], K_q8, K_sc, cache_base + d, lane);
}

__global__ __launch_bounds__(256, 2) void k_gqa_attention_gated_q8(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ K_q8, const uint16_t* __restrict__ K_sc,
    const int8_t* __restrict__ V_q8, const uint16_t* __restrict__ V_sc,
    float* __restrict__ out,
    int M, int pos_offset, const int32_t* __restrict__ d_pos, int pos_bias,
    int n_head, int n_kv_head, int head_dim,
    float scale)
{
    __shared__ float s_wave[8];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_head || m >= M || d >= head_dim) return;

    const int p0      = (d_pos != nullptr) ? (*d_pos + pos_bias) : pos_offset;
    const int kv_h    = h / (n_head / n_kv_head);
    const int seq_len = p0 + m + 1;

    const int64_t q_off = (static_cast<int64_t>(m) * n_head + h) * head_dim + d;
    const float q_d = Q[q_off] * scale;

    const int64_t kv_stride = static_cast<int64_t>(n_kv_head) * head_dim;
    const int64_t sc_stride = kv_stride >> 5;
    const int64_t head_off  = static_cast<int64_t>(kv_h) * head_dim + d;
    const int64_t sc_off    = head_off >> 5;

    const int8_t*   kq_ptr = K_q8 + head_off;
    const uint16_t* ks_ptr = K_sc + sc_off;
    const int8_t*   vq_ptr = V_q8 + head_off;
    const uint16_t* vs_ptr = V_sc + sc_off;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const uint16_t ksb = ks_ptr[static_cast<int64_t>(t) * sc_stride];
        const uint16_t vsb = vs_ptr[static_cast<int64_t>(t) * sc_stride];
        const float ks = __half2float(*reinterpret_cast<const __half*>(&ksb));
        const float vs = __half2float(*reinterpret_cast<const __half*>(&vsb));
        const float k_d = static_cast<float>(kq_ptr[static_cast<int64_t>(t) * kv_stride]) * ks;
        const float v_d = static_cast<float>(vq_ptr[static_cast<int64_t>(t) * kv_stride]) * vs;

        const float score = block_sum_256(q_d * k_d, s_wave);
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        o_acc = o_acc * alpha + p * v_d;
        m_max = m_new;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    if (gate != nullptr) {
        const float g = gate[q_off];
        res *= 1.0f / (1.0f + expf(-g));
    }
    out[q_off] = res;
}

// ============================================================================
// Pass 6: TurboQuant KV-Cache (FWHT-256 + Rademacher signs + Lloyd-Max LUT)
// ============================================================================

__device__ __forceinline__ float tq_sign(int d) {
    uint32_t x = (static_cast<uint32_t>(d) * 0x9E3779B1u) ^ 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    return ((x >> 16) & 1u) ? -1.0f : 1.0f;
}

// Orthogonal symmetric normalized Sylvester FWHT-256 (H^T = H, H^2 = I).
// Stages 1..16 run in registers via Wave32 __shfl_xor; stages 32..128 use LDS s[256].
__device__ __forceinline__ float fwht_256_reg_lds(float val, float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float other = __shfl_xor(val, len);
        val = (tid & len) ? (other - val) : (val + other);
    }
    #pragma unroll
    for (int len = 32; len < 256; len <<= 1) {
        s[tid] = val;
        __syncthreads();
        const float other = s[tid ^ len];
        __syncthreads();
        val = (tid & len) ? (other - val) : (val + other);
    }
    return val * 0.0625f; // 1 / sqrt(256)
}

__device__ static constexpr float kTQ4Centroids[16] = {
    -2.732897f, -2.069364f, -1.618400f, -1.256565f,
    -0.942629f, -0.656982f, -0.388189f, -0.128443f,
     0.128443f,  0.388189f,  0.656982f,  0.942629f,
     1.256565f,  1.618400f,  2.069364f,  2.732897f
};

__device__ static constexpr float kTQ2Centroids[4] = {
    -1.510418f, -0.452780f, 0.452780f, 1.510418f
};

template <int BITS>
__device__ __forceinline__ int tq_quantize_scalar(float z) {
    if constexpr (BITS == 4) {
        const float az = fabsf(z);
        int q;
        if (az < 1.0995970f) {
            if (az < 0.5225855f) {
                q = (az < 0.2583160f) ? 0 : 1;
            } else {
                q = (az < 0.7998055f) ? 2 : 3;
            }
        } else {
            if (az < 1.8438820f) {
                q = (az < 1.4374825f) ? 4 : 5;
            } else {
                q = (az < 2.4011305f) ? 6 : 7;
            }
        }
        return (z >= 0.0f) ? (8 + q) : (7 - q);
    } else {
        const int q = (fabsf(z) < 0.981599f) ? 0 : 1;
        return (z >= 0.0f) ? (2 + q) : (1 - q);
    }
}

template <int BITS>
__device__ __forceinline__ void tq_store_head(
    float rot_val, float sigma,
    uint8_t* __restrict__ q_dst, uint16_t* __restrict__ sc_dst,
    int64_t head_idx, int d)
{
    const float inv_sigma = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f;
    const int q = tq_quantize_scalar<BITS>(rot_val * inv_sigma);

    if constexpr (BITS == 4) {
        const int q_hi = __shfl_xor(q, 1);
        if ((d & 1) == 0) {
            q_dst[head_idx * 128 + (d >> 1)] = static_cast<uint8_t>((q_hi << 4) | q);
        }
    } else {
        const int q1 = __shfl_xor(q, 1);
        const int q2 = __shfl_xor(q, 2);
        const int q3 = __shfl_xor(q, 3);
        if ((d & 3) == 0) {
            q_dst[head_idx * 64 + (d >> 2)] =
                static_cast<uint8_t>(q | (q1 << 2) | (q2 << 4) | (q3 << 6));
        }
    }

    if (d == 0) {
        const __half sh = __float2half(sigma);
        sc_dst[head_idx] = *reinterpret_cast<const uint16_t*>(&sh);
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 4) void k_k_norm_rope_kv_write_tq(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ k_norm_w,
    uint8_t* __restrict__ K_tq, uint16_t* __restrict__ K_sc,
    uint8_t* __restrict__ V_tq, uint16_t* __restrict__ V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, const int32_t* __restrict__ d_pos, int pos_bias,
    float rope_theta, float eps)
{
    __shared__ float s_wave[8];
    __shared__ float s_buf[256];
    __shared__ float s_kr[256];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_head || m >= M || d >= head_dim) return;

    const int p0 = (d_pos != nullptr) ? (*d_pos + pos_bias) : pos_offset;
    const int64_t in_base  = (static_cast<int64_t>(m) * n_kv_head + h) * head_dim;
    const int64_t head_idx = static_cast<int64_t>(p0 + m) * n_kv_head + h;
    const float sign_d = tq_sign(d);

    // 1. Rotate & quantize V (orthogonal FWHT preserves L2 norm -> sigma = sqrt(sum(v^2)/256))
    const float v_val   = V_in[in_base + d];
    const float v_sq    = block_sum_256(v_val * v_val, s_wave);
    const float v_sigma = sqrtf(v_sq * (1.0f / 256.0f));
    const float v_rot   = fwht_256_reg_lds(v_val * sign_d, s_buf, d);
    tq_store_head<BITS>(v_rot, v_sigma, V_tq, V_sc, head_idx, d);

    // 2. K-RMSNorm
    const float k_val    = K_in[in_base + d];
    const float total_sq = block_sum_256(k_val * k_val, s_wave);
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    s_buf[d] = k_val * inv_rms * k_norm_w[d];
    __syncthreads();

    // 3. Partial NeoX RoPE into s_kr
    const int half_rot = rope_dim >> 1;
    if (d < half_rot) {
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(p0 + m) * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);
        const float x0    = s_buf[d];
        const float x1    = s_buf[d + half_rot];
        s_kr[d]            = x0 * c - x1 * s;
        s_kr[d + half_rot] = x0 * s + x1 * c;
    } else if (d >= rope_dim) {
        s_kr[d] = s_buf[d];
    }
    __syncthreads();

    // 4. Rotate & quantize K
    const float kr_val  = s_kr[d];
    const float k_sq    = block_sum_256(kr_val * kr_val, s_wave);
    const float k_sigma = sqrtf(k_sq * (1.0f / 256.0f));
    const float k_rot   = fwht_256_reg_lds(kr_val * sign_d, s_buf, d);
    tq_store_head<BITS>(k_rot, k_sigma, K_tq, K_sc, head_idx, d);
}

template <int BITS>
__global__ __launch_bounds__(256, 2) void k_gqa_attention_gated_tq(
    const float* __restrict__ Q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ K_tq, const uint16_t* __restrict__ K_sc,
    const uint8_t* __restrict__ V_tq, const uint16_t* __restrict__ V_sc,
    float* __restrict__ out,
    int M, int pos_offset, const int32_t* __restrict__ d_pos, int pos_bias,
    int n_head, int n_kv_head, int head_dim,
    float scale)
{
    __shared__ float s_wave[8];
    __shared__ float s_tmp[256];
    __shared__ float s_lut[16];

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_head || m >= M || d >= head_dim) return;

    if constexpr (BITS == 4) {
        if (d < 16) s_lut[d] = kTQ4Centroids[d];
    } else {
        if (d < 4) s_lut[d] = kTQ2Centroids[d];
    }

    const int p0      = (d_pos != nullptr) ? (*d_pos + pos_bias) : pos_offset;
    const int kv_h    = h / (n_head / n_kv_head);
    const int seq_len = p0 + m + 1;
    const float sign_d = tq_sign(d);

    const int64_t q_off = (static_cast<int64_t>(m) * n_head + h) * head_dim + d;
    // Rotate Q ONCE before the t = 0..seq_len loop (inner product is invariant under H*D)
    const float q_rot = fwht_256_reg_lds(Q[q_off] * scale * sign_d, s_tmp, d);

    constexpr int HEAD_BYTES = (BITS == 4) ? 128 : 64;
    const int64_t kv_stride  = static_cast<int64_t>(n_kv_head) * HEAD_BYTES;
    const int64_t sc_stride  = static_cast<int64_t>(n_kv_head);
    const int byte_off       = (BITS == 4) ? (d >> 1) : (d >> 2);

    const uint8_t*  kq_ptr = K_tq + static_cast<int64_t>(kv_h) * HEAD_BYTES + byte_off;
    const uint16_t* ks_ptr = K_sc + kv_h;
    const uint8_t*  vq_ptr = V_tq + static_cast<int64_t>(kv_h) * HEAD_BYTES + byte_off;
    const uint16_t* vs_ptr = V_sc + kv_h;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const uint16_t ksb = ks_ptr[static_cast<int64_t>(t) * sc_stride];
        const uint16_t vsb = vs_ptr[static_cast<int64_t>(t) * sc_stride];
        const float ks = __half2float(*reinterpret_cast<const __half*>(&ksb));
        const float vs = __half2float(*reinterpret_cast<const __half*>(&vsb));

        const uint8_t kb = kq_ptr[static_cast<int64_t>(t) * kv_stride];
        const uint8_t vb = vq_ptr[static_cast<int64_t>(t) * kv_stride];
        int kq, vq;
        if constexpr (BITS == 4) {
            kq = (d & 1) ? (kb >> 4) : (kb & 0xF);
            vq = (d & 1) ? (vb >> 4) : (vb & 0xF);
        } else {
            const int sh = (d & 3) << 1;
            kq = (kb >> sh) & 3;
            vq = (vb >> sh) & 3;
        }
        const float k_rot = s_lut[kq] * ks;
        const float v_rot = s_lut[vq] * vs;

        const float score = block_sum_256(q_rot * k_rot, s_wave);
        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        o_acc = o_acc * alpha + p * v_rot;
        m_max = m_new;
    }

    // One inverse transform D * H(o_acc / l_sum) after the loop
    const float o_rot = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float res = fwht_256_reg_lds(o_rot, s_tmp, d) * sign_d;
    if (gate != nullptr) {
        const float g = gate[q_off];
        res *= 1.0f / (1.0f + expf(-g));
    }
    out[q_off] = res;
}

} // anonymous namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_hadamard_forward(
    const float* x,
    const float* signs,
    float* out,
    int M, int K,
    int block_size,
    hipStream_t stream)
{
    (void)block_size; // fixed 1024 for Prism Hadamard v1
    dim3 grid(K / 1024, M);
    k_hadamard_forward_1024<<<grid, 512, 0, stream>>>(x, signs, out, M, K);
}

void launch_hadamard_forward_gdn_grouped(
    const float* x,
    const float* signs,
    float* out,
    int M, int hd, int nk, int rep,
    int block_size,
    hipStream_t stream)
{
    (void)block_size;
    const int K = hd * nk * rep;
    dim3 grid(K / 1024, M);
    k_hadamard_forward_gdn_grouped_1024<<<grid, 512, 0, stream>>>(x, signs, out, M, hd, nk, rep);
}

void launch_hadamard_inverse(
    const float* x,
    const float* signs,
    float* out,
    int M, int K,
    int block_size,
    hipStream_t stream)
{
    (void)block_size;
    dim3 grid(K / 1024, M);
    k_hadamard_inverse_1024<<<grid, 512, 0, stream>>>(x, signs, out, M, K);
}

void launch_rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int M, int D,
    float eps,
    hipStream_t stream)
{
    k_rmsnorm<<<M, 256, 0, stream>>>(x, weight, out, M, D, eps);
}

void launch_add(
    const float* a,
    const float* b,
    float* out,
    int n,
    hipStream_t stream)
{
    const int blocks = (n + 255) / 256;
    k_add<<<blocks, 256, 0, stream>>>(a, b, out, n);
}

void launch_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int n,
    hipStream_t stream)
{
    const int blocks = (n + 255) / 256;
    k_swiglu<<<blocks, 256, 0, stream>>>(gate, up, out, n);
}

void launch_q_gate_split_norm_rope(
    const float* q_gate_in,
    const float* q_norm_w,
    float* Q_out,
    float* gate_out,
    int M, int n_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps,
    hipStream_t stream)
{
    dim3 grid(n_head, M);
    k_q_gate_split_norm_rope<<<grid, head_dim, 0, stream>>>(
        q_gate_in, q_norm_w, Q_out, gate_out,
        M, n_head, head_dim, rope_dim, pos_offset, rope_theta, eps);
}

void launch_k_norm_rope_kv_write(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint16_t* K_cache,
    uint16_t* V_cache,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps,
    hipStream_t stream)
{
    dim3 grid(n_kv_head, M);
    k_k_norm_rope_kv_write<<<grid, head_dim, 0, stream>>>(
        K_in, V_in, k_norm_w, K_cache, V_cache,
        M, n_kv_head, head_dim, rope_dim, pos_offset, rope_theta, eps);
}

void launch_gqa_attention_gated(
    const float* Q,
    const float* gate,
    const uint16_t* K_cache,
    const uint16_t* V_cache,
    float* out,
    int M, int pos_offset,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream)
{
    dim3 grid(n_head, M);
    k_gqa_attention_gated<<<grid, head_dim, 0, stream>>>(
        Q, gate, K_cache, V_cache, out,
        M, pos_offset, n_head, n_kv_head, head_dim, scale);
}

void launch_ssm_conv1d_silu(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int M, int conv_dim,
    int kernel_size,
    hipStream_t stream)
{
    (void)kernel_size; // fixed k=4 for Qwen3.5
    const int blocks = (conv_dim + 255) / 256;
    k_ssm_conv1d_silu_k4<<<blocks, 256, 0, stream>>>(qkv_in, conv_w, conv_state, qkv_out, M, conv_dim);
}

void launch_gated_delta_net(
    const float* qkv_conv,
    const float* z,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* state,
    float* out,
    int M, int hd, int num_k_heads, int num_v_heads,
    float eps,
    hipStream_t stream)
{
    k_gated_delta_net<<<num_v_heads, hd, 0, stream>>>(
        qkv_conv, z, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w,
        state, out, M, hd, num_k_heads, num_v_heads, eps);
}

void launch_ssm_conv1d_silu_verify(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* conv_ckpt0,
    float* conv_ckpt1,
    float* conv_ckpt2,
    float* qkv_out,
    int M, int conv_dim,
    int kernel_size,
    hipStream_t stream)
{
    (void)kernel_size; // fixed k=4 for Qwen3.5
    const int blocks = (conv_dim + 255) / 256;
    k_ssm_conv1d_silu_verify_k4<<<blocks, 256, 0, stream>>>(
        qkv_in, conv_w, conv_state, conv_ckpt0, conv_ckpt1, conv_ckpt2, qkv_out, M, conv_dim);
}

void launch_gated_delta_net_verify(
    const float* qkv_conv,
    const float* z,
    const float* alpha_raw,
    const float* beta_raw,
    const float* ssm_dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* state,
    float* ssm_ckpt0,
    float* ssm_ckpt1,
    float* ssm_ckpt2,
    float* out,
    int M, int hd, int num_k_heads, int num_v_heads,
    float eps,
    hipStream_t stream)
{
    k_gated_delta_net_verify<<<num_v_heads, hd, 0, stream>>>(
        qkv_conv, z, alpha_raw, beta_raw, ssm_dt_bias, ssm_a, ssm_norm_w,
        state, ssm_ckpt0, ssm_ckpt1, ssm_ckpt2, out,
        M, hd, num_k_heads, num_v_heads, eps);
}

void launch_argmax(
    const float* logits,
    int32_t* out_idx,
    int n,
    hipStream_t stream)
{
    k_argmax<<<1, 256, 0, stream>>>(logits, out_idx, n);
}

void launch_rmsnorm_hadamard_q8(
    const float* x,
    const float* weight,
    const float* signs,
    float* norm_out,
    Q8ActBlock* q8_out,
    int D,
    float eps,
    hipStream_t stream)
{
    k_rmsnorm_hadamard_q8_1024<<<1, 512, 0, stream>>>(x, weight, signs, norm_out, q8_out, D, eps);
}

void launch_hadamard_q8(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int K,
    hipStream_t stream)
{
    k_hadamard_q8_1024<<<K / 1024, 512, 0, stream>>>(x, signs, q8_out);
}

void launch_hadamard_gdn_grouped_q8(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int hd, int nk, int rep,
    hipStream_t stream)
{
    const int K = hd * nk * rep;
    k_hadamard_gdn_grouped_q8_1024<<<K / 1024, 512, 0, stream>>>(x, signs, q8_out, hd, nk, rep);
}

void launch_set_pos(int32_t* d_pos, int32_t val, hipStream_t stream) {
    k_set_pos<<<1, 1, 0, stream>>>(d_pos, val);
}

void launch_inc_pos(int32_t* d_pos, int32_t delta, hipStream_t stream) {
    k_inc_pos<<<1, 1, 0, stream>>>(d_pos, delta);
}

void launch_q_gate_split_norm_rope_dpos(
    const float* q_gate_in,
    const float* q_norm_w,
    float* Q_out,
    float* gate_out,
    int M, int n_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_head, M);
    k_q_gate_split_norm_rope_dpos<<<grid, head_dim, 0, stream>>>(
        q_gate_in, q_norm_w, Q_out, gate_out,
        M, n_head, head_dim, rope_dim, d_pos, pos_bias, rope_theta, eps);
}

void launch_k_norm_rope_kv_write_dpos(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint16_t* K_cache,
    uint16_t* V_cache,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_kv_head, M);
    k_k_norm_rope_kv_write_dpos<<<grid, head_dim, 0, stream>>>(
        K_in, V_in, k_norm_w, K_cache, V_cache,
        M, n_kv_head, head_dim, rope_dim, d_pos, pos_bias, rope_theta, eps);
}

void launch_gqa_attention_gated_dpos(
    const float* Q,
    const float* gate,
    const uint16_t* K_cache,
    const uint16_t* V_cache,
    float* out,
    int M, const int32_t* d_pos,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_head, M);
    k_gqa_attention_gated_dpos<<<grid, head_dim, 0, stream>>>(
        Q, gate, K_cache, V_cache, out,
        M, d_pos, pos_bias, n_head, n_kv_head, head_dim, scale);
}

void launch_rmsnorm_hadamard_q8_batch(
    const float* x,
    const float* weight,
    const float* signs,
    float* norm_out,
    Q8ActBlock* q8_out,
    int M, int D,
    float eps,
    hipStream_t stream)
{
    if (M == 1) {
        launch_rmsnorm_hadamard_q8(x, weight, signs, norm_out, q8_out, D, eps, stream);
        return;
    }
    k_rmsnorm_hadamard_q8_batch<<<M, 512, 0, stream>>>(x, weight, signs, norm_out, q8_out, M, D, eps);
}

void launch_hadamard_q8_batch(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int M, int K,
    hipStream_t stream)
{
    if (M == 1) {
        launch_hadamard_q8(x, signs, q8_out, K, stream);
        return;
    }
    dim3 grid(K / 1024, M);
    k_hadamard_q8_1024_batch<<<grid, 512, 0, stream>>>(x, signs, q8_out, M, K);
}

void launch_hadamard_gdn_grouped_q8_batch(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int M, int hd, int nk, int rep,
    hipStream_t stream)
{
    if (M == 1) {
        launch_hadamard_gdn_grouped_q8(x, signs, q8_out, hd, nk, rep, stream);
        return;
    }
    const int K = hd * nk * rep;
    dim3 grid(K / 1024, M);
    k_hadamard_gdn_grouped_q8_1024_batch<<<grid, 512, 0, stream>>>(x, signs, q8_out, M, hd, nk, rep);
}

void launch_mtp_concat_norm_q8(
    const float* e,
    const float* h,
    const float* enorm_w,
    const float* hnorm_w,
    Q8ActBlock* q8_out,
    int M, int D,
    float eps,
    hipStream_t stream)
{
    k_rmsnorm_q8_batch<<<M, 512, 0, stream>>>(e, enorm_w, q8_out, M, D, 0, eps);
    k_rmsnorm_q8_batch<<<M, 512, 0, stream>>>(h, hnorm_w, q8_out, M, D, D / 32, eps);
}

void launch_rmsnorm_q8_batch(
    const float* x,
    const float* weight,
    Q8ActBlock* q8_out,
    int M, int D,
    float eps,
    hipStream_t stream)
{
    k_rmsnorm_q8_batch<<<M, 512, 0, stream>>>(x, weight, q8_out, M, D, 0, eps);
}

void launch_k_norm_rope_kv_write_q8(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    int8_t* K_q8, uint16_t* K_sc,
    int8_t* V_q8, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps,
    hipStream_t stream)
{
    dim3 grid(n_kv_head, M);
    k_k_norm_rope_kv_write_q8<<<grid, head_dim, 0, stream>>>(
        K_in, V_in, k_norm_w, K_q8, K_sc, V_q8, V_sc,
        M, n_kv_head, head_dim, rope_dim, pos_offset, nullptr, 0, rope_theta, eps);
}

void launch_k_norm_rope_kv_write_q8_dpos(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    int8_t* K_q8, uint16_t* K_sc,
    int8_t* V_q8, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_kv_head, M);
    k_k_norm_rope_kv_write_q8<<<grid, head_dim, 0, stream>>>(
        K_in, V_in, k_norm_w, K_q8, K_sc, V_q8, V_sc,
        M, n_kv_head, head_dim, rope_dim, 0, d_pos, pos_bias, rope_theta, eps);
}

void launch_gqa_attention_gated_q8(
    const float* Q,
    const float* gate,
    const int8_t* K_q8, const uint16_t* K_sc,
    const int8_t* V_q8, const uint16_t* V_sc,
    float* out,
    int M, int pos_offset,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream)
{
    dim3 grid(n_head, M);
    k_gqa_attention_gated_q8<<<grid, head_dim, 0, stream>>>(
        Q, gate, K_q8, K_sc, V_q8, V_sc, out,
        M, pos_offset, nullptr, 0, n_head, n_kv_head, head_dim, scale);
}

void launch_gqa_attention_gated_q8_dpos(
    const float* Q,
    const float* gate,
    const int8_t* K_q8, const uint16_t* K_sc,
    const int8_t* V_q8, const uint16_t* V_sc,
    float* out,
    int M, const int32_t* d_pos,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_head, M);
    k_gqa_attention_gated_q8<<<grid, head_dim, 0, stream>>>(
        Q, gate, K_q8, K_sc, V_q8, V_sc, out,
        M, 0, d_pos, pos_bias, n_head, n_kv_head, head_dim, scale);
}

void launch_k_norm_rope_kv_write_tq(
    int bits,
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint8_t* K_tq, uint16_t* K_sc,
    uint8_t* V_tq, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps,
    hipStream_t stream)
{
    dim3 grid(n_kv_head, M);
    if (bits == 2) {
        k_k_norm_rope_kv_write_tq<2><<<grid, head_dim, 0, stream>>>(
            K_in, V_in, k_norm_w, K_tq, K_sc, V_tq, V_sc,
            M, n_kv_head, head_dim, rope_dim, pos_offset, nullptr, 0, rope_theta, eps);
    } else {
        k_k_norm_rope_kv_write_tq<4><<<grid, head_dim, 0, stream>>>(
            K_in, V_in, k_norm_w, K_tq, K_sc, V_tq, V_sc,
            M, n_kv_head, head_dim, rope_dim, pos_offset, nullptr, 0, rope_theta, eps);
    }
}

void launch_k_norm_rope_kv_write_tq_dpos(
    int bits,
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint8_t* K_tq, uint16_t* K_sc,
    uint8_t* V_tq, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_kv_head, M);
    if (bits == 2) {
        k_k_norm_rope_kv_write_tq<2><<<grid, head_dim, 0, stream>>>(
            K_in, V_in, k_norm_w, K_tq, K_sc, V_tq, V_sc,
            M, n_kv_head, head_dim, rope_dim, 0, d_pos, pos_bias, rope_theta, eps);
    } else {
        k_k_norm_rope_kv_write_tq<4><<<grid, head_dim, 0, stream>>>(
            K_in, V_in, k_norm_w, K_tq, K_sc, V_tq, V_sc,
            M, n_kv_head, head_dim, rope_dim, 0, d_pos, pos_bias, rope_theta, eps);
    }
}

void launch_gqa_attention_gated_tq(
    int bits,
    const float* Q,
    const float* gate,
    const uint8_t* K_tq, const uint16_t* K_sc,
    const uint8_t* V_tq, const uint16_t* V_sc,
    float* out,
    int M, int pos_offset,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream)
{
    dim3 grid(n_head, M);
    if (bits == 2) {
        k_gqa_attention_gated_tq<2><<<grid, head_dim, 0, stream>>>(
            Q, gate, K_tq, K_sc, V_tq, V_sc, out,
            M, pos_offset, nullptr, 0, n_head, n_kv_head, head_dim, scale);
    } else {
        k_gqa_attention_gated_tq<4><<<grid, head_dim, 0, stream>>>(
            Q, gate, K_tq, K_sc, V_tq, V_sc, out,
            M, pos_offset, nullptr, 0, n_head, n_kv_head, head_dim, scale);
    }
}

void launch_gqa_attention_gated_tq_dpos(
    int bits,
    const float* Q,
    const float* gate,
    const uint8_t* K_tq, const uint16_t* K_sc,
    const uint8_t* V_tq, const uint16_t* V_sc,
    float* out,
    int M, const int32_t* d_pos,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream,
    int pos_bias)
{
    dim3 grid(n_head, M);
    if (bits == 2) {
        k_gqa_attention_gated_tq<2><<<grid, head_dim, 0, stream>>>(
            Q, gate, K_tq, K_sc, V_tq, V_sc, out,
            M, 0, d_pos, pos_bias, n_head, n_kv_head, head_dim, scale);
    } else {
        k_gqa_attention_gated_tq<4><<<grid, head_dim, 0, stream>>>(
            Q, gate, K_tq, K_sc, V_tq, V_sc, out,
            M, 0, d_pos, pos_bias, n_head, n_kv_head, head_dim, scale);
    }
}

} // namespace bonsai
