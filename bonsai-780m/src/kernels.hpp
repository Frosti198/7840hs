#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace bonsai {

// ============================================================================
// PTQ1_0 Block Layout (GGML_TYPE_PTQ1_0 = 143, 28 bytes per 128 ternary weights)
// ============================================================================
static constexpr int QK_PTQ1_0 = 128;

struct block_ptq1_0 {
    uint8_t  qs[24]; // 24 B: 5 base-3 trits per byte -> 120 values
    uint8_t  qh[2];  //  2 B: 4 base-3 trits per byte ->   8 values
    uint16_t d;      // IEEE 754 binary16 scale
};
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 must be 28 bytes");

// ============================================================================
// Q4_0 Block Layout (GGML_TYPE_Q4_0 = 2, 18 bytes per 32 weights, used by blk.64 MTP)
// ============================================================================
static constexpr int QK_Q4_0 = 32;

struct block_q4_0 {
    uint16_t d;      // IEEE 754 binary16 scale
    uint8_t  qs[16]; // 32 x 4-bit nibbles (low nibbles = 0..15, high nibbles = 16..31)
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

// ============================================================================
// Q8ActBlock: Per-32-element quantized activation for sdot4 PTQ1_0 GEMV (M=1)
//   4 Q8ActBlocks cover 1 block_ptq1_0 (128 weights).
//   sum((trit - 1) * q) = sdot4(trit, q) - isum  (exact in int32!)
// ============================================================================
struct Q8ActBlock {
    int32_t qs[8]; // 32 signed int8_t activations packed as 8 int32 words
    float   d;     // symmetric absmax / 127.0f scale
    int32_t isum;  // exact sum of the 32 int8_t quantized activations
};
static_assert(sizeof(Q8ActBlock) == 40, "Q8ActBlock must be 40 bytes");

inline size_t q8_act_blocks_bytes(int K) {
    return static_cast<size_t>(K / 32) * sizeof(Q8ActBlock);
}

// ============================================================================
// Scratch buffer sizing for PTQ1_0 WMMA GEMM (quantized activation buffer)
// ============================================================================
inline size_t ptq1_matmul_scratch_bytes(int max_M, int max_K) {
    size_t q_bytes = static_cast<size_t>(max_M) * static_cast<size_t>(max_K);
    q_bytes = (q_bytes + 255u) & ~size_t(255u);
    size_t d_bytes = static_cast<size_t>(max_M) * static_cast<size_t>(max_K / 32) * sizeof(float);
    return q_bytes + d_bytes;
}

// ============================================================================
// kernels_ptq1.hip — PTQ1_0 GEMV/WMMA GEMM, Embeddings, F32 Small Matmul
// ============================================================================

// Unified PTQ1_0 matmul: Y[M, N] = X[M, K] * W[N, K]^T
//   W: [N, K / 128] block_ptq1_0 (K must be a multiple of 128)
//   X: [M, K] float
//   Y: [M, N] float
//   scratch_q8: device buffer >= ptq1_matmul_scratch_bytes(M, K) for WMMA path
// Dispatches to fused Wave32 GEMV for M < 16 (decode) and fused INT8 WMMA GEMM
// (v_wmma_i32_16x16x16_iu8_w32, zero FP16 dequant buffer) for M >= 16 (prefill).
void launch_ptq1_matmul(
    const block_ptq1_0* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    void* scratch_q8,
    hipStream_t stream = 0);

// Direct entry points (also exposed for standalone unit tests & microbenchmarks)
void launch_ptq1_gemv(
    const block_ptq1_0* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    hipStream_t stream = 0);

void launch_ptq1_wmma_gemm(
    const block_ptq1_0* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    void* scratch_q8,
    hipStream_t stream = 0);

// Pass 2: Max-BW sdot4 PTQ1_0 GEMV (M=1 decode) reading Q8ActBlock[K/32] directly.
//   W: [N, K/128] block_ptq1_0
//   X_q8: [K/32] Q8ActBlock
//   Y: [N] float
//   residual_add: optional [N] float; if non-null, writes Y[n] = residual_add[n] + dot
void launch_ptq1_gemv_sdot4(
    const block_ptq1_0* W,
    const Q8ActBlock* X_q8,
    float* Y,
    int N, int K,
    const float* residual_add = nullptr,
    hipStream_t stream = 0);

// Pass 2: Fused ffn_gate + ffn_up + SwiGLU (silu(gate) * up) for M=1 decode.
// Reads X_q8 once for both W_gate and W_up.
void launch_ptq1_gemv_gate_up_swiglu_sdot4(
    const block_ptq1_0* W_gate,
    const block_ptq1_0* W_up,
    const Q8ActBlock* X_q8,
    float* Y,
    int N, int K,
    hipStream_t stream = 0);

// Quantize standalone FP32 vector X[K] -> Q8ActBlock[K/32] (for tests / standalone use)
void launch_quantize_q8_act(
    const float* X,
    Q8ActBlock* out_q8,
    int K,
    hipStream_t stream = 0);

// Batch quantize FP32 X[M, K] -> interleaved Q8ActBlock[(K/32) * M] ([g * M + m]; identical to [g] for M=1)
void launch_quantize_q8_act_batch(
    const float* X,
    Q8ActBlock* out_q8,
    int M, int K,
    hipStream_t stream = 0);

// Multi-token (M = 1..4) sdot4 PTQ1_0 GEMV: reads W ONCE for all M tokens!
//   X_q8: interleaved Q8ActBlock[(K/32) * M] indexed as [g * M + m] (identical to [g] for M=1)
//   Y: [M, N] float
//   residual_add: optional [M, N] float
void launch_ptq1_gemv_sdot4_multi(
    const block_ptq1_0* W,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    const float* residual_add = nullptr,
    hipStream_t stream = 0);

// Multi-token (M = 1..4) fused ffn_gate + ffn_up + SwiGLU sdot4 GEMV
void launch_ptq1_gemv_gate_up_swiglu_sdot4_multi(
    const block_ptq1_0* W_gate,
    const block_ptq1_0* W_up,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    hipStream_t stream = 0);

// Q4_0 sdot4 GEMV (M = 1..4) for blk.64 MTP draft layer:
//   W: [N, K/32] block_q4_0, X_q8: interleaved [g * M + m] Q8ActBlock, Y: [M, N] float
void launch_q4_0_gemv_sdot4(
    const block_q4_0* W,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    const float* residual_add = nullptr,
    hipStream_t stream = 0);

// Q4_0 fused gate + up + SwiGLU sdot4 GEMV (M = 1..4) for blk.64 MTP FFN
void launch_q4_0_gemv_gate_up_swiglu_sdot4(
    const block_q4_0* W_gate,
    const block_q4_0* W_up,
    const Q8ActBlock* X_q8,
    float* Y,
    int M, int N, int K,
    hipStream_t stream = 0);

// PTQ1_0 embedding row lookup (token_embd.weight):
//   W_embd: [n_vocab, K / 128] block_ptq1_0
//   token_ids: [M] int32_t (device pointer)
//   out: [M, K] float (still in Hadamard-latent basis; call launch_hadamard_inverse next)
void launch_ptq1_get_rows(
    const block_ptq1_0* W_embd,
    const int32_t* token_ids,
    float* out,
    int M, int K,
    hipStream_t stream = 0);

// F32 small matmul: Y[M, N] = X[M, K] * W[N, K]^T
// Used for ssm_alpha.weight & ssm_beta.weight ([48, 5120] F32)
void launch_f32_matmul(
    const float* W,
    const float* X,
    float* Y,
    int M, int N, int K,
    hipStream_t stream = 0);

// Reference PTQ1_0 dequantize to FP32 (for verification/debugging)
void launch_dequantize_ptq1_0(
    const block_ptq1_0* W,
    float* out,
    int64_t n_elements,
    hipStream_t stream = 0);

// ============================================================================
// kernels_ops.hip — Hadamard, Norms, Full Attention, Gated DeltaNet, SwiGLU
// ============================================================================

// Prism Hadamard forward transform (before any folded PTQ1_0 matmul):
//   out = H(signs * x), block_size = 1024, normalized Sylvester FWHT (1/sqrt(1024) = 1/32).
//   x, out: [M, K] float (in-place safe: out == x), signs: [K] float (+/-1.0f, or nullptr)
void launch_hadamard_forward(
    const float* x,
    const float* signs,
    float* out,
    int M, int K,
    int block_size = 1024,
    hipStream_t stream = 0);

// Prism Hadamard forward WITH gdn_v_grouped permutation (for blk.*.ssm_out.weight):
//   Permutes tiled [hd=128, nk=16, rep=3] -> grouped [hd=128, rep=3, nk=16],
//   multiplies by signs[K], then applies normalized Sylvester FWHT (block_size = 1024).
//   x, out: [M, hd * nk * rep] float (out MUST NOT alias x)
void launch_hadamard_forward_gdn_grouped(
    const float* x,
    const float* signs,
    float* out,
    int M, int hd, int nk, int rep,
    int block_size = 1024,
    hipStream_t stream = 0);

// Prism Hadamard inverse transform (after token_embd.weight lookup):
//   out = signs * H(x), block_size = 1024, normalized Sylvester FWHT.
//   x, out: [M, K] float (in-place safe: out == x), signs: [K] float (+/-1.0f, or nullptr)
void launch_hadamard_inverse(
    const float* x,
    const float* signs,
    float* out,
    int M, int K,
    int block_size = 1024,
    hipStream_t stream = 0);

// RMSNorm: out[m, i] = (x[m, i] / sqrt(mean(x[m]^2) + eps)) * weight[i]
//   x, out: [M, D] float (in-place safe), weight: [D] float
void launch_rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int M, int D,
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Elementwise add: out[i] = a[i] + b[i] (in-place safe: out == a or out == b)
void launch_add(
    const float* a,
    const float* b,
    float* out,
    int n,
    hipStream_t stream = 0);

// SwiGLU: out[i] = silu(gate[i]) * up[i] (in-place safe)
void launch_swiglu(
    const float* gate,
    const float* up,
    float* out,
    int n,
    hipStream_t stream = 0);

// Full Attention: split joint Q+gate [M, n_head * 2 * head_dim] where each head is
// [head_dim Q | head_dim gate], apply per-head RMSNorm(Q, q_norm_w, eps), and apply
// partial NeoX RoPE on dims [0 .. rope_dim-1] with positions pos_offset + m.
//   Q_out:    [M, n_head * head_dim] float
//   gate_out: [M, n_head * head_dim] float (raw, before sigmoid)
void launch_q_gate_split_norm_rope(
    const float* q_gate_in,
    const float* q_norm_w,
    float* Q_out,
    float* gate_out,
    int M, int n_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Full Attention: per-head RMSNorm(K, k_norm_w, eps) + partial NeoX RoPE on dims [0 .. rope_dim-1],
// and store K, V into FP16 KV cache at positions [pos_offset .. pos_offset + M - 1].
//   K_in, V_in:       [M, n_kv_head * head_dim] float
//   K_cache, V_cache: [max_ctx, n_kv_head, head_dim] uint16_t (IEEE FP16)
void launch_k_norm_rope_kv_write(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint16_t* K_cache,
    uint16_t* V_cache,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Full Attention: causal GQA attention over KV cache + sigmoid output gating:
//   out = Attn(Q, K_cache[0..pos_offset+m], V_cache[0..pos_offset+m]) * sigmoid(gate)
//   Q, gate, out:     [M, n_head * head_dim] float (gate may be nullptr to skip gating)
//   K_cache, V_cache: [max_ctx, n_kv_head, head_dim] uint16_t (IEEE FP16)
void launch_gqa_attention_gated(
    const float* Q,
    const float* gate,
    const uint16_t* K_cache,
    const uint16_t* V_cache,
    float* out,
    int M, int pos_offset,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream = 0);

// Gated DeltaNet: causal depthwise Conv1D (kernel_size=4) + SiLU + update conv_state
//   qkv_in:     [M, conv_dim] float
//   conv_w:     [conv_dim, 4] float (GGUF ssm_conv1d.weight: ne0=4, ne1=conv_dim)
//   conv_state: [3, conv_dim] float (in/out rolling history of last 3 pre-conv inputs)
//   qkv_out:    [M, conv_dim] float (silu(conv1d(qkv_in)))
void launch_ssm_conv1d_silu(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int M, int conv_dim,
    int kernel_size = 4,
    hipStream_t stream = 0);

// Gated DeltaNet: L2-norm Q/K + Q scale 1/sqrt(hd) + beta/g gates + state recurrence + gated RMSNorm
//   qkv_conv:    [M, 2*num_k_heads*hd + num_v_heads*hd] float (output of launch_ssm_conv1d_silu)
//   z:           [M, num_v_heads * hd] float (from attn_gate.weight)
//   alpha_raw:   [M, num_v_heads] float (from ssm_alpha.weight)
//   beta_raw:    [M, num_v_heads] float (from ssm_beta.weight)
//   ssm_dt_bias: [num_v_heads] float
//   ssm_a:       [num_v_heads] float
//   ssm_norm_w:  [hd] float
//   state:       [num_v_heads, hd, hd] float (in/out recurrent state S[hv][v][k])
//   out:         [M, num_v_heads * hd] float (tiled V-head order, ready for gdn_v_grouped Hadamard)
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
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Fused MTP verify Conv1D (k=4) + SiLU for M = 1..4 in a single launch:
//   Writes intermediate conv_state [3, conv_dim] after m=0..M-2 directly to conv_ckpt[m]
//   and final conv_state after m=M-1 to conv_state.
//   Unused checkpoint pointers (e.g. conv_ckpt1/2 for M=2) may be nullptr.
void launch_ssm_conv1d_silu_verify(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* conv_ckpt0,
    float* conv_ckpt1,
    float* conv_ckpt2,
    float* qkv_out,
    int M, int conv_dim,
    int kernel_size = 4,
    hipStream_t stream = 0);

// Fused MTP verify Gated DeltaNet for M = 1..4 in a single launch:
//   m=0 reads state -> writes ssm_ckpt0 (or state if M==1)
//   m=1 reads ssm_ckpt0 -> writes state (if M==2) or ssm_ckpt1 (if M>2)
//   m=2 reads ssm_ckpt1 -> writes state (if M==3) or ssm_ckpt2 (if M>3)
//   m=3 reads ssm_ckpt2 -> writes state
//   Unused checkpoint pointers may be nullptr.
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
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Fast GPU argmax over logits[0..n-1]; writes winning token index to *out_idx (device ptr)
void launch_argmax(
    const float* logits,
    int32_t* out_idx,
    int n,
    hipStream_t stream = 0);

// ============================================================================
// Pass 2: Fused M=1 Norm/Hadamard -> Q8ActBlock & Static HIP Graph d_pos Ops
// ============================================================================

// Fused RMSNorm(x, weight, eps) -> optional norm_out -> Hadamard(signs * norm) -> Q8ActBlock[D/32]
//   x: [D] float, weight: [D] float, signs: [D] float (or nullptr)
//   norm_out: optional [D] float (pass non-null on DeltaNet layers for ssm_alpha/ssm_beta)
//   q8_out: [D/32] Q8ActBlock
void launch_rmsnorm_hadamard_q8(
    const float* x,
    const float* weight,
    const float* signs,
    float* norm_out,
    Q8ActBlock* q8_out,
    int D,
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Fused Hadamard(signs * x) -> Q8ActBlock[K/32] for M=1 (e.g. after SwiGLU or attn_gated)
void launch_hadamard_q8(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int K,
    hipStream_t stream = 0);

// Fused gdn_v_grouped permute + Hadamard(signs * x) -> Q8ActBlock[K/32] for M=1 (before ssm_out)
void launch_hadamard_gdn_grouped_q8(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int hd, int nk, int rep,
    hipStream_t stream = 0);

// Batch (M >= 1) versions of fused Norm/Hadamard -> interleaved Q8ActBlock[(D/32) * M] ([g * M + m]) for MTP verify
void launch_rmsnorm_hadamard_q8_batch(
    const float* x,
    const float* weight,
    const float* signs,
    float* norm_out,
    Q8ActBlock* q8_out,
    int M, int D,
    float eps = 1e-6f,
    hipStream_t stream = 0);

void launch_hadamard_q8_batch(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int M, int K,
    hipStream_t stream = 0);

void launch_hadamard_gdn_grouped_q8_batch(
    const float* x,
    const float* signs,
    Q8ActBlock* q8_out,
    int M, int hd, int nk, int rep,
    hipStream_t stream = 0);

// MTP blk.64 input fusion: RMSNorm(e, enorm) + RMSNorm(h, hnorm) -> concat[M, 2*D] -> Q8ActBlock[M, 2*D/32]
void launch_mtp_concat_norm_q8(
    const float* e,
    const float* h,
    const float* enorm_w,
    const float* hnorm_w,
    Q8ActBlock* q8_out,
    int M, int D,
    float eps = 1e-6f,
    hipStream_t stream = 0);

// MTP blk.64 RMSNorm -> Q8ActBlock[M, D/32] (no Hadamard, for Q4_0 attn/FFN)
void launch_rmsnorm_q8_batch(
    const float* x,
    const float* weight,
    Q8ActBlock* q8_out,
    int M, int D,
    float eps = 1e-6f,
    hipStream_t stream = 0);

// Static HIP Graph position helpers (device-resident pos counter)
void launch_set_pos(int32_t* d_pos, int32_t val, hipStream_t stream = 0);
void launch_inc_pos(int32_t* d_pos, int32_t delta = 1, hipStream_t stream = 0);

// Static HIP Graph device-pointer pos variants of Full Attention kernels (M=1 or general M)
void launch_q_gate_split_norm_rope_dpos(
    const float* q_gate_in,
    const float* q_norm_w,
    float* Q_out,
    float* gate_out,
    int M, int n_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0,
    int pos_bias = 0);

void launch_k_norm_rope_kv_write_dpos(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint16_t* K_cache,
    uint16_t* V_cache,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0,
    int pos_bias = 0);

void launch_gqa_attention_gated_dpos(
    const float* Q,
    const float* gate,
    const uint16_t* K_cache,
    const uint16_t* V_cache,
    float* out,
    int M, const int32_t* d_pos,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream = 0,
    int pos_bias = 0);

// Pass 5: Q8_0 KV-Cache (group-32 int8 + FP16 scale -> -47% KV RAM & ~1.8x faster long-ctx attention)
void launch_k_norm_rope_kv_write_q8(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    int8_t* K_q8, uint16_t* K_sc,
    int8_t* V_q8, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0);

void launch_k_norm_rope_kv_write_q8_dpos(
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    int8_t* K_q8, uint16_t* K_sc,
    int8_t* V_q8, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0,
    int pos_bias = 0);

void launch_gqa_attention_gated_q8(
    const float* Q,
    const float* gate,
    const int8_t* K_q8, const uint16_t* K_sc,
    const int8_t* V_q8, const uint16_t* V_sc,
    float* out,
    int M, int pos_offset,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream = 0);

void launch_gqa_attention_gated_q8_dpos(
    const float* Q,
    const float* gate,
    const int8_t* K_q8, const uint16_t* K_sc,
    const int8_t* V_q8, const uint16_t* V_sc,
    float* out,
    int M, const int32_t* d_pos,
    int n_head, int n_kv_head, int head_dim,
    float scale,
    hipStream_t stream = 0,
    int pos_bias = 0);

// Pass 6: TurboQuant KV-Cache (FWHT-256 + Rademacher signs + Lloyd-Max centroids)
//   bits = 4 (TQ4): 128 B packed + 2 B FP16 sigma = 130 B/head (3.94x vs FP16, +20.2 dB SNR)
//   bits = 2 (TQ2):  64 B packed + 2 B FP16 sigma =  66 B/head (7.76x vs FP16,  +9.3 dB SNR)
void launch_k_norm_rope_kv_write_tq(
    int bits,
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint8_t* K_tq, uint16_t* K_sc,
    uint8_t* V_tq, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    int pos_offset, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0);

void launch_k_norm_rope_kv_write_tq_dpos(
    int bits,
    const float* K_in,
    const float* V_in,
    const float* k_norm_w,
    uint8_t* K_tq, uint16_t* K_sc,
    uint8_t* V_tq, uint16_t* V_sc,
    int M, int n_kv_head, int head_dim, int rope_dim,
    const int32_t* d_pos, float rope_theta,
    float eps = 1e-6f,
    hipStream_t stream = 0,
    int pos_bias = 0);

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
    hipStream_t stream = 0);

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
    hipStream_t stream = 0,
    int pos_bias = 0);

} // namespace bonsai
