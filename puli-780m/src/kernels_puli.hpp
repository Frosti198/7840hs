#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

// 16-element int8 quantized activation block (matches 16-element gain block!)
// 24 bytes per 16 elements -> 10 KiB for K=6656, 30 KiB for K=19968 (fits in 64 KiB RDNA3 LDS!)
struct alignas(8) Q8Blk16 {
    int32_t q[4];   // 16 signed int8 values in bit-interleaved layout matching q2
    float   d;      // dequant scale (amax / 127.0f)
    int32_t isum;   // sum of all 16 int8 values (for exact {0,1,2} -> {-1,0,+1} bias correction)
};

// Pass 10: 128-element int8 quantized activation block for prefill WMMA16 (Hadamard-rotated!)
// 132 bytes per 128 elements (31% smaller than 8 x Q8Blk16 = 192 B, reuses d_q8_!)
struct alignas(4) Q8Blk128 {
    int32_t q[32];  // 8 sub-blocks x 4 int32 (128 signed int8 values)
    float   d;      // dequant scale (amax / 127.0f)
};

// 28-byte aligned 5-trit + embedded gain block for 128 weights (-1.22 GiB VRAM!)
// w[0..3]: 80 trits (sub 0..4), w[4..5]: 40 trits (80..119), w[6]: lo16=8 trits (120..127) | hi16=g16
struct PuliBlk128 {
    uint32_t w[7];
};

// Initialize constant LUT tables on GPU
void puli_init_luts();

// One-time GPU repack: 5-trit/byte q5 + g -> 28-byte PuliBlk128[M * (K/128)]
void puli_repack_ternary_5toblk128(
    const uint8_t* d_q5,
    const uint8_t* d_g,
    PuliBlk128*    d_blk,
    int M, int K,
    hipStream_t stream
);

// Embedding lookup + 3-bit unpack + rot(d) + RMSNorm (eps=1e-5) -> fp32 hidden[6656]
void puli_embed_token_f32(
    const uint8_t* d_emb_q,
    const __half*  d_emb_s,
    const __half*  d_emb_d,
    const int*     d_token_ptr,
    float* d_out,
    float rms_eps,
    hipStream_t stream
);

// Centered RMSNorm: out = (x * rsqrt(mean(x^2) + eps)) * (1.0 + w_bf16)
void puli_centered_rmsnorm_f32(
    const float* d_in,
    const hip_bfloat16* d_w,
    float* d_out,
    int dim,
    float eps,
    hipStream_t stream
);

// Standard RMSNorm: out = (x * rsqrt(mean(x^2) + eps)) * w_bf16
void puli_rmsnorm_f32(
    const float* d_in,
    const hip_bfloat16* d_w,
    float* d_out,
    int dim,
    float eps,
    hipStream_t stream
);

// Fused Centered RMSNorm + Residual Add: x = x + centered_rmsnorm(branch, w, eps)
void puli_centered_rmsnorm_res_add_f32(
    float* d_x,
    const float* d_branch,
    const hip_bfloat16* d_w,
    int dim,
    float eps,
    hipStream_t stream
);

// Fused Centered RMSNorm + Residual Add + Next Centered RMSNorm (saves 103 launches/token!)
void puli_res_add_and_next_rmsnorm_f32(
    float* d_x,
    const float* d_branch,
    const hip_bfloat16* d_w_post,
    const hip_bfloat16* d_w_next,
    float* d_norm_out,
    int dim,
    float post_eps,
    float next_eps,
    hipStream_t stream
);

void puli_res_add_and_next_rmsnorm_batch_f32(
    float* d_x,
    const float* d_branch,
    const hip_bfloat16* d_w_post,
    const hip_bfloat16* d_w_next,
    float* d_norm_out,
    int dim,
    int B,
    float post_eps,
    float next_eps,
    hipStream_t stream
);

// Fused x_rot = FWHT_512(x * d_f16) -> fp32 (for quad4/int8)
void puli_mul_fwht512_f32(
    const float* d_x,
    const __half* d_d,
    float* d_out,
    int dim,
    hipStream_t stream
);

// Fused x_rot = FWHT_512(x * d_f16) -> Q8Blk16[dim/16] (Pass 13: 8-warp parallel quant)
void puli_mul_fwht512_q8(
    const float* d_x,
    const __half* d_d,
    Q8Blk16* d_q8_out,
    int dim,
    hipStream_t stream
);

// Pass 13: Fused multi-projection B=1 FWHT+Q8 (eliminates 208 launches/tok & 13-block CU tail!)
void puli_mul_fwht512_q8_x4(
    const float* d_x,
    const __half* d_d0, const __half* d_d1, const __half* d_d2, const __half* d_d3,
    Q8Blk16* d_q8_out, // [4 * (dim/16)] contiguous slices
    int dim,
    hipStream_t stream
);

void puli_mul_fwht512_q8_x2(
    const float* d_x,
    const __half* d_d0, const __half* d_d1,
    Q8Blk16* d_q8_out, // [2 * (dim/16)] contiguous slices
    int dim,
    hipStream_t stream
);

// Ultra-fast RDNA 3 sudot4 Ternary GEMV (5-trit PuliBlk128, 0-LDS, 2 rows/warp)
void puli_gemv_ternary_sdot4(
    const PuliBlk128* d_blk,
    const uint8_t*    d_s,
    const __half*     d_r,
    const Q8Blk16*    d_x_q8,
    float*            d_y,
    int M, int K,
    hipStream_t stream
);

// Fused Ternary GEMV + SiLU(gate) * up -> writes directly to d_gate_inout (saves 52 kernel launches!)
void puli_gemv_ternary_sdot4_silu_mul(
    const PuliBlk128* d_blk,
    const uint8_t*    d_s,
    const __half*     d_r,
    const Q8Blk16*    d_x_q8,
    float*            d_gate_inout,
    int M, int K,
    hipStream_t stream
);

// Ultra-fast RDNA 3 sudot4 4-bit Quad GEMV (0-LDS, 2 rows/warp): y[M] = W_quad4 @ x_q8
void puli_gemv_quad4_sdot4(
    const uint8_t* d_q,          // [M, K/2]  U8
    const __half*  d_s,          // [M, K/64] F16
    const Q8Blk16* d_x_q8,       // [K/16]    quantized rotated activations
    float*         d_y,          // [M]       F32
    int M, int K,
    hipStream_t stream
);

// Pass 21: Indexed-row Quad4 GEMV directly over Puli's frozen lm_head (0 extra weight VRAM!)
void puli_gemv_quad4_sdot4_indexed(
    const uint8_t* d_q,          // [V_full, K/2]  U8 (Puli head_.q)
    const __half*  d_s,          // [V_full, K/64] F16 (Puli head_.s)
    const int32_t* d_row_ids,    // [M_short]      row indices into V_full
    const Q8Blk16* d_x_q8,       // [K/16]         quantized rotated activations
    float*         d_y,          // [M_short]      F32
    int M_short, int K,
    hipStream_t stream
);

// Int8 GEMV via RDNA 3 sudot4 (protected v_proj layers)
void puli_gemv_int8_sdot4(
    const int8_t*  d_q,          // [M, K]    I8
    const __half*  d_s,          // [M, K/64] F16
    const Q8Blk16* d_x_q8,       // [K/16]    quantized rotated activations
    float*         d_y,          // [M]       F32
    int M, int K,
    hipStream_t stream
);

// QK-Norm (no weight) + q_scale(3.87) + conditional NeoX RoPE + write K,V to cache
// If d_h2o_scores != nullptr and pos >= cache_cap, evicts lowest-score non-sink slot (O(1) H2O!)
void puli_qk_norm_rope_kv_write(
    float* d_q,
    float* d_k,
    const float* d_v,
    __half* d_k_cache,
    __half* d_v_cache,
    float* d_h2o_scores,         // [cache_cap] or nullptr for standard ring/linear
    const int* d_pos_ptr,
    int cache_cap,
    int use_rope,
    float qk_scale,
    float rms_eps,
    hipStream_t stream
);

// GQA 32:2 Attention Decode + Sigmoid Gate multiply (Pass 11: 16-Q-Head Split-K=12 FlashDecoding -> 24 blocks = 2/CU!)
static constexpr int PULI_ATTN_SPLITS = 12;

void puli_gqa_attn_decode_gated(
    const float*  d_q,
    const __half* d_k_cache,
    const __half* d_v_cache,
    float*        d_h2o_scores,  // [cache_cap] or nullptr
    const float*  d_gate,
    float*        d_out,
    float*        d_split_o,     // [32 * PULI_ATTN_SPLITS * 128]
    float*        d_split_ml,    // [32 * PULI_ATTN_SPLITS * 2] (m, l pairs)
    const int*    d_pos_ptr,
    int           cache_cap,
    int           sliding_win,
    hipStream_t   stream
);

// Fused SiLU(gate) * up
void puli_silu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int dim,
    hipStream_t stream
);

// Argmax over vocab logits -> writes best token id to d_argmax[0] (Pass 14: 12-block all-CU reduction!)
void puli_argmax_f32(
    const float* d_logits,
    int vocab_size,
    int* d_argmax,
    float* d_stage_vals,
    int*   d_stage_ids,
    hipStream_t stream
);

// Pass 11: GPU Top-K / Top-P Sampling with Puli softcap (eliminates 808 KB D2H + CPU partial_sort!)
static constexpr int PULI_SAMPLE_BLOCKS = 12;
static constexpr int PULI_SAMPLE_MAX_K  = 64;

void puli_sample_topk_topp_f32(
    const float* d_logits,
    int vocab_size,
    int top_k,
    float temperature,
    float top_p,
    float out_mult,
    float softcap,
    float rand_u,
    float* d_stage_vals,  // [PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K]
    int*   d_stage_ids,   // [PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K]
    int*   d_out_tok,     // [1]
    hipStream_t stream
);

// Pass 13: Extract softcapped top-K for B logit rows (for exact Leviathan rejection sampling on temp>0)
void puli_extract_topk_batch_f32(
    const float* d_logits,
    int vocab_size,
    int B,
    int top_k,
    float out_mult,
    float softcap,
    float* d_stage_vals,  // [PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K]
    int*   d_stage_ids,   // [PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K]
    float* d_out_vals,    // [B * top_k] (already softcapped!)
    int*   d_out_ids,     // [B * top_k]
    hipStream_t stream
);

// Pass 14: Per-Head Symmetric INT8 KV Cache kernels (1.97x less VRAM & 2x less KV BW -> 32K-64K ctx!)
void puli_qk_norm_rope_kv_write_i8(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache, int8_t* d_v_cache,
    __half* d_k_scale, __half* d_v_scale,
    const int* d_pos_ptr, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream
);

void puli_gqa_attn_decode_gated_i8(
    const float*  d_q,
    const int8_t* d_k_cache, const int8_t* d_v_cache,
    const __half* d_k_scale, const __half* d_v_scale,
    const float*  d_gate, float* d_out,
    float* d_split_o, float* d_split_ml,
    const int* d_pos_ptr, int cache_cap, int sliding_win, hipStream_t stream
);

void puli_qk_norm_rope_kv_write_batch_i8(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache, int8_t* d_v_cache,
    __half* d_k_scale, __half* d_v_scale,
    int pos_base, int B, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream,
    const int* d_pos_ptr = nullptr
);

void puli_gqa_attn_causal_batch_gated_i8(
    const float*  d_q,
    const int8_t* d_k_cache, const int8_t* d_v_cache,
    const __half* d_k_scale, const __half* d_v_scale,
    const float*  d_gate, float* d_out,
    int pos_base, int B, int cache_cap, int sliding_win, hipStream_t stream,
    const int* d_pos_ptr = nullptr
);

// =============================================================================
// Pass 4-14: Batched kernels (1 <= B <= 128) for 4x2 WMMA128 Prefill & Verify
// =============================================================================
static constexpr int PULI_MAX_BATCH = 128;

void puli_embed_tokens_batch_f32(
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const int* d_tokens, int B, float* d_out, float rms_eps, hipStream_t stream
);

void puli_embed_tokens_batch_raw_f32(
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const int* d_tokens, int B, float* d_out, hipStream_t stream
);

void puli_centered_rmsnorm_batch_f32(
    const float* d_in, const hip_bfloat16* d_w, float* d_out, int dim, int B, float eps, hipStream_t stream
);

void puli_rmsnorm_batch_f32(
    const float* d_in, const hip_bfloat16* d_w, float* d_out, int dim, int B, float eps, hipStream_t stream
);

void puli_centered_rmsnorm_res_add_batch_f32(
    float* d_x, const float* d_branch, const hip_bfloat16* d_w, int dim, int B, float eps, hipStream_t stream
);

void puli_mul_fwht512_q8_batch(
    const float* d_x, const __half* d_d, Q8Blk16* d_q8_out, int dim, int B, hipStream_t stream, bool col_major = false
);

// Pass 10: Fused FWHT-512 -> Q8Blk128[n_blk128][B] col-major for 8-step int32 WMMA prefill!
void puli_mul_fwht512_q8_128_batch(
    const float* d_x, const __half* d_d, Q8Blk128* d_q8_out, int dim, int B, hipStream_t stream
);

void puli_mul_fwht512_q8_128_batch_x2(
    const float* d_x, const __half* d_d0, const __half* d_d1,
    Q8Blk128* d_q8_out0, Q8Blk128* d_q8_out1, int dim, int B, hipStream_t stream
);

void puli_gemm_ternary_wmma128_batch(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk128* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
);

void puli_gemm_ternary_wmma128_batch_silu_mul(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk128* d_x_q8, float* d_gate_inout, int M, int K, int B, hipStream_t stream
);

void puli_mul_fwht512_f32_batch(
    const float* d_x, const __half* d_d, float* d_out, int dim, int B, hipStream_t stream
);

// Read 5.46 GB PuliBlk128 weights ONCE for all B tokens!
void puli_gemm_ternary_sdot4_batch(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_y, int M, int K, int B, hipStream_t stream
);

// Fused Batched Ternary GEMM + SiLU(gate) * up -> writes directly to d_gate_inout
void puli_gemm_ternary_sdot4_batch_silu_mul(
    const PuliBlk128* d_blk, const uint8_t* d_s, const __half* d_r,
    const Q8Blk16* d_x_q8, float* d_gate_inout, int M, int K, int B, hipStream_t stream
);

void puli_gemm_quad4_sdot4_batch(
    const uint8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8,
    float* d_y, int M, int K, int B, hipStream_t stream
);

void puli_gemm_int8_sdot4_batch(
    const int8_t* d_q, const __half* d_s, const Q8Blk16* d_x_q8,
    float* d_y, int M, int K, int B, hipStream_t stream
);

void puli_qk_norm_rope_kv_write_batch(
    float* d_q, float* d_k, const float* d_v,
    __half* d_k_cache, __half* d_v_cache, float* d_h2o_scores,
    int pos_base, int B, int cache_cap, int use_rope,
    float qk_scale, float rms_eps, hipStream_t stream,
    const int* d_pos_ptr = nullptr
);

void puli_gqa_attn_causal_batch_gated(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_h2o_scores, const float* d_gate, float* d_out,
    int pos_base, int B, int cache_cap, int sliding_win, hipStream_t stream,
    const int* d_pos_ptr = nullptr
);

void puli_argmax_batch_f32(
    const float* d_logits, int vocab_size, int B, int* d_argmax, hipStream_t stream
);
