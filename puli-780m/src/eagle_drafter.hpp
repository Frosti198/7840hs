#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "kernels_puli.hpp"

struct EagleConfig {
    static constexpr int TARGET_DIM = 6656;
    static constexpr int DRAFT_DIM  = 1024;
    static constexpr int INTER_DIM  = 2816;
    static constexpr int NUM_HEADS  = 8;
    static constexpr int NUM_KV     = 2;
    static constexpr int HEAD_DIM   = 128;
    static constexpr int Q_DIM      = NUM_HEADS * HEAD_DIM; // 1024
    static constexpr int KV_DIM     = NUM_KV * HEAD_DIM;    // 256
    static constexpr int FULL_VOCAB = 202048;
    static constexpr int CACHE_CAP  = 2048;
    static constexpr float RMS_EPS    = 1e-5f;
    static constexpr float ROPE_THETA = 500000.0f;
};

struct EagleQ4Mat {
    uint8_t* q = nullptr; // [M, K/2]
    __half*  s = nullptr; // [M, K/64]
    int M = 0, K = 0;
};

// Lightweight HIP kernels for PuliEagleV2 (1-layer D=1024 GQA 8:2)
void eagle_rmsnorm_fp16w_f32(
    const float* d_in, const __half* d_w, float* d_out, int dim, float eps, hipStream_t stream
);

void eagle_qk_norm_rope_kv_write_f32(
    float* d_q, float* d_k, const float* d_v,
    const __half* d_q_norm, const __half* d_k_norm,
    __half* d_k_cache, __half* d_v_cache,
    int pos, int cache_cap, float rms_eps, float rope_theta, hipStream_t stream
);

void eagle_gqa_attn_decode_f32(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    float* d_out, int total_len, int cache_cap, hipStream_t stream
);

void eagle_res_add_f32(float* d_x, const float* d_add, int n, hipStream_t stream);

// Top-2 argmax + softcapped logit margin (top1 - top2) for zero-waste confidence gating!
void eagle_argmax_margin_f32(
    const float* d_logits, int n, float out_mult, float softcap,
    float* d_s1, int* d_i1, float* d_s2,
    int* d_out_id, float* d_out_margin, hipStream_t stream
);

class EagleDrafter {
public:
    EagleDrafter() = default;
    ~EagleDrafter();

    EagleDrafter(const EagleDrafter&) = delete;
    EagleDrafter& operator=(const EagleDrafter&) = delete;

    // Load PULIEAG2 binary (~19 MiB GPU VRAM, reuses Puli's frozen embed_tokens & lm_head!)
    bool load(const std::string& path, hipStream_t stream);
    void reset_cache();

    // Lightweight KV-only ingest for prompt context & accepted tokens (~0.12 ms/tok, skips attn/MLP/lm_head!)
    void ingest_step(
        const float* d_target_norm_h,
        int tok_full,
        const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d
    );

    // Propose `draft_len` tokens (1..8) using Puli's own frozen embedding & indexed lm_head (~1.5 ms/tok!)
    // Confidence-gated: skips drafting if softcapped (top1 - top2) logit margin < min_margin!
    std::vector<int> propose(
        const float* d_target_norm_h,
        int tok_full,
        int draft_len,
        const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
        const uint8_t* d_head_q, const __half* d_head_s, const __half* d_head_d,
        float min_margin = 1.5f
    );

    // Roll back draft KV cache to `saved_pos` after rejection (never advance past valid written pos_)
    void rewind(int new_pos) { pos_ = (new_pos < 0) ? 0 : ((new_pos > pos_) ? pos_ : new_pos); }
    int  pos() const { return pos_; }

    bool   is_loaded()  const { return loaded_; }
    size_t vram_bytes() const { return total_gpu_bytes_; }

private:
    void* gpu_alloc(size_t nbytes);
    void* gpu_upload(const void* src, size_t nbytes);
    EagleQ4Mat read_q4(FILE* f, int M, int K);
    __half*    read_fp16(FILE* f, size_t count);
    void linear_q4(const EagleQ4Mat& mat, const float* d_in, float* d_out);

    bool loaded_ = false;
    hipStream_t stream_ = nullptr;
    size_t total_gpu_bytes_ = 0;
    std::vector<void*> gpu_allocs_;

    int short_vocab_ = 0;
    std::vector<int32_t> short_to_full_;
    int32_t* d_short_to_full_ = nullptr;

    __half* d_norm1_w_    = nullptr;
    __half* d_norm2_w_    = nullptr;
    __half* d_final_nw_   = nullptr;
    __half* d_q_norm_w_   = nullptr;
    __half* d_k_norm_w_   = nullptr;

    EagleQ4Mat fc_h_;       // [1024, 6656]
    EagleQ4Mat fc_e_;       // [1024, 6656]
    EagleQ4Mat q_proj_;     // [1024, 1024]
    EagleQ4Mat k_proj_;     // [256,  1024]
    EagleQ4Mat v_proj_;     // [256,  1024]
    EagleQ4Mat o_proj_;     // [1024, 1024]
    EagleQ4Mat gate_proj_;  // [2816, 1024]
    EagleQ4Mat up_proj_;    // [2816, 1024]
    EagleQ4Mat down_proj_;  // [1024, 2816]
    EagleQ4Mat fc_out_;     // [6656, 1024]

    // 1-layer rotating KV cache [CACHE_CAP=2048, 256] FP16 (2 MiB total)
    __half* d_k_cache_ = nullptr;
    __half* d_v_cache_ = nullptr;
    int pos_ = 0;

    // Tiny scratch buffers (< 1 MiB)
    int*     d_tok_id_  = nullptr; // [1]
    float*   d_emb_vec_ = nullptr; // [6656]
    float*   d_h_hat_   = nullptr; // [6656]
    float*   d_hproj_   = nullptr; // [1024]
    float*   d_x_       = nullptr; // [1024]
    float*   d_norm_    = nullptr; // [1024]
    float*   d_q_       = nullptr; // [1024]
    float*   d_k_       = nullptr; // [256]
    float*   d_v_       = nullptr; // [256]
    float*   d_attn_    = nullptr; // [1024]
    float*   d_branch_  = nullptr; // [1024]
    float*   d_mgate_   = nullptr; // [2816]
    float*   d_mup_     = nullptr; // [2816]
    float*   d_logits_  = nullptr; // [short_vocab_]
    Q8Blk16* d_q8_      = nullptr; // [6656/16]
    float*   d_am_vals_   = nullptr; // [PULI_SAMPLE_BLOCKS]
    float*   d_am_vals2_  = nullptr; // [PULI_SAMPLE_BLOCKS]
    int*     d_am_ids_    = nullptr; // [PULI_SAMPLE_BLOCKS]
    int*     d_argmax_    = nullptr; // [1]
    float*   d_margin_    = nullptr; // [1]
};
