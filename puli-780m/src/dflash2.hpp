#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include "kernels_puli.hpp"
#include "safetensors.hpp"

struct DFlash2Config {
    static constexpr int HIDDEN      = 6656;
    static constexpr int INTER       = 19968;
    static constexpr int NUM_LAYERS  = 5;
    static constexpr int NUM_HEADS   = 32;
    static constexpr int NUM_KV      = 8;
    static constexpr int HEAD_DIM    = 128;
    static constexpr int Q_DIM       = NUM_HEADS * HEAD_DIM; // 4096
    static constexpr int KV_DIM      = NUM_KV * HEAD_DIM;    // 1024
    static constexpr int VOCAB       = 202048;
    static constexpr int SLIDING_WIN = 2048;
    static constexpr int CACHE_CAP   = 2047;                 // sliding_window - 1
    static constexpr int BLOCK_SIZE  = 16;
    static constexpr int MASK_TOKEN  = 201818;
    static constexpr int CONV_K      = 2;
    static constexpr int CONV_G      = 16;
    static constexpr int CONV_GROUPS = HIDDEN / CONV_G;      // 416
    static constexpr int CONV_PROJ_M = 2 * CONV_K * CONV_GROUPS; // 1664
    static constexpr int SEL_RANK    = 256;
    static constexpr int SEL_TOPK    = 16;
    static constexpr int NUM_TAPS    = 5;
    static constexpr int CONCAT_DIM  = NUM_TAPS * HIDDEN;    // 33280
    static constexpr int TAP_LAYERS[NUM_TAPS] = {1, 13, 25, 37, 49};
    static constexpr float RMS_EPS   = 1e-5f;
    static constexpr float ROPE_THETA = 500000.0f;
    static constexpr float OUT_MULT  = 0.19611613513818404f;
    static constexpr float SOFTCAP   = 20.0f;
};

struct DFlashQ4Mat {
    uint8_t* q = nullptr; // [M, K/2]
    __half*  s = nullptr; // [M, K/64]
    int M = 0, K = 0;
};

struct DFlashLayerWeights {
    hip_bfloat16* input_norm = nullptr;
    hip_bfloat16* post_attn_norm = nullptr;

    hip_bfloat16* attn_conv_base = nullptr; // [2, 2, 6656]
    DFlashQ4Mat   attn_conv_proj;           // [1664, 6656]
    hip_bfloat16* mlp_conv_base = nullptr;  // [2, 2, 6656]
    DFlashQ4Mat   mlp_conv_proj;            // [1664, 6656]

    DFlashQ4Mat   q_proj;                   // [4096, 6656]
    DFlashQ4Mat   k_proj;                   // [1024, 6656]
    DFlashQ4Mat   v_proj;                   // [1024, 6656]
    DFlashQ4Mat   o_proj;                   // [6656, 4096]
    hip_bfloat16* q_norm = nullptr;         // [128]
    hip_bfloat16* k_norm = nullptr;         // [128]

    DFlashQ4Mat   gate_proj;                // [19968, 6656]
    DFlashQ4Mat   up_proj;                  // [19968, 6656]
    DFlashQ4Mat   down_proj;                // [6656, 19968]
};

// DFlash-2 HIP kernels
void dflash_quantize_bf16_to_quad4(
    const hip_bfloat16* d_bf16, uint8_t* d_q, __half* d_s,
    int M, int K, hipStream_t stream
);

void dflash_quantize_f32_to_q8_batch(
    const float* d_x, Q8Blk16* d_q8, int K, int B, hipStream_t stream
);

void dflash_grouped_dyn_conv_f32(
    const float* d_x, const float* d_dyn, const hip_bfloat16* d_base,
    float* d_out, int L, int phase, hipStream_t stream
);

void dflash_res_add_f32(
    float* d_x, const float* d_add, int n, hipStream_t stream
);

void dflash_ctx_k_norm_rope_kv_write(
    const float* d_k_in, const float* d_v_in, const hip_bfloat16* d_k_norm,
    __half* d_k_cache, __half* d_v_cache,
    int offset, int S, int cache_cap, float rms_eps, float rope_theta, hipStream_t stream
);

void dflash_prop_qk_norm_rope(
    float* d_q, float* d_k,
    const hip_bfloat16* d_q_norm, const hip_bfloat16* d_k_norm,
    int offset, int L, float rms_eps, float rope_theta, hipStream_t stream
);

void dflash_gqa_attn_block_f32(
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    const float* d_prop_k, const float* d_prop_v, float* d_out,
    int total_ctx, int cache_cap, int sliding_win, int L, hipStream_t stream
);

void dflash_softcap_topk16_f32(
    const float* d_logits, int vocab, int B, float out_mult, float softcap,
    int* d_topk_ids, float* d_topk_vals, hipStream_t stream
);

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load DFlash-2 safetensors, quantize linear layers on GPU to Quad4 (~1.37 GiB)
    bool load(const std::string& draft_dir, hipStream_t stream);

    void reset_cache();

    // Project target hidden states [S, 33280] -> h_ctx [S, 6656] and append K/V to 5-layer cache.
    // S must be 1 <= S <= 16.
    void ingest_context(const float* d_taps_S, int S);

    // Propose `draft_len` (1 <= draft_len <= 15) tokens starting from `anchor_token`.
    // Uses target model's raw embeddings and lm_head (borrowed pointers).
    std::vector<int> propose(
        int anchor_token,
        int draft_len,
        const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
        const uint8_t* d_head_q, const __half* d_head_s, const __half* d_head_d,
        float* d_shared_logits // [16 * VOCAB] borrowed from PuliEngine
    );

    size_t vram_bytes() const { return total_gpu_bytes_; }
    bool is_loaded() const { return loaded_; }

private:
    void* gpu_alloc(size_t nbytes);
    void* gpu_upload(const void* src, size_t nbytes);
    DFlashQ4Mat upload_bf16_as_q4(const std::string& name, int M, int K, hip_bfloat16* d_tmp);
    void linear_q4_batch(const DFlashQ4Mat& mat, const float* d_in, float* d_out, int B);

    bool loaded_ = false;
    hipStream_t stream_ = nullptr;
    size_t total_gpu_bytes_ = 0;
    std::vector<void*> gpu_allocs_;

    // Keep safetensors mmap open for CPU-resident candidate selector codebooks (0 MiB VRAM!)
    SafeTensorsFile st_;
    const uint16_t* h_pred_cb_ = nullptr; // [202048, 256] BF16 in mmap
    const uint16_t* h_succ_cb_ = nullptr; // [202048, 256] BF16 in mmap

    // Weights
    DFlashQ4Mat   fc_;
    hip_bfloat16* d_hidden_norm_ = nullptr;
    hip_bfloat16* d_final_norm_  = nullptr;
    DFlashQ4Mat   sel_hidden_proj_;
    DFlashLayerWeights layers_[DFlash2Config::NUM_LAYERS];

    // 5-layer rotating KV cache [CACHE_CAP=2047, 1024] FP16
    __half* d_k_cache_[DFlash2Config::NUM_LAYERS] = {};
    __half* d_v_cache_[DFlash2Config::NUM_LAYERS] = {};
    int cache_offset_ = 0;

    // Scratch buffers (sized for L <= 16)
    int*     d_in_tokens_ = nullptr; // [16]
    float*   d_h_         = nullptr; // [16, 6656]
    float*   d_h_ctx_     = nullptr; // [16, 6656]
    float*   d_norm_      = nullptr; // [16, 6656]
    float*   d_conv_in_   = nullptr; // [16, 6656]
    float*   d_conv_out_  = nullptr; // [16, 6656]
    float*   d_dyn_       = nullptr; // [16, 1664]
    float*   d_q_         = nullptr; // [16, 4096]
    float*   d_k_         = nullptr; // [16, 1024]
    float*   d_v_         = nullptr; // [16, 1024]
    float*   d_attn_      = nullptr; // [16, 4096]
    float*   d_mgate_     = nullptr; // [16, 19968]
    float*   d_mup_       = nullptr; // [16, 19968]
    float*   d_sel_h_     = nullptr; // [16, 256]
    Q8Blk16* d_q8_        = nullptr; // [16, 33280/16]
    int*     d_topk_ids_  = nullptr; // [16, 16]
    float*   d_topk_vals_ = nullptr; // [16, 16]
};
