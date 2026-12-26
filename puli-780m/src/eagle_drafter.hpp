#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "kernels_puli.hpp"

struct EagleConfig {
    static constexpr int TARGET_DIM  = 6656;
    static constexpr int DRAFT_DIM   = 1024;
    static constexpr int INTER_DIM   = 2816;
    static constexpr int NUM_HEADS   = 8;
    static constexpr int NUM_KV      = 2;
    static constexpr int HEAD_DIM    = 128;
    static constexpr int Q_DIM       = NUM_HEADS * HEAD_DIM; // 1024
    static constexpr int KV_DIM      = NUM_KV * HEAD_DIM;    // 256
    static constexpr int SHORT_VOCAB = 32768;
    static constexpr int FULL_VOCAB  = 202048;
    static constexpr int CACHE_CAP   = 2048;
    static constexpr float RMS_EPS   = 1e-5f;
    static constexpr float ROPE_THETA = 500000.0f;
};

struct EagleQ4Mat {
    uint8_t* q = nullptr; // [M, K/2]
    __half*  s = nullptr; // [M, K/64]
    int M = 0, K = 0;
};

// Lightweight HIP kernels for PuliMiniEagle (1-layer D=1024 GQA 8:2)
void eagle_rmsnorm_fp16w_f32(
    const float* d_in, const __half* d_w, float* d_out, int dim, float eps, hipStream_t stream
);

void eagle_concat_h_emb_f32(
    const float* d_h, const __half* d_emb_table, int short_tok, float* d_out_2d, int dim, hipStream_t stream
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

class EagleDrafter {
public:
    EagleDrafter() = default;
    ~EagleDrafter();

    EagleDrafter(const EagleDrafter&) = delete;
    EagleDrafter& operator=(const EagleDrafter&) = delete;

    // Load PULIEAG1 binary (~92 MiB GPU VRAM)
    bool load(const std::string& path, hipStream_t stream);
    void reset_cache();

    // Advance draft KV cache by 1 accepted step using target's post-final-norm hidden state [6656]
    // and the sampled token id `tok_full`, then propose `draft_len` tokens (1..8) in ~3 ms!
    std::vector<int> propose(const float* d_target_norm_h, int tok_full, int draft_len);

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

    std::vector<int32_t> short_to_full_;
    std::vector<int32_t> full_to_short_;

    __half* d_emb_short_  = nullptr;
    __half* d_norm1_w_    = nullptr;
    __half* d_norm2_w_    = nullptr;
    __half* d_final_nw_   = nullptr;
    __half* d_q_norm_w_   = nullptr;
    __half* d_k_norm_w_   = nullptr;

    EagleQ4Mat fc_h_;
    EagleQ4Mat fc_fuse_;
    EagleQ4Mat q_proj_;
    EagleQ4Mat k_proj_;
    EagleQ4Mat v_proj_;
    EagleQ4Mat o_proj_;
    EagleQ4Mat gate_proj_;
    EagleQ4Mat up_proj_;
    EagleQ4Mat down_proj_;
    EagleQ4Mat head_short_;

    // 1-layer rotating KV cache [CACHE_CAP=2048, 256] FP16 (2 MiB total)
    __half* d_k_cache_ = nullptr;
    __half* d_v_cache_ = nullptr;
    int pos_ = 0;

    // Tiny scratch buffers (< 1 MiB)
    float*   d_hproj_   = nullptr; // [1024]
    float*   d_fuse_in_ = nullptr; // [2048]
    float*   d_x_       = nullptr; // [1024]
    float*   d_norm_    = nullptr; // [1024]
    float*   d_q_       = nullptr; // [1024]
    float*   d_k_       = nullptr; // [256]
    float*   d_v_       = nullptr; // [256]
    float*   d_attn_    = nullptr; // [1024]
    float*   d_branch_  = nullptr; // [1024]
    float*   d_mgate_   = nullptr; // [2816]
    float*   d_mup_     = nullptr; // [2816]
    float*   d_logits_  = nullptr; // [32768]
    Q8Blk16* d_q8_      = nullptr; // [6656/16]
    float*   d_am_vals_ = nullptr; // [PULI_SAMPLE_BLOCKS * 64]
    int*     d_am_ids_  = nullptr;
    int*     d_argmax_  = nullptr;
};
