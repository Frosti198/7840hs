#pragma once

#include "gguf.hpp"
#include "kernels.hpp"
#include "model_meta.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace bonsai {

struct SamplingParams {
    float    temp  = 0.0f;   // <= 0.0f -> greedy argmax on GPU
    int32_t  top_k = 40;
    float    top_p = 0.95f;
    float    min_p = 0.05f;
    uint64_t seed  = 42;
};

enum class WeightAllocMode {
    ZeroCopy,    // Default: hipHostRegister on mmap (96.8 GB/s, 99% of hipMalloc, 0 RAM dup)
    DeviceAlloc  // hipMalloc arena + MADV_DONTNEED
};

enum class KvCacheMode : uint32_t {
    FP16 = 0,
    Q8_0 = 1,
    TQ4  = 2, // TurboQuant 4-bit (FWHT-256 + 16 Lloyd-Max centroids, 130 B/head, 3.94x vs FP16)
    TQ2  = 3  // TurboQuant 2-bit (FWHT-256 +  4 Lloyd-Max centroids,  66 B/head, 7.76x vs FP16)
};

struct EngineConfig {
    int32_t         max_ctx       = 2048;
    int32_t         prefill_chunk = 256;
    WeightAllocMode alloc_mode    = WeightAllocMode::ZeroCopy;
    bool            use_graph     = true;
    bool            enable_mtp    = true;
    bool            enable_ngram  = true;
    KvCacheMode     kv_mode       = KvCacheMode::TQ4;
    int32_t         mtp_max_draft = 3; // max chained draft tokens (1..3)
    bool            verbose       = false;
};

class Engine {
public:
    Engine() = default;
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Load trunk weights onto GPU (zero-copy hipHostRegister on mmap by default,
    // or single hipMalloc arena + MADV_DONTNEED).
    // Caller must keep `gguf` alive for the lifetime of `Engine`.
    bool init(const GgufFile& gguf, const EngineConfig& cfg, std::string* err = nullptr);
    void release();

    // Reset KV cache, GDN recurrent states, conv1d states, and device pos counter.
    void reset_state();

    struct StateSnapshot {
        int32_t               pos     = 0;
        KvCacheMode           kv_mode = KvCacheMode::FP16;
        std::vector<int32_t>  tokens;
        std::vector<uint16_t> k_cache;
        std::vector<uint16_t> v_cache;
        std::vector<int8_t>   k_q8;
        std::vector<uint16_t> k_sc;
        std::vector<int8_t>   v_q8;
        std::vector<uint16_t> v_sc;
        std::vector<float>    ssm_state;
        std::vector<float>    conv_state;
        std::vector<uint16_t> mtp_k_cache;
        std::vector<uint16_t> mtp_v_cache;
        std::vector<int8_t>   mtp_k_q8;
        std::vector<uint16_t> mtp_k_sc;
        std::vector<int8_t>   mtp_v_q8;
        std::vector<uint16_t> mtp_v_sc;
        std::vector<float>    h_last;
    };

    // Save/restore active KV [0..pos) + GDN/conv state to host RAM (~10 ms)
    bool save_snapshot(StateSnapshot& snap, const std::vector<int32_t>& tokens);
    bool restore_snapshot(const StateSnapshot& snap);

    // Persistent NVMe snapshot serialization (atomic write via .tmp + rename)
    static bool save_snapshot_file(const StateSnapshot& snap, const std::string& path, uint64_t model_sig);
    static bool load_snapshot_file(StateSnapshot& snap, const std::string& path, uint64_t model_sig);

    // Run forward pass for a batch of tokens starting at current position `pos_`.
    // M == 1 uses fused sdot4 + static hipGraphExec_t decode path.
    // M > 1 uses fused INT8 WMMA prefill path (chunked by prefill_chunk_).
    bool forward(const int32_t* token_ids, int32_t n_tokens, std::string* err = nullptr);

    // Sample the next token from the current `d_logits_` / `d_argmax_` buffer.
    int32_t sample(const SamplingParams& params, std::mt19937_64& rng);

    // Lossless MTP speculative decode step (blk.64 draft + multi-col sdot4 verify):
    //   last_tok: the already-emitted token to feed at current pos_
    //   draft_k:  number of draft tokens to propose (1..3)
    //   out_tokens: receives 1..(draft_k+1) verified next tokens
    bool mtp_step(int32_t last_tok, int32_t draft_k,
                  const SamplingParams& params, std::mt19937_64& rng,
                  std::vector<int32_t>& out_tokens,
                  int32_t& out_drafted, int32_t& out_accepted,
                  std::string* err = nullptr);

    int32_t pos() const noexcept { return pos_; }
    int32_t max_ctx() const noexcept { return max_ctx_; }
    const ModelMeta& meta() const noexcept { return meta_; }
    bool using_zero_copy() const noexcept { return zero_copy_registered_; }
    bool using_graph() const noexcept { return decode_graph_exec_[0] != nullptr; }
    bool has_mtp() const noexcept { return has_mtp_; }
    uint64_t model_sig() const noexcept { return model_sig_; }
    size_t weight_bytes() const noexcept { return total_weight_bytes_; }

private:
    struct LayerWeights {
        bool is_recurrent = false;
        int  fa_idx       = -1; // 0..15 for full-attention layers
        int  gdn_idx      = -1; // 0..47 for Gated DeltaNet layers

        // Shared norms (F32)
        const float* attn_norm           = nullptr;
        const float* post_attention_norm = nullptr;

        // Full attention (PTQ1_0 + F32 norms)
        const block_ptq1_0* attn_q      = nullptr;
        const block_ptq1_0* attn_k      = nullptr;
        const block_ptq1_0* attn_v      = nullptr;
        const block_ptq1_0* attn_output = nullptr;
        const float*        attn_q_norm = nullptr;
        const float*        attn_k_norm = nullptr;
        bool attn_q_hadamard      = false;
        bool attn_output_hadamard = false;

        // Gated DeltaNet (PTQ1_0 + F32)
        const block_ptq1_0* attn_qkv    = nullptr;
        const block_ptq1_0* attn_gate   = nullptr;
        const float*        ssm_alpha   = nullptr;
        const float*        ssm_beta    = nullptr;
        const float*        ssm_dt_bias = nullptr;
        const float*        ssm_a       = nullptr;
        const float*        ssm_conv1d  = nullptr;
        const float*        ssm_norm    = nullptr;
        const block_ptq1_0* ssm_out     = nullptr;
        bool attn_qkv_hadamard   = false;
        bool ssm_out_hadamard    = false;
        bool ssm_out_gdn_grouped = false;

        // SwiGLU FFN (PTQ1_0)
        const block_ptq1_0* ffn_gate = nullptr;
        const block_ptq1_0* ffn_up   = nullptr;
        const block_ptq1_0* ffn_down = nullptr;
        bool ffn_gate_hadamard = false;
        bool ffn_down_hadamard = false;
    };

    bool forward_chunk(const int32_t* token_ids, int32_t M, bool compute_logits, std::string* err);
    bool forward_decode_one(int32_t token_id, std::string* err);
    bool forward_verify_batch(const int32_t* token_ids, int32_t M, std::string* err);
    int32_t mtp_draft_one(int32_t tok_id, const float* d_h_in, float* d_h_out, int32_t mtp_pos);
    void mtp_kv_fill(const int32_t* next_tokens, const float* d_h_seq, int32_t count, int32_t start_pos);
    bool try_ngram_draft(int32_t last_tok, int32_t& out_draft) const;
    int32_t sample_from_slot(int32_t slot, const SamplingParams& params, std::mt19937_64& rng);
    void emit_decode_step_kernels(int buf_idx);
    void emit_verify_batch_kernels(int32_t M, int buf_idx);
    void emit_draft_one_kernels();
    float* active_ssm_state() const noexcept { return (ssm_buf_idx_ && d_ssm_ckpt_[0]) ? d_ssm_ckpt_[0] : d_ssm_state_; }
    float* active_conv_state() const noexcept { return (ssm_buf_idx_ && d_conv_ckpt_[0]) ? d_conv_ckpt_[0] : d_conv_state_; }
    const float* signs_dev(int32_t width) const noexcept;

    struct MtpWeights {
        const block_q4_0* eh_proj          = nullptr;
        const float*      enorm            = nullptr;
        const float*      hnorm            = nullptr;
        const float*      shared_head_norm = nullptr;
        const float*      attn_norm        = nullptr;
        const float*      post_attn_norm   = nullptr;
        const block_q4_0* attn_q           = nullptr;
        const block_q4_0* attn_k           = nullptr;
        const block_q4_0* attn_v           = nullptr;
        const block_q4_0* attn_output      = nullptr;
        const float*      attn_q_norm      = nullptr;
        const float*      attn_k_norm      = nullptr;
        const block_q4_0* ffn_gate         = nullptr;
        const block_q4_0* ffn_up           = nullptr;
        const block_q4_0* ffn_down         = nullptr;
    };

    ModelMeta meta_;
    int32_t   max_ctx_       = 2048;
    int32_t   prefill_chunk_ = 256;
    int32_t   pos_           = 0;
    int32_t   n_fa_layers_   = 0;
    int32_t   n_gdn_layers_  = 0;
    bool      use_graph_     = true;
    bool      has_mtp_       = false;
    bool      enable_ngram_  = true;
    KvCacheMode kv_mode_     = KvCacheMode::TQ4;
    int32_t   mtp_max_draft_ = 3;
    bool      verbose_       = false;
    uint64_t  model_sig_     = 0;
    MtpWeights mtp_;

    int            ssm_buf_idx_             = 0;
    hipStream_t    stream_                  = nullptr;
    hipGraphExec_t decode_graph_exec_[2]    = {nullptr, nullptr};
    hipGraphExec_t verify_m2_graph_exec_[2] = {nullptr, nullptr};
    hipGraphExec_t draft_graph_exec_        = nullptr;

    // Weight backing storage: either hipHostRegister on mmap or a single hipMalloc arena
    bool        zero_copy_registered_ = false;
    void*       registered_host_ptr_  = nullptr;
    void*       weight_arena_dev_     = nullptr;
    size_t      total_weight_bytes_   = 0;

    // Global weights
    const block_ptq1_0* w_tok_embd_    = nullptr;
    const float*        w_output_norm_ = nullptr;
    const block_ptq1_0* w_output_      = nullptr;
    bool tok_embd_hadamard_inv_ = false;
    bool output_hadamard_       = false;

    std::vector<LayerWeights> layers_;

    // Prism Hadamard signs on device (keyed by width: 5120, 6144, 17408)
    std::unordered_map<int32_t, float*> d_signs_;

    // Persistent sequence state (KV cache FP16 or Q8_0 + GDN recurrent state + Conv1D state + device pos)
    uint16_t* d_k_cache_     = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim] FP16
    uint16_t* d_v_cache_     = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim] FP16
    int8_t*   d_k_cache_q8_  = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim] Q8_0
    uint16_t* d_k_scale_q8_  = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim/32] FP16
    int8_t*   d_v_cache_q8_  = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim] Q8_0
    uint16_t* d_v_scale_q8_  = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim/32] FP16
    float*    d_ssm_state_   = nullptr; // [n_gdn, num_v_heads, hd, hd] FP32
    float*    d_conv_state_  = nullptr; // [n_gdn, conv_kernel - 1, conv_dim] FP32
    int32_t*  d_pos_         = nullptr; // [1] device-resident sequence position for HIP Graph

    // MTP blk.64 state + GDN rollback checkpoints (allocated only when has_mtp_)
    uint16_t* d_mtp_k_cache_    = nullptr; // [max_ctx, n_head_kv, head_dim] FP16
    uint16_t* d_mtp_v_cache_    = nullptr; // [max_ctx, n_head_kv, head_dim] FP16
    int8_t*   d_mtp_k_cache_q8_ = nullptr; // [max_ctx, n_head_kv, head_dim] Q8_0
    uint16_t* d_mtp_k_scale_q8_ = nullptr; // [max_ctx, n_head_kv, head_dim/32] FP16
    int8_t*   d_mtp_v_cache_q8_ = nullptr; // [max_ctx, n_head_kv, head_dim] Q8_0
    uint16_t* d_mtp_v_scale_q8_ = nullptr; // [max_ctx, n_head_kv, head_dim/32] FP16
    float*    d_h_last_      = nullptr; // [n_embd] last trunk hidden state before output_norm
    float*    d_mtp_h_a_     = nullptr; // [n_embd] ping-pong draft hidden state
    float*    d_mtp_h_b_     = nullptr; // [n_embd]
    float*    d_ssm_ckpt_[3]  = {nullptr, nullptr, nullptr}; // per-step GDN rollback ckpts
    float*    d_conv_ckpt_[3] = {nullptr, nullptr, nullptr}; // per-step conv rollback ckpts

    // Activation scratch buffers (sized for prefill_chunk_)
    float*      d_x_          = nullptr; // [max_M, n_embd]
    float*      d_norm_       = nullptr; // [max_M, n_embd]
    float*      d_norm_h_     = nullptr; // [max_M, n_embd]
    float*      d_proj_       = nullptr; // [max_M, n_embd]
    float*      d_buf_a_      = nullptr; // [max_M, max(n_ff, 2*q_dim, conv_dim)]
    float*      d_buf_b_      = nullptr; // [max_M, max(n_ff, q_dim+2*kv_dim, conv_dim+2*nv)]
    float*      d_buf_c_      = nullptr; // [max_M, 2 * max(q_dim, ssm_inner)]
    float*      d_buf_d_      = nullptr; // [max_M, max(q_dim, ssm_inner)]
    void*       d_scratch_q8_ = nullptr; // ptq1_matmul_scratch_bytes(max_M, max_K)
    Q8ActBlock* d_q8_act_     = nullptr; // [max_K / 32] Q8ActBlock for M=1 sdot4 decode
    float*      d_logits_     = nullptr; // [n_vocab]
    int32_t*    d_tokens_     = nullptr; // [max_M]
    int32_t*    d_argmax_     = nullptr; // [1]

    // Host staging for sampling & recent token history (for 4-gram lossless draft)
    std::vector<float>   h_logits_;
    std::vector<int32_t> token_history_;
};

} // namespace bonsai
