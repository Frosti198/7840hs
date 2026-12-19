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

struct EngineConfig {
    int32_t         max_ctx       = 2048;
    int32_t         prefill_chunk = 256;
    WeightAllocMode alloc_mode    = WeightAllocMode::ZeroCopy;
    bool            use_graph     = true;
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
        int32_t               pos = 0;
        std::vector<int32_t>  tokens;
        std::vector<uint16_t> k_cache;
        std::vector<uint16_t> v_cache;
        std::vector<float>    ssm_state;
        std::vector<float>    conv_state;
    };

    // Save/restore active KV [0..pos) + GDN/conv state to host RAM (~10 ms)
    bool save_snapshot(StateSnapshot& snap, const std::vector<int32_t>& tokens);
    bool restore_snapshot(const StateSnapshot& snap);

    // Run forward pass for a batch of tokens starting at current position `pos_`.
    // M == 1 uses fused sdot4 + static hipGraphExec_t decode path.
    // M > 1 uses fused INT8 WMMA prefill path (chunked by prefill_chunk_).
    bool forward(const int32_t* token_ids, int32_t n_tokens, std::string* err = nullptr);

    // Sample the next token from the current `d_logits_` / `d_argmax_` buffer.
    int32_t sample(const SamplingParams& params, std::mt19937_64& rng);

    int32_t pos() const noexcept { return pos_; }
    int32_t max_ctx() const noexcept { return max_ctx_; }
    const ModelMeta& meta() const noexcept { return meta_; }
    bool using_zero_copy() const noexcept { return zero_copy_registered_; }
    bool using_graph() const noexcept { return decode_graph_exec_ != nullptr; }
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
    void emit_decode_step_kernels();
    const float* signs_dev(int32_t width) const noexcept;

    ModelMeta meta_;
    int32_t   max_ctx_       = 2048;
    int32_t   prefill_chunk_ = 256;
    int32_t   pos_           = 0;
    int32_t   n_fa_layers_   = 0;
    int32_t   n_gdn_layers_  = 0;
    bool      use_graph_     = true;
    bool      verbose_       = false;

    hipStream_t    stream_            = nullptr;
    hipGraphExec_t decode_graph_exec_ = nullptr;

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

    // Persistent sequence state (KV cache + GDN recurrent state + Conv1D state + device pos)
    uint16_t* d_k_cache_    = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim] FP16
    uint16_t* d_v_cache_    = nullptr; // [n_fa, max_ctx, n_head_kv, head_dim] FP16
    float*    d_ssm_state_  = nullptr; // [n_gdn, num_v_heads, hd, hd] FP32
    float*    d_conv_state_ = nullptr; // [n_gdn, conv_kernel - 1, conv_dim] FP32
    int32_t*  d_pos_        = nullptr; // [1] device-resident sequence position for HIP Graph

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

    // Host staging for sampling
    std::vector<float> h_logits_;
};

} // namespace bonsai
