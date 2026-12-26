#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include "kernels_puli.hpp"
#include "dflash2.hpp"
#include "eagle_drafter.hpp"

struct PuliConfig {
    static constexpr int HIDDEN      = 6656;
    static constexpr int INTER       = 19968;
    static constexpr int NUM_LAYERS  = 52;
    static constexpr int NUM_HEADS   = 32;
    static constexpr int NUM_KV      = 2;
    static constexpr int HEAD_DIM    = 128;
    static constexpr int Q_DIM       = NUM_HEADS * HEAD_DIM; // 4096
    static constexpr int KV_DIM      = NUM_KV * HEAD_DIM;    // 256
    static constexpr int VOCAB       = 202048;
    static constexpr int SLIDING_WIN = 2048;
    static constexpr float RMS_EPS      = 1e-5f;
    static constexpr float POST_EPS     = 1e-8f;
    static constexpr float QK_SCALE     = 3.87f;
    static constexpr float OUT_MULT     = 0.19611613513818404f;
    static constexpr float SOFTCAP      = 20.0f;

    static constexpr bool is_sliding(int layer_idx) {
        return (layer_idx % 4) != 3;
    }
};

struct TernaryMat {
    PuliBlk128* blk = nullptr; // 28-byte 5-trit + embedded gain [M, K/128] (-1.22 GiB!)
    uint8_t*    s   = nullptr;
    __half*     r   = nullptr;
    __half*     d   = nullptr;
    int M = 0, K = 0;
};

struct QuadOrInt8Mat {
    void*   q = nullptr;   // uint8_t* for quad4, int8_t* for int8
    __half* s = nullptr;
    __half* d = nullptr;
    int M = 0, K = 0;
    bool is_int8 = false;
};

struct PuliLayerWeights {
    hip_bfloat16* input_norm = nullptr;
    hip_bfloat16* post_attn_norm = nullptr;
    hip_bfloat16* pre_ffn_norm = nullptr;
    hip_bfloat16* post_ffn_norm = nullptr;

    TernaryMat    q_proj;
    QuadOrInt8Mat k_proj;
    QuadOrInt8Mat v_proj;
    TernaryMat    attn_gate;
    TernaryMat    o_proj;

    TernaryMat    mlp_gate;
    TernaryMat    mlp_up;
    TernaryMat    mlp_down;
};

struct GenerateParams {
    int max_tokens = 256;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 64;
    float presence_penalty = 0.0f;    // Pass 18: subtract from logits of tokens seen in recent generation
    float repetition_penalty = 1.0f;  // Pass 18: divide (>0) / multiply (<0) logits of seen tokens
    uint64_t seed = 42;
    bool speculative = true;   // O(1) LZ77 suffix lookup or DFlash-2 speculative decoding
    int draft_len = 2;         // Draft tokens per step (1..15)
    float eagle_thresh = 2.0f; // Pass 21: min softcapped top1-top2 margin to emit PuliEagleV2 draft (0=always)
};

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

class PuliEngine {
public:
    PuliEngine() = default;
    ~PuliEngine();

    PuliEngine(const PuliEngine&) = delete;
    PuliEngine& operator=(const PuliEngine&) = delete;

    bool load(const std::string& model_dir, int max_ctx = 8192, bool use_graph = true, bool h2o_kv = false, int h2o_slots = 512, bool int8_kv = false);
    bool load_drafter(const std::string& draft_dir);
    bool load_eagle(const std::string& eagle_path);
    void reset_kv();

    // Pass 20-21: Offline teacher-tap & frozen vocab slice exporter (PULITEA1 + PULIVOC2 for Colab Free T4!)
    bool export_teacher_dataset(const std::vector<int>& all_ids, const std::string& out_path, int seq_len = 128);
    bool export_eagle_vocab(const std::string& shortlist_ids_path, const std::string& out_vocab_path);

    // Run single token forward pass at current pos_, advances pos_, returns argmax token id (or -1 if !sync_argmax)
    int forward_token(int token_id, bool compute_logits = true, bool sync_argmax = true);

    // Run batched forward pass (1 <= B <= 16).
    // If logits_all=false: computes argmax only for last token (returns size 1) if compute_logits=true.
    // If logits_all=true: computes argmax for all B tokens (returns size B).
    // If capture_taps=true: captures target hidden states at layers {1,13,25,37,49} into d_taps_.
    std::vector<int> forward_batch(const int* token_ids, int B, bool compute_logits, bool logits_all = false, bool capture_taps = false, bool skip_argmax = false);

    // Full generation loop; calls on_token(tok_id) for each generated token (return false to stop)
    GenerateStats generate(
        const std::vector<int>& prompt_ids,
        const GenerateParams& params,
        const std::function<bool(int)>& on_token
    );

    // Copy last logits to host (for parity testing or sampling)
    void get_logits(std::vector<float>& out_logits);

    // Built-in HIP event micro-profiler (B=1 decode + B=PULI_MAX_BATCH prefill)
    void profile_breakdown();

    // Pass 18: Disk-backed KV prefix cache (~/.cache/puli-780m/kv_prefix_v1.bin)
    void enable_disk_kv_cache(bool enable, const std::string& path = "");
    bool save_disk_kv_cache();
    bool load_disk_kv_cache();

    int max_ctx() const { return max_ctx_; }
    size_t vram_bytes() const { return total_gpu_bytes_; }

private:
    void* gpu_alloc(size_t nbytes);
    void* gpu_upload(const void* src, size_t nbytes);
    void* gpu_upload_async(const void* src, size_t nbytes);
    void emit_step_kernels(bool compute_logits, hipStream_t stream);
    void emit_verify_b2_kernels(hipStream_t stream);
    void build_graphs();
    int sample_from_logits(const GenerateParams& params, uint64_t& rng_state, const std::vector<int>* recent_gen = nullptr);
    void save_prefix_slot();
    bool restore_prefix_slot(int slot_idx, size_t keep_len);
    void compact_kv_sink();

    // Pass 18: Single-slab GPU arena allocator (cuts ~1,500 hipMalloc ioctls -> ~7 slabs!)
    struct GpuSlab {
        uint8_t* base = nullptr;
        size_t cap = 0;
        size_t used = 0;
    };
    std::vector<GpuSlab> gpu_slabs_;
    bool disk_kv_enabled_ = false;
    std::string disk_kv_path_;
    size_t disk_kv_saved_len_ = 0;

    // Pass 12-14: Multi-slot Host-RAM LRU KV Prefix Cache (supports FP16 and INT8 KV!)
    struct KvPrefixSlot {
        std::vector<int> tokens;
        std::vector<__half> kv_host;      // FP16 KV mode
        std::vector<int8_t> kv_i8_host;   // INT8 KV mode
        std::vector<__half> kv_sc_host;   // INT8 KV scales
        uint64_t last_used = 0;
    };
    static constexpr int MAX_PREFIX_SLOTS = 3;
    std::vector<KvPrefixSlot> prefix_slots_;
    uint64_t prefix_lru_tick_ = 0;

    int max_ctx_ = 8192;
    int pos_ = 0;
    bool use_graph_ = true;
    bool h2o_kv_ = false;
    bool int8_kv_ = false;
    int h2o_slots_ = 512;
    size_t total_gpu_bytes_ = 0;
    size_t kv_gpu_bytes_ = 0;
    std::vector<void*> gpu_allocs_;

    hipStream_t stream_ = nullptr;
    hipGraph_t graph_decode_ = nullptr;
    hipGraphExec_t exec_decode_ = nullptr;
    hipGraph_t graph_prefill_ = nullptr;
    hipGraphExec_t exec_prefill_ = nullptr;
    hipGraph_t graph_verify_b2_ = nullptr;
    hipGraphExec_t exec_verify_b2_ = nullptr;

    // Embeddings & head
    uint8_t* d_emb_q_ = nullptr;
    __half*  d_emb_s_ = nullptr;
    __half*  d_emb_d_ = nullptr;
    hip_bfloat16* d_final_norm_ = nullptr;
    QuadOrInt8Mat head_;

    // 52 layers
    PuliLayerWeights layers_[PuliConfig::NUM_LAYERS];

    // KV caches (FP16 or Pass 14 INT8)
    __half* d_k_cache_[PuliConfig::NUM_LAYERS] = {};
    __half* d_v_cache_[PuliConfig::NUM_LAYERS] = {};
    int8_t* d_k_cache_i8_[PuliConfig::NUM_LAYERS] = {};
    int8_t* d_v_cache_i8_[PuliConfig::NUM_LAYERS] = {};
    __half* d_k_scale_[PuliConfig::NUM_LAYERS] = {};
    __half* d_v_scale_[PuliConfig::NUM_LAYERS] = {};
    float*  d_h2o_scores_[PuliConfig::NUM_LAYERS] = {};
    int cache_cap_[PuliConfig::NUM_LAYERS] = {};

    // Scratch buffers
    float* d_x_ = nullptr;         // [6656]
    float* d_norm_ = nullptr;      // [6656]
    Q8Blk16* d_q8_ = nullptr;      // [19968/16] (for RDNA3 sudot4 ternary)
    float* d_q_ = nullptr;         // [4096]
    float* d_k_ = nullptr;         // [256]
    float* d_v_ = nullptr;         // [256]
    float* d_agate_ = nullptr;     // [4096]
    float* d_attn_ = nullptr;      // [4096]
    float* d_attn_split_o_ = nullptr;  // [32 * PULI_ATTN_SPLITS * 128]
    float* d_attn_split_ml_ = nullptr; // [32 * PULI_ATTN_SPLITS * 2]
    float* d_branch_ = nullptr;    // [6656]
    float* d_mgate_ = nullptr;     // [19968]
    float* d_logits_ = nullptr;    // [202048]
    float* d_sample_vals_ = nullptr; // [PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K]
    int*   d_sample_ids_  = nullptr; // [PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K]
    float* d_spec_vals_   = nullptr; // [16 * PULI_SAMPLE_MAX_K] (for temp>0 Leviathan verify)
    int*   d_spec_ids_    = nullptr; // [16 * PULI_SAMPLE_MAX_K]

    int* d_token_ = nullptr;       // [16]
    int* d_pos_ = nullptr;         // [1]
    int* d_argmax_ = nullptr;      // [16]
    float* d_taps_ = nullptr;      // [16, 33280] for DFlash-2 (allocated only when drafter loaded)
    std::unique_ptr<DFlash2Drafter> drafter_;
    std::unique_ptr<EagleDrafter>   eagle_;
    std::vector<int> cached_ids_;  // Tokens currently valid in FP16 KV cache [0 .. pos_-1]
    std::vector<float> h_logits_;
};
