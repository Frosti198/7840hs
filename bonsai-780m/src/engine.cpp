#include "engine.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <utility>

namespace bonsai {

namespace {

inline bool check_hip(hipError_t e, const char* what, std::string* err) {
    if (e == hipSuccess) return true;
    if (err) {
        *err = std::string(what) + ": " + hipGetErrorString(e);
    }
    return false;
}

inline size_t align_up(size_t n, size_t a) noexcept {
    return (n + a - 1) & ~(a - 1);
}

std::string blk_name(uint32_t il, const char* suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

constexpr char kSnapMagic[16] = "BONSAI_SNAP_V4";

inline const char* kv_mode_name(KvCacheMode m) noexcept {
    switch (m) {
        case KvCacheMode::FP16: return "fp16";
        case KvCacheMode::Q8_0: return "q8_0";
        case KvCacheMode::TQ4:  return "tq4";
        case KvCacheMode::TQ2:  return "tq2";
    }
    return "unknown";
}

inline size_t kv_head_q_bytes(KvCacheMode m, size_t head_dim) noexcept {
    switch (m) {
        case KvCacheMode::Q8_0: return head_dim;
        case KvCacheMode::TQ4:  return head_dim / 2;
        case KvCacheMode::TQ2:  return head_dim / 4;
        case KvCacheMode::FP16: return 0;
    }
    return 0;
}

inline size_t kv_head_sc_count(KvCacheMode m, size_t head_dim) noexcept {
    switch (m) {
        case KvCacheMode::Q8_0: return head_dim / 32;
        case KvCacheMode::TQ4:  return 1;
        case KvCacheMode::TQ2:  return 1;
        case KvCacheMode::FP16: return 0;
    }
    return 0;
}

inline int kv_tq_bits(KvCacheMode m) noexcept {
    return (m == KvCacheMode::TQ2) ? 2 : 4;
}

struct SnapFileHeader {
    char     magic[16];
    uint64_t model_sig;
    int32_t  pos;
    uint32_t flags; // bit0: has_mtp, bits1..2: KvCacheMode (0=FP16, 1=Q8_0, 2=TQ4, 3=TQ2)
    uint64_t n_tokens;
    uint64_t n_k_cache;
    uint64_t n_v_cache;
    uint64_t n_k_scale;
    uint64_t n_v_scale;
    uint64_t n_ssm_state;
    uint64_t n_conv_state;
    uint64_t n_mtp_k_cache;
    uint64_t n_mtp_v_cache;
    uint64_t n_mtp_k_scale;
    uint64_t n_mtp_v_scale;
    uint64_t n_h_last;
};

inline void fnv1a_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
}

uint64_t compute_model_sig(size_t file_size, const ModelMeta& m, bool has_mtp, KvCacheMode kv_mode) noexcept {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_mix_u64(h, static_cast<uint64_t>(file_size));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.n_layer));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.n_embd));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.n_head_kv));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.head_dim));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.ssm_dt_rank));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.ssm_state_size));
    fnv1a_mix_u64(h, static_cast<uint64_t>(m.ssm_conv_kernel));
    fnv1a_mix_u64(h, has_mtp ? 1ULL : 0ULL);
    fnv1a_mix_u64(h, static_cast<uint64_t>(kv_mode));
    return h;
}

} // namespace

Engine::~Engine() {
    release();
}

void Engine::release() {
    if (draft_graph_exec_) {
        (void)hipGraphExecDestroy(draft_graph_exec_);
        draft_graph_exec_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (verify_m2_graph_exec_[i]) {
            (void)hipGraphExecDestroy(verify_m2_graph_exec_[i]);
            verify_m2_graph_exec_[i] = nullptr;
        }
        if (decode_graph_exec_[i]) {
            (void)hipGraphExecDestroy(decode_graph_exec_[i]);
            decode_graph_exec_[i] = nullptr;
        }
    }
    ssm_buf_idx_ = 0;

    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }

    auto free_dev = [](auto*& p) {
        if (p) {
            (void)hipFree(p);
            p = nullptr;
        }
    };

    free_dev(d_x_);
    free_dev(d_norm_);
    free_dev(d_norm_h_);
    free_dev(d_proj_);
    free_dev(d_buf_a_);
    free_dev(d_buf_b_);
    free_dev(d_buf_c_);
    free_dev(d_buf_d_);
    free_dev(d_scratch_q8_);
    free_dev(d_q8_act_);
    free_dev(d_logits_);
    free_dev(d_tokens_);
    free_dev(d_argmax_);

    free_dev(d_k_cache_);
    free_dev(d_v_cache_);
    free_dev(d_k_cache_q8_);
    free_dev(d_k_scale_q8_);
    free_dev(d_v_cache_q8_);
    free_dev(d_v_scale_q8_);
    free_dev(d_ssm_state_);
    free_dev(d_conv_state_);
    free_dev(d_pos_);

    free_dev(d_mtp_k_cache_);
    free_dev(d_mtp_v_cache_);
    free_dev(d_mtp_k_cache_q8_);
    free_dev(d_mtp_k_scale_q8_);
    free_dev(d_mtp_v_cache_q8_);
    free_dev(d_mtp_v_scale_q8_);
    free_dev(d_h_last_);
    free_dev(d_mtp_h_a_);
    free_dev(d_mtp_h_b_);
    for (int i = 0; i < 3; ++i) {
        free_dev(d_ssm_ckpt_[i]);
        free_dev(d_conv_ckpt_[i]);
    }
    has_mtp_ = false;
    mtp_     = MtpWeights{};

    for (auto& kv : d_signs_) {
        if (kv.second) (void)hipFree(kv.second);
    }
    d_signs_.clear();

    if (weight_arena_dev_) {
        (void)hipFree(weight_arena_dev_);
        weight_arena_dev_ = nullptr;
    }
    if (zero_copy_registered_ && registered_host_ptr_) {
        (void)hipHostUnregister(registered_host_ptr_);
        zero_copy_registered_ = false;
        registered_host_ptr_ = nullptr;
    }

    layers_.clear();
    h_logits_.clear();
    token_history_.clear();
    pos_ = 0;
    model_sig_ = 0;
}

const float* Engine::signs_dev(int32_t width) const noexcept {
    auto it = d_signs_.find(width);
    return it == d_signs_.end() ? nullptr : it->second;
}

bool Engine::init(const GgufFile& gguf, const EngineConfig& cfg, std::string* err) {
    release();

    if (!gguf.is_open()) {
        if (err) *err = "GgufFile is not open";
        return false;
    }

    meta_          = gguf.meta();
    max_ctx_       = std::max<int32_t>(1, cfg.max_ctx);
    prefill_chunk_ = std::max<int32_t>(1, cfg.prefill_chunk);
    use_graph_     = cfg.use_graph;
    enable_ngram_  = cfg.enable_ngram;
    kv_mode_       = cfg.kv_mode;
    mtp_max_draft_ = std::clamp<int32_t>(cfg.mtp_max_draft, 1, 3);
    verbose_       = cfg.verbose;
    pos_           = 0;

    if (meta_.arch != "qwen35") {
        if (err) *err = "Unsupported model architecture: " + meta_.arch + " (expected qwen35)";
        return false;
    }

    if (!check_hip(hipStreamCreate(&stream_), "hipStreamCreate", err)) {
        return false;
    }

    // ------------------------------------------------------------------------
    // 1. Collect ONLY trunk tensors (skip blk.64.* MTP draft layer)
    // ------------------------------------------------------------------------
    struct TensorBinding {
        const TensorInfo* info = nullptr;
        const void**      dst  = nullptr;
        GgmlType          expected_type = GgmlType::UNKNOWN;
    };
    std::vector<TensorBinding> bindings;
    bindings.reserve(meta_.n_layer * 14 + 4);

    auto bind = [&](const std::string& name, auto*& dst_ptr, GgmlType expected_type,
                    const TensorInfo** out_info = nullptr) -> bool {
        const TensorInfo* t = gguf.find_tensor(name);
        if (!t) {
            if (err) *err = "Missing required tensor: " + name;
            return false;
        }
        if (t->type != expected_type) {
            if (err) {
                *err = "Tensor " + name + " has type " + ggml_type_name(t->type) +
                       ", expected " + ggml_type_name(expected_type);
            }
            return false;
        }
        if (out_info) *out_info = t;
        bindings.push_back(TensorBinding{t, reinterpret_cast<const void**>(&dst_ptr), expected_type});
        return true;
    };

    const TensorInfo* ti_embd = nullptr;
    const TensorInfo* ti_out  = nullptr;
    if (!bind("token_embd.weight", w_tok_embd_, GgmlType::PTQ1_0, &ti_embd)) return false;
    if (!bind("output_norm.weight", w_output_norm_, GgmlType::F32)) return false;
    if (!bind("output.weight", w_output_, GgmlType::PTQ1_0, &ti_out)) return false;
    tok_embd_hadamard_inv_ = ti_embd->is_hadamard_inverse;
    output_hadamard_       = ti_out->is_hadamard_folded;

    layers_.resize(meta_.n_layer);
    n_fa_layers_  = 0;
    n_gdn_layers_ = 0;

    for (uint32_t il = 0; il < meta_.n_layer; ++il) {
        auto& L = layers_[il];
        L.is_recurrent = meta_.is_recurrent_layer(il);

        if (!bind(blk_name(il, "attn_norm.weight"), L.attn_norm, GgmlType::F32)) return false;
        if (!bind(blk_name(il, "post_attention_norm.weight"), L.post_attention_norm, GgmlType::F32)) return false;

        if (!L.is_recurrent) {
            L.fa_idx = n_fa_layers_++;
            const TensorInfo* ti_q  = nullptr;
            const TensorInfo* ti_wo = nullptr;
            if (!bind(blk_name(il, "attn_q.weight"),      L.attn_q,      GgmlType::PTQ1_0, &ti_q)) return false;
            if (!bind(blk_name(il, "attn_k.weight"),      L.attn_k,      GgmlType::PTQ1_0)) return false;
            if (!bind(blk_name(il, "attn_v.weight"),      L.attn_v,      GgmlType::PTQ1_0)) return false;
            if (!bind(blk_name(il, "attn_output.weight"), L.attn_output, GgmlType::PTQ1_0, &ti_wo)) return false;
            if (!bind(blk_name(il, "attn_q_norm.weight"), L.attn_q_norm, GgmlType::F32)) return false;
            if (!bind(blk_name(il, "attn_k_norm.weight"), L.attn_k_norm, GgmlType::F32)) return false;
            L.attn_q_hadamard      = ti_q->is_hadamard_folded;
            L.attn_output_hadamard = ti_wo->is_hadamard_folded;
        } else {
            L.gdn_idx = n_gdn_layers_++;
            const TensorInfo* ti_qkv = nullptr;
            const TensorInfo* ti_out_ssm = nullptr;
            if (!bind(blk_name(il, "attn_qkv.weight"),   L.attn_qkv,    GgmlType::PTQ1_0, &ti_qkv)) return false;
            if (!bind(blk_name(il, "attn_gate.weight"),  L.attn_gate,   GgmlType::PTQ1_0)) return false;
            if (!bind(blk_name(il, "ssm_alpha.weight"),  L.ssm_alpha,   GgmlType::F32)) return false;
            if (!bind(blk_name(il, "ssm_beta.weight"),   L.ssm_beta,    GgmlType::F32)) return false;
            if (!bind(blk_name(il, "ssm_dt.bias"),       L.ssm_dt_bias, GgmlType::F32)) return false;
            if (!bind(blk_name(il, "ssm_a"),             L.ssm_a,       GgmlType::F32)) return false;
            if (!bind(blk_name(il, "ssm_conv1d.weight"), L.ssm_conv1d,  GgmlType::F32)) return false;
            if (!bind(blk_name(il, "ssm_norm.weight"),   L.ssm_norm,    GgmlType::F32)) return false;
            if (!bind(blk_name(il, "ssm_out.weight"),    L.ssm_out,     GgmlType::PTQ1_0, &ti_out_ssm)) return false;
            L.attn_qkv_hadamard   = ti_qkv->is_hadamard_folded;
            L.ssm_out_hadamard    = ti_out_ssm->is_hadamard_folded;
            L.ssm_out_gdn_grouped = ti_out_ssm->is_gdn_v_grouped;
        }

        const TensorInfo* ti_fg = nullptr;
        const TensorInfo* ti_fd = nullptr;
        if (!bind(blk_name(il, "ffn_gate.weight"), L.ffn_gate, GgmlType::PTQ1_0, &ti_fg)) return false;
        if (!bind(blk_name(il, "ffn_up.weight"),   L.ffn_up,   GgmlType::PTQ1_0)) return false;
        if (!bind(blk_name(il, "ffn_down.weight"), L.ffn_down, GgmlType::PTQ1_0, &ti_fd)) return false;
        L.ffn_gate_hadamard = ti_fg->is_hadamard_folded;
        L.ffn_down_hadamard = ti_fd->is_hadamard_folded;
    }

    // Optional MTP draft layer (blk.64.* Q4_0 + F32 norms)
    has_mtp_ = false;
    if (cfg.enable_mtp && gguf.find_tensor("blk.64.nextn.eh_proj.weight") != nullptr) {
        const uint32_t il = meta_.n_layer; // 64
        bool ok = true;
        ok = ok && bind(blk_name(il, "nextn.eh_proj.weight"),          mtp_.eh_proj,          GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "nextn.enorm.weight"),            mtp_.enorm,            GgmlType::F32);
        ok = ok && bind(blk_name(il, "nextn.hnorm.weight"),            mtp_.hnorm,            GgmlType::F32);
        ok = ok && bind(blk_name(il, "nextn.shared_head_norm.weight"), mtp_.shared_head_norm, GgmlType::F32);
        ok = ok && bind(blk_name(il, "attn_norm.weight"),              mtp_.attn_norm,        GgmlType::F32);
        ok = ok && bind(blk_name(il, "post_attention_norm.weight"),    mtp_.post_attn_norm,   GgmlType::F32);
        ok = ok && bind(blk_name(il, "attn_q.weight"),                 mtp_.attn_q,           GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "attn_k.weight"),                 mtp_.attn_k,           GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "attn_v.weight"),                 mtp_.attn_v,           GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "attn_output.weight"),            mtp_.attn_output,      GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "attn_q_norm.weight"),            mtp_.attn_q_norm,      GgmlType::F32);
        ok = ok && bind(blk_name(il, "attn_k_norm.weight"),            mtp_.attn_k_norm,      GgmlType::F32);
        ok = ok && bind(blk_name(il, "ffn_gate.weight"),               mtp_.ffn_gate,         GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "ffn_up.weight"),                 mtp_.ffn_up,           GgmlType::Q4_0);
        ok = ok && bind(blk_name(il, "ffn_down.weight"),               mtp_.ffn_down,         GgmlType::Q4_0);
        if (!ok) return false;
        has_mtp_ = true;
    }
    model_sig_ = compute_model_sig(gguf.file_size(), meta_, has_mtp_, kv_mode_);

    // Compute total trunk (+ optional MTP) weight bytes
    total_weight_bytes_ = 0;
    for (const auto& b : bindings) {
        total_weight_bytes_ += align_up(b.info->nbytes, 256);
    }

    // ------------------------------------------------------------------------
    // 2. Allocate device-resident signs, KV/GDN states & scratch in VRAM FIRST
    //    (before hipHostRegister pins 5.79 GiB of system RAM, preventing TTM
    //    memory-reclaim stalls on 12 GiB APU systems).
    // ------------------------------------------------------------------------
    if (meta_.hadamard.enabled) {
        for (const auto& kv : meta_.hadamard.signs) {
            float* d_s = nullptr;
            const size_t bytes = kv.second.size() * sizeof(float);
            if (!check_hip(hipMalloc(&d_s, bytes), "hipMalloc(hadamard_signs)", err)) return false;
            if (!check_hip(hipMemcpy(d_s, kv.second.data(), bytes, hipMemcpyHostToDevice),
                           "hipMemcpy(hadamard_signs)", err)) {
                (void)hipFree(d_s);
                return false;
            }
            d_signs_[kv.first] = d_s;
        }
    }

    const size_t kv_layer_heads  = static_cast<size_t>(max_ctx_) * meta_.n_head_kv;
    const size_t kv_layer_elems  = kv_layer_heads * meta_.head_dim;
    const size_t kv_layer_qbytes = kv_layer_heads * kv_head_q_bytes(kv_mode_, meta_.head_dim);
    const size_t kv_layer_scales = kv_layer_heads * kv_head_sc_count(kv_mode_, meta_.head_dim);
    size_t kv_alloc_bytes = 0;
    if (kv_mode_ != KvCacheMode::FP16) {
        const size_t q_bytes = static_cast<size_t>(n_fa_layers_) * kv_layer_qbytes;
        const size_t s_bytes = static_cast<size_t>(n_fa_layers_) * kv_layer_scales * sizeof(uint16_t);
        if (!check_hip(hipMalloc(&d_k_cache_q8_, q_bytes), "hipMalloc(k_cache_q)", err)) return false;
        if (!check_hip(hipMalloc(&d_k_scale_q8_, s_bytes), "hipMalloc(k_scale_q)", err)) return false;
        if (!check_hip(hipMalloc(&d_v_cache_q8_, q_bytes), "hipMalloc(v_cache_q)", err)) return false;
        if (!check_hip(hipMalloc(&d_v_scale_q8_, s_bytes), "hipMalloc(v_scale_q)", err)) return false;
        kv_alloc_bytes = 2 * (q_bytes + s_bytes);
    } else {
        const size_t kv_total_bytes = static_cast<size_t>(n_fa_layers_) * kv_layer_elems * sizeof(uint16_t);
        if (!check_hip(hipMalloc(&d_k_cache_, kv_total_bytes), "hipMalloc(k_cache)", err)) return false;
        if (!check_hip(hipMalloc(&d_v_cache_, kv_total_bytes), "hipMalloc(v_cache)", err)) return false;
        kv_alloc_bytes = 2 * kv_total_bytes;
    }

    const size_t ssm_layer_elems  = static_cast<size_t>(meta_.ssm_dt_rank) * meta_.ssm_state_size * meta_.ssm_state_size;
    const size_t ssm_total_bytes  = static_cast<size_t>(n_gdn_layers_) * ssm_layer_elems * sizeof(float);
    const size_t conv_layer_elems = static_cast<size_t>(meta_.ssm_conv_kernel - 1) * meta_.ssm_conv_dim();
    const size_t conv_total_bytes = static_cast<size_t>(n_gdn_layers_) * conv_layer_elems * sizeof(float);
    if (!check_hip(hipMalloc(&d_ssm_state_, ssm_total_bytes), "hipMalloc(ssm_state)", err)) return false;
    if (!check_hip(hipMalloc(&d_conv_state_, conv_total_bytes), "hipMalloc(conv_state)", err)) return false;
    if (!check_hip(hipMalloc(&d_pos_, sizeof(int32_t)), "hipMalloc(d_pos)", err)) return false;

    const size_t M = static_cast<size_t>(prefill_chunk_);
    const size_t n_embd    = meta_.n_embd;
    const size_t n_ff      = meta_.n_ff;
    const size_t q_dim     = static_cast<size_t>(meta_.n_head) * meta_.head_dim;
    const size_t kv_dim    = static_cast<size_t>(meta_.n_head_kv) * meta_.head_dim;
    const size_t conv_dim  = meta_.ssm_conv_dim();
    const size_t ssm_inner = meta_.ssm_inner_size;
    const size_t nv        = meta_.ssm_dt_rank;

    const size_t buf_a_cols = std::max({n_ff, 2 * q_dim, conv_dim});
    const size_t buf_b_cols = std::max({n_ff, q_dim + 2 * kv_dim, conv_dim + 2 * nv});
    const size_t buf_c_cols = 2 * std::max(q_dim, ssm_inner);
    const size_t buf_d_cols = std::max(q_dim, ssm_inner);
    const int    max_K      = static_cast<int>(std::max({n_embd, n_ff, q_dim, ssm_inner, 2 * n_embd}));
    const size_t q8_bytes   = ptq1_matmul_scratch_bytes(prefill_chunk_, max_K);
    const size_t q8_act_sz  = static_cast<size_t>(4) * q8_act_blocks_bytes(max_K);

    if (!check_hip(hipMalloc(&d_x_,          M * n_embd * sizeof(float)),     "hipMalloc(d_x)", err)) return false;
    if (!check_hip(hipMalloc(&d_norm_,       M * n_embd * sizeof(float)),     "hipMalloc(d_norm)", err)) return false;
    if (!check_hip(hipMalloc(&d_norm_h_,     M * n_embd * sizeof(float)),     "hipMalloc(d_norm_h)", err)) return false;
    if (!check_hip(hipMalloc(&d_proj_,       M * n_embd * sizeof(float)),     "hipMalloc(d_proj)", err)) return false;
    if (!check_hip(hipMalloc(&d_buf_a_,      M * buf_a_cols * sizeof(float)), "hipMalloc(d_buf_a)", err)) return false;
    if (!check_hip(hipMalloc(&d_buf_b_,      M * buf_b_cols * sizeof(float)), "hipMalloc(d_buf_b)", err)) return false;
    if (!check_hip(hipMalloc(&d_buf_c_,      M * buf_c_cols * sizeof(float)), "hipMalloc(d_buf_c)", err)) return false;
    if (!check_hip(hipMalloc(&d_buf_d_,      M * buf_d_cols * sizeof(float)), "hipMalloc(d_buf_d)", err)) return false;
    if (!check_hip(hipMalloc(&d_scratch_q8_, q8_bytes),                       "hipMalloc(d_scratch_q8)", err)) return false;
    if (!check_hip(hipMalloc(&d_q8_act_,     q8_act_sz),                      "hipMalloc(d_q8_act)", err)) return false;
    if (!check_hip(hipMalloc(&d_logits_,     static_cast<size_t>(4) * meta_.n_vocab * sizeof(float)), "hipMalloc(d_logits)", err)) return false;
    if (!check_hip(hipMalloc(&d_tokens_,     M * sizeof(int32_t)),            "hipMalloc(d_tokens)", err)) return false;
    if (!check_hip(hipMalloc(&d_argmax_,     static_cast<size_t>(4) * sizeof(int32_t)), "hipMalloc(d_argmax)", err)) return false;

    if (has_mtp_) {
        if (kv_mode_ != KvCacheMode::FP16) {
            const size_t mq_bytes = kv_layer_qbytes;
            const size_t ms_bytes = kv_layer_scales * sizeof(uint16_t);
            if (!check_hip(hipMalloc(&d_mtp_k_cache_q8_, mq_bytes), "hipMalloc(mtp_k_cache_q)", err)) return false;
            if (!check_hip(hipMalloc(&d_mtp_k_scale_q8_, ms_bytes), "hipMalloc(mtp_k_scale_q)", err)) return false;
            if (!check_hip(hipMalloc(&d_mtp_v_cache_q8_, mq_bytes), "hipMalloc(mtp_v_cache_q)", err)) return false;
            if (!check_hip(hipMalloc(&d_mtp_v_scale_q8_, ms_bytes), "hipMalloc(mtp_v_scale_q)", err)) return false;
        } else {
            const size_t mtp_kv_bytes = kv_layer_elems * sizeof(uint16_t);
            if (!check_hip(hipMalloc(&d_mtp_k_cache_, mtp_kv_bytes), "hipMalloc(mtp_k_cache)", err)) return false;
            if (!check_hip(hipMalloc(&d_mtp_v_cache_, mtp_kv_bytes), "hipMalloc(mtp_v_cache)", err)) return false;
        }
        if (!check_hip(hipMalloc(&d_h_last_,  n_embd * sizeof(float)), "hipMalloc(d_h_last)", err)) return false;
        if (!check_hip(hipMalloc(&d_mtp_h_a_, n_embd * sizeof(float)), "hipMalloc(d_mtp_h_a)", err)) return false;
        if (!check_hip(hipMalloc(&d_mtp_h_b_, n_embd * sizeof(float)), "hipMalloc(d_mtp_h_b)", err)) return false;
        for (int i = 0; i < mtp_max_draft_; ++i) {
            if (!check_hip(hipMalloc(&d_ssm_ckpt_[i],  ssm_total_bytes),  "hipMalloc(ssm_ckpt)", err)) return false;
            if (!check_hip(hipMalloc(&d_conv_ckpt_[i], conv_total_bytes), "hipMalloc(conv_ckpt)", err)) return false;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Map/Upload weights to GPU
    //    Default: Zero-copy hipHostRegister on mmap (96.75 GB/s = 99% of hipMalloc,
    //    0 RAM duplication). Optional/fallback: hipMalloc arena + MADV_DONTNEED.
    // ------------------------------------------------------------------------
    const bool force_hipmalloc =
        (cfg.alloc_mode == WeightAllocMode::DeviceAlloc) ||
        (std::getenv("BONSAI_FORCE_HIPMALLOC") != nullptr);
    bool weights_ready = false;

    if (!force_hipmalloc) {
        const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(gguf.base_ptr());
        const uintptr_t data_addr = base_addr + gguf.data_offset();
        const uintptr_t reg_start = data_addr & ~(page_sz - 1);
        const size_t    reg_len   = (base_addr + gguf.file_size()) - reg_start;
        void* reg_ptr = reinterpret_cast<void*>(reg_start);

        hipError_t reg_err = hipHostRegister(reg_ptr, reg_len,
                                             hipHostRegisterMapped | hipHostRegisterReadOnly);
        if (reg_err != hipSuccess) {
            reg_err = hipHostRegister(reg_ptr, reg_len, hipHostRegisterMapped);
        }
        if (reg_err == hipSuccess) {
            void* dev_base = nullptr;
            if (hipHostGetDevicePointer(&dev_base, reg_ptr, 0) == hipSuccess && dev_base != nullptr) {
                zero_copy_registered_ = true;
                registered_host_ptr_  = reg_ptr;
                const uint8_t* dev_u8 = static_cast<const uint8_t*>(dev_base);
                for (auto& b : bindings) {
                    const uintptr_t t_addr = reinterpret_cast<uintptr_t>(b.info->data);
                    *b.dst = dev_u8 + (t_addr - reg_start);
                }
                weights_ready = true;
                if (cfg.verbose) {
                    std::fprintf(stderr, "[engine] zero-copy hipHostRegister OK (%.2f GiB mmap)\n",
                                 static_cast<double>(reg_len) / (1024.0 * 1024.0 * 1024.0));
                }
            } else {
                (void)hipHostUnregister(reg_ptr);
            }
        }
    }

    if (!weights_ready) {
        if (cfg.verbose) {
            std::fprintf(stderr, "[engine] allocating hipMalloc arena (%.2f GiB trunk weights)\n",
                         static_cast<double>(total_weight_bytes_) / (1024.0 * 1024.0 * 1024.0));
        }
        if (!check_hip(hipMalloc(&weight_arena_dev_, total_weight_bytes_), "hipMalloc(weight_arena)", err)) {
            return false;
        }
        uint8_t* dst_base = static_cast<uint8_t*>(weight_arena_dev_);
        size_t cursor = 0;
        const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));

        for (auto& b : bindings) {
            uint8_t* dst_ptr = dst_base + cursor;
            if (!check_hip(hipMemcpy(dst_ptr, b.info->data, b.info->nbytes, hipMemcpyHostToDevice),
                           "hipMemcpy(weight)", err)) {
                return false;
            }
            *b.dst = dst_ptr;
            cursor += align_up(b.info->nbytes, 256);

            // Release mmap page-cache pages immediately so we never duplicate 5.6 GiB in RAM
            uintptr_t p_start = align_up(reinterpret_cast<uintptr_t>(b.info->data), page_sz);
            uintptr_t p_end   = (reinterpret_cast<uintptr_t>(b.info->data) + b.info->nbytes) & ~(page_sz - 1);
            if (p_end > p_start) {
                madvise(reinterpret_cast<void*>(p_start), p_end - p_start, MADV_DONTNEED);
            }
        }
    }

    h_logits_.resize(meta_.n_vocab);
    reset_state();

    if (use_graph_) {
        auto capture_graph = [&](hipGraphExec_t& dst, auto&& fn, const char* label) -> bool {
            (void)hipStreamSynchronize(stream_);
            hipGraph_t g = nullptr;
            hipError_t cap_err = hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal);
            if (cap_err == hipSuccess) {
                fn();
                cap_err = hipStreamEndCapture(stream_, &g);
            }
            if (cap_err == hipSuccess && g != nullptr) {
                hipError_t inst_err = hipGraphInstantiate(&dst, g, nullptr, nullptr, 0);
                (void)hipGraphDestroy(g);
                if (inst_err == hipSuccess) return true;
                dst = nullptr;
                if (verbose_) {
                    std::fprintf(stderr, "[engine] %s hipGraphInstantiate failed (%s)\n",
                                 label, hipGetErrorString(inst_err));
                }
                return false;
            }
            if (g) (void)hipGraphDestroy(g);
            if (verbose_) {
                std::fprintf(stderr, "[engine] %s hipStreamBeginCapture failed (%s)\n",
                             label, hipGetErrorString(cap_err));
            }
            return false;
        };

        if (!capture_graph(decode_graph_exec_[0], [&] { emit_decode_step_kernels(0); }, "decode[0]")) {
            use_graph_ = false;
        } else if (has_mtp_) {
            (void)capture_graph(decode_graph_exec_[1], [&] { emit_decode_step_kernels(1); }, "decode[1]");
            (void)capture_graph(verify_m2_graph_exec_[0], [&] { emit_verify_batch_kernels(2, 0); }, "verify_m2[0]");
            (void)capture_graph(verify_m2_graph_exec_[1], [&] { emit_verify_batch_kernels(2, 1); }, "verify_m2[1]");
            (void)capture_graph(draft_graph_exec_, [&] { emit_draft_one_kernels(); }, "mtp_draft");
        }
    }

    if (cfg.verbose) {
        const double state_mib = static_cast<double>(kv_alloc_bytes + ssm_total_bytes + conv_total_bytes) / (1024.0 * 1024.0);
        std::fprintf(stderr, "[engine] ready: %u layers (%d GDN + %d FullAttn), ctx=%d, kv=%s, states=%.1f MiB, graph=%d, verify_graph=%d, draft_graph=%d\n",
                     meta_.n_layer, n_gdn_layers_, n_fa_layers_, max_ctx_, kv_mode_name(kv_mode_), state_mib,
                     decode_graph_exec_[0] ? 1 : 0, verify_m2_graph_exec_[0] ? 1 : 0, draft_graph_exec_ ? 1 : 0);
    }
    return true;
}

void Engine::reset_state() {
    pos_ = 0;
    ssm_buf_idx_ = 0;
    token_history_.clear();
    const size_t ssm_layer_elems  = static_cast<size_t>(meta_.ssm_dt_rank) * meta_.ssm_state_size * meta_.ssm_state_size;
    const size_t ssm_total_bytes  = static_cast<size_t>(n_gdn_layers_) * ssm_layer_elems * sizeof(float);
    const size_t conv_layer_elems = static_cast<size_t>(meta_.ssm_conv_kernel - 1) * meta_.ssm_conv_dim();
    const size_t conv_total_bytes = static_cast<size_t>(n_gdn_layers_) * conv_layer_elems * sizeof(float);
    if (d_ssm_state_)  (void)hipMemsetAsync(d_ssm_state_,  0, ssm_total_bytes,  stream_);
    if (d_conv_state_) (void)hipMemsetAsync(d_conv_state_, 0, conv_total_bytes, stream_);
    if (d_pos_)        launch_set_pos(d_pos_, 0, stream_);
    if (has_mtp_) {
        if (kv_mode_ != KvCacheMode::FP16) {
            const size_t heads    = static_cast<size_t>(max_ctx_) * meta_.n_head_kv;
            const size_t mq_bytes = heads * kv_head_q_bytes(kv_mode_, meta_.head_dim);
            const size_t ms_bytes = heads * kv_head_sc_count(kv_mode_, meta_.head_dim) * sizeof(uint16_t);
            if (d_mtp_k_cache_q8_) (void)hipMemsetAsync(d_mtp_k_cache_q8_, 0, mq_bytes, stream_);
            if (d_mtp_k_scale_q8_) (void)hipMemsetAsync(d_mtp_k_scale_q8_, 0, ms_bytes, stream_);
            if (d_mtp_v_cache_q8_) (void)hipMemsetAsync(d_mtp_v_cache_q8_, 0, mq_bytes, stream_);
            if (d_mtp_v_scale_q8_) (void)hipMemsetAsync(d_mtp_v_scale_q8_, 0, ms_bytes, stream_);
        } else {
            const size_t mtp_kv_bytes = static_cast<size_t>(max_ctx_) * meta_.n_head_kv * meta_.head_dim * sizeof(uint16_t);
            if (d_mtp_k_cache_) (void)hipMemsetAsync(d_mtp_k_cache_, 0, mtp_kv_bytes, stream_);
            if (d_mtp_v_cache_) (void)hipMemsetAsync(d_mtp_v_cache_, 0, mtp_kv_bytes, stream_);
        }
    }
}

bool Engine::save_snapshot(StateSnapshot& snap, const std::vector<int32_t>& tokens) {
    if (pos_ <= 0 || pos_ > max_ctx_) return false;
    (void)hipStreamSynchronize(stream_);

    const size_t active_heads    = static_cast<size_t>(pos_) * meta_.n_head_kv;
    const size_t cap_heads       = static_cast<size_t>(max_ctx_) * meta_.n_head_kv;
    const size_t layer_active    = active_heads * meta_.head_dim;
    const size_t layer_cap       = cap_heads * meta_.head_dim;
    const size_t layer_act_qb    = active_heads * kv_head_q_bytes(kv_mode_, meta_.head_dim);
    const size_t layer_cap_qb    = cap_heads * kv_head_q_bytes(kv_mode_, meta_.head_dim);
    const size_t layer_act_sc    = active_heads * kv_head_sc_count(kv_mode_, meta_.head_dim);
    const size_t layer_cap_sc    = cap_heads * kv_head_sc_count(kv_mode_, meta_.head_dim);
    const size_t total_kv_elems  = static_cast<size_t>(n_fa_layers_) * layer_active;
    const size_t total_kv_qbytes = static_cast<size_t>(n_fa_layers_) * layer_act_qb;
    const size_t total_kv_scales = static_cast<size_t>(n_fa_layers_) * layer_act_sc;

    const size_t ssm_elems  = static_cast<size_t>(n_gdn_layers_) * meta_.ssm_dt_rank * meta_.ssm_state_size * meta_.ssm_state_size;
    const size_t conv_elems = static_cast<size_t>(n_gdn_layers_) * (meta_.ssm_conv_kernel - 1) * meta_.ssm_conv_dim();

    snap = StateSnapshot{};
    snap.pos     = pos_;
    snap.kv_mode = kv_mode_;
    snap.tokens  = tokens;
    snap.ssm_state.resize(ssm_elems);
    snap.conv_state.resize(conv_elems);

    if (kv_mode_ != KvCacheMode::FP16) {
        snap.k_q8.resize(total_kv_qbytes);
        snap.k_sc.resize(total_kv_scales);
        snap.v_q8.resize(total_kv_qbytes);
        snap.v_sc.resize(total_kv_scales);
        for (int32_t l = 0; l < n_fa_layers_; ++l) {
            if (hipMemcpy(snap.k_q8.data() + static_cast<size_t>(l) * layer_act_qb, d_k_cache_q8_ + static_cast<size_t>(l) * layer_cap_qb, layer_act_qb * sizeof(int8_t),   hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.k_sc.data() + static_cast<size_t>(l) * layer_act_sc, d_k_scale_q8_ + static_cast<size_t>(l) * layer_cap_sc, layer_act_sc * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.v_q8.data() + static_cast<size_t>(l) * layer_act_qb, d_v_cache_q8_ + static_cast<size_t>(l) * layer_cap_qb, layer_act_qb * sizeof(int8_t),   hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.v_sc.data() + static_cast<size_t>(l) * layer_act_sc, d_v_scale_q8_ + static_cast<size_t>(l) * layer_cap_sc, layer_act_sc * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
        }
    } else {
        snap.k_cache.resize(total_kv_elems);
        snap.v_cache.resize(total_kv_elems);
        for (int32_t l = 0; l < n_fa_layers_; ++l) {
            if (hipMemcpy(snap.k_cache.data() + static_cast<size_t>(l) * layer_active, d_k_cache_ + static_cast<size_t>(l) * layer_cap, layer_active * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.v_cache.data() + static_cast<size_t>(l) * layer_active, d_v_cache_ + static_cast<size_t>(l) * layer_cap, layer_active * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
        }
    }
    if (hipMemcpy(snap.ssm_state.data(),  active_ssm_state(),  ssm_elems  * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    if (hipMemcpy(snap.conv_state.data(), active_conv_state(), conv_elems * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    if (has_mtp_) {
        snap.h_last.resize(meta_.n_embd);
        if (kv_mode_ != KvCacheMode::FP16) {
            snap.mtp_k_q8.resize(layer_act_qb);
            snap.mtp_k_sc.resize(layer_act_sc);
            snap.mtp_v_q8.resize(layer_act_qb);
            snap.mtp_v_sc.resize(layer_act_sc);
            if (hipMemcpy(snap.mtp_k_q8.data(), d_mtp_k_cache_q8_, layer_act_qb * sizeof(int8_t),   hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.mtp_k_sc.data(), d_mtp_k_scale_q8_, layer_act_sc * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.mtp_v_q8.data(), d_mtp_v_cache_q8_, layer_act_qb * sizeof(int8_t),   hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.mtp_v_sc.data(), d_mtp_v_scale_q8_, layer_act_sc * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
        } else {
            snap.mtp_k_cache.resize(layer_active);
            snap.mtp_v_cache.resize(layer_active);
            if (hipMemcpy(snap.mtp_k_cache.data(), d_mtp_k_cache_, layer_active * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
            if (hipMemcpy(snap.mtp_v_cache.data(), d_mtp_v_cache_, layer_active * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess) return false;
        }
        if (hipMemcpy(snap.h_last.data(), d_h_last_, meta_.n_embd * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    }
    return true;
}

bool Engine::restore_snapshot(const StateSnapshot& snap) {
    if (snap.pos <= 0 || snap.pos > max_ctx_ || snap.kv_mode != kv_mode_) return false;
    (void)hipStreamSynchronize(stream_);

    const size_t active_heads = static_cast<size_t>(snap.pos) * meta_.n_head_kv;
    const size_t cap_heads    = static_cast<size_t>(max_ctx_) * meta_.n_head_kv;
    const size_t layer_active = active_heads * meta_.head_dim;
    const size_t layer_cap    = cap_heads * meta_.head_dim;
    const size_t layer_act_qb = active_heads * kv_head_q_bytes(kv_mode_, meta_.head_dim);
    const size_t layer_cap_qb = cap_heads * kv_head_q_bytes(kv_mode_, meta_.head_dim);
    const size_t layer_act_sc = active_heads * kv_head_sc_count(kv_mode_, meta_.head_dim);
    const size_t layer_cap_sc = cap_heads * kv_head_sc_count(kv_mode_, meta_.head_dim);

    const size_t ssm_elems  = static_cast<size_t>(n_gdn_layers_) * meta_.ssm_dt_rank * meta_.ssm_state_size * meta_.ssm_state_size;
    const size_t conv_elems = static_cast<size_t>(n_gdn_layers_) * (meta_.ssm_conv_kernel - 1) * meta_.ssm_conv_dim();

    if (snap.ssm_state.size() != ssm_elems || snap.conv_state.size() != conv_elems) return false;

    if (kv_mode_ != KvCacheMode::FP16) {
        if (snap.k_q8.size() != static_cast<size_t>(n_fa_layers_) * layer_act_qb ||
            snap.v_q8.size() != static_cast<size_t>(n_fa_layers_) * layer_act_qb ||
            snap.k_sc.size() != static_cast<size_t>(n_fa_layers_) * layer_act_sc ||
            snap.v_sc.size() != static_cast<size_t>(n_fa_layers_) * layer_act_sc) return false;
        for (int32_t l = 0; l < n_fa_layers_; ++l) {
            if (hipMemcpy(d_k_cache_q8_ + static_cast<size_t>(l) * layer_cap_qb, snap.k_q8.data() + static_cast<size_t>(l) * layer_act_qb, layer_act_qb * sizeof(int8_t),   hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_k_scale_q8_ + static_cast<size_t>(l) * layer_cap_sc, snap.k_sc.data() + static_cast<size_t>(l) * layer_act_sc, layer_act_sc * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_v_cache_q8_ + static_cast<size_t>(l) * layer_cap_qb, snap.v_q8.data() + static_cast<size_t>(l) * layer_act_qb, layer_act_qb * sizeof(int8_t),   hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_v_scale_q8_ + static_cast<size_t>(l) * layer_cap_sc, snap.v_sc.data() + static_cast<size_t>(l) * layer_act_sc, layer_act_sc * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
        }
    } else {
        if (snap.k_cache.size() != static_cast<size_t>(n_fa_layers_) * layer_active ||
            snap.v_cache.size() != static_cast<size_t>(n_fa_layers_) * layer_active) return false;
        for (int32_t l = 0; l < n_fa_layers_; ++l) {
            if (hipMemcpy(d_k_cache_ + static_cast<size_t>(l) * layer_cap, snap.k_cache.data() + static_cast<size_t>(l) * layer_active, layer_active * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_v_cache_ + static_cast<size_t>(l) * layer_cap, snap.v_cache.data() + static_cast<size_t>(l) * layer_active, layer_active * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
        }
    }
    ssm_buf_idx_ = 0;
    if (hipMemcpy(d_ssm_state_,  snap.ssm_state.data(),  ssm_elems  * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    if (hipMemcpy(d_conv_state_, snap.conv_state.data(), conv_elems * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    if (has_mtp_ && snap.h_last.size() == meta_.n_embd) {
        if (kv_mode_ != KvCacheMode::FP16 && snap.mtp_k_q8.size() == layer_act_qb && snap.mtp_k_sc.size() == layer_act_sc) {
            if (hipMemcpy(d_mtp_k_cache_q8_, snap.mtp_k_q8.data(), layer_act_qb * sizeof(int8_t),   hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_mtp_k_scale_q8_, snap.mtp_k_sc.data(), layer_act_sc * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_mtp_v_cache_q8_, snap.mtp_v_q8.data(), layer_act_qb * sizeof(int8_t),   hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_mtp_v_scale_q8_, snap.mtp_v_sc.data(), layer_act_sc * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
        } else if (kv_mode_ == KvCacheMode::FP16 && snap.mtp_k_cache.size() == layer_active && snap.mtp_v_cache.size() == layer_active) {
            if (hipMemcpy(d_mtp_k_cache_, snap.mtp_k_cache.data(), layer_active * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
            if (hipMemcpy(d_mtp_v_cache_, snap.mtp_v_cache.data(), layer_active * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        if (hipMemcpy(d_h_last_, snap.h_last.data(), meta_.n_embd * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    }

    pos_ = snap.pos;
    if (snap.tokens.size() == static_cast<size_t>(snap.pos)) {
        token_history_ = snap.tokens;
    } else {
        token_history_.clear();
    }
    if (d_pos_) launch_set_pos(d_pos_, pos_, stream_);
    (void)hipStreamSynchronize(stream_);
    return true;
}

bool Engine::save_snapshot_file(const StateSnapshot& snap, const std::string& path, uint64_t model_sig) {
    if (snap.pos <= 0 || snap.tokens.size() != static_cast<size_t>(snap.pos)) return false;

    const bool is_quant = (snap.kv_mode != KvCacheMode::FP16);
    SnapFileHeader hdr{};
    std::memcpy(hdr.magic, kSnapMagic, sizeof(hdr.magic));
    hdr.model_sig     = model_sig;
    hdr.pos           = snap.pos;
    const bool has_mtp = !snap.h_last.empty() &&
        (is_quant ? (!snap.mtp_k_q8.empty() && !snap.mtp_k_sc.empty())
                  : (!snap.mtp_k_cache.empty() && !snap.mtp_v_cache.empty()));
    hdr.flags         = (has_mtp ? 1U : 0U) | ((static_cast<uint32_t>(snap.kv_mode) & 3U) << 1);
    hdr.n_tokens      = snap.tokens.size();
    hdr.n_k_cache     = is_quant ? snap.k_q8.size() : snap.k_cache.size();
    hdr.n_v_cache     = is_quant ? snap.v_q8.size() : snap.v_cache.size();
    hdr.n_k_scale     = is_quant ? snap.k_sc.size() : 0;
    hdr.n_v_scale     = is_quant ? snap.v_sc.size() : 0;
    hdr.n_ssm_state   = snap.ssm_state.size();
    hdr.n_conv_state  = snap.conv_state.size();
    hdr.n_mtp_k_cache = has_mtp ? (is_quant ? snap.mtp_k_q8.size() : snap.mtp_k_cache.size()) : 0;
    hdr.n_mtp_v_cache = has_mtp ? (is_quant ? snap.mtp_v_q8.size() : snap.mtp_v_cache.size()) : 0;
    hdr.n_mtp_k_scale = (has_mtp && is_quant) ? snap.mtp_k_sc.size() : 0;
    hdr.n_mtp_v_scale = (has_mtp && is_quant) ? snap.mtp_v_sc.size() : 0;
    hdr.n_h_last      = has_mtp ? snap.h_last.size() : 0;

    const std::string tmp_path = path + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;

        auto write_vec = [&](const auto& vec, uint64_t count) -> bool {
            if (count == 0) return true;
            ofs.write(reinterpret_cast<const char*>(vec.data()),
                      static_cast<std::streamsize>(count * sizeof(vec[0])));
            return ofs.good();
        };

        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        bool ok = ofs.good() && write_vec(snap.tokens, hdr.n_tokens);
        if (is_quant) {
            ok = ok && write_vec(snap.k_q8, hdr.n_k_cache) && write_vec(snap.v_q8, hdr.n_v_cache)
                    && write_vec(snap.k_sc, hdr.n_k_scale) && write_vec(snap.v_sc, hdr.n_v_scale);
        } else {
            ok = ok && write_vec(snap.k_cache, hdr.n_k_cache) && write_vec(snap.v_cache, hdr.n_v_cache);
        }
        ok = ok && write_vec(snap.ssm_state, hdr.n_ssm_state) && write_vec(snap.conv_state, hdr.n_conv_state);
        if (is_quant) {
            ok = ok && write_vec(snap.mtp_k_q8, hdr.n_mtp_k_cache) && write_vec(snap.mtp_v_q8, hdr.n_mtp_v_cache)
                    && write_vec(snap.mtp_k_sc, hdr.n_mtp_k_scale) && write_vec(snap.mtp_v_sc, hdr.n_mtp_v_scale);
        } else {
            ok = ok && write_vec(snap.mtp_k_cache, hdr.n_mtp_k_cache) && write_vec(snap.mtp_v_cache, hdr.n_mtp_v_cache);
        }
        ok = ok && write_vec(snap.h_last, hdr.n_h_last);
        ofs.flush();
        if (!ok || !ofs.good()) {
            ofs.close();
            std::remove(tmp_path.c_str());
            return false;
        }
    }

    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool Engine::load_snapshot_file(StateSnapshot& snap, const std::string& path, uint64_t model_sig) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;

    const std::streamoff file_len = ifs.tellg();
    if (file_len < static_cast<std::streamoff>(sizeof(SnapFileHeader))) return false;
    ifs.seekg(0, std::ios::beg);

    SnapFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good()) return false;

    if (std::memcmp(hdr.magic, kSnapMagic, sizeof(kSnapMagic)) != 0) return false;
    if (hdr.model_sig != model_sig) return false;
    if (hdr.pos <= 0 || hdr.n_tokens != static_cast<uint64_t>(hdr.pos)) return false;

    const auto kv_mode = static_cast<KvCacheMode>((hdr.flags >> 1) & 3U);
    const bool is_quant = (kv_mode != KvCacheMode::FP16);
    const uint64_t kv_elem_sz = is_quant ? sizeof(int8_t) : sizeof(uint16_t);
    const uint64_t expected_bytes =
        sizeof(SnapFileHeader) +
        hdr.n_tokens      * sizeof(int32_t)  +
        hdr.n_k_cache     * kv_elem_sz       +
        hdr.n_v_cache     * kv_elem_sz       +
        hdr.n_k_scale     * sizeof(uint16_t) +
        hdr.n_v_scale     * sizeof(uint16_t) +
        hdr.n_ssm_state   * sizeof(float)    +
        hdr.n_conv_state  * sizeof(float)    +
        hdr.n_mtp_k_cache * kv_elem_sz       +
        hdr.n_mtp_v_cache * kv_elem_sz       +
        hdr.n_mtp_k_scale * sizeof(uint16_t) +
        hdr.n_mtp_v_scale * sizeof(uint16_t) +
        hdr.n_h_last      * sizeof(float);
    if (static_cast<uint64_t>(file_len) != expected_bytes) return false;

    StateSnapshot tmp;
    tmp.pos     = hdr.pos;
    tmp.kv_mode = kv_mode;

    auto read_vec = [&](auto& vec, uint64_t count) -> bool {
        vec.resize(static_cast<size_t>(count));
        if (count == 0) return true;
        ifs.read(reinterpret_cast<char*>(vec.data()),
                 static_cast<std::streamsize>(count * sizeof(vec[0])));
        return ifs.good();
    };

    bool ok = read_vec(tmp.tokens, hdr.n_tokens);
    if (is_quant) {
        ok = ok && read_vec(tmp.k_q8, hdr.n_k_cache) && read_vec(tmp.v_q8, hdr.n_v_cache)
                && read_vec(tmp.k_sc, hdr.n_k_scale) && read_vec(tmp.v_sc, hdr.n_v_scale);
    } else {
        ok = ok && read_vec(tmp.k_cache, hdr.n_k_cache) && read_vec(tmp.v_cache, hdr.n_v_cache);
    }
    ok = ok && read_vec(tmp.ssm_state, hdr.n_ssm_state) && read_vec(tmp.conv_state, hdr.n_conv_state);
    if (is_quant) {
        ok = ok && read_vec(tmp.mtp_k_q8, hdr.n_mtp_k_cache) && read_vec(tmp.mtp_v_q8, hdr.n_mtp_v_cache)
                && read_vec(tmp.mtp_k_sc, hdr.n_mtp_k_scale) && read_vec(tmp.mtp_v_sc, hdr.n_mtp_v_scale);
    } else {
        ok = ok && read_vec(tmp.mtp_k_cache, hdr.n_mtp_k_cache) && read_vec(tmp.mtp_v_cache, hdr.n_mtp_v_cache);
    }
    ok = ok && read_vec(tmp.h_last, hdr.n_h_last);
    if (!ok) return false;

    snap = std::move(tmp);
    return true;
}

bool Engine::forward(const int32_t* token_ids, int32_t n_tokens, std::string* err) {
    if (n_tokens <= 0) return true;
    if (pos_ + n_tokens > max_ctx_) {
        if (err) {
            *err = "Context overflow: pos=" + std::to_string(pos_) +
                   " + n_tokens=" + std::to_string(n_tokens) +
                   " > max_ctx=" + std::to_string(max_ctx_);
        }
        return false;
    }

    // Fast M == 1 decode path: fused sdot4 kernels + static hipGraphExec_t
    if (n_tokens == 1) {
        if (has_mtp_ && pos_ > 0 && d_h_last_) {
            mtp_kv_fill(token_ids, d_h_last_, 1, pos_ - 1);
        }
        return forward_decode_one(token_ids[0], err);
    }

    // Prefill path (M > 1): chunked fused INT8 WMMA
    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min(prefill_chunk_, n_tokens - offset);
        const bool is_last  = (offset + chunk == n_tokens);
        if (has_mtp_ && pos_ > 0 && d_h_last_) {
            mtp_kv_fill(token_ids + offset, d_h_last_, 1, pos_ - 1);
        }
        if (!forward_chunk(token_ids + offset, chunk, is_last, err)) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

void Engine::emit_decode_step_kernels(int buf_idx) {
    const int n_embd     = static_cast<int>(meta_.n_embd);
    const int n_ff       = static_cast<int>(meta_.n_ff);
    const int n_vocab    = static_cast<int>(meta_.n_vocab);
    const int n_head     = static_cast<int>(meta_.n_head);
    const int n_head_kv  = static_cast<int>(meta_.n_head_kv);
    const int head_dim   = static_cast<int>(meta_.head_dim);
    const int rope_dim   = static_cast<int>(meta_.rope_dim);
    const int q_dim      = n_head * head_dim;
    const int kv_dim     = n_head_kv * head_dim;
    const int hd         = static_cast<int>(meta_.ssm_state_size);
    const int nk         = static_cast<int>(meta_.ssm_group_count);
    const int nv         = static_cast<int>(meta_.ssm_dt_rank);
    const int rep        = nv / nk;
    const int ssm_inner  = static_cast<int>(meta_.ssm_inner_size);
    const int conv_dim   = static_cast<int>(meta_.ssm_conv_dim());
    const int conv_k     = static_cast<int>(meta_.ssm_conv_kernel);
    const int h_blk      = meta_.hadamard.enabled ? static_cast<int>(meta_.hadamard.block_size) : 1024;
    const float eps      = meta_.rms_norm_eps;
    const float theta    = meta_.rope_theta;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const float* s_embd  = signs_dev(n_embd);
    const float* s_inner = signs_dev(q_dim);
    const float* s_ff    = signs_dev(n_ff);

    const size_t kv_layer_stride   = static_cast<size_t>(max_ctx_) * n_head_kv * head_dim;
    const size_t ssm_layer_stride  = static_cast<size_t>(nv) * hd * hd;
    const size_t conv_layer_stride = static_cast<size_t>(conv_k - 1) * conv_dim;

    // 0. Embedding lookup (reads d_tokens_[0]) + inverse Prism Hadamard
    launch_ptq1_get_rows(w_tok_embd_, d_tokens_, d_x_, 1, n_embd, stream_);
    if (tok_embd_hadamard_inv_) {
        launch_hadamard_inverse(d_x_, s_embd, d_x_, 1, n_embd, h_blk, stream_);
    }

    // 1. 64 Transformer trunk layers (M = 1 fused sdot4 path)
    for (uint32_t il = 0; il < meta_.n_layer; ++il) {
        const auto& L = layers_[il];

        if (!L.is_recurrent) {
            // Full Attention layer
            launch_rmsnorm_hadamard_q8(d_x_, L.attn_norm,
                                       L.attn_q_hadamard ? s_embd : nullptr,
                                       nullptr, d_q8_act_, n_embd, eps, stream_);

            float* d_qgate    = d_buf_a_;
            float* d_q        = d_buf_b_;
            float* d_k        = d_buf_b_ + q_dim;
            float* d_v        = d_k      + kv_dim;
            float* d_gate     = d_buf_c_;
            float* d_attn_out = d_buf_c_ + q_dim;

            launch_ptq1_gemv_sdot4(L.attn_q, d_q8_act_, d_qgate, 2 * q_dim, n_embd, nullptr, stream_);
            launch_ptq1_gemv_sdot4(L.attn_k, d_q8_act_, d_k,     kv_dim,    n_embd, nullptr, stream_);
            launch_ptq1_gemv_sdot4(L.attn_v, d_q8_act_, d_v,     kv_dim,    n_embd, nullptr, stream_);

            launch_q_gate_split_norm_rope_dpos(d_qgate, L.attn_q_norm, d_q, d_gate,
                                               1, n_head, head_dim, rope_dim, d_pos_, theta, eps, stream_);
            if (kv_mode_ == KvCacheMode::TQ4 || kv_mode_ == KvCacheMode::TQ2) {
                const int bits = kv_tq_bits(kv_mode_);
                const size_t q_stride  = static_cast<size_t>(max_ctx_) * n_head_kv * kv_head_q_bytes(kv_mode_, head_dim);
                const size_t sc_stride = static_cast<size_t>(max_ctx_) * n_head_kv;
                auto* kq = reinterpret_cast<uint8_t*>(d_k_cache_q8_) + static_cast<size_t>(L.fa_idx) * q_stride;
                auto* ks = d_k_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                auto* vq = reinterpret_cast<uint8_t*>(d_v_cache_q8_) + static_cast<size_t>(L.fa_idx) * q_stride;
                auto* vs = d_v_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                launch_k_norm_rope_kv_write_tq_dpos(bits, d_k, d_v, L.attn_k_norm, kq, ks, vq, vs,
                                                    1, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_);
                launch_gqa_attention_gated_tq_dpos(bits, d_q, d_gate, kq, ks, vq, vs, d_attn_out,
                                                   1, d_pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            } else if (kv_mode_ == KvCacheMode::Q8_0) {
                const size_t sc_stride = kv_layer_stride / 32;
                int8_t*   kq = d_k_cache_q8_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* ks = d_k_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                int8_t*   vq = d_v_cache_q8_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* vs = d_v_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                launch_k_norm_rope_kv_write_q8_dpos(d_k, d_v, L.attn_k_norm, kq, ks, vq, vs,
                                                    1, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_);
                launch_gqa_attention_gated_q8_dpos(d_q, d_gate, kq, ks, vq, vs, d_attn_out,
                                                   1, d_pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            } else {
                uint16_t* k_cache = d_k_cache_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* v_cache = d_v_cache_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                launch_k_norm_rope_kv_write_dpos(d_k, d_v, L.attn_k_norm, k_cache, v_cache,
                                                 1, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_);
                launch_gqa_attention_gated_dpos(d_q, d_gate, k_cache, v_cache, d_attn_out,
                                                1, d_pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            }

            launch_hadamard_q8(d_attn_out, L.attn_output_hadamard ? s_inner : nullptr,
                               d_q8_act_, q_dim, stream_);
            // Output projection + fused residual add into d_x_
            launch_ptq1_gemv_sdot4(L.attn_output, d_q8_act_, d_x_, n_embd, q_dim, d_x_, stream_);
        } else {
            // Gated DeltaNet layer: write both primal d_norm_ (for alpha/beta) and Q8 d_q8_act_
            launch_rmsnorm_hadamard_q8(d_x_, L.attn_norm,
                                       L.attn_qkv_hadamard ? s_embd : nullptr,
                                       d_norm_, d_q8_act_, n_embd, eps, stream_);

            float* d_qkv_in   = d_buf_a_;
            float* d_qkv_conv = d_buf_b_;
            float* d_alpha    = d_buf_b_ + conv_dim;
            float* d_beta     = d_alpha  + nv;
            float* d_z        = d_buf_c_;
            float* d_attn_out = d_buf_c_ + ssm_inner;

            launch_ptq1_gemv_sdot4(L.attn_qkv,  d_q8_act_, d_qkv_in, conv_dim,  n_embd, nullptr, stream_);
            launch_ptq1_gemv_sdot4(L.attn_gate, d_q8_act_, d_z,      ssm_inner, n_embd, nullptr, stream_);
            launch_f32_matmul(L.ssm_alpha, d_norm_, d_alpha, 1, nv, n_embd, stream_);
            launch_f32_matmul(L.ssm_beta,  d_norm_, d_beta,  1, nv, n_embd, stream_);

            float* base_conv = (buf_idx && d_conv_ckpt_[0]) ? d_conv_ckpt_[0] : d_conv_state_;
            float* base_ssm  = (buf_idx && d_ssm_ckpt_[0])  ? d_ssm_ckpt_[0]  : d_ssm_state_;
            float* conv_state = base_conv + static_cast<size_t>(L.gdn_idx) * conv_layer_stride;
            float* ssm_state  = base_ssm  + static_cast<size_t>(L.gdn_idx) * ssm_layer_stride;

            launch_ssm_conv1d_silu(d_qkv_in, L.ssm_conv1d, conv_state, d_qkv_conv,
                                   1, conv_dim, conv_k, stream_);
            launch_gated_delta_net(d_qkv_conv, d_z, d_alpha, d_beta,
                                   L.ssm_dt_bias, L.ssm_a, L.ssm_norm,
                                   ssm_state, d_attn_out,
                                   1, hd, nk, nv, eps, stream_);

            if (L.ssm_out_gdn_grouped) {
                launch_hadamard_gdn_grouped_q8(d_attn_out, s_inner, d_q8_act_, hd, nk, rep, stream_);
            } else {
                launch_hadamard_q8(d_attn_out, L.ssm_out_hadamard ? s_inner : nullptr,
                                   d_q8_act_, ssm_inner, stream_);
            }
            // Output projection + fused residual add into d_x_
            launch_ptq1_gemv_sdot4(L.ssm_out, d_q8_act_, d_x_, n_embd, ssm_inner, d_x_, stream_);
        }

        // Post-attention RMSNorm + Hadamard + Q8 -> Fused gate+up+SwiGLU -> Hadamard+Q8 -> ffn_down + residual
        launch_rmsnorm_hadamard_q8(d_x_, L.post_attention_norm,
                                   L.ffn_gate_hadamard ? s_embd : nullptr,
                                   nullptr, d_q8_act_, n_embd, eps, stream_);
        launch_ptq1_gemv_gate_up_swiglu_sdot4(L.ffn_gate, L.ffn_up, d_q8_act_, d_buf_a_, n_ff, n_embd, stream_);
        launch_hadamard_q8(d_buf_a_, L.ffn_down_hadamard ? s_ff : nullptr, d_q8_act_, n_ff, stream_);
        launch_ptq1_gemv_sdot4(L.ffn_down, d_q8_act_, d_x_, n_embd, n_ff, d_x_, stream_);
    }

    // 2. Advance device pos + save h_last for MTP + Final RMSNorm/Hadamard/Q8 + LM Head + GPU argmax
    launch_inc_pos(d_pos_, 1, stream_);
    if (has_mtp_ && d_h_last_) {
        (void)hipMemcpyAsync(d_h_last_, d_x_, static_cast<size_t>(n_embd) * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_);
    }
    launch_rmsnorm_hadamard_q8(d_x_, w_output_norm_,
                               output_hadamard_ ? s_embd : nullptr,
                               nullptr, d_q8_act_, n_embd, eps, stream_);
    launch_ptq1_gemv_sdot4(w_output_, d_q8_act_, d_logits_, n_vocab, n_embd, nullptr, stream_);
    launch_argmax(d_logits_, d_argmax_, n_vocab, stream_);
}

bool Engine::forward_decode_one(int32_t token_id, std::string* err) {
    if (!check_hip(hipMemcpyAsync(d_tokens_, &token_id, sizeof(int32_t),
                                  hipMemcpyHostToDevice, stream_),
                   "hipMemcpyAsync(decode_token)", err)) {
        return false;
    }

    if (use_graph_ && decode_graph_exec_[ssm_buf_idx_]) {
        if (!check_hip(hipGraphLaunch(decode_graph_exec_[ssm_buf_idx_], stream_), "hipGraphLaunch", err)) {
            return false;
        }
        pos_ += 1;
        token_history_.push_back(token_id);
        return true;
    }

    // Eager fallback (either --no-graph or graph capture unavailable)
    emit_decode_step_kernels(ssm_buf_idx_);
    pos_ += 1;
    token_history_.push_back(token_id);
    return check_hip(hipGetLastError(), "forward_decode_one kernel launch", err);
}

bool Engine::forward_chunk(const int32_t* token_ids, int32_t M, bool compute_logits, std::string* err) {
    const int n_embd     = static_cast<int>(meta_.n_embd);
    const int n_ff       = static_cast<int>(meta_.n_ff);
    const int n_vocab    = static_cast<int>(meta_.n_vocab);
    const int n_head     = static_cast<int>(meta_.n_head);
    const int n_head_kv  = static_cast<int>(meta_.n_head_kv);
    const int head_dim   = static_cast<int>(meta_.head_dim);
    const int rope_dim   = static_cast<int>(meta_.rope_dim);
    const int q_dim      = n_head * head_dim;
    const int kv_dim     = n_head_kv * head_dim;
    const int hd         = static_cast<int>(meta_.ssm_state_size);
    const int nk         = static_cast<int>(meta_.ssm_group_count);
    const int nv         = static_cast<int>(meta_.ssm_dt_rank);
    const int rep        = nv / nk;
    const int ssm_inner  = static_cast<int>(meta_.ssm_inner_size);
    const int conv_dim   = static_cast<int>(meta_.ssm_conv_dim());
    const int conv_k     = static_cast<int>(meta_.ssm_conv_kernel);
    const int h_blk      = meta_.hadamard.enabled ? static_cast<int>(meta_.hadamard.block_size) : 1024;
    const float eps      = meta_.rms_norm_eps;
    const float theta    = meta_.rope_theta;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const float* s_embd  = signs_dev(n_embd);
    const float* s_inner = signs_dev(q_dim);
    const float* s_ff    = signs_dev(n_ff);

    const size_t kv_layer_stride   = static_cast<size_t>(max_ctx_) * n_head_kv * head_dim;
    const size_t ssm_layer_stride  = static_cast<size_t>(nv) * hd * hd;
    const size_t conv_layer_stride = static_cast<size_t>(conv_k - 1) * conv_dim;

    // 0. Token embedding lookup + inverse Prism Hadamard
    if (!check_hip(hipMemcpyAsync(d_tokens_, token_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                  hipMemcpyHostToDevice, stream_),
                   "hipMemcpyAsync(tokens)", err)) {
        return false;
    }
    launch_ptq1_get_rows(w_tok_embd_, d_tokens_, d_x_, M, n_embd, stream_);
    if (tok_embd_hadamard_inv_) {
        launch_hadamard_inverse(d_x_, s_embd, d_x_, M, n_embd, h_blk, stream_);
    }

    // 1. 64 Transformer trunk layers (WMMA prefill path)
    for (uint32_t il = 0; il < meta_.n_layer; ++il) {
        const auto& L = layers_[il];

        // Pre-attention RMSNorm
        launch_rmsnorm(d_x_, L.attn_norm, d_norm_, M, n_embd, eps, stream_);

        // Attention block
        if (!L.is_recurrent) {
            const float* mm_in = d_norm_;
            if (L.attn_q_hadamard) {
                launch_hadamard_forward(d_norm_, s_embd, d_norm_h_, M, n_embd, h_blk, stream_);
                mm_in = d_norm_h_;
            }

            float* d_qgate    = d_buf_a_;
            float* d_q        = d_buf_b_;
            float* d_k        = d_buf_b_ + static_cast<size_t>(M) * q_dim;
            float* d_v        = d_k      + static_cast<size_t>(M) * kv_dim;
            float* d_gate     = d_buf_c_;
            float* d_attn_out = d_buf_c_ + static_cast<size_t>(M) * q_dim;

            launch_ptq1_matmul(L.attn_q, mm_in, d_qgate, M, 2 * q_dim, n_embd, d_scratch_q8_, stream_);
            launch_ptq1_matmul(L.attn_k, mm_in, d_k,     M, kv_dim,    n_embd, d_scratch_q8_, stream_);
            launch_ptq1_matmul(L.attn_v, mm_in, d_v,     M, kv_dim,    n_embd, d_scratch_q8_, stream_);

            launch_q_gate_split_norm_rope(d_qgate, L.attn_q_norm, d_q, d_gate,
                                          M, n_head, head_dim, rope_dim, pos_, theta, eps, stream_);
            if (kv_mode_ == KvCacheMode::TQ4 || kv_mode_ == KvCacheMode::TQ2) {
                const int bits = kv_tq_bits(kv_mode_);
                const size_t q_stride  = static_cast<size_t>(max_ctx_) * n_head_kv * kv_head_q_bytes(kv_mode_, head_dim);
                const size_t sc_stride = static_cast<size_t>(max_ctx_) * n_head_kv;
                auto* kq = reinterpret_cast<uint8_t*>(d_k_cache_q8_) + static_cast<size_t>(L.fa_idx) * q_stride;
                auto* ks = d_k_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                auto* vq = reinterpret_cast<uint8_t*>(d_v_cache_q8_) + static_cast<size_t>(L.fa_idx) * q_stride;
                auto* vs = d_v_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                launch_k_norm_rope_kv_write_tq(bits, d_k, d_v, L.attn_k_norm, kq, ks, vq, vs,
                                               M, n_head_kv, head_dim, rope_dim, pos_, theta, eps, stream_);
                launch_gqa_attention_gated_tq(bits, d_q, d_gate, kq, ks, vq, vs, d_attn_out,
                                              M, pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            } else if (kv_mode_ == KvCacheMode::Q8_0) {
                const size_t sc_stride = kv_layer_stride / 32;
                int8_t*   kq = d_k_cache_q8_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* ks = d_k_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                int8_t*   vq = d_v_cache_q8_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* vs = d_v_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                launch_k_norm_rope_kv_write_q8(d_k, d_v, L.attn_k_norm, kq, ks, vq, vs,
                                               M, n_head_kv, head_dim, rope_dim, pos_, theta, eps, stream_);
                launch_gqa_attention_gated_q8(d_q, d_gate, kq, ks, vq, vs, d_attn_out,
                                              M, pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            } else {
                uint16_t* k_cache = d_k_cache_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* v_cache = d_v_cache_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                launch_k_norm_rope_kv_write(d_k, d_v, L.attn_k_norm, k_cache, v_cache,
                                            M, n_head_kv, head_dim, rope_dim, pos_, theta, eps, stream_);
                launch_gqa_attention_gated(d_q, d_gate, k_cache, v_cache, d_attn_out,
                                           M, pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            }

            if (L.attn_output_hadamard) {
                launch_hadamard_forward(d_attn_out, s_inner, d_attn_out, M, q_dim, h_blk, stream_);
            }
            launch_ptq1_matmul(L.attn_output, d_attn_out, d_proj_, M, n_embd, q_dim, d_scratch_q8_, stream_);
        } else {
            const float* mm_in = d_norm_;
            if (L.attn_qkv_hadamard) {
                launch_hadamard_forward(d_norm_, s_embd, d_norm_h_, M, n_embd, h_blk, stream_);
                mm_in = d_norm_h_;
            }

            float* d_qkv_in     = d_buf_a_;
            float* d_qkv_conv   = d_buf_b_;
            float* d_alpha      = d_buf_b_ + static_cast<size_t>(M) * conv_dim;
            float* d_beta       = d_alpha  + static_cast<size_t>(M) * nv;
            float* d_z          = d_buf_c_;
            float* d_attn_out   = d_buf_c_ + static_cast<size_t>(M) * ssm_inner;
            float* d_attn_out_h = d_buf_d_;

            launch_ptq1_matmul(L.attn_qkv,  mm_in, d_qkv_in, M, conv_dim,  n_embd, d_scratch_q8_, stream_);
            launch_ptq1_matmul(L.attn_gate, mm_in, d_z,      M, ssm_inner, n_embd, d_scratch_q8_, stream_);
            launch_f32_matmul(L.ssm_alpha, d_norm_, d_alpha, M, nv, n_embd, stream_);
            launch_f32_matmul(L.ssm_beta,  d_norm_, d_beta,  M, nv, n_embd, stream_);

            float* conv_state = active_conv_state() + static_cast<size_t>(L.gdn_idx) * conv_layer_stride;
            float* ssm_state  = active_ssm_state()  + static_cast<size_t>(L.gdn_idx) * ssm_layer_stride;

            launch_ssm_conv1d_silu(d_qkv_in, L.ssm_conv1d, conv_state, d_qkv_conv,
                                   M, conv_dim, conv_k, stream_);
            launch_gated_delta_net(d_qkv_conv, d_z, d_alpha, d_beta,
                                   L.ssm_dt_bias, L.ssm_a, L.ssm_norm,
                                   ssm_state, d_attn_out,
                                   M, hd, nk, nv, eps, stream_);

            const float* out_proj_in = d_attn_out;
            if (L.ssm_out_gdn_grouped) {
                launch_hadamard_forward_gdn_grouped(d_attn_out, s_inner, d_attn_out_h,
                                                    M, hd, nk, rep, h_blk, stream_);
                out_proj_in = d_attn_out_h;
            } else if (L.ssm_out_hadamard) {
                launch_hadamard_forward(d_attn_out, s_inner, d_attn_out_h, M, ssm_inner, h_blk, stream_);
                out_proj_in = d_attn_out_h;
            }
            launch_ptq1_matmul(L.ssm_out, out_proj_in, d_proj_, M, n_embd, ssm_inner, d_scratch_q8_, stream_);
        }

        // Attention residual
        launch_add(d_x_, d_proj_, d_x_, M * n_embd, stream_);

        // Post-attention RMSNorm + SwiGLU FFN
        launch_rmsnorm(d_x_, L.post_attention_norm, d_norm_, M, n_embd, eps, stream_);
        const float* ffn_in = d_norm_;
        if (L.ffn_gate_hadamard) {
            launch_hadamard_forward(d_norm_, s_embd, d_norm_h_, M, n_embd, h_blk, stream_);
            ffn_in = d_norm_h_;
        }

        float* d_ffn_gate = d_buf_a_;
        float* d_ffn_up   = d_buf_b_;
        launch_ptq1_matmul(L.ffn_gate, ffn_in, d_ffn_gate, M, n_ff, n_embd, d_scratch_q8_, stream_);
        launch_ptq1_matmul(L.ffn_up,   ffn_in, d_ffn_up,   M, n_ff, n_embd, d_scratch_q8_, stream_);
        launch_swiglu(d_ffn_gate, d_ffn_up, d_ffn_gate, M * n_ff, stream_);

        if (L.ffn_down_hadamard) {
            launch_hadamard_forward(d_ffn_gate, s_ff, d_ffn_gate, M, n_ff, h_blk, stream_);
        }
        launch_ptq1_matmul(L.ffn_down, d_ffn_gate, d_proj_, M, n_embd, n_ff, d_scratch_q8_, stream_);

        // FFN residual
        launch_add(d_x_, d_proj_, d_x_, M * n_embd, stream_);
    }

    const int32_t base_pos = pos_;
    pos_ += M;
    token_history_.insert(token_history_.end(), token_ids, token_ids + M);
    // Keep device pos counter synced for subsequent static HIP Graph decode steps
    launch_set_pos(d_pos_, pos_, stream_);

    if (has_mtp_) {
        if (M >= 2) {
            mtp_kv_fill(token_ids + 1, d_x_, M - 1, base_pos);
        }
        if (d_h_last_) {
            const float* d_last = d_x_ + static_cast<size_t>(M - 1) * n_embd;
            (void)hipMemcpyAsync(d_h_last_, d_last, static_cast<size_t>(n_embd) * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_);
        }
    }

    // 2. Final RMSNorm + LM Head (last token only, using fast sdot4 GEMV) + GPU argmax
    if (compute_logits) {
        const float* d_last = d_x_ + static_cast<size_t>(M - 1) * n_embd;
        launch_rmsnorm_hadamard_q8(d_last, w_output_norm_,
                                   output_hadamard_ ? s_embd : nullptr,
                                   nullptr, d_q8_act_, n_embd, eps, stream_);
        launch_ptq1_gemv_sdot4(w_output_, d_q8_act_, d_logits_, n_vocab, n_embd, nullptr, stream_);
        launch_argmax(d_logits_, d_argmax_, n_vocab, stream_);
    }

    return check_hip(hipGetLastError(), "forward_chunk kernel launch", err);
}

int32_t Engine::sample_from_slot(int32_t slot, const SamplingParams& params, std::mt19937_64& rng) {
    const int n_vocab = static_cast<int>(meta_.n_vocab);

    if (params.temp <= 0.0f) {
        int32_t best = 0;
        (void)hipMemcpyAsync(&best, d_argmax_ + slot, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
        return best;
    }

    (void)hipMemcpyAsync(h_logits_.data(), d_logits_ + static_cast<size_t>(slot) * n_vocab,
                         static_cast<size_t>(n_vocab) * sizeof(float),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    const float inv_temp = 1.0f / params.temp;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(n_vocab);
    float max_l = -1e30f;
    for (int i = 0; i < n_vocab; ++i) {
        float v = h_logits_[i] * inv_temp;
        if (v > max_l) max_l = v;
        cand.emplace_back(v, i);
    }

    int k = (params.top_k > 0 && params.top_k < n_vocab) ? params.top_k : n_vocab;
    if (k < n_vocab) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
    }
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    double sum_p = 0.0;
    for (auto& c : cand) {
        c.first = std::exp(c.first - max_l);
        sum_p += c.first;
    }
    const float inv_sum = static_cast<float>(1.0 / sum_p);
    for (auto& c : cand) c.first *= inv_sum;

    if (params.min_p > 0.0f && !cand.empty()) {
        const float thresh = cand[0].first * params.min_p;
        size_t keep = 1;
        while (keep < cand.size() && cand[keep].first >= thresh) ++keep;
        cand.resize(keep);
    }

    if (params.top_p > 0.0f && params.top_p < 1.0f && cand.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cum += cand[keep].first;
            if (cum >= params.top_p) {
                ++keep;
                break;
            }
        }
        cand.resize(std::max<size_t>(1, keep));
    }

    double total = 0.0;
    for (const auto& c : cand) total += c.first;
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}

int32_t Engine::sample(const SamplingParams& params, std::mt19937_64& rng) {
    return sample_from_slot(0, params, rng);
}

void Engine::mtp_kv_fill(const int32_t* next_tokens, const float* d_h_seq, int32_t count, int32_t start_pos) {
    if (!has_mtp_ || count <= 0) return;
    const int n_embd    = static_cast<int>(meta_.n_embd);
    const int n_head_kv = static_cast<int>(meta_.n_head_kv);
    const int head_dim  = static_cast<int>(meta_.head_dim);
    const int rope_dim  = static_cast<int>(meta_.rope_dim);
    const int kv_dim    = n_head_kv * head_dim;
    const int h_blk     = meta_.hadamard.enabled ? static_cast<int>(meta_.hadamard.block_size) : 1024;
    const float eps     = meta_.rms_norm_eps;
    const float theta   = meta_.rope_theta;
    const float* s_embd = signs_dev(n_embd);

    for (int32_t off = 0; off < count; off += 4) {
        const int b = std::min<int>(4, count - off);
        (void)hipMemcpyAsync(d_tokens_, next_tokens + off, static_cast<size_t>(b) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_);
        launch_ptq1_get_rows(w_tok_embd_, d_tokens_, d_norm_, b, n_embd, stream_);
        if (tok_embd_hadamard_inv_) {
            launch_hadamard_inverse(d_norm_, s_embd, d_norm_, b, n_embd, h_blk, stream_);
        }
        launch_mtp_concat_norm_q8(d_norm_, d_h_seq + static_cast<size_t>(off) * n_embd,
                                  mtp_.enorm, mtp_.hnorm, d_q8_act_, b, n_embd, eps, stream_);
        launch_q4_0_gemv_sdot4(mtp_.eh_proj, d_q8_act_, d_proj_, b, n_embd, 2 * n_embd, nullptr, stream_);
        launch_rmsnorm_q8_batch(d_proj_, mtp_.attn_norm, d_q8_act_, b, n_embd, eps, stream_);

        float* d_k = d_buf_b_;
        float* d_v = d_buf_b_ + static_cast<size_t>(b) * kv_dim;
        launch_q4_0_gemv_sdot4(mtp_.attn_k, d_q8_act_, d_k, b, kv_dim, n_embd, nullptr, stream_);
        launch_q4_0_gemv_sdot4(mtp_.attn_v, d_q8_act_, d_v, b, kv_dim, n_embd, nullptr, stream_);
        if (kv_mode_ == KvCacheMode::TQ4 || kv_mode_ == KvCacheMode::TQ2) {
            launch_k_norm_rope_kv_write_tq(kv_tq_bits(kv_mode_), d_k, d_v, mtp_.attn_k_norm,
                                           reinterpret_cast<uint8_t*>(d_mtp_k_cache_q8_), d_mtp_k_scale_q8_,
                                           reinterpret_cast<uint8_t*>(d_mtp_v_cache_q8_), d_mtp_v_scale_q8_,
                                           b, n_head_kv, head_dim, rope_dim, start_pos + off, theta, eps, stream_);
        } else if (kv_mode_ == KvCacheMode::Q8_0) {
            launch_k_norm_rope_kv_write_q8(d_k, d_v, mtp_.attn_k_norm,
                                           d_mtp_k_cache_q8_, d_mtp_k_scale_q8_,
                                           d_mtp_v_cache_q8_, d_mtp_v_scale_q8_,
                                           b, n_head_kv, head_dim, rope_dim, start_pos + off, theta, eps, stream_);
        } else {
            launch_k_norm_rope_kv_write(d_k, d_v, mtp_.attn_k_norm, d_mtp_k_cache_, d_mtp_v_cache_,
                                        b, n_head_kv, head_dim, rope_dim, start_pos + off, theta, eps, stream_);
        }
    }
}

int32_t Engine::mtp_draft_one(int32_t tok_id, const float* d_h_in, float* d_h_out, int32_t mtp_pos) {
    const int n_embd    = static_cast<int>(meta_.n_embd);
    const int n_ff      = static_cast<int>(meta_.n_ff);
    const int n_vocab   = static_cast<int>(meta_.n_vocab);
    const int n_head    = static_cast<int>(meta_.n_head);
    const int n_head_kv = static_cast<int>(meta_.n_head_kv);
    const int head_dim  = static_cast<int>(meta_.head_dim);
    const int rope_dim  = static_cast<int>(meta_.rope_dim);
    const int q_dim     = n_head * head_dim;
    const int kv_dim    = n_head_kv * head_dim;
    const int h_blk     = meta_.hadamard.enabled ? static_cast<int>(meta_.hadamard.block_size) : 1024;
    const float eps     = meta_.rms_norm_eps;
    const float theta   = meta_.rope_theta;
    const float scale   = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float* s_embd = signs_dev(n_embd);

    (void)hipMemcpyAsync(d_tokens_, &tok_id, sizeof(int32_t), hipMemcpyHostToDevice, stream_);
    launch_ptq1_get_rows(w_tok_embd_, d_tokens_, d_norm_, 1, n_embd, stream_);
    if (tok_embd_hadamard_inv_) {
        launch_hadamard_inverse(d_norm_, s_embd, d_norm_, 1, n_embd, h_blk, stream_);
    }

    // [RMSNorm(e, enorm) | RMSNorm(h, hnorm)] -> Q8 -> eh_proj -> d_h_out
    launch_mtp_concat_norm_q8(d_norm_, d_h_in, mtp_.enorm, mtp_.hnorm, d_q8_act_, 1, n_embd, eps, stream_);
    launch_q4_0_gemv_sdot4(mtp_.eh_proj, d_q8_act_, d_h_out, 1, n_embd, 2 * n_embd, nullptr, stream_);

    // Full Attention (Q4_0, no Hadamard)
    launch_rmsnorm_q8_batch(d_h_out, mtp_.attn_norm, d_q8_act_, 1, n_embd, eps, stream_);
    float* d_qgate    = d_buf_a_;
    float* d_q        = d_buf_b_;
    float* d_k        = d_buf_b_ + q_dim;
    float* d_v        = d_k      + kv_dim;
    float* d_gate     = d_buf_c_;
    float* d_attn_out = d_buf_c_ + q_dim;

    launch_q4_0_gemv_sdot4(mtp_.attn_q, d_q8_act_, d_qgate, 1, 2 * q_dim, n_embd, nullptr, stream_);
    launch_q4_0_gemv_sdot4(mtp_.attn_k, d_q8_act_, d_k,     1, kv_dim,    n_embd, nullptr, stream_);
    launch_q4_0_gemv_sdot4(mtp_.attn_v, d_q8_act_, d_v,     1, kv_dim,    n_embd, nullptr, stream_);

    launch_q_gate_split_norm_rope(d_qgate, mtp_.attn_q_norm, d_q, d_gate,
                                  1, n_head, head_dim, rope_dim, mtp_pos, theta, eps, stream_);
    if (kv_mode_ == KvCacheMode::TQ4 || kv_mode_ == KvCacheMode::TQ2) {
        const int bits = kv_tq_bits(kv_mode_);
        auto* kq = reinterpret_cast<uint8_t*>(d_mtp_k_cache_q8_);
        auto* vq = reinterpret_cast<uint8_t*>(d_mtp_v_cache_q8_);
        launch_k_norm_rope_kv_write_tq(bits, d_k, d_v, mtp_.attn_k_norm,
                                       kq, d_mtp_k_scale_q8_, vq, d_mtp_v_scale_q8_,
                                       1, n_head_kv, head_dim, rope_dim, mtp_pos, theta, eps, stream_);
        launch_gqa_attention_gated_tq(bits, d_q, d_gate,
                                      kq, d_mtp_k_scale_q8_, vq, d_mtp_v_scale_q8_,
                                      d_attn_out, 1, mtp_pos, n_head, n_head_kv, head_dim, scale, stream_);
    } else if (kv_mode_ == KvCacheMode::Q8_0) {
        launch_k_norm_rope_kv_write_q8(d_k, d_v, mtp_.attn_k_norm,
                                       d_mtp_k_cache_q8_, d_mtp_k_scale_q8_,
                                       d_mtp_v_cache_q8_, d_mtp_v_scale_q8_,
                                       1, n_head_kv, head_dim, rope_dim, mtp_pos, theta, eps, stream_);
        launch_gqa_attention_gated_q8(d_q, d_gate,
                                      d_mtp_k_cache_q8_, d_mtp_k_scale_q8_,
                                      d_mtp_v_cache_q8_, d_mtp_v_scale_q8_,
                                      d_attn_out, 1, mtp_pos, n_head, n_head_kv, head_dim, scale, stream_);
    } else {
        launch_k_norm_rope_kv_write(d_k, d_v, mtp_.attn_k_norm, d_mtp_k_cache_, d_mtp_v_cache_,
                                    1, n_head_kv, head_dim, rope_dim, mtp_pos, theta, eps, stream_);
        launch_gqa_attention_gated(d_q, d_gate, d_mtp_k_cache_, d_mtp_v_cache_, d_attn_out,
                                   1, mtp_pos, n_head, n_head_kv, head_dim, scale, stream_);
    }

    launch_quantize_q8_act(d_attn_out, d_q8_act_, q_dim, stream_);
    launch_q4_0_gemv_sdot4(mtp_.attn_output, d_q8_act_, d_h_out, 1, n_embd, q_dim, d_h_out, stream_);

    // SwiGLU FFN (Q4_0, no Hadamard)
    launch_rmsnorm_q8_batch(d_h_out, mtp_.post_attn_norm, d_q8_act_, 1, n_embd, eps, stream_);
    launch_q4_0_gemv_gate_up_swiglu_sdot4(mtp_.ffn_gate, mtp_.ffn_up, d_q8_act_, d_buf_a_, 1, n_ff, n_embd, stream_);
    launch_quantize_q8_act(d_buf_a_, d_q8_act_, n_ff, stream_);
    launch_q4_0_gemv_sdot4(mtp_.ffn_down, d_q8_act_, d_h_out, 1, n_embd, n_ff, d_h_out, stream_);

    // Shared LM Head (PTQ1_0 with Hadamard!)
    launch_rmsnorm_hadamard_q8(d_h_out, mtp_.shared_head_norm,
                               output_hadamard_ ? s_embd : nullptr,
                               nullptr, d_q8_act_, n_embd, eps, stream_);
    launch_ptq1_gemv_sdot4(w_output_, d_q8_act_, d_logits_, n_vocab, n_embd, nullptr, stream_);
    launch_argmax(d_logits_, d_argmax_, n_vocab, stream_);

    int32_t draft_tok = 0;
    (void)hipMemcpyAsync(&draft_tok, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
    return draft_tok;
}

void Engine::emit_draft_one_kernels() {
    const int n_embd    = static_cast<int>(meta_.n_embd);
    const int n_ff      = static_cast<int>(meta_.n_ff);
    const int n_vocab   = static_cast<int>(meta_.n_vocab);
    const int n_head    = static_cast<int>(meta_.n_head);
    const int n_head_kv = static_cast<int>(meta_.n_head_kv);
    const int head_dim  = static_cast<int>(meta_.head_dim);
    const int rope_dim  = static_cast<int>(meta_.rope_dim);
    const int q_dim     = n_head * head_dim;
    const int kv_dim    = n_head_kv * head_dim;
    const int h_blk     = meta_.hadamard.enabled ? static_cast<int>(meta_.hadamard.block_size) : 1024;
    const float eps     = meta_.rms_norm_eps;
    const float theta   = meta_.rope_theta;
    const float scale   = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float* s_embd = signs_dev(n_embd);

    launch_ptq1_get_rows(w_tok_embd_, d_tokens_, d_norm_, 1, n_embd, stream_);
    if (tok_embd_hadamard_inv_) {
        launch_hadamard_inverse(d_norm_, s_embd, d_norm_, 1, n_embd, h_blk, stream_);
    }

    launch_mtp_concat_norm_q8(d_norm_, d_h_last_, mtp_.enorm, mtp_.hnorm, d_q8_act_, 1, n_embd, eps, stream_);
    launch_q4_0_gemv_sdot4(mtp_.eh_proj, d_q8_act_, d_mtp_h_a_, 1, n_embd, 2 * n_embd, nullptr, stream_);

    launch_rmsnorm_q8_batch(d_mtp_h_a_, mtp_.attn_norm, d_q8_act_, 1, n_embd, eps, stream_);
    float* d_qgate    = d_buf_a_;
    float* d_q        = d_buf_b_;
    float* d_k        = d_buf_b_ + q_dim;
    float* d_v        = d_k      + kv_dim;
    float* d_gate     = d_buf_c_;
    float* d_attn_out = d_buf_c_ + q_dim;

    launch_q4_0_gemv_sdot4(mtp_.attn_q, d_q8_act_, d_qgate, 1, 2 * q_dim, n_embd, nullptr, stream_);
    launch_q4_0_gemv_sdot4(mtp_.attn_k, d_q8_act_, d_k,     1, kv_dim,    n_embd, nullptr, stream_);
    launch_q4_0_gemv_sdot4(mtp_.attn_v, d_q8_act_, d_v,     1, kv_dim,    n_embd, nullptr, stream_);

    launch_q_gate_split_norm_rope_dpos(d_qgate, mtp_.attn_q_norm, d_q, d_gate,
                                       1, n_head, head_dim, rope_dim, d_pos_, theta, eps, stream_, -1);
    if (kv_mode_ == KvCacheMode::TQ4 || kv_mode_ == KvCacheMode::TQ2) {
        const int bits = kv_tq_bits(kv_mode_);
        auto* kq = reinterpret_cast<uint8_t*>(d_mtp_k_cache_q8_);
        auto* vq = reinterpret_cast<uint8_t*>(d_mtp_v_cache_q8_);
        launch_k_norm_rope_kv_write_tq_dpos(bits, d_k, d_v, mtp_.attn_k_norm,
                                            kq, d_mtp_k_scale_q8_, vq, d_mtp_v_scale_q8_,
                                            1, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_, -1);
        launch_gqa_attention_gated_tq_dpos(bits, d_q, d_gate,
                                           kq, d_mtp_k_scale_q8_, vq, d_mtp_v_scale_q8_,
                                           d_attn_out, 1, d_pos_, n_head, n_head_kv, head_dim, scale, stream_, -1);
    } else if (kv_mode_ == KvCacheMode::Q8_0) {
        launch_k_norm_rope_kv_write_q8_dpos(d_k, d_v, mtp_.attn_k_norm,
                                            d_mtp_k_cache_q8_, d_mtp_k_scale_q8_,
                                            d_mtp_v_cache_q8_, d_mtp_v_scale_q8_,
                                            1, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_, -1);
        launch_gqa_attention_gated_q8_dpos(d_q, d_gate,
                                           d_mtp_k_cache_q8_, d_mtp_k_scale_q8_,
                                           d_mtp_v_cache_q8_, d_mtp_v_scale_q8_,
                                           d_attn_out, 1, d_pos_, n_head, n_head_kv, head_dim, scale, stream_, -1);
    } else {
        launch_k_norm_rope_kv_write_dpos(d_k, d_v, mtp_.attn_k_norm, d_mtp_k_cache_, d_mtp_v_cache_,
                                         1, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_, -1);
        launch_gqa_attention_gated_dpos(d_q, d_gate, d_mtp_k_cache_, d_mtp_v_cache_, d_attn_out,
                                        1, d_pos_, n_head, n_head_kv, head_dim, scale, stream_, -1);
    }

    launch_quantize_q8_act(d_attn_out, d_q8_act_, q_dim, stream_);
    launch_q4_0_gemv_sdot4(mtp_.attn_output, d_q8_act_, d_mtp_h_a_, 1, n_embd, q_dim, d_mtp_h_a_, stream_);

    launch_rmsnorm_q8_batch(d_mtp_h_a_, mtp_.post_attn_norm, d_q8_act_, 1, n_embd, eps, stream_);
    launch_q4_0_gemv_gate_up_swiglu_sdot4(mtp_.ffn_gate, mtp_.ffn_up, d_q8_act_, d_buf_a_, 1, n_ff, n_embd, stream_);
    launch_quantize_q8_act(d_buf_a_, d_q8_act_, n_ff, stream_);
    launch_q4_0_gemv_sdot4(mtp_.ffn_down, d_q8_act_, d_mtp_h_a_, 1, n_embd, n_ff, d_mtp_h_a_, stream_);

    launch_rmsnorm_hadamard_q8(d_mtp_h_a_, mtp_.shared_head_norm,
                               output_hadamard_ ? s_embd : nullptr,
                               nullptr, d_q8_act_, n_embd, eps, stream_);
    launch_ptq1_gemv_sdot4(w_output_, d_q8_act_, d_logits_, n_vocab, n_embd, nullptr, stream_);
    launch_argmax(d_logits_, d_argmax_, n_vocab, stream_);
}

void Engine::emit_verify_batch_kernels(int32_t M, int buf_idx) {
    const int n_embd     = static_cast<int>(meta_.n_embd);
    const int n_ff       = static_cast<int>(meta_.n_ff);
    const int n_vocab    = static_cast<int>(meta_.n_vocab);
    const int n_head     = static_cast<int>(meta_.n_head);
    const int n_head_kv  = static_cast<int>(meta_.n_head_kv);
    const int head_dim   = static_cast<int>(meta_.head_dim);
    const int rope_dim   = static_cast<int>(meta_.rope_dim);
    const int q_dim      = n_head * head_dim;
    const int kv_dim     = n_head_kv * head_dim;
    const int hd         = static_cast<int>(meta_.ssm_state_size);
    const int nk         = static_cast<int>(meta_.ssm_group_count);
    const int nv         = static_cast<int>(meta_.ssm_dt_rank);
    const int rep        = nv / nk;
    const int ssm_inner  = static_cast<int>(meta_.ssm_inner_size);
    const int conv_dim   = static_cast<int>(meta_.ssm_conv_dim());
    const int conv_k     = static_cast<int>(meta_.ssm_conv_kernel);
    const int h_blk      = meta_.hadamard.enabled ? static_cast<int>(meta_.hadamard.block_size) : 1024;
    const float eps      = meta_.rms_norm_eps;
    const float theta    = meta_.rope_theta;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const float* s_embd  = signs_dev(n_embd);
    const float* s_inner = signs_dev(q_dim);
    const float* s_ff    = signs_dev(n_ff);

    const size_t kv_layer_stride   = static_cast<size_t>(max_ctx_) * n_head_kv * head_dim;
    const size_t ssm_layer_stride  = static_cast<size_t>(nv) * hd * hd;
    const size_t conv_layer_stride = static_cast<size_t>(conv_k - 1) * conv_dim;

    // 0. Embedding lookup (reads d_tokens_[0..M-1]) + inverse Prism Hadamard
    launch_ptq1_get_rows(w_tok_embd_, d_tokens_, d_x_, M, n_embd, stream_);
    if (tok_embd_hadamard_inv_) {
        launch_hadamard_inverse(d_x_, s_embd, d_x_, M, n_embd, h_blk, stream_);
    }

    // 1. 64 Transformer layers reading PTQ1_0 weights ONCE for all M tokens!
    for (uint32_t il = 0; il < meta_.n_layer; ++il) {
        const auto& L = layers_[il];

        if (!L.is_recurrent) {
            launch_rmsnorm_hadamard_q8_batch(d_x_, L.attn_norm,
                                             L.attn_q_hadamard ? s_embd : nullptr,
                                             nullptr, d_q8_act_, M, n_embd, eps, stream_);

            float* d_qgate    = d_buf_a_;
            float* d_q        = d_buf_b_;
            float* d_k        = d_buf_b_ + static_cast<size_t>(M) * q_dim;
            float* d_v        = d_k      + static_cast<size_t>(M) * kv_dim;
            float* d_gate     = d_buf_c_;
            float* d_attn_out = d_buf_c_ + static_cast<size_t>(M) * q_dim;

            launch_ptq1_gemv_sdot4_multi(L.attn_q, d_q8_act_, d_qgate, M, 2 * q_dim, n_embd, nullptr, stream_);
            launch_ptq1_gemv_sdot4_multi(L.attn_k, d_q8_act_, d_k,     M, kv_dim,    n_embd, nullptr, stream_);
            launch_ptq1_gemv_sdot4_multi(L.attn_v, d_q8_act_, d_v,     M, kv_dim,    n_embd, nullptr, stream_);

            launch_q_gate_split_norm_rope_dpos(d_qgate, L.attn_q_norm, d_q, d_gate,
                                               M, n_head, head_dim, rope_dim, d_pos_, theta, eps, stream_);
            if (kv_mode_ == KvCacheMode::TQ4 || kv_mode_ == KvCacheMode::TQ2) {
                const int bits = kv_tq_bits(kv_mode_);
                const size_t q_stride  = static_cast<size_t>(max_ctx_) * n_head_kv * kv_head_q_bytes(kv_mode_, head_dim);
                const size_t sc_stride = static_cast<size_t>(max_ctx_) * n_head_kv;
                auto* kq = reinterpret_cast<uint8_t*>(d_k_cache_q8_) + static_cast<size_t>(L.fa_idx) * q_stride;
                auto* ks = d_k_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                auto* vq = reinterpret_cast<uint8_t*>(d_v_cache_q8_) + static_cast<size_t>(L.fa_idx) * q_stride;
                auto* vs = d_v_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                launch_k_norm_rope_kv_write_tq_dpos(bits, d_k, d_v, L.attn_k_norm, kq, ks, vq, vs,
                                                    M, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_);
                launch_gqa_attention_gated_tq_dpos(bits, d_q, d_gate, kq, ks, vq, vs, d_attn_out,
                                                   M, d_pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            } else if (kv_mode_ == KvCacheMode::Q8_0) {
                const size_t sc_stride = kv_layer_stride / 32;
                int8_t*   kq = d_k_cache_q8_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* ks = d_k_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                int8_t*   vq = d_v_cache_q8_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* vs = d_v_scale_q8_ + static_cast<size_t>(L.fa_idx) * sc_stride;
                launch_k_norm_rope_kv_write_q8_dpos(d_k, d_v, L.attn_k_norm, kq, ks, vq, vs,
                                                    M, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_);
                launch_gqa_attention_gated_q8_dpos(d_q, d_gate, kq, ks, vq, vs, d_attn_out,
                                                   M, d_pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            } else {
                uint16_t* k_cache = d_k_cache_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                uint16_t* v_cache = d_v_cache_ + static_cast<size_t>(L.fa_idx) * kv_layer_stride;
                launch_k_norm_rope_kv_write_dpos(d_k, d_v, L.attn_k_norm, k_cache, v_cache,
                                                 M, n_head_kv, head_dim, rope_dim, d_pos_, theta, eps, stream_);
                launch_gqa_attention_gated_dpos(d_q, d_gate, k_cache, v_cache, d_attn_out,
                                                M, d_pos_, n_head, n_head_kv, head_dim, attn_scale, stream_);
            }

            launch_hadamard_q8_batch(d_attn_out, L.attn_output_hadamard ? s_inner : nullptr,
                                     d_q8_act_, M, q_dim, stream_);
            launch_ptq1_gemv_sdot4_multi(L.attn_output, d_q8_act_, d_x_, M, n_embd, q_dim, d_x_, stream_);
        } else {
            launch_rmsnorm_hadamard_q8_batch(d_x_, L.attn_norm,
                                             L.attn_qkv_hadamard ? s_embd : nullptr,
                                             d_norm_, d_q8_act_, M, n_embd, eps, stream_);

            float* d_qkv_in   = d_buf_a_;
            float* d_qkv_conv = d_buf_b_;
            float* d_alpha    = d_buf_b_ + static_cast<size_t>(M) * conv_dim;
            float* d_beta     = d_alpha  + static_cast<size_t>(M) * nv;
            float* d_z        = d_buf_c_;
            float* d_attn_out = d_buf_c_ + static_cast<size_t>(M) * ssm_inner;

            launch_ptq1_gemv_sdot4_multi(L.attn_qkv,  d_q8_act_, d_qkv_in, M, conv_dim,  n_embd, nullptr, stream_);
            launch_ptq1_gemv_sdot4_multi(L.attn_gate, d_q8_act_, d_z,      M, ssm_inner, n_embd, nullptr, stream_);
            launch_f32_matmul(L.ssm_alpha, d_norm_, d_alpha, M, nv, n_embd, stream_);
            launch_f32_matmul(L.ssm_beta,  d_norm_, d_beta,  M, nv, n_embd, stream_);

            const size_t ssm_off  = static_cast<size_t>(L.gdn_idx) * ssm_layer_stride;
            const size_t conv_off = static_cast<size_t>(L.gdn_idx) * conv_layer_stride;
            float* ssm_primary  = (buf_idx && d_ssm_ckpt_[0])  ? d_ssm_ckpt_[0]  : d_ssm_state_;
            float* ssm_alt      = (buf_idx && d_ssm_ckpt_[0])  ? d_ssm_state_    : d_ssm_ckpt_[0];
            float* conv_primary = (buf_idx && d_conv_ckpt_[0]) ? d_conv_ckpt_[0] : d_conv_state_;
            float* conv_alt     = (buf_idx && d_conv_ckpt_[0]) ? d_conv_state_   : d_conv_ckpt_[0];

            float* conv_state = conv_primary + conv_off;
            float* ssm_state  = ssm_primary  + ssm_off;

            // Fused single-launch Conv1D + GDN verify writing checkpoints directly (0 hipMemcpyAsync!)
            float* conv_ckpt0 = (M >= 2 && conv_alt)         ? (conv_alt         + conv_off) : nullptr;
            float* conv_ckpt1 = (M >= 3 && d_conv_ckpt_[1])  ? (d_conv_ckpt_[1]  + conv_off) : nullptr;
            float* conv_ckpt2 = (M >= 4 && d_conv_ckpt_[2])  ? (d_conv_ckpt_[2]  + conv_off) : nullptr;
            float* ssm_ckpt0  = (M >= 2 && ssm_alt)          ? (ssm_alt          + ssm_off)  : nullptr;
            float* ssm_ckpt1  = (M >= 3 && d_ssm_ckpt_[1])   ? (d_ssm_ckpt_[1]   + ssm_off)  : nullptr;
            float* ssm_ckpt2  = (M >= 4 && d_ssm_ckpt_[2])   ? (d_ssm_ckpt_[2]   + ssm_off)  : nullptr;

            launch_ssm_conv1d_silu_verify(d_qkv_in, L.ssm_conv1d, conv_state,
                                          conv_ckpt0, conv_ckpt1, conv_ckpt2,
                                          d_qkv_conv, M, conv_dim, conv_k, stream_);
            launch_gated_delta_net_verify(d_qkv_conv, d_z, d_alpha, d_beta,
                                          L.ssm_dt_bias, L.ssm_a, L.ssm_norm,
                                          ssm_state, ssm_ckpt0, ssm_ckpt1, ssm_ckpt2,
                                          d_attn_out, M, hd, nk, nv, eps, stream_);

            if (L.ssm_out_gdn_grouped) {
                launch_hadamard_gdn_grouped_q8_batch(d_attn_out, s_inner, d_q8_act_, M, hd, nk, rep, stream_);
            } else {
                launch_hadamard_q8_batch(d_attn_out, L.ssm_out_hadamard ? s_inner : nullptr,
                                         d_q8_act_, M, ssm_inner, stream_);
            }
            launch_ptq1_gemv_sdot4_multi(L.ssm_out, d_q8_act_, d_x_, M, n_embd, ssm_inner, d_x_, stream_);
        }

        // SwiGLU FFN reading ffn_gate/ffn_up/ffn_down ONCE for all M tokens!
        launch_rmsnorm_hadamard_q8_batch(d_x_, L.post_attention_norm,
                                         L.ffn_gate_hadamard ? s_embd : nullptr,
                                         nullptr, d_q8_act_, M, n_embd, eps, stream_);
        launch_ptq1_gemv_gate_up_swiglu_sdot4_multi(L.ffn_gate, L.ffn_up, d_q8_act_, d_buf_a_, M, n_ff, n_embd, stream_);
        launch_hadamard_q8_batch(d_buf_a_, L.ffn_down_hadamard ? s_ff : nullptr, d_q8_act_, M, n_ff, stream_);
        launch_ptq1_gemv_sdot4_multi(L.ffn_down, d_q8_act_, d_x_, M, n_embd, n_ff, d_x_, stream_);
    }

    // 2. Final RMSNorm + LM Head for ALL M tokens (reads output.weight ONCE!) + argmax per slot
    launch_rmsnorm_hadamard_q8_batch(d_x_, w_output_norm_,
                                     output_hadamard_ ? s_embd : nullptr,
                                     nullptr, d_q8_act_, M, n_embd, eps, stream_);
    launch_ptq1_gemv_sdot4_multi(w_output_, d_q8_act_, d_logits_, M, n_vocab, n_embd, nullptr, stream_);
    for (int j = 0; j < M; ++j) {
        launch_argmax(d_logits_ + static_cast<size_t>(j) * n_vocab, d_argmax_ + j, n_vocab, stream_);
    }
}

bool Engine::forward_verify_batch(const int32_t* token_ids, int32_t M, std::string* err) {
    if (!check_hip(hipMemcpyAsync(d_tokens_, token_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                  hipMemcpyHostToDevice, stream_),
                   "hipMemcpyAsync(verify_tokens)", err)) {
        return false;
    }

    if (M == 2 && use_graph_ && verify_m2_graph_exec_[ssm_buf_idx_]) {
        return check_hip(hipGraphLaunch(verify_m2_graph_exec_[ssm_buf_idx_], stream_), "hipGraphLaunch(verify_m2)", err);
    }

    emit_verify_batch_kernels(M, ssm_buf_idx_);
    return check_hip(hipGetLastError(), "forward_verify_batch", err);
}

bool Engine::try_ngram_draft(int32_t last_tok, int32_t& out_draft) const {
    const size_t n = token_history_.size();
    if (n < 4) return false;
    const int32_t g0 = token_history_[n - 3];
    const int32_t g1 = token_history_[n - 2];
    const int32_t g2 = token_history_[n - 1];
    const int32_t g3 = last_tok;
    const size_t min_i = (n > 4096 + 4) ? (n - 4096 - 4) : 0;
    for (size_t i = n - 4; ; --i) {
        if (token_history_[i]     == g0 &&
            token_history_[i + 1] == g1 &&
            token_history_[i + 2] == g2 &&
            token_history_[i + 3] == g3) {
            out_draft = (i + 4 < n) ? token_history_[i + 4] : last_tok;
            return true;
        }
        if (i == min_i) break;
    }
    return false;
}

bool Engine::mtp_step(int32_t last_tok, int32_t draft_k,
                      const SamplingParams& params, std::mt19937_64& rng,
                      std::vector<int32_t>& out_tokens,
                      int32_t& out_drafted, int32_t& out_accepted,
                      std::string* err) {
    out_tokens.clear();
    out_drafted  = 0;
    out_accepted = 0;

    // Fallback to standard 1-token decode if MTP unavailable or near ctx end
    const int32_t avail = max_ctx_ - pos_ - 1;
    const int32_t K = has_mtp_ ? std::min<int32_t>({draft_k, mtp_max_draft_, avail}) : 0;
    if (K <= 0 || pos_ <= 0) {
        if (!forward_decode_one(last_tok, err)) return false;
        out_tokens.push_back(sample_from_slot(0, params, rng));
        return true;
    }

    // 1. Draft K tokens: fast 0.01ms 4-gram suffix lookup for K=1, else blk.64 MTP draft
    int32_t verify_toks[4];
    verify_toks[0] = last_tok;

    static const bool s_prof = (std::getenv("BONSAI_PROFILE") != nullptr);
    hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr;
    if (s_prof) {
        (void)hipEventCreate(&ev0); (void)hipEventCreate(&ev1);
        (void)hipEventCreate(&ev2); (void)hipEventCreate(&ev3); (void)hipEventCreate(&ev4);
        (void)hipEventRecord(ev0, stream_);
    }

    int32_t ngram_tok = 0;
    if (K == 1 && enable_ngram_ && try_ngram_draft(last_tok, ngram_tok)) {
        verify_toks[1] = ngram_tok;
        // Keep blk.64 KV cache 100% in sync asynchronously without running full blk.64 draft or CPU sync
        mtp_kv_fill(&last_tok, d_h_last_, 1, pos_ - 1);
    } else if (K == 1 && use_graph_ && draft_graph_exec_) {
        (void)hipMemcpyAsync(d_tokens_, &last_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        (void)hipGraphLaunch(draft_graph_exec_, stream_);
        int32_t d_tok = 0;
        (void)hipMemcpyAsync(&d_tok, d_argmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
        verify_toks[1] = d_tok;
    } else {
        const float* cur_h = d_h_last_;
        int32_t cur_tok    = last_tok;
        for (int k = 0; k < K; ++k) {
            float* next_h = (k & 1) ? d_mtp_h_b_ : d_mtp_h_a_;
            int32_t d_tok = mtp_draft_one(cur_tok, cur_h, next_h, pos_ - 1 + k);
            verify_toks[k + 1] = d_tok;
            cur_h   = next_h;
            cur_tok = d_tok;
        }
    }
    out_drafted = K;
    if (s_prof) (void)hipEventRecord(ev1, stream_);

    // 2. Verify all M = K + 1 tokens in ONE 64-layer trunk pass
    const int32_t M = K + 1;
    const int32_t base_pos = pos_;
    if (!forward_verify_batch(verify_toks, M, err)) return false;
    if (s_prof) (void)hipEventRecord(ev2, stream_);

    // 3. Exact lossless verification (single 16B D2H sync for greedy!)
    int32_t accepted = 0;
    int32_t final_tok = 0;
    if (params.temp <= 0.0f) {
        int32_t argmax_all[4] = {0, 0, 0, 0};
        (void)hipMemcpyAsync(argmax_all, d_argmax_, static_cast<size_t>(M) * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
        for (int j = 0; j < K; ++j) {
            if (argmax_all[j] == verify_toks[j + 1]) {
                out_tokens.push_back(argmax_all[j]);
                ++accepted;
            } else {
                final_tok = argmax_all[j];
                out_tokens.push_back(final_tok);
                break;
            }
        }
        if (accepted == K) {
            final_tok = argmax_all[K];
            out_tokens.push_back(final_tok);
        }
    } else {
        for (int j = 0; j < K; ++j) {
            int32_t target_tok = sample_from_slot(j, params, rng);
            if (target_tok == verify_toks[j + 1]) {
                out_tokens.push_back(target_tok);
                ++accepted;
            } else {
                final_tok = target_tok;
                out_tokens.push_back(final_tok);
                break;
            }
        }
        if (accepted == K) {
            final_tok = sample_from_slot(K, params, rng);
            out_tokens.push_back(final_tok);
        }
    }
    out_accepted = accepted;

    // 4. Commit exact state: advance pos_, token_history_, and zero-copy rollback GDN+Conv!
    pos_ = base_pos + accepted + 1;
    token_history_.insert(token_history_.end(), verify_toks, verify_toks + accepted + 1);
    launch_set_pos(d_pos_, pos_, stream_);

    if (accepted < K) {
        if (accepted == 0 && d_ssm_ckpt_[0] && d_conv_ckpt_[0]) {
            // ZERO-COPY O(1) rollback: m=0 already wrote exact rollback state into alt buffer!
            ssm_buf_idx_ ^= 1;
        } else {
            const size_t ssm_total_bytes  = static_cast<size_t>(n_gdn_layers_) * meta_.ssm_dt_rank * meta_.ssm_state_size * meta_.ssm_state_size * sizeof(float);
            const size_t conv_total_bytes = static_cast<size_t>(n_gdn_layers_) * (meta_.ssm_conv_kernel - 1) * meta_.ssm_conv_dim() * sizeof(float);
            (void)hipMemcpyAsync(active_ssm_state(),  d_ssm_ckpt_[accepted],  ssm_total_bytes,  hipMemcpyDeviceToDevice, stream_);
            (void)hipMemcpyAsync(active_conv_state(), d_conv_ckpt_[accepted], conv_total_bytes, hipMemcpyDeviceToDevice, stream_);
        }
    }

    // Save exact trunk hidden state h_{pos_-1} for next MTP draft step
    const int n_embd = static_cast<int>(meta_.n_embd);
    (void)hipMemcpyAsync(d_h_last_, d_x_ + static_cast<size_t>(accepted) * n_embd,
                         static_cast<size_t>(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, stream_);
    if (s_prof) (void)hipEventRecord(ev3, stream_);

    // Keep blk.64 KV cache exact for any newly accepted trunk steps (if accepted >= 1, refresh pos base_pos..base_pos+accepted-1)
    if (accepted >= 1) {
        mtp_kv_fill(verify_toks + 1, d_x_, accepted, base_pos);
    }
    if (s_prof) {
        (void)hipEventRecord(ev4, stream_);
        (void)hipEventSynchronize(ev4);
        float t_draft = 0, t_verify = 0, t_rb = 0, t_kv = 0;
        (void)hipEventElapsedTime(&t_draft,  ev0, ev1);
        (void)hipEventElapsedTime(&t_verify, ev1, ev2);
        (void)hipEventElapsedTime(&t_rb,     ev2, ev3);
        (void)hipEventElapsedTime(&t_kv,     ev3, ev4);
        static int s_pstep = 0;
        if (s_pstep < 12) {
            std::fprintf(stderr, "[prof] step=%2d acc=%d | draft=%5.1fms verify=%5.1fms rb=%4.1fms kvfill=%4.1fms | sum=%5.1fms\n",
                         s_pstep, accepted, t_draft, t_verify, t_rb, t_kv, t_draft + t_verify + t_rb + t_kv);
        }
        ++s_pstep;
        (void)hipEventDestroy(ev0); (void)hipEventDestroy(ev1);
        (void)hipEventDestroy(ev2); (void)hipEventDestroy(ev3); (void)hipEventDestroy(ev4);
    }

    return true;
}

} // namespace bonsai
