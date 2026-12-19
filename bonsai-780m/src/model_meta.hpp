#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bonsai {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    BF16    = 30,
    PTQ1_0  = 143, // Prism ternary quantization: 128 weights per 28-byte block
    UNKNOWN = 0xFFFFFFFFu
};

inline uint32_t ggml_type_block_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return 1;
        case GgmlType::F16:    return 1;
        case GgmlType::BF16:   return 1;
        case GgmlType::Q4_0:   return 32;
        case GgmlType::Q4_1:   return 32;
        case GgmlType::Q5_0:   return 32;
        case GgmlType::Q5_1:   return 32;
        case GgmlType::Q8_0:   return 32;
        case GgmlType::Q8_1:   return 32;
        case GgmlType::Q2_K:   return 256;
        case GgmlType::Q3_K:   return 256;
        case GgmlType::Q4_K:   return 256;
        case GgmlType::Q5_K:   return 256;
        case GgmlType::Q6_K:   return 256;
        case GgmlType::PTQ1_0: return 128;
        default:               return 0;
    }
}

inline uint32_t ggml_type_byte_size(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return 4;
        case GgmlType::F16:    return 2;
        case GgmlType::BF16:   return 2;
        case GgmlType::Q4_0:   return 18;
        case GgmlType::Q4_1:   return 20;
        case GgmlType::Q5_0:   return 22;
        case GgmlType::Q5_1:   return 24;
        case GgmlType::Q8_0:   return 34;
        case GgmlType::Q8_1:   return 36;
        case GgmlType::Q2_K:   return 84;
        case GgmlType::Q3_K:   return 110;
        case GgmlType::Q4_K:   return 144;
        case GgmlType::Q5_K:   return 176;
        case GgmlType::Q6_K:   return 210;
        case GgmlType::PTQ1_0: return 28;
        default:               return 0;
    }
}

inline const char* ggml_type_name(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:    return "F32";
        case GgmlType::F16:    return "F16";
        case GgmlType::BF16:   return "BF16";
        case GgmlType::Q4_0:   return "Q4_0";
        case GgmlType::Q8_0:   return "Q8_0";
        case GgmlType::PTQ1_0: return "PTQ1_0";
        default:               return "UNKNOWN";
    }
}

inline uint64_t ggml_tensor_nbytes(GgmlType t, uint64_t nelements) noexcept {
    const uint32_t bs = ggml_type_block_size(t);
    const uint32_t ts = ggml_type_byte_size(t);
    if (bs == 0 || ts == 0) return 0;
    return (nelements / bs) * static_cast<uint64_t>(ts);
}

struct TensorInfo {
    std::string name;
    uint32_t    n_dims   = 0;
    uint64_t    dims[4]  = {1, 1, 1, 1}; // GGUF order: dims[0] is innermost (K for [K, N])
    GgmlType    type     = GgmlType::UNKNOWN;
    uint64_t    offset   = 0;            // byte offset relative to GGUF data section
    uint64_t    nbytes   = 0;
    const void* data     = nullptr;      // pointer into mmap'd GGUF file

    // Prism Hadamard annotations populated from GGUF KV metadata
    bool is_hadamard_folded  = false;    // weight is W_f = W * D * H -> transform x = H(D * x)
    bool is_hadamard_inverse = false;    // latent lookup table -> restore h = D * (H * z)
    bool is_gdn_v_grouped    = false;    // blk.*.ssm_out.weight: permute [hd, nk, rep] -> [hd, rep, nk] before D, H

    uint64_t nelements() const noexcept {
        uint64_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= dims[i];
        return n;
    }
};

struct HadamardMeta {
    bool     enabled       = false;
    uint32_t version       = 0;
    uint32_t block_size    = 0;     // 1024 for Ternary-Bonsai-2.5-27B
    bool     gdn_v_grouped = false; // true for Qwen3.5 GDN ssm_out.weight
    std::string transform;          // "normalized-sylvester-walsh-hadamard"
    std::string axis;               // "input-last-dimension"
    std::string sign_mode;          // "explicit" or "identity"

    // Map from input width (e.g. 5120, 6144, 17408) -> vector of +1.0f / -1.0f signs
    std::unordered_map<int32_t, std::vector<float>> signs;

    std::unordered_set<std::string> weight_names;
    std::unordered_set<std::string> inverse_weight_names;

    const std::vector<float>* find_signs(int32_t width) const noexcept {
        auto it = signs.find(width);
        return it == signs.end() ? nullptr : &it->second;
    }
};

struct ModelMeta {
    // General
    std::string arch; // "qwen35"
    std::string name; // "Ternary-Bonsai-2.5-27B"
    uint32_t    file_type            = 0;
    uint32_t    quantization_version = 0;

    // Core transformer dimensions
    uint32_t n_block_total      = 0;        // 65 (64 trunk + 1 MTP)
    uint32_t n_nextn_layers     = 0;        // 1
    uint32_t n_layer            = 0;        // 64 (trunk layers executed in main pass)
    uint32_t n_ctx_train        = 0;        // 262144
    uint32_t n_embd             = 0;        // 5120
    uint32_t n_ff               = 0;        // 17408
    uint32_t n_vocab            = 0;        // 248320

    // Full attention parameters (layers where (il + 1) % full_attn_interval == 0)
    uint32_t n_head             = 0;        // 24
    uint32_t n_head_kv          = 0;        // 4
    uint32_t head_dim           = 0;        // 256
    uint32_t rope_dim           = 0;        // 64 (partial IMROPE)
    uint32_t rope_sections[4]   = {0, 0, 0, 0}; // {11, 11, 10, 0}
    float    rope_theta         = 10000000.0f;
    float    rms_norm_eps       = 1e-6f;
    uint32_t full_attn_interval = 4;

    // Linear attention (Gated DeltaNet) parameters (layers where (il + 1) % full_attn_interval != 0)
    uint32_t ssm_conv_kernel    = 4;
    uint32_t ssm_state_size     = 128;      // head_k_dim = head_v_dim = 128
    uint32_t ssm_group_count    = 16;       // num_k_heads = 16
    uint32_t ssm_dt_rank        = 48;       // num_v_heads = 48
    uint32_t ssm_inner_size     = 6144;     // 48 * 128

    // Tokenizer metadata
    std::string tokenizer_model;            // "gpt2"
    std::string tokenizer_pre;              // "qwen35"
    std::string chat_template;
    uint32_t    bos_token_id   = 248044;
    uint32_t    eos_token_id   = 248046;
    uint32_t    pad_token_id   = 248044;
    bool        add_bos_token  = false;

    // Sampling defaults from GGUF
    int32_t default_top_k = 20;
    float   default_top_p = 0.95f;
    float   default_min_p = 0.05f;
    float   default_temp  = 1.0f;

    // Prism Hadamard folding metadata
    HadamardMeta hadamard;

    bool is_recurrent_layer(uint32_t il) const noexcept {
        if (il >= n_layer) return false; // MTP layers are full attention
        if (full_attn_interval == 0) return false;
        return ((il + 1) % full_attn_interval) != 0;
    }

    uint32_t ssm_key_dim() const noexcept { return ssm_state_size * ssm_group_count; }
    uint32_t ssm_val_dim() const noexcept { return ssm_inner_size; }
    uint32_t ssm_conv_dim() const noexcept { return 2 * ssm_key_dim() + ssm_val_dim(); }
};

} // namespace bonsai
