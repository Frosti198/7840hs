#include "gguf.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bonsai {

namespace {

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    size_t remaining() const noexcept { return static_cast<size_t>(end - ptr); }

    template <typename T>
    bool read(T& out) noexcept {
        if (remaining() < sizeof(T)) return false;
        std::memcpy(&out, ptr, sizeof(T));
        ptr += sizeof(T);
        return true;
    }

    bool read_string_view(std::string_view& out) noexcept {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (remaining() < len) return false;
        out = std::string_view(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return true;
    }

    bool skip(size_t n) noexcept {
        if (remaining() < n) return false;
        ptr += n;
        return true;
    }

    bool skip_value(GgufValType vt) noexcept {
        switch (vt) {
            case GgufValType::UINT8:
            case GgufValType::INT8:
            case GgufValType::BOOL:    return skip(1);
            case GgufValType::UINT16:
            case GgufValType::INT16:   return skip(2);
            case GgufValType::UINT32:
            case GgufValType::INT32:
            case GgufValType::FLOAT32: return skip(4);
            case GgufValType::UINT64:
            case GgufValType::INT64:
            case GgufValType::FLOAT64: return skip(8);
            case GgufValType::STRING: {
                std::string_view s;
                return read_string_view(s);
            }
            case GgufValType::ARRAY: {
                uint32_t atype_raw = 0;
                uint64_t alen = 0;
                if (!read(atype_raw) || !read(alen)) return false;
                auto atype = static_cast<GgufValType>(atype_raw);
                // Fast fixed-size array skip
                size_t elem_sz = 0;
                switch (atype) {
                    case GgufValType::UINT8:
                    case GgufValType::INT8:
                    case GgufValType::BOOL:    elem_sz = 1; break;
                    case GgufValType::UINT16:
                    case GgufValType::INT16:   elem_sz = 2; break;
                    case GgufValType::UINT32:
                    case GgufValType::INT32:
                    case GgufValType::FLOAT32: elem_sz = 4; break;
                    case GgufValType::UINT64:
                    case GgufValType::INT64:
                    case GgufValType::FLOAT64: elem_sz = 8; break;
                    default: elem_sz = 0; break;
                }
                if (elem_sz > 0) {
                    if (alen > remaining() / elem_sz) return false;
                    return skip(static_cast<size_t>(alen) * elem_sz);
                }
                for (uint64_t i = 0; i < alen; ++i) {
                    if (!skip_value(atype)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }

    bool read_u32_any(GgufValType vt, uint32_t& out) noexcept {
        switch (vt) {
            case GgufValType::UINT32: return read(out);
            case GgufValType::INT32:  { int32_t v; if (!read(v)) return false; out = static_cast<uint32_t>(v); return true; }
            case GgufValType::UINT64: { uint64_t v; if (!read(v)) return false; out = static_cast<uint32_t>(v); return true; }
            case GgufValType::INT64:  { int64_t v; if (!read(v)) return false; out = static_cast<uint32_t>(v); return true; }
            default: return false;
        }
    }

    bool read_i32_any(GgufValType vt, int32_t& out) noexcept {
        switch (vt) {
            case GgufValType::INT32:  return read(out);
            case GgufValType::UINT32: { uint32_t v; if (!read(v)) return false; out = static_cast<int32_t>(v); return true; }
            case GgufValType::INT64:  { int64_t v; if (!read(v)) return false; out = static_cast<int32_t>(v); return true; }
            default: return false;
        }
    }

    bool read_f32_any(GgufValType vt, float& out) noexcept {
        switch (vt) {
            case GgufValType::FLOAT32: return read(out);
            case GgufValType::FLOAT64: { double v; if (!read(v)) return false; out = static_cast<float>(v); return true; }
            default: return false;
        }
    }
};

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.substr(s.size() - suffix.size()) == suffix;
}

} // namespace

GgufFile::~GgufFile() {
    close();
}

GgufFile::GgufFile(GgufFile&& other) noexcept
    : fd_(other.fd_),
      base_(other.base_),
      file_size_(other.file_size_),
      data_offset_(other.data_offset_),
      version_(other.version_),
      alignment_(other.alignment_),
      meta_(std::move(other.meta_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      vocab_tokens_(std::move(other.vocab_tokens_)),
      vocab_token_types_(std::move(other.vocab_token_types_)),
      vocab_merges_(std::move(other.vocab_merges_)) {
    other.fd_ = -1;
    other.base_ = nullptr;
    other.file_size_ = 0;
}

GgufFile& GgufFile::operator=(GgufFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_                = other.fd_;
        base_              = other.base_;
        file_size_         = other.file_size_;
        data_offset_       = other.data_offset_;
        version_           = other.version_;
        alignment_         = other.alignment_;
        meta_              = std::move(other.meta_);
        tensors_           = std::move(other.tensors_);
        tensor_index_      = std::move(other.tensor_index_);
        vocab_tokens_      = std::move(other.vocab_tokens_);
        vocab_token_types_ = std::move(other.vocab_token_types_);
        vocab_merges_      = std::move(other.vocab_merges_);
        other.fd_          = -1;
        other.base_        = nullptr;
        other.file_size_   = 0;
    }
    return *this;
}

void GgufFile::close() {
    if (base_ != nullptr) {
        munmap(base_, file_size_);
        base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    data_offset_ = 0;
    tensors_.clear();
    tensor_index_.clear();
    vocab_tokens_.clear();
    vocab_token_types_.clear();
    vocab_merges_.clear();
}

bool GgufFile::open(const std::string& path, std::string* err) {
    close();

    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        close();
        return false;
    };

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return fail("Failed to open GGUF file: " + path);

    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        return fail("Invalid GGUF file size: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);

    base_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (base_ == MAP_FAILED) {
        base_ = nullptr;
        return fail("mmap failed for GGUF file: " + path);
    }
    // Hint kernel that header/metadata will be read sequentially first
    madvise(base_, file_size_, MADV_SEQUENTIAL);

    const auto* bytes = static_cast<const uint8_t*>(base_);
    Cursor cur{bytes, bytes + file_size_};

    if (std::memcmp(cur.ptr, "GGUF", 4) != 0) {
        return fail("Not a GGUF file (bad magic)");
    }
    cur.skip(4);

    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read(version_) || !cur.read(n_tensors) || !cur.read(n_kv)) {
        return fail("Truncated GGUF header");
    }
    if (version_ < 2 || version_ > 3) {
        return fail("Unsupported GGUF version: " + std::to_string(version_));
    }

    alignment_ = 32;
    meta_ = ModelMeta{};

    std::vector<int32_t> hadamard_sign_widths;
    std::vector<int32_t> hadamard_sign_values;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string_view key;
        uint32_t vt_raw = 0;
        if (!cur.read_string_view(key) || !cur.read(vt_raw)) {
            return fail("Truncated GGUF KV entry");
        }
        auto vt = static_cast<GgufValType>(vt_raw);

        bool handled = true;
        if (key == "general.alignment") {
            if (!cur.read_u32_any(vt, alignment_)) return fail("Bad general.alignment");
        } else if (key == "general.architecture" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad general.architecture");
            meta_.arch = std::string(s);
        } else if (key == "general.name" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad general.name");
            meta_.name = std::string(s);
        } else if (key == "general.file_type") {
            if (!cur.read_u32_any(vt, meta_.file_type)) return fail("Bad general.file_type");
        } else if (key == "general.quantization_version") {
            if (!cur.read_u32_any(vt, meta_.quantization_version)) return fail("Bad general.quantization_version");
        } else if (key == "general.sampling.top_k") {
            if (!cur.read_i32_any(vt, meta_.default_top_k)) return fail("Bad sampling.top_k");
        } else if (key == "general.sampling.top_p") {
            if (!cur.read_f32_any(vt, meta_.default_top_p)) return fail("Bad sampling.top_p");
        } else if (key == "general.sampling.min_p") {
            if (!cur.read_f32_any(vt, meta_.default_min_p)) return fail("Bad sampling.min_p");
        } else if (key == "general.sampling.temp") {
            if (!cur.read_f32_any(vt, meta_.default_temp)) return fail("Bad sampling.temp");
        } else if (ends_with(key, ".block_count")) {
            if (!cur.read_u32_any(vt, meta_.n_block_total)) return fail("Bad block_count");
        } else if (ends_with(key, ".nextn_predict_layers")) {
            if (!cur.read_u32_any(vt, meta_.n_nextn_layers)) return fail("Bad nextn_predict_layers");
        } else if (ends_with(key, ".context_length")) {
            if (!cur.read_u32_any(vt, meta_.n_ctx_train)) return fail("Bad context_length");
        } else if (ends_with(key, ".embedding_length")) {
            if (!cur.read_u32_any(vt, meta_.n_embd)) return fail("Bad embedding_length");
        } else if (ends_with(key, ".feed_forward_length")) {
            if (!cur.read_u32_any(vt, meta_.n_ff)) return fail("Bad feed_forward_length");
        } else if (ends_with(key, ".attention.head_count")) {
            if (!cur.read_u32_any(vt, meta_.n_head)) return fail("Bad attention.head_count");
        } else if (ends_with(key, ".attention.head_count_kv")) {
            if (!cur.read_u32_any(vt, meta_.n_head_kv)) return fail("Bad attention.head_count_kv");
        } else if (ends_with(key, ".attention.key_length")) {
            if (!cur.read_u32_any(vt, meta_.head_dim)) return fail("Bad attention.key_length");
        } else if (ends_with(key, ".attention.layer_norm_rms_epsilon")) {
            if (!cur.read_f32_any(vt, meta_.rms_norm_eps)) return fail("Bad layer_norm_rms_epsilon");
        } else if (ends_with(key, ".rope.freq_base")) {
            if (!cur.read_f32_any(vt, meta_.rope_theta)) return fail("Bad rope.freq_base");
        } else if (ends_with(key, ".rope.dimension_count")) {
            if (!cur.read_u32_any(vt, meta_.rope_dim)) return fail("Bad rope.dimension_count");
        } else if (ends_with(key, ".rope.dimension_sections") && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen)) return fail("Bad rope.dimension_sections");
            auto atype = static_cast<GgufValType>(atype_raw);
            for (uint64_t j = 0; j < alen; ++j) {
                uint32_t v = 0;
                if (!cur.read_u32_any(atype, v)) return fail("Bad rope.dimension_sections elem");
                if (j < 4) meta_.rope_sections[j] = v;
            }
        } else if (ends_with(key, ".full_attention_interval")) {
            if (!cur.read_u32_any(vt, meta_.full_attn_interval)) return fail("Bad full_attention_interval");
        } else if (ends_with(key, ".ssm.conv_kernel")) {
            if (!cur.read_u32_any(vt, meta_.ssm_conv_kernel)) return fail("Bad ssm.conv_kernel");
        } else if (ends_with(key, ".ssm.state_size")) {
            if (!cur.read_u32_any(vt, meta_.ssm_state_size)) return fail("Bad ssm.state_size");
        } else if (ends_with(key, ".ssm.group_count")) {
            if (!cur.read_u32_any(vt, meta_.ssm_group_count)) return fail("Bad ssm.group_count");
        } else if (ends_with(key, ".ssm.time_step_rank")) {
            if (!cur.read_u32_any(vt, meta_.ssm_dt_rank)) return fail("Bad ssm.time_step_rank");
        } else if (ends_with(key, ".ssm.inner_size")) {
            if (!cur.read_u32_any(vt, meta_.ssm_inner_size)) return fail("Bad ssm.inner_size");
        }
        // Prism Hadamard KV keys
        else if (key == "prism.hadamard.version") {
            if (!cur.read_u32_any(vt, meta_.hadamard.version)) return fail("Bad prism.hadamard.version");
            meta_.hadamard.enabled = (meta_.hadamard.version > 0);
        } else if (key == "prism.hadamard.block_size") {
            if (!cur.read_u32_any(vt, meta_.hadamard.block_size)) return fail("Bad prism.hadamard.block_size");
        } else if (key == "prism.hadamard.transform" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad prism.hadamard.transform");
            meta_.hadamard.transform = std::string(s);
        } else if (key == "prism.hadamard.axis" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad prism.hadamard.axis");
            meta_.hadamard.axis = std::string(s);
        } else if (key == "prism.hadamard.sign_mode" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad prism.hadamard.sign_mode");
            meta_.hadamard.sign_mode = std::string(s);
        } else if (key == "prism.hadamard.gdn_v_grouped" && vt == GgufValType::BOOL) {
            uint8_t b = 0;
            if (!cur.read(b)) return fail("Bad prism.hadamard.gdn_v_grouped");
            meta_.hadamard.gdn_v_grouped = (b != 0);
        } else if (key == "prism.hadamard.weight_names" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen) ||
                static_cast<GgufValType>(atype_raw) != GgufValType::STRING) {
                return fail("Bad prism.hadamard.weight_names");
            }
            meta_.hadamard.weight_names.reserve(static_cast<size_t>(alen));
            for (uint64_t j = 0; j < alen; ++j) {
                std::string_view s;
                if (!cur.read_string_view(s)) return fail("Bad prism.hadamard.weight_names elem");
                meta_.hadamard.weight_names.emplace(s);
            }
        } else if (key == "prism.hadamard.inverse_weight_names" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen) ||
                static_cast<GgufValType>(atype_raw) != GgufValType::STRING) {
                return fail("Bad prism.hadamard.inverse_weight_names");
            }
            for (uint64_t j = 0; j < alen; ++j) {
                std::string_view s;
                if (!cur.read_string_view(s)) return fail("Bad prism.hadamard.inverse_weight_names elem");
                meta_.hadamard.inverse_weight_names.emplace(s);
            }
        } else if (key == "prism.hadamard.sign_widths" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen)) return fail("Bad prism.hadamard.sign_widths");
            auto atype = static_cast<GgufValType>(atype_raw);
            hadamard_sign_widths.resize(static_cast<size_t>(alen));
            for (uint64_t j = 0; j < alen; ++j) {
                if (!cur.read_i32_any(atype, hadamard_sign_widths[j])) {
                    return fail("Bad prism.hadamard.sign_widths elem");
                }
            }
        } else if (key == "prism.hadamard.sign_values" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen)) return fail("Bad prism.hadamard.sign_values");
            auto atype = static_cast<GgufValType>(atype_raw);
            hadamard_sign_values.resize(static_cast<size_t>(alen));
            if (atype == GgufValType::INT32) {
                const size_t nbytes = static_cast<size_t>(alen) * sizeof(int32_t);
                if (cur.remaining() < nbytes) return fail("Truncated prism.hadamard.sign_values");
                std::memcpy(hadamard_sign_values.data(), cur.ptr, nbytes);
                cur.ptr += nbytes;
            } else {
                for (uint64_t j = 0; j < alen; ++j) {
                    if (!cur.read_i32_any(atype, hadamard_sign_values[j])) {
                        return fail("Bad prism.hadamard.sign_values elem");
                    }
                }
            }
        }
        // Tokenizer KV keys
        else if (key == "tokenizer.ggml.model" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad tokenizer.ggml.model");
            meta_.tokenizer_model = std::string(s);
        } else if (key == "tokenizer.ggml.pre" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad tokenizer.ggml.pre");
            meta_.tokenizer_pre = std::string(s);
        } else if (key == "tokenizer.chat_template" && vt == GgufValType::STRING) {
            std::string_view s;
            if (!cur.read_string_view(s)) return fail("Bad tokenizer.chat_template");
            meta_.chat_template = std::string(s);
        } else if (key == "tokenizer.ggml.bos_token_id") {
            if (!cur.read_u32_any(vt, meta_.bos_token_id)) return fail("Bad bos_token_id");
        } else if (key == "tokenizer.ggml.eos_token_id") {
            if (!cur.read_u32_any(vt, meta_.eos_token_id)) return fail("Bad eos_token_id");
        } else if (key == "tokenizer.ggml.padding_token_id") {
            if (!cur.read_u32_any(vt, meta_.pad_token_id)) return fail("Bad padding_token_id");
        } else if (key == "tokenizer.ggml.add_bos_token" && vt == GgufValType::BOOL) {
            uint8_t b = 0;
            if (!cur.read(b)) return fail("Bad add_bos_token");
            meta_.add_bos_token = (b != 0);
        } else if (key == "tokenizer.ggml.tokens" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen) ||
                static_cast<GgufValType>(atype_raw) != GgufValType::STRING) {
                return fail("Bad tokenizer.ggml.tokens");
            }
            vocab_tokens_.resize(static_cast<size_t>(alen));
            for (uint64_t j = 0; j < alen; ++j) {
                if (!cur.read_string_view(vocab_tokens_[j])) return fail("Truncated tokenizer.ggml.tokens");
            }
            meta_.n_vocab = static_cast<uint32_t>(alen);
        } else if (key == "tokenizer.ggml.token_type" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen)) return fail("Bad tokenizer.ggml.token_type");
            auto atype = static_cast<GgufValType>(atype_raw);
            vocab_token_types_.resize(static_cast<size_t>(alen));
            if (atype == GgufValType::INT32) {
                const size_t nbytes = static_cast<size_t>(alen) * sizeof(int32_t);
                if (cur.remaining() < nbytes) return fail("Truncated tokenizer.ggml.token_type");
                std::memcpy(vocab_token_types_.data(), cur.ptr, nbytes);
                cur.ptr += nbytes;
            } else {
                for (uint64_t j = 0; j < alen; ++j) {
                    if (!cur.read_i32_any(atype, vocab_token_types_[j])) {
                        return fail("Bad tokenizer.ggml.token_type elem");
                    }
                }
            }
        } else if (key == "tokenizer.ggml.merges" && vt == GgufValType::ARRAY) {
            uint32_t atype_raw = 0;
            uint64_t alen = 0;
            if (!cur.read(atype_raw) || !cur.read(alen) ||
                static_cast<GgufValType>(atype_raw) != GgufValType::STRING) {
                return fail("Bad tokenizer.ggml.merges");
            }
            vocab_merges_.resize(static_cast<size_t>(alen));
            for (uint64_t j = 0; j < alen; ++j) {
                if (!cur.read_string_view(vocab_merges_[j])) return fail("Truncated tokenizer.ggml.merges");
            }
        } else {
            handled = false;
        }

        if (!handled) {
            if (!cur.skip_value(vt)) {
                return fail("Failed to skip GGUF KV value for key: " + std::string(key));
            }
        }
    }

    // Derive trunk layer count (exclude MTP NextN layers from main pass)
    meta_.n_layer = (meta_.n_block_total >= meta_.n_nextn_layers)
                        ? (meta_.n_block_total - meta_.n_nextn_layers)
                        : meta_.n_block_total;
    if (meta_.head_dim == 0 && meta_.n_head > 0) {
        meta_.head_dim = meta_.n_embd / meta_.n_head;
    }

    // Unpack Hadamard explicit signs per width
    if (meta_.hadamard.enabled && !hadamard_sign_widths.empty()) {
        size_t off = 0;
        for (int32_t w : hadamard_sign_widths) {
            if (w <= 0 || off + static_cast<size_t>(w) > hadamard_sign_values.size()) {
                return fail("Invalid prism.hadamard sign_widths/sign_values");
            }
            std::vector<float> vec(static_cast<size_t>(w));
            for (int32_t j = 0; j < w; ++j) {
                vec[j] = static_cast<float>(hadamard_sign_values[off + j]);
            }
            meta_.hadamard.signs.emplace(w, std::move(vec));
            off += static_cast<size_t>(w);
        }
    }

    // Parse tensor table
    tensors_.resize(static_cast<size_t>(n_tensors));
    tensor_index_.reserve(static_cast<size_t>(n_tensors) * 2);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo& ti = tensors_[i];
        std::string_view name_sv;
        if (!cur.read_string_view(name_sv) || !cur.read(ti.n_dims)) {
            return fail("Truncated GGUF tensor header");
        }
        if (ti.n_dims > 4) {
            return fail("Tensor has >4 dims: " + std::string(name_sv));
        }
        ti.name = std::string(name_sv);
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!cur.read(ti.dims[d])) return fail("Truncated tensor dims");
        }
        uint32_t ttype_raw = 0;
        if (!cur.read(ttype_raw) || !cur.read(ti.offset)) {
            return fail("Truncated tensor type/offset");
        }
        ti.type   = static_cast<GgmlType>(ttype_raw);
        ti.nbytes = ggml_tensor_nbytes(ti.type, ti.nelements());

        if (meta_.hadamard.enabled) {
            ti.is_hadamard_folded  = meta_.hadamard.weight_names.count(ti.name) > 0;
            ti.is_hadamard_inverse = meta_.hadamard.inverse_weight_names.count(ti.name) > 0;
            ti.is_gdn_v_grouped    = meta_.hadamard.gdn_v_grouped &&
                                     ti.is_hadamard_folded &&
                                     ends_with(ti.name, ".ssm_out.weight");
        }
    }

    // Compute aligned data section start
    const size_t pos = static_cast<size_t>(cur.ptr - bytes);
    const size_t align = alignment_ > 0 ? alignment_ : 32;
    data_offset_ = (pos + align - 1) / align * align;
    if (data_offset_ > file_size_) {
        return fail("GGUF data_offset exceeds file size");
    }

    for (size_t i = 0; i < tensors_.size(); ++i) {
        TensorInfo& ti = tensors_[i];
        if (data_offset_ + ti.offset + ti.nbytes > file_size_) {
            return fail("Tensor out of bounds: " + ti.name);
        }
        ti.data = bytes + data_offset_ + ti.offset;
        tensor_index_.emplace(ti.name, i);
    }

    return true;
}

const TensorInfo* GgufFile::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const TensorInfo& GgufFile::require_tensor(std::string_view name) const {
    const TensorInfo* t = find_tensor(name);
    if (!t) {
        throw std::runtime_error("Missing required GGUF tensor: " + std::string(name));
    }
    return *t;
}

} // namespace bonsai
