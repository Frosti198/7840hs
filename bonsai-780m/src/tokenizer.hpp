#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bonsai {

// Fast zero-dependency GPT-2 byte-level BPE tokenizer with Qwen3.5 pre-tokenizer
// and chat template support.
// Note: Tokenizer holds string_view references into GgufFile's mmap buffer, so
// the GgufFile instance must outlive this Tokenizer.
class Tokenizer {
public:
    Tokenizer() = default;

    bool init(const GgufFile& gguf, std::string* err = nullptr);

    // Encode UTF-8 text into token IDs.
    // If add_bos is true, prepends bos_id() (note: Qwen3.5 default add_bos_token is false).
    // If parse_special is true, control/user-defined tokens like <|im_start|>, <think> are matched verbatim.
    std::vector<int32_t> encode(std::string_view text,
                                bool add_bos = false,
                                bool parse_special = true) const;

    // Decode a single token ID to UTF-8 bytes.
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Decode a sequence of token IDs to UTF-8 bytes.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;

    // Format a single-turn user prompt with Qwen3.5 ChatML template.
    // enable_thinking=true  -> "...<|im_start|>assistant\n<think>\n"
    // enable_thinking=false -> "...<|im_start|>assistant\n<think>\n\n</think>\n\n"
    std::string format_chat(std::string_view user_prompt,
                            bool enable_thinking = true,
                            std::string_view system_prompt = "") const;

    bool is_eog(int32_t id) const noexcept {
        return id == eos_id_ || id == bos_id_;
    }

    bool is_special(int32_t id) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
        const int32_t t = token_types_[id];
        return t == 3 || t == 4; // CONTROL or USER_DEFINED
    }

    int32_t vocab_size() const noexcept { return static_cast<int32_t>(tokens_.size()); }
    int32_t bos_id() const noexcept { return bos_id_; }
    int32_t eos_id() const noexcept { return eos_id_; }
    int32_t pad_id() const noexcept { return pad_id_; }
    bool    add_bos_default() const noexcept { return add_bos_default_; }

    int32_t token_to_id(std::string_view token) const noexcept;
    std::string_view id_to_raw_token(int32_t id) const noexcept;

private:
    struct MergePair {
        std::string_view a;
        std::string_view b;
        bool operator==(const MergePair& o) const noexcept { return a == o.a && b == o.b; }
    };

    struct MergePairHash {
        size_t operator()(const MergePair& p) const noexcept {
            size_t h1 = std::hash<std::string_view>{}(p.a);
            size_t h2 = std::hash<std::string_view>{}(p.b);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    struct SpecialToken {
        std::string_view text;
        int32_t          id;
        bool             is_control; // true for CONTROL (type 3), false for USER_DEFINED (type 4)
    };

    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;

    std::vector<std::string_view> tokens_;
    std::vector<int32_t>          token_types_;

    std::unordered_map<std::string_view, int32_t>         token_to_id_;
    std::unordered_map<MergePair, uint32_t, MergePairHash> merge_ranks_;

    // Special tokens (CONTROL / USER_DEFINED) sorted by length descending for greedy match
    std::vector<SpecialToken> special_tokens_;
    bool                      special_first_char_[256] = {};

    // GPT-2 byte-to-UTF8 lookup table (256 entries, each 1 or 2 UTF-8 bytes)
    std::string byte_to_utf8_[256];
    // Inverse: Unicode codepoint (up to 0x143) -> raw byte (0..255), -1 if invalid
    int16_t     cp_to_byte_[324];

    int32_t bos_id_          = 248044;
    int32_t eos_id_          = 248046;
    int32_t pad_id_          = 248044;
    bool    add_bos_default_ = false;
};

} // namespace bonsai
