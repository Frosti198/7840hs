#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class PuliTokenizer {
public:
    bool load(const std::string& tokenizer_json_path);

    std::vector<int> encode(const std::string& text) const;
    std::string decode_token(int id) const;
    std::string decode(const std::vector<int>& ids, bool skip_special = false) const;

    // Build Muse Glimmer chat prompt string for Loyal-Puli-30B
    std::string format_chat(
        const std::vector<std::pair<std::string, std::string>>& messages,
        const std::string& reasoning_strength = "low",
        const std::string& system_prompt = ""
    ) const;

    int vocab_size() const { return (int)id_to_piece_.size(); }

private:
    void init_byte_tables();
    std::string bytes_to_bpe_unicode(const std::string& raw) const;
    std::string bpe_unicode_to_bytes(const std::string& bpe) const;
    std::vector<int> bpe_encode_chunk(const std::string& raw_chunk) const;

    std::vector<std::string> id_to_piece_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int> piece_to_id_;
    std::unordered_map<std::string, int> special_to_id_;
    std::vector<std::pair<std::string, int>> special_sorted_;
    std::unordered_map<uint64_t, int> merge_ranks_; // (id_a << 32 | id_b) -> rank

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
};
