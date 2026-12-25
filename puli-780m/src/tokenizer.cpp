#include "tokenizer.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <fstream>
#include <sstream>

static std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

void PuliTokenizer::init_byte_tables() {
    // Standard GPT-2 / HuggingFace ByteLevel byte-to-unicode mapping
    std::vector<int> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string u = cp_to_utf8((uint32_t)cs[i]);
        byte_to_utf8_[bs[i]] = u;
        utf8_to_byte_[u] = (uint8_t)bs[i];
    }
}

std::string PuliTokenizer::bytes_to_bpe_unicode(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += byte_to_utf8_[c];
    return out;
}

std::string PuliTokenizer::bpe_unicode_to_bytes(const std::string& bpe) const {
    std::string out;
    out.reserve(bpe.size());
    size_t i = 0;
    while (i < bpe.size()) {
        unsigned char c = (unsigned char)bpe[i];
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > bpe.size()) len = 1;
        std::string ch = bpe.substr(i, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) out.push_back((char)it->second);
        else out += ch;
        i += len;
    }
    return out;
}

namespace {
// Fast streaming JSON string parser for tokenizer.json
struct TokJson {
    const char* s;
    size_t n;
    size_t p = 0;

    void ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
    }
    bool eat(char c) {
        ws();
        if (p < n && s[p] == c) { p++; return true; }
        return false;
    }
    std::string str() {
        ws();
        if (p >= n || s[p] != '"') return {};
        p++;
        std::string out;
        while (p < n && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < n) {
                p++;
                char e = s[p++];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'u' && p + 4 <= n) {
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                    }
                    // Handle surrogate pair
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                        p += 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[p++];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
                        }
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                    out += cp_to_utf8(cp);
                } else {
                    out.push_back(e);
                }
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p < n && s[p] == '"') p++;
        return out;
    }
    int64_t num() {
        ws();
        bool neg = false;
        if (p < n && s[p] == '-') { neg = true; p++; }
        int64_t v = 0;
        while (p < n && s[p] >= '0' && s[p] <= '9') v = v * 10 + (s[p++] - '0');
        return neg ? -v : v;
    }
    void skip() {
        ws();
        if (p >= n) return;
        char c = s[p];
        if (c == '"') { str(); return; }
        if (c == '{' || c == '[') {
            char close = (c == '{') ? '}' : ']';
            p++;
            int depth = 1;
            while (p < n && depth > 0) {
                if (s[p] == '"') { str(); continue; }
                if (s[p] == c) depth++;
                else if (s[p] == close) depth--;
                p++;
            }
            return;
        }
        while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
               s[p] != ' ' && s[p] != '\n' && s[p] != '\r' && s[p] != '\t') p++;
    }
};
} // namespace

bool PuliTokenizer::load(const std::string& path) {
    init_byte_tables();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "tokenizer: cannot open %s\n", path.c_str());
        return false;
    }
    size_t fsz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::string buf(fsz, '\0');
    ifs.read(buf.data(), (std::streamsize)fsz);

    id_to_piece_.assign(202048, "");
    is_special_.assign(202048, false);
    piece_to_id_.reserve(210000);
    merge_ranks_.reserve(450000);

    TokJson jp{buf.data(), buf.size(), 0};
    if (!jp.eat('{')) return false;
    while (jp.p < jp.n) {
        jp.ws();
        if (jp.p < jp.n && jp.s[jp.p] == '}') { jp.p++; break; }
        std::string key = jp.str();
        jp.eat(':');
        if (key == "added_tokens") {
            jp.eat('[');
            while (jp.p < jp.n) {
                jp.ws();
                if (jp.s[jp.p] == ']') { jp.p++; break; }
                jp.eat('{');
                int id = -1;
                std::string content;
                bool sp = false;
                while (jp.p < jp.n) {
                    jp.ws();
                    if (jp.s[jp.p] == '}') { jp.p++; break; }
                    std::string ak = jp.str();
                    jp.eat(':');
                    if (ak == "id") id = (int)jp.num();
                    else if (ak == "content") content = jp.str();
                    else if (ak == "special") {
                        jp.ws();
                        sp = (jp.p < jp.n && jp.s[jp.p] == 't');
                        jp.skip();
                    } else jp.skip();
                    jp.eat(',');
                }
                if (id >= 0) {
                    if (id >= (int)id_to_piece_.size()) {
                        id_to_piece_.resize(id + 1);
                        is_special_.resize(id + 1, false);
                    }
                    id_to_piece_[id] = content;
                    is_special_[id] = sp;
                    special_to_id_[content] = id;
                    piece_to_id_[content] = id;
                }
                jp.eat(',');
            }
        } else if (key == "model") {
            jp.eat('{');
            while (jp.p < jp.n) {
                jp.ws();
                if (jp.s[jp.p] == '}') { jp.p++; break; }
                std::string mk = jp.str();
                jp.eat(':');
                if (mk == "vocab") {
                    jp.eat('{');
                    while (jp.p < jp.n) {
                        jp.ws();
                        if (jp.s[jp.p] == '}') { jp.p++; break; }
                        std::string piece = jp.str();
                        jp.eat(':');
                        int id = (int)jp.num();
                        if (id >= 0) {
                            if (id >= (int)id_to_piece_.size()) {
                                id_to_piece_.resize(id + 1);
                                is_special_.resize(id + 1, false);
                            }
                            id_to_piece_[id] = piece;
                            piece_to_id_[piece] = id;
                        }
                        jp.eat(',');
                    }
                } else if (mk == "merges") {
                    jp.eat('[');
                    int rank = 0;
                    while (jp.p < jp.n) {
                        jp.ws();
                        if (jp.s[jp.p] == ']') { jp.p++; break; }
                        std::string a, b;
                        if (jp.s[jp.p] == '[') {
                            jp.p++;
                            a = jp.str();
                            jp.eat(',');
                            b = jp.str();
                            jp.eat(']');
                        } else {
                            std::string pair = jp.str();
                            size_t sp = pair.find(' ');
                            if (sp != std::string::npos) {
                                a = pair.substr(0, sp);
                                b = pair.substr(sp + 1);
                            }
                        }
                        auto ia = piece_to_id_.find(a);
                        auto ib = piece_to_id_.find(b);
                        if (ia != piece_to_id_.end() && ib != piece_to_id_.end()) {
                            uint64_t pk = ((uint64_t)(uint32_t)ia->second << 32) | (uint32_t)ib->second;
                            merge_ranks_.emplace(pk, rank);
                        }
                        rank++;
                        jp.eat(',');
                    }
                } else {
                    jp.skip();
                }
                jp.eat(',');
            }
        } else {
            jp.skip();
        }
        jp.eat(',');
    }

    // Sort special tokens longest-first for greedy matching
    special_sorted_.reserve(special_to_id_.size());
    for (const auto& kv : special_to_id_) {
        if (!kv.first.empty() && kv.first.rfind("<|reserved_special_token_", 0) != 0) {
            special_sorted_.push_back(kv);
        }
    }
    std::sort(special_sorted_.begin(), special_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    std::fprintf(stderr, "puli-780m: tokenizer loaded (%zu vocab, %zu merges, %zu active specials)\n",
                 id_to_piece_.size(), merge_ranks_.size(), special_sorted_.size());
    return true;
}

std::vector<int> PuliTokenizer::bpe_encode_chunk(const std::string& raw_chunk) const {
    if (raw_chunk.empty()) return {};
    // Convert each byte to its single-byte BPE piece ID
    std::vector<int> ids;
    ids.reserve(raw_chunk.size());
    for (unsigned char c : raw_chunk) {
        auto it = piece_to_id_.find(byte_to_utf8_[c]);
        if (it != piece_to_id_.end()) ids.push_back(it->second);
    }
    if (ids.size() <= 1) return ids;

    // Standard BPE merge loop
    while (ids.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            uint64_t pk = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
            auto it = merge_ranks_.find(pk);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_rank == INT_MAX) break;
        std::string merged = id_to_piece_[ids[best_pos]] + id_to_piece_[ids[best_pos + 1]];
        auto mit = piece_to_id_.find(merged);
        if (mit == piece_to_id_.end()) break;
        ids[best_pos] = mit->second;
        ids.erase(ids.begin() + (ptrdiff_t)best_pos + 1);
    }
    return ids;
}

namespace {
// Pre-tokenizer splitting similar to Llama-3/Tiktoken (letters, digits, whitespace, punctuation)
std::vector<std::string> split_pretokens(const std::string& s) {
    std::vector<std::string> chunks;
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        // Newlines
        if (c == '\r' || c == '\n') {
            size_t j = i;
            while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Space + word (or spaces)
        if (c == ' ') {
            if (i + 1 < n && std::isalpha((unsigned char)s[i + 1])) {
                size_t j = i + 1;
                while (j < n && (std::isalpha((unsigned char)s[j]) || (unsigned char)s[j] >= 0x80)) j++;
                chunks.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            if (i + 1 < n && (unsigned char)s[i + 1] >= 0x80) {
                size_t j = i + 1;
                while (j < n && ((unsigned char)s[j] >= 0x80 || std::isalpha((unsigned char)s[j]))) j++;
                chunks.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            size_t j = i;
            while (j < n && s[j] == ' ') j++;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Word (ASCII letters or UTF-8 multibyte letters)
        if (std::isalpha(c) || c >= 0x80) {
            size_t j = i;
            while (j < n && (std::isalpha((unsigned char)s[j]) || (unsigned char)s[j] >= 0x80)) j++;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Digits (up to 3 at a time, like tiktoken/Llama-3)
        if (std::isdigit(c)) {
            size_t j = i;
            while (j < n && std::isdigit((unsigned char)s[j]) && (j - i) < 3) j++;
            chunks.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // Punctuation / symbols
        size_t j = i + 1;
        while (j < n && !std::isalnum((unsigned char)s[j]) && (unsigned char)s[j] < 0x80 &&
               s[j] != ' ' && s[j] != '\n' && s[j] != '\r') {
            j++;
        }
        chunks.push_back(s.substr(i, j - i));
        i = j;
    }
    return chunks;
}
} // namespace

std::vector<int> PuliTokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    size_t i = 0, n = text.size();
    std::string plain;

    auto flush_plain = [&]() {
        if (plain.empty()) return;
        for (const auto& ch : split_pretokens(plain)) {
            auto sub = bpe_encode_chunk(ch);
            out.insert(out.end(), sub.begin(), sub.end());
        }
        plain.clear();
    };

    while (i < n) {
        if (text[i] == '<') {
            bool matched = false;
            for (const auto& sp : special_sorted_) {
                if (i + sp.first.size() <= n && text.compare(i, sp.first.size(), sp.first) == 0) {
                    flush_plain();
                    out.push_back(sp.second);
                    i += sp.first.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        plain.push_back(text[i++]);
    }
    flush_plain();
    return out;
}

std::string PuliTokenizer::decode_token(int id) const {
    if (id < 0 || id >= (int)id_to_piece_.size()) return "";
    if (is_special_[id]) return id_to_piece_[id];
    return bpe_unicode_to_bytes(id_to_piece_[id]);
}

std::string PuliTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= (int)id_to_piece_.size()) continue;
        if (skip_special && is_special_[id]) continue;
        out += decode_token(id);
    }
    return out;
}

std::string PuliTokenizer::format_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    const std::string& reasoning_strength,
    const std::string& system_prompt
) const {
    std::string sys = system_prompt.empty() ? "You are a helpful AI assistant." : system_prompt;
    // Loyal Puli 1.5 (Muse Glimmer 1.5) uses numeric reasoning strength: low=8, medium=32, high=256, xhigh=512
    std::string rs = reasoning_strength;
    if      (rs == "low")    rs = "8";
    else if (rs == "medium") rs = "32";
    else if (rs == "high")   rs = "256";
    else if (rs == "xhigh")  rs = "512";

    std::ostringstream oss;
    oss << "<|begin_of_text|><|start|>system<|message|>"
        << sys << "\n\n"
        << "Knowledge cutoff: 2026-02-28.\n\n"
        << "Reasoning strength: " << rs << ".\n\n"
        << "# Valid recipients: \"self\", \"user\".<|eot|>";
    for (const auto& m : messages) {
        if (m.first == "system") continue;
        oss << "<|start|>" << m.first << "<|message|>" << m.second << "<|eot|>";
    }
    oss << "<|start|>assistant";
    return oss.str();
}
