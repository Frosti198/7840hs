#include "gguf.hpp"
#include "tokenizer.hpp"

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<int32_t> llama_ref_encode(const llama_vocab* vocab,
                                             const std::string& text,
                                             bool add_special,
                                             bool parse_special) {
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               nullptr, 0, add_special, parse_special);
    int32_t cap = (n < 0) ? -n : n;
    std::vector<llama_token> out(cap);
    int32_t got = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                 out.data(), cap, add_special, parse_special);
    if (got < 0) {
        std::fprintf(stderr, "llama_tokenize failed (%d)\n", got);
        std::exit(2);
    }
    out.resize(got);
    return std::vector<int32_t>(out.begin(), out.end());
}

static void print_ids(const char* label, const std::vector<int32_t>& ids) {
    std::printf("  %s (%zu):", label, ids.size());
    for (size_t i = 0; i < ids.size() && i < 24; ++i) {
        std::printf(" %d", ids[i]);
    }
    if (ids.size() > 24) std::printf(" ...");
    std::printf("\n");
}

int main(int argc, char** argv) {
    const char* model_path = (argc > 1) ? argv[1]
        : "/home/erolox/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";

    // 1. Load bonsai GGUF + Tokenizer
    bonsai::GgufFile gguf;
    std::string err;
    if (!gguf.open(model_path, &err)) {
        std::fprintf(stderr, "FAIL: gguf.open: %s\n", err.c_str());
        return 1;
    }
    bonsai::Tokenizer tok;
    if (!tok.init(gguf, &err)) {
        std::fprintf(stderr, "FAIL: tok.init: %s\n", err.c_str());
        return 1;
    }

    // 2. Load prism-llama.cpp vocab-only reference
    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "FAIL: llama_model_load_from_file\n");
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    struct TestCase {
        const char* name;
        std::string text;
        bool parse_special;
    };

    std::vector<TestCase> cases = {
        {"en_basic", "The quick brown fox jumps over the lazy dog. 1234567890!", true},
        {"en_contractions", "I'm sure they've said we'll see what's happening, don't you'd've?", true},
        {"ru_basic", "Привет, мир! Проверка токенизатора на русском языке: ёж, щука, 2026 год.", true},
        {"ru_en_mixed", "Модель Ternary-Bonsai-2.5-27B работает на Radeon 780M (gfx1103) с PTQ1_0.", true},
        {"whitespace_newlines", "  leading   spaces\n\n\tindented\r\n  trailing   \n", true},
        {"chat_think", tok.format_chat("What is 2 + 2?", true, "You are a helpful assistant."), true},
        {"chat_nothink", tok.format_chat("Объясни квантовую запутанность кратко.", false), true},
        {"special_literal", "<|im_start|>user\nHello <|im_end|><think>abc</think><|endoftext|>", false},
        {"special_parsed", "<|im_start|>user\nHello <|im_end|><think>abc</think><|endoftext|>", true},
        {"code_cpp_py", "for (int i = 0; i < 128; ++i) {\n    y[i] = std::fma(a[i], b[i], c[i]); // 3.14159\n}\ndef f(x): return x**2\n", true},
        {"cjk_emoji", "你好世界！日本語テスト 🚀🔥✨ — «кавычки»", true},
        {"empty", "", true},
    };

    int passed = 0;
    int failed = 0;
    for (const auto& tc : cases) {
        auto got = tok.encode(tc.text, false, tc.parse_special);
        auto ref = llama_ref_encode(vocab, tc.text, false, tc.parse_special);
        bool match = (got == ref);
        std::string decoded = tok.decode(got, false);
        bool rt_ok = (decoded == tc.text);

        if (match && rt_ok) {
            std::printf("[PASS] %-20s (%zu tokens, roundtrip=OK)\n", tc.name, got.size());
            ++passed;
        } else {
            std::printf("[FAIL] %-20s (match=%d, roundtrip=%d)\n", tc.name, (int)match, (int)rt_ok);
            print_ids("got", got);
            print_ids("ref", ref);
            if (!rt_ok) {
                std::printf("  orig   : [%s]\n  decoded: [%s]\n", tc.text.c_str(), decoded.c_str());
            }
            ++failed;
        }
    }

    llama_model_free(model);
    llama_backend_free();

    std::printf("\nGate 1 Tokenizer Parity: %d/%d PASSED\n", passed, passed + failed);
    return (failed == 0) ? 0 : 1;
}
