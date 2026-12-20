#include "engine.hpp"
#include "gguf.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s -m <model.gguf> -p \"<prompt>\" [options]\n"
        "Options:\n"
        "  -m, --model <path>     Path to GGUF model file (required)\n"
        "  -p, --prompt <text>    Prompt text\n"
        "  -f, --file <path>      Read prompt text from file\n"
        "  -n, --n-predict <int>  Max tokens to generate (default: 128)\n"
        "  --temp <float>         Sampling temperature, 0.0 = greedy (default: 0.0)\n"
        "  --top-k <int>          Top-k sampling (default: 40)\n"
        "  --top-p <float>        Top-p nucleus sampling (default: 0.95)\n"
        "  --min-p <float>        Min-p sampling (default: 0.05)\n"
        "  --seed <uint64>        RNG seed (default: 42)\n"
        "  --ctx <int>            Max context length (default: 2048)\n"
        "  --chat                 Wrap prompt in Qwen3.5 ChatML template\n"
        "  --no-think             Disable <think> block when using --chat\n"
        "  --system <text>        Optional system prompt for --chat\n"
        "  --zero-copy            Use zero-copy hipHostRegister on mmap (default)\n"
        "  --device-alloc         Use hipMalloc arena + MADV_DONTNEED instead of zero-copy\n"
        "  --no-graph             Disable static HIP Graph capture on decode\n"
        "  --mtp-draft <0..3>     MTP speculative draft tokens per step (default: 1, 0=off)\n"
        "  --no-mtp               Disable MTP speculative decoding\n"
        "  --no-ngram             Disable 4-gram lossless draft shortcut\n"
        "  --kv-tq4               Use TurboQuant-4 KV-cache (default: 130 B/head, 3.94x vs FP16)\n"
        "  --kv-tq2               Use TurboQuant-2 KV-cache (66 B/head, 7.76x vs FP16)\n"
        "  --kv-q8                Use Q8_0 KV-cache (272 B/head, 1.88x vs FP16)\n"
        "  --kv-fp16              Use FP16 KV-cache (512 B/head)\n"
        "  --server               Run OpenAI-compatible HTTP/SSE server + WebUI\n"
        "  --host <ip>            Server bind host (default: 127.0.0.1)\n"
        "  --port <int>           Server bind port (default: 8765)\n"
        "  --cache-dir <path>     NVMe prompt cache dir (default: $HOME/.cache/bonsai-780m)\n"
        "  --no-disk-cache        Disable persistent NVMe system-prompt cache\n"
        "  --ignore-eos           Do not stop on EOS/EOG token\n"
        "  --show-tokens          Print generated token IDs to stderr\n"
        "  -v, --verbose          Print startup/memory diagnostics to stderr\n"
        "  -h, --help             Show this help\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    const auto t_start = Clock::now();

    std::string model_path;
    std::string prompt;
    std::string prompt_file;
    std::string system_prompt;
    int32_t max_tokens  = 128;
    int32_t max_ctx     = 2048;
    bool    use_chat    = false;
    bool    no_think    = false;
    bool    ignore_eos  = false;
    bool    show_tokens = false;
    bool    verbose     = false;
    bool    use_graph   = true;
    bool    enable_ngram = true;
    bonsai::KvCacheMode kv_mode = bonsai::KvCacheMode::TQ4;
    int32_t mtp_draft   = 1;
    bool    server_mode = false;
    std::string host    = "127.0.0.1";
    int     port        = 8765;
    bool    disk_cache  = true;
    std::string cache_dir;
    if (const char* home = std::getenv("HOME"); home && *home) {
        cache_dir = std::string(home) + "/.cache/bonsai-780m";
    }
    bonsai::WeightAllocMode alloc_mode = bonsai::WeightAllocMode::ZeroCopy;

    bonsai::SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s requires an argument\n", name);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-m" || arg == "--model") {
            model_path = need_val(arg.c_str());
        } else if (arg == "-p" || arg == "--prompt") {
            prompt = need_val(arg.c_str());
        } else if (arg == "-f" || arg == "--file") {
            prompt_file = need_val(arg.c_str());
        } else if (arg == "-n" || arg == "--n-predict") {
            max_tokens = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--temp") {
            sp.temp = std::strtof(need_val(arg.c_str()), nullptr);
        } else if (arg == "--top-k") {
            sp.top_k = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--top-p") {
            sp.top_p = std::strtof(need_val(arg.c_str()), nullptr);
        } else if (arg == "--min-p") {
            sp.min_p = std::strtof(need_val(arg.c_str()), nullptr);
        } else if (arg == "--seed") {
            sp.seed = std::strtoull(need_val(arg.c_str()), nullptr, 10);
        } else if (arg == "--ctx") {
            max_ctx = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--chat") {
            use_chat = true;
        } else if (arg == "--no-think") {
            no_think = true;
        } else if (arg == "--system") {
            system_prompt = need_val(arg.c_str());
        } else if (arg == "--zero-copy") {
            alloc_mode = bonsai::WeightAllocMode::ZeroCopy;
        } else if (arg == "--device-alloc") {
            alloc_mode = bonsai::WeightAllocMode::DeviceAlloc;
        } else if (arg == "--no-graph") {
            use_graph = false;
        } else if (arg == "--mtp-draft") {
            mtp_draft = std::max(0, std::min(3, std::atoi(need_val(arg.c_str()))));
        } else if (arg == "--no-mtp") {
            mtp_draft = 0;
        } else if (arg == "--no-ngram") {
            enable_ngram = false;
        } else if (arg == "--kv-tq4") {
            kv_mode = bonsai::KvCacheMode::TQ4;
        } else if (arg == "--kv-tq2") {
            kv_mode = bonsai::KvCacheMode::TQ2;
        } else if (arg == "--kv-q8") {
            kv_mode = bonsai::KvCacheMode::Q8_0;
        } else if (arg == "--kv-fp16") {
            kv_mode = bonsai::KvCacheMode::FP16;
        } else if (arg == "--server") {
            server_mode = true;
        } else if (arg == "--host") {
            host = need_val(arg.c_str());
        } else if (arg == "--port") {
            port = std::atoi(need_val(arg.c_str()));
        } else if (arg == "--cache-dir") {
            cache_dir = need_val(arg.c_str());
            disk_cache = !cache_dir.empty();
        } else if (arg == "--no-disk-cache") {
            disk_cache = false;
        } else if (arg == "--ignore-eos") {
            ignore_eos = true;
        } else if (arg == "--show-tokens") {
            show_tokens = true;
        } else if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: -m <model.gguf> is required\n");
        print_usage(argv[0]);
        return 1;
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file);
        if (!ifs) {
            std::fprintf(stderr, "Error: cannot open prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt = oss.str();
    }

    // 1. Open GGUF
    std::string err;
    bonsai::GgufFile gguf;
    if (!gguf.open(model_path, &err)) {
        std::fprintf(stderr, "Error opening GGUF: %s\n", err.c_str());
        return 1;
    }

    // 2. Init Tokenizer
    bonsai::Tokenizer tok;
    if (!tok.init(gguf, &err)) {
        std::fprintf(stderr, "Error initializing tokenizer: %s\n", err.c_str());
        return 1;
    }

    // 3. Init GPU Engine
    bonsai::EngineConfig cfg;
    cfg.max_ctx       = max_ctx;
    cfg.alloc_mode    = alloc_mode;
    cfg.use_graph     = use_graph;
    cfg.enable_mtp    = (mtp_draft > 0);
    cfg.enable_ngram  = enable_ngram;
    cfg.kv_mode       = kv_mode;
    cfg.mtp_max_draft = std::max(1, mtp_draft);
    cfg.verbose       = verbose;

    bonsai::Engine engine;
    if (!engine.init(gguf, cfg, &err)) {
        std::fprintf(stderr, "Error initializing engine: %s\n", err.c_str());
        return 1;
    }

    const auto t_loaded = Clock::now();
    if (verbose) {
        std::fprintf(stderr, "[startup] loaded in %.1f ms (zero_copy=%d)\n",
                     elapsed_sec(t_start, t_loaded) * 1000.0,
                     engine.using_zero_copy() ? 1 : 0);
    }

    if (server_mode) {
        bonsai::ServerConfig scfg;
        scfg.host               = host;
        scfg.port               = port;
        scfg.default_sampling   = sp;
        scfg.default_max_tokens = max_tokens > 0 ? max_tokens : 2048;
        scfg.default_thinking   = !no_think;
        scfg.mtp_draft          = mtp_draft;
        scfg.cache_dir          = disk_cache ? cache_dir : std::string();
        return bonsai::run_http_server(engine, tok, scfg);
    }

    // 4. Tokenize prompt
    std::string full_prompt = use_chat
        ? tok.format_chat(prompt, !no_think, system_prompt)
        : prompt;

    std::vector<int32_t> prompt_ids = tok.encode(full_prompt, tok.add_bos_default(), true);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(tok.bos_id());
    }

    if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx) {
        std::fprintf(stderr, "Error: prompt length (%zu) >= --ctx (%d)\n", prompt_ids.size(), max_ctx);
        return 1;
    }

    if (verbose) {
        std::fprintf(stderr, "[prompt] %zu tokens\n", prompt_ids.size());
    }

    std::mt19937_64 rng(sp.seed);
    std::vector<int32_t> gen_ids;
    gen_ids.reserve(std::max<int32_t>(0, max_tokens));

    // 5. Prefill
    const auto t_pf0 = Clock::now();
    if (!engine.forward(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), &err)) {
        std::fprintf(stderr, "Error in prefill: %s\n", err.c_str());
        return 1;
    }
    int32_t next_tok = engine.sample(sp, rng);
    const auto t_pf1 = Clock::now();
    const double pf_sec = elapsed_sec(t_pf0, t_pf1);
    const double pf_tps = pf_sec > 0.0 ? static_cast<double>(prompt_ids.size()) / pf_sec : 0.0;

    // 6. Decode loop
    int32_t n_generated = 0;
    int32_t n_mtp_steps = 0;
    int32_t total_drafted = 0;
    int32_t total_accepted = 0;
    const bool use_mtp = (mtp_draft > 0 && engine.has_mtp());
    std::vector<int32_t> step_toks;
    const auto t_dec0 = Clock::now();

    auto emit_tok = [&](int32_t t) -> bool {
        if (!ignore_eos && tok.is_eog(t)) return false;
        gen_ids.push_back(t);
        const std::string piece = tok.decode_token(t, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        ++n_generated;
        return true;
    };

    while (n_generated < max_tokens) {
        if (!emit_tok(next_tok)) break;
        if (n_generated >= max_tokens || engine.pos() >= max_ctx) break;

        if (use_mtp) {
            int32_t drafted = 0, accepted = 0;
            if (!engine.mtp_step(next_tok, mtp_draft, sp, rng, step_toks, drafted, accepted, &err)) {
                std::fprintf(stderr, "\nError in MTP decode: %s\n", err.c_str());
                return 1;
            }
            total_drafted  += drafted;
            total_accepted += accepted;
            ++n_mtp_steps;

            bool stop = false;
            for (size_t i = 0; i + 1 < step_toks.size(); ++i) {
                if (n_generated >= max_tokens || !emit_tok(step_toks[i])) {
                    stop = true;
                    break;
                }
            }
            if (stop || n_generated >= max_tokens) break;
            next_tok = step_toks.back();
        } else {
            if (!engine.forward(&next_tok, 1, &err)) {
                std::fprintf(stderr, "\nError in decode: %s\n", err.c_str());
                return 1;
            }
            next_tok = engine.sample(sp, rng);
        }
    }

    const auto t_dec1 = Clock::now();
    const double dec_sec = elapsed_sec(t_dec0, t_dec1);
    const int32_t n_decode_toks = std::max<int32_t>(0, n_generated - 1);
    const double dec_tps = (n_decode_toks > 0 && dec_sec > 0.0)
        ? static_cast<double>(n_decode_toks) / dec_sec
        : 0.0;

    if (use_mtp && total_drafted > 0) {
        const double acc_pct = 100.0 * static_cast<double>(total_accepted) / static_cast<double>(total_drafted);
        const double tok_per_step = n_mtp_steps > 0
            ? static_cast<double>(total_accepted + n_mtp_steps) / static_cast<double>(n_mtp_steps)
            : 1.0;
        std::printf("\n[ Prompt: %.2f t/s | Decode: %.2f t/s | MTP(K=%d): %.1f%% accept (%.2f tok/step) ]\n",
                    pf_tps, dec_tps, mtp_draft, acc_pct, tok_per_step);
    } else {
        std::printf("\n[ Prompt: %.2f t/s | Decode: %.2f t/s ]\n", pf_tps, dec_tps);
    }

    if (show_tokens) {
        std::fprintf(stderr, "[tokens] (%zu):", gen_ids.size());
        for (int32_t id : gen_ids) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }

    return 0;
}
