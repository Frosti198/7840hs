#include "engine.hpp"
#include "server.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void print_usage() {
    std::fprintf(stderr,
        "Usage: puli-780m [options] [prompt]\n"
        "  --model-dir DIR     Model directory (default: /home/erolox/models/Loyal-Puli-1.5-30B)\n"
        "  --draft DIR         DFlash-2 draft model directory (enables neural speculative decode)\n"
        "  --eagle FILE        PuliEagleV2 Q4 drafter binary (~19 MiB GPU, ~1.5 ms/draft)\n"
        "  --eagle-thresh F    Min softcapped top1-top2 margin to draft (default: 1.5, 0=always)\n"
        "  --draft-len N       Draft tokens per verify step 1..15 (default: 4)\n"
        "  --export-teacher IN OUT    Export PULITEA1 teacher dataset for Colab Free T4\n"
        "  --export-eagle-vocab IN OUT  Export PULIVOC2 frozen embed+lm_head shortlist slice\n"
        "  --max-export-tokens N    Max tokens to export (default: 102400)\n"
        "  --max-tokens N      Max generated tokens (default: 256)\n"
        "  --ctx N             Max global KV context for fp16 mode (default: 8192)\n"
        "  --kv MODE           KV mode: fp16 (lossless) | h2o (O(1) constant ~7-13 MiB)\n"
        "  --h2o-slots N       Fixed slots per layer in h2o mode (default: 256 -> ~13 MiB total)\n"
        "  --strength S        Reasoning strength: low|medium|high|xhigh (default: low)\n"
        "  --temp F            Temperature (default: 0.0 greedy)\n"
        "  --raw               Print raw output including reasoning channel\n"
        "  --no-graph          Disable static HIP Graph\n"
        "  --no-spec           Disable 4-gram speculative decoding\n"
        "  --ids CSV           Feed exact comma-separated token IDs (for parity testing)\n"
        "  -i                  Interactive chat mode\n"
        "  --server            Start OpenAI-compatible HTTP server\n"
        "  --host IP           Server bind host (default: 127.0.0.1)\n"
        "  --port N            Server bind port (default: 8081)\n"
    );
}

int main(int argc, char** argv) {
    std::string model_dir = "/home/erolox/models/Loyal-Puli-1.5-30B";
    std::string draft_dir;
    std::string eagle_path;
    std::string export_in, export_out;
    std::string vocab_in, vocab_out;
    int max_export_tokens = 102400;
    int draft_len = 2;
    float eagle_thresh = 2.0f;
    int max_tokens = 256;
    int max_ctx = 8192;
    bool h2o_kv = false;
    bool int8_kv = false;
    int h2o_slots = 256;
    std::string strength = "low";
    float temp = 0.0f;
    bool raw_out = false;
    bool use_graph = true;
    bool use_spec = true;
    bool interactive = false;
    bool server_mode = false;
    bool profile_mode = false;
    std::string host = "127.0.0.1";
    int port = 8081;
    std::string ids_csv;
    std::string prompt;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_dir = argv[++i];
        else if (a == "--eagle" && i + 1 < argc) eagle_path = argv[++i];
        else if (a == "--eagle-thresh" && i + 1 < argc) eagle_thresh = std::strtof(argv[++i], nullptr);
        else if (a == "--export-teacher" && i + 2 < argc) { export_in = argv[++i]; export_out = argv[++i]; }
        else if (a == "--export-eagle-vocab" && i + 2 < argc) { vocab_in = argv[++i]; vocab_out = argv[++i]; }
        else if (a == "--max-export-tokens" && i + 1 < argc) max_export_tokens = std::atoi(argv[++i]);
        else if (a == "--draft-len" && i + 1 < argc) draft_len = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            h2o_kv  = (kv == "h2o");
            int8_kv = (kv == "int8");
        }
        else if (a == "--h2o-slots" && i + 1 < argc) h2o_slots = std::atoi(argv[++i]);
        else if (a == "--strength" && i + 1 < argc) strength = argv[++i];
        else if (a == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (a == "--raw") raw_out = true;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--no-spec") use_spec = false;
        else if (a == "--ids" && i + 1 < argc) ids_csv = argv[++i];
        else if (a == "-i" || a == "--interactive") interactive = true;
        else if (a == "--server") server_mode = true;
        else if (a == "--profile") profile_mode = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a[0] != '-') {
            if (!prompt.empty()) prompt += " ";
            prompt += a;
        }
    }

    PuliTokenizer tok;
    if (!tok.load(model_dir + "/tokenizer.json")) return 1;

    PuliEngine engine;
    if (!engine.load(model_dir, max_ctx, use_graph, h2o_kv, h2o_slots, int8_kv)) return 1;
    if (!draft_dir.empty()) {
        if (!engine.load_drafter(draft_dir)) return 1;
    }
    if (!eagle_path.empty()) {
        if (!engine.load_eagle(eagle_path)) return 1;
    }

    if (!vocab_in.empty() && !vocab_out.empty()) {
        return engine.export_eagle_vocab(vocab_in, vocab_out) ? 0 : 1;
    }

    if (!export_in.empty() && !export_out.empty()) {
        std::ifstream ifs(export_in, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "puli-780m: cannot open corpus %s\n", export_in.c_str());
            return 1;
        }
        std::string corpus((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::vector<int> ids = tok.encode(corpus);
        if ((int)ids.size() > max_export_tokens) ids.resize((size_t)max_export_tokens);
        std::fprintf(stderr, "puli-780m: tokenized corpus -> %zu tokens\n", ids.size());
        return engine.export_teacher_dataset(ids, export_out, 128) ? 0 : 1;
    }

    if (server_mode) {
        return run_openai_server(engine, tok, host, port);
    }

    if (profile_mode) {
        engine.profile_breakdown();
        return 0;
    }

    GenerateParams gp;
    gp.max_tokens = max_tokens;
    gp.temperature = temp;
    gp.speculative = use_spec;
    gp.draft_len = draft_len;
    gp.eagle_thresh = eagle_thresh;
    const std::string sep = " to=user<|message|>";

    auto run_once = [&](const std::vector<int>& input_ids) {
        engine.reset_kv();
        std::vector<int> gen_ids;
        std::string acc;
        bool in_answer = raw_out;

        GenerateStats st = engine.generate(input_ids, gp, [&](int tid) -> bool {
            gen_ids.push_back(tid);
            std::string piece = tok.decode_token(tid);
            if (in_answer) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            } else {
                acc += piece;
                size_t p = acc.find(sep);
                if (p != std::string::npos) {
                    in_answer = true;
                    std::string tail = acc.substr(p + sep.size());
                    if (!tail.empty()) {
                        std::fwrite(tail.data(), 1, tail.size(), stdout);
                        std::fflush(stdout);
                    }
                }
            }
            return true;
        });

        if (!in_answer && !raw_out) {
            std::printf("[No final answer within token limit; pass --raw or increase --max-tokens]\n");
        } else {
            std::printf("\n");
        }

        double prefill_tps = (st.prefill_ms > 0) ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
        double decode_tps  = (st.decode_ms > 0)  ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
        std::fprintf(stderr,
            "puli-780m: prompt=%d tok (%.1f ms, %.1f tok/s) | decode=%d tok (%.1f ms, %.2f tok/s) | spec=%d/%d\n",
            st.prompt_tokens, st.prefill_ms, prefill_tps,
            st.generated_tokens, st.decode_ms, decode_tps,
            st.spec_accepted, st.spec_drafted);
    };

    if (!ids_csv.empty()) {
        std::vector<int> ids;
        std::stringstream ss(ids_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) ids.push_back(std::atoi(item.c_str()));
        }
        run_once(ids);
        return 0;
    }

    if (interactive) {
        std::fprintf(stderr, "puli-780m interactive mode (Ctrl-D to exit)\n");
        std::string line;
        while (true) {
            std::fprintf(stderr, "\n> ");
            if (!std::getline(std::cin, line)) break;
            if (line.empty()) continue;
            if (line == "/quit" || line == "/exit") break;
            std::string p = tok.format_chat({{"user", line}}, strength);
            run_once(tok.encode(p));
        }
        return 0;
    }

    if (prompt.empty()) {
        print_usage();
        return 1;
    }

    std::string formatted = tok.format_chat({{"user", prompt}}, strength);
    run_once(tok.encode(formatted));
    return 0;
}
