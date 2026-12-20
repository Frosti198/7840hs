#pragma once

#include "engine.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <string>

namespace bonsai {

struct ServerConfig {
    std::string    host = "127.0.0.1";
    int            port = 8765;
    std::string    model_name = "Ternary-Bonsai-2.5-27B";
    SamplingParams default_sampling;
    int32_t        default_max_tokens = 2048;
    bool           default_thinking   = true;
    int32_t        mtp_draft          = 1;
    std::string    cache_dir;         // empty = disk cache disabled
};

// Blocking HTTP/SSE server with embedded Nord WebUI + OpenAI-compatible API:
//   GET  /                    -> Embedded Nord Chat WebUI
//   GET  /health              -> {"status":"ok"}
//   GET  /v1/models           -> OpenAI model list
//   POST /v1/chat/completions -> OpenAI chat completions (stream: true/false)
int run_http_server(Engine& engine, const Tokenizer& tok, const ServerConfig& cfg);

} // namespace bonsai
