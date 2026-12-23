#pragma once
#include "engine.hpp"
#include "tokenizer.hpp"
#include <string>

int run_openai_server(PuliEngine& engine, PuliTokenizer& tok, const std::string& host, int port);
