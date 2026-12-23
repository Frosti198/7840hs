#include "server.hpp"
#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace {

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else o.push_back((char)c);
    }
    return o;
}

bool send_all(int fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t r = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (r <= 0) return false;
        sent += (size_t)r;
    }
    return true;
}

void send_json(int fd, int code, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << (code == 200 ? " OK" : (code == 404 ? " Not Found" : " Bad Request")) << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    (void)send_all(fd, oss.str());
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

struct JsonCursor {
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
    char peek() {
        ws();
        return (p < n) ? s[p] : '\0';
    }
    static int hexval(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    }
    std::string parse_string() {
        ws();
        if (p >= n || s[p] != '"') return {};
        p++;
        std::string out;
        while (p < n && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < n) {
                p++;
                char e = s[p++];
                if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'u' && p + 4 <= n) {
                    uint32_t cp = (uint32_t)((hexval(s[p]) << 12) | (hexval(s[p+1]) << 8) |
                                             (hexval(s[p+2]) << 4) | hexval(s[p+3]));
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= n && s[p] == '\\' && s[p+1] == 'u') {
                        p += 2;
                        uint32_t lo = (uint32_t)((hexval(s[p]) << 12) | (hexval(s[p+1]) << 8) |
                                                 (hexval(s[p+2]) << 4) | hexval(s[p+3]));
                        p += 4;
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8(out, cp);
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
    double parse_number() {
        ws();
        char* end = nullptr;
        double v = std::strtod(s + p, &end);
        if (end && end > s + p) p = (size_t)(end - s);
        return v;
    }
    bool parse_bool() {
        ws();
        if (p + 4 <= n && std::memcmp(s + p, "true", 4) == 0) { p += 4; return true; }
        if (p + 5 <= n && std::memcmp(s + p, "false", 5) == 0) { p += 5; return false; }
        skip_value();
        return false;
    }
    void skip_value() {
        ws();
        if (p >= n) return;
        char c = s[p];
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            p++;
            if (eat('}')) return;
            while (p < n) {
                (void)parse_string();
                eat(':');
                skip_value();
                if (!eat(',')) break;
            }
            eat('}');
        } else if (c == '[') {
            p++;
            if (eat(']')) return;
            while (p < n) {
                skip_value();
                if (!eat(',')) break;
            }
            eat(']');
        } else {
            while (p < n && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
                   s[p] != ' ' && s[p] != '\t' && s[p] != '\n' && s[p] != '\r') {
                p++;
            }
        }
    }
};

struct ChatReq {
    std::vector<std::pair<std::string, std::string>> messages;
    int max_tokens = 1024;
    float temperature = 0.6f; // recommended default for Puli to prevent greedy thought loops
    bool stream = false;
    std::string strength = "low";
};

std::string parse_content_value(JsonCursor& jc) {
    char c = jc.peek();
    if (c == '"') return jc.parse_string();
    if (c == '[') {
        // OpenAI / AI SDK multi-part content array: [{"type":"text","text":"..."}]
        std::string combined;
        jc.eat('[');
        if (jc.eat(']')) return combined;
        while (jc.p < jc.n) {
            if (jc.peek() == '{') {
                jc.eat('{');
                std::string part_text;
                if (!jc.eat('}')) {
                    while (jc.p < jc.n) {
                        std::string k = jc.parse_string();
                        jc.eat(':');
                        if (k == "text" && jc.peek() == '"') {
                            part_text = jc.parse_string();
                        } else {
                            jc.skip_value();
                        }
                        if (!jc.eat(',')) break;
                    }
                    jc.eat('}');
                }
                if (!part_text.empty()) {
                    if (!combined.empty()) combined.push_back('\n');
                    combined += part_text;
                }
            } else if (jc.peek() == '"') {
                std::string s = jc.parse_string();
                if (!combined.empty()) combined.push_back('\n');
                combined += s;
            } else {
                jc.skip_value();
            }
            if (!jc.eat(',')) break;
        }
        jc.eat(']');
        return combined;
    }
    jc.skip_value();
    return {};
}

ChatReq parse_chat_req(const std::string& body) {
    ChatReq req;
    JsonCursor jc{body.data(), body.size(), 0};
    if (!jc.eat('{')) return req;
    if (jc.eat('}')) return req;

    while (jc.p < jc.n) {
        std::string key = jc.parse_string();
        if (!jc.eat(':')) break;

        if (key == "stream") {
            req.stream = jc.parse_bool();
        } else if (key == "max_tokens" || key == "max_completion_tokens") {
            int mt = (int)jc.parse_number();
            if (mt > 0) req.max_tokens = mt;
        } else if (key == "temperature") {
            req.temperature = (float)jc.parse_number();
        } else if (key == "reasoning_strength") {
            if (jc.peek() == '"') req.strength = jc.parse_string();
            else jc.skip_value();
        } else if (key == "messages" && jc.peek() == '[') {
            jc.eat('[');
            if (!jc.eat(']')) {
                while (jc.p < jc.n) {
                    if (jc.eat('{')) {
                        std::string role, content;
                        if (!jc.eat('}')) {
                            while (jc.p < jc.n) {
                                std::string mk = jc.parse_string();
                                jc.eat(':');
                                if (mk == "role" && jc.peek() == '"') role = jc.parse_string();
                                else if (mk == "content") content = parse_content_value(jc);
                                else jc.skip_value();
                                if (!jc.eat(',')) break;
                            }
                            jc.eat('}');
                        }
                        if (!role.empty() && !content.empty()) {
                            req.messages.emplace_back(std::move(role), std::move(content));
                        }
                    } else {
                        jc.skip_value();
                    }
                    if (!jc.eat(',')) break;
                }
                jc.eat(']');
            }
        } else {
            jc.skip_value();
        }

        if (!jc.eat(',')) break;
    }
    return req;
}

std::string decode_chunked(const std::string& in) {
    std::string out;
    size_t pos = 0;
    while (pos < in.size()) {
        size_t nl = in.find("\r\n", pos);
        if (nl == std::string::npos) break;
        size_t sz = (size_t)std::strtoull(in.c_str() + pos, nullptr, 16);
        pos = nl + 2;
        if (sz == 0) break;
        if (pos + sz > in.size()) break;
        out.append(in, pos, sz);
        pos += sz + 2;
    }
    return out;
}

bool contains_ci(const std::string& hay, size_t len, const char* needle) {
    size_t nlen = std::strlen(needle);
    if (nlen > len) return false;
    for (size_t i = 0; i + nlen <= len; ++i) {
        size_t j = 0;
        while (j < nlen && std::tolower((unsigned char)hay[i + j]) == std::tolower((unsigned char)needle[j])) j++;
        if (j == nlen) return true;
    }
    return false;
}

} // namespace

int run_openai_server(PuliEngine& engine, PuliTokenizer& tok, const std::string& host, int port) {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) { std::perror("bind"); ::close(srv); return 1; }
    if (::listen(srv, 16) != 0) { std::perror("listen"); ::close(srv); return 1; }

    std::fprintf(stderr, "puli-780m: OpenAI HTTP server listening on http://%s:%d/v1\n", host.c_str(), port);
    std::mutex eng_mtx;

    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        std::string raw;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        bool is_chunked = false;

        while (true) {
            ssize_t r = ::recv(cli, buf, sizeof(buf), 0);
            if (r <= 0) break;
            raw.append(buf, (size_t)r);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    is_chunked = contains_ci(raw, header_end, "transfer-encoding: chunked");
                    for (size_t i = 0; i + 15 <= header_end; ++i) {
                        if (strncasecmp(raw.c_str() + i, "content-length:", 15) == 0) {
                            content_len = (size_t)std::strtoull(raw.c_str() + i + 15, nullptr, 10);
                            break;
                        }
                    }
                }
            }
            if (header_end != std::string::npos) {
                if (is_chunked) {
                    if (raw.find("0\r\n\r\n", header_end + 4) != std::string::npos) break;
                } else if (raw.size() >= header_end + 4 + content_len) {
                    break;
                }
            }
        }

        if (raw.rfind("OPTIONS ", 0) == 0) {
            std::string opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            (void)send_all(cli, opt);
            ::close(cli);
            continue;
        }
        if (raw.rfind("GET /health", 0) == 0) {
            send_json(cli, 200, "{\"status\":\"ok\",\"model\":\"loyal-puli-30b\"}");
            ::close(cli);
            continue;
        }
        if (raw.rfind("GET /v1/models", 0) == 0) {
            send_json(cli, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"loyal-puli-30b\",\"object\":\"model\"}]}");
            ::close(cli);
            continue;
        }
        if (raw.rfind("POST /v1/chat/completions", 0) != 0 || header_end == std::string::npos) {
            send_json(cli, 404, "{\"error\":\"not found\"}");
            ::close(cli);
            continue;
        }

        std::string body = raw.substr(header_end + 4);
        if (is_chunked) body = decode_chunked(body);

        ChatReq req = parse_chat_req(body);
        std::string sys_p;
        for (const auto& m : req.messages) if (m.first == "system") sys_p = m.second;
        std::string prompt = tok.format_chat(req.messages, req.strength, sys_p);
        std::vector<int> ids = tok.encode(prompt);

        std::lock_guard<std::mutex> lk(eng_mtx);
        // Do NOT call engine.reset_kv() here — generate() reuses the matching KV prefix automatically!
        GenerateParams gp;
        gp.max_tokens = req.max_tokens;
        gp.temperature = req.temperature;
        gp.seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() | 1ULL;

        const std::string sep_user    = " to=user<|message|>";
        const std::string sep_thought = "<|message|>";
        bool aborted = false;
        GenerateStats st;

        if (req.stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(cli, hdr)) {
                ::close(cli);
                continue;
            }

            // State machine:
            // 0 = waiting for first <|message|> (skipping "<|channel|>thought<|message|>")
            // 1 = streaming reasoning_content until "<|end|>" / " to=user<|message|>"
            // 2 = streaming final answer content
            int phase = 0;
            std::string buf_str;
            const std::string end_tok = "<|eom|>";

            auto emit_delta = [&](const char* field, const std::string& text) -> bool {
                if (text.empty()) return true;
                std::string ev = std::string("data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"")
                    + field + "\":\"" + json_escape(text) + "\"}}]}\n\n";
                if (!send_all(cli, ev)) {
                    aborted = true;
                    return false;
                }
                return true;
            };

            st = engine.generate(ids, gp, [&](int tid) -> bool {
                std::string piece = tok.decode_token(tid);
                if (phase == 2) {
                    return emit_delta("content", piece);
                }

                buf_str += piece;

                // Check if we already crossed into final user answer
                size_t pu = buf_str.find(sep_user);
                if (pu != std::string::npos) {
                    if (phase == 1) {
                        std::string rem = buf_str.substr(0, pu);
                        size_t pe = rem.find(end_tok);
                        if (pe != std::string::npos) rem.resize(pe);
                        if (!emit_delta("reasoning_content", rem)) return false;
                    }
                    std::string tail = buf_str.substr(pu + sep_user.size());
                    buf_str.clear();
                    phase = 2;
                    return emit_delta("content", tail);
                }

                if (phase == 0) {
                    size_t pm = buf_str.find(sep_thought);
                    if (pm != std::string::npos) {
                        buf_str = buf_str.substr(pm + sep_thought.size());
                        phase = 1;
                    }
                    return true;
                }

                // phase == 1: stream safe prefix of reasoning_content, keeping tail for marker detection
                size_t pe = buf_str.find(end_tok);
                if (pe != std::string::npos) {
                    std::string rem = buf_str.substr(0, pe);
                    if (!emit_delta("reasoning_content", rem)) return false;
                    // Keep everything after <|end|> until " to=user<|message|>" arrives
                    buf_str = buf_str.substr(pe + end_tok.size());
                    phase = 0; // wait for sep_user (checked above on every token!)
                    return true;
                }

                constexpr size_t KEEP = 24;
                if (buf_str.size() > KEEP) {
                    size_t safe = buf_str.size() - KEEP;
                    // Don't split UTF-8 multi-byte sequence
                    while (safe > 0 && ((unsigned char)buf_str[safe] & 0xC0) == 0x80) safe--;
                    if (safe > 0) {
                        std::string chunk = buf_str.substr(0, safe);
                        buf_str.erase(0, safe);
                        if (!emit_delta("reasoning_content", chunk)) return false;
                    }
                }
                return true;
            });

            if (!aborted) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\","
                    << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                    << ",\"completion_tokens\":" << st.generated_tokens
                    << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}\n\n"
                    << "data: [DONE]\n\n";
                (void)send_all(cli, fin.str());
            }
        } else {
            std::vector<int> gen;
            st = engine.generate(ids, gp, [&](int tid) -> bool {
                gen.push_back(tid);
                return true;
            });
            std::string full = tok.decode(gen, false);
            std::string ans = full;
            std::string reason;
            size_t pu = full.find(sep_user);
            if (pu != std::string::npos) {
                ans = full.substr(pu + sep_user.size());
                reason = full.substr(0, pu);
                size_t pm = reason.find(sep_thought);
                if (pm != std::string::npos) reason = reason.substr(pm + sep_thought.size());
                size_t pe = reason.find("<|eom|>");
                if (pe != std::string::npos) reason.resize(pe);
            }
            std::ostringstream resp;
            resp << "{\"id\":\"puli\",\"object\":\"chat.completion\",\"model\":\"loyal-puli-30b\","
                 << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                 << "\"reasoning_content\":\"" << json_escape(reason) << "\","
                 << "\"content\":\"" << json_escape(ans) << "\"},\"finish_reason\":\"stop\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                 << ",\"completion_tokens\":" << st.generated_tokens
                 << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}";
            send_json(cli, 200, resp.str());
        }

        int new_toks = st.prompt_tokens - st.cached_tokens;
        double ptps = (st.prefill_ms > 0) ? (new_toks * 1000.0 / st.prefill_ms) : 0.0;
        double dtps = (st.decode_ms > 0)  ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
        std::fprintf(stderr,
            "puli-780m: req msgs=%zu prompt=%d (cached=%d, new=%d in %.0f ms, %.1f tok/s) gen=%d (%.0f ms, %.1f tok/s) aborted=%d\n",
            req.messages.size(), st.prompt_tokens, st.cached_tokens, new_toks, st.prefill_ms, ptps,
            st.generated_tokens, st.decode_ms, dtps, aborted ? 1 : 0);
        std::fflush(stderr);
        ::close(cli);
    }
    return 0;
}
