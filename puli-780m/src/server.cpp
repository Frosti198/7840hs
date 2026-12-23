#include "server.hpp"
#include <arpa/inet.h>
#include <cstdio>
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

void send_all(int fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t r = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (r <= 0) break;
        sent += (size_t)r;
    }
}

void send_json(int fd, int code, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << (code == 200 ? " OK" : " Bad Request") << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(fd, oss.str());
}

// Extract simple fields from OpenAI /v1/chat/completions JSON body
struct ChatReq {
    std::vector<std::pair<std::string, std::string>> messages;
    int max_tokens = 512;
    float temperature = 0.0f;
    bool stream = false;
    std::string strength = "low";
};

std::string extract_json_str(const std::string& body, size_t start, size_t& end_out) {
    std::string out;
    size_t i = start + 1;
    while (i < body.size() && body[i] != '"') {
        if (body[i] == '\\' && i + 1 < body.size()) {
            i++;
            char e = body[i++];
            if (e == 'n') out.push_back('\n');
            else if (e == 't') out.push_back('\t');
            else if (e == 'r') out.push_back('\r');
            else out.push_back(e);
        } else {
            out.push_back(body[i++]);
        }
    }
    end_out = (i < body.size()) ? i + 1 : i;
    return out;
}

ChatReq parse_chat_req(const std::string& body) {
    ChatReq req;
    if (body.find("\"stream\":true") != std::string::npos ||
        body.find("\"stream\": true") != std::string::npos) {
        req.stream = true;
    }
    auto find_num = [&](const std::string& key, double def) -> double {
        size_t pos = body.find("\"" + key + "\"");
        if (pos == std::string::npos) return def;
        pos = body.find(':', pos);
        if (pos == std::string::npos) return def;
        return std::strtod(body.c_str() + pos + 1, nullptr);
    };
    req.max_tokens = (int)find_num("max_tokens", 512);
    if (req.max_tokens <= 0) req.max_tokens = 512;
    req.temperature = (float)find_num("temperature", 0.0);

    size_t sp = body.find("\"reasoning_strength\"");
    if (sp != std::string::npos) {
        size_t q = body.find('"', body.find(':', sp) + 1);
        if (q != std::string::npos) {
            size_t e = 0;
            req.strength = extract_json_str(body, q, e);
        }
    }

    // Parse messages array (role + content pairs)
    size_t mpos = body.find("\"messages\"");
    if (mpos != std::string::npos) {
        size_t cur = mpos;
        while (true) {
            size_t rpos = body.find("\"role\"", cur);
            if (rpos == std::string::npos) break;
            size_t rq = body.find('"', body.find(':', rpos) + 1);
            if (rq == std::string::npos) break;
            size_t rend = 0;
            std::string role = extract_json_str(body, rq, rend);

            size_t cpos = body.find("\"content\"", rend);
            if (cpos == std::string::npos) break;
            size_t cq = body.find('"', body.find(':', cpos) + 1);
            if (cq == std::string::npos) break;
            size_t cend = 0;
            std::string content = extract_json_str(body, cq, cend);

            req.messages.emplace_back(std::move(role), std::move(content));
            cur = cend;
        }
    }
    return req;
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
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            ssize_t r = ::recv(cli, buf, sizeof(buf), 0);
            if (r <= 0) break;
            raw.append(buf, (size_t)r);
            if (header_end == std::string::npos) {
                header_end = raw.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    size_t cl = raw.find("Content-Length:");
                    if (cl == std::string::npos) cl = raw.find("content-length:");
                    if (cl != std::string::npos && cl < header_end) {
                        content_len = (size_t)std::strtoull(raw.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) break;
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
        ChatReq req = parse_chat_req(body);
        std::string sys_p;
        for (const auto& m : req.messages) if (m.first == "system") sys_p = m.second;
        std::string prompt = tok.format_chat(req.messages, req.strength, sys_p);
        std::vector<int> ids = tok.encode(prompt);

        std::lock_guard<std::mutex> lk(eng_mtx);
        engine.reset_kv();
        GenerateParams gp;
        gp.max_tokens = req.max_tokens;
        gp.temperature = req.temperature;

        const std::string sep = " to=user<|message|>";

        if (req.stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            send_all(cli, hdr);

            std::string acc;
            bool in_answer = false;
            engine.generate(ids, gp, [&](int tid) -> bool {
                std::string piece = tok.decode_token(tid);
                if (!in_answer) {
                    acc += piece;
                    size_t p = acc.find(sep);
                    if (p != std::string::npos) {
                        in_answer = true;
                        std::string tail = acc.substr(p + sep.size());
                        if (!tail.empty()) {
                            std::string ev = "data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(tail) + "\"}}]}\n\n";
                            send_all(cli, ev);
                        }
                    }
                    return true;
                }
                std::string ev = "data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(piece) + "\"}}]}\n\n";
                send_all(cli, ev);
                return true;
            });
            send_all(cli, "data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        } else {
            std::vector<int> gen;
            GenerateStats st = engine.generate(ids, gp, [&](int tid) -> bool {
                gen.push_back(tid);
                return true;
            });
            std::string full = tok.decode(gen, false);
            std::string ans = full;
            size_t p = full.find(sep);
            if (p != std::string::npos) ans = full.substr(p + sep.size());
            std::ostringstream resp;
            resp << "{\"id\":\"puli\",\"object\":\"chat.completion\",\"model\":\"loyal-puli-30b\","
                 << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                 << json_escape(ans) << "\"},\"finish_reason\":\"stop\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                 << ",\"completion_tokens\":" << st.generated_tokens
                 << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}";
            send_json(cli, 200, resp.str());
        }
        ::close(cli);
    }
    return 0;
}
