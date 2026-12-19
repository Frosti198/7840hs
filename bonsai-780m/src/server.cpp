#include "server.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace bonsai {

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop_server{false};
std::atomic<int>  g_listen_fd{-1};

void handle_sigint(int) {
    g_stop_server.store(true, std::memory_order_relaxed);
    int fd = g_listen_fd.exchange(-1, std::memory_order_relaxed);
    if (fd >= 0) ::close(fd);
}

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Minimal, strict JSON parser sufficient for OpenAI /v1/chat/completions requests
struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::string> keys;
    std::vector<JsonVal> vals;

    const JsonVal* get(std::string_view key) const {
        if (type != Obj) return nullptr;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return &vals[i];
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > end) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = p[i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        p += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonVal& v) {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            v.type = JsonVal::Str;
            return parse_string(v.str);
        }
        if (c == '{') {
            ++p;
            v.type = JsonVal::Obj;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal child;
                if (!parse_value(child)) return false;
                v.keys.push_back(std::move(k));
                v.vals.push_back(std::move(child));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            v.type = JsonVal::Arr;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal elem;
                if (!parse_value(elem)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) {
            p += 4; v.type = JsonVal::Bool; v.b = true; return true;
        }
        if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) {
            p += 5; v.type = JsonVal::Bool; v.b = false; return true;
        }
        if (p + 4 <= end && std::memcmp(p, "null", 4) == 0) {
            p += 4; v.type = JsonVal::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* next = nullptr;
            v.num = std::strtod(p, &next);
            if (next == p) return false;
            p = next;
            v.type = JsonVal::Num;
            return true;
        }
        return false;
    }
};

struct ChatMessage {
    std::string role;
    std::string content;
};

std::string build_qwen35_chat_prompt(const std::vector<ChatMessage>& msgs, bool enable_thinking) {
    std::string out;
    out.reserve(512);
    for (const auto& m : msgs) {
        out += "<|im_start|>";
        out += m.role;
        out += "\n";
        out += m.content;
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    if (enable_thinking) {
        out += "<think>\n";
    } else {
        out += "<think>\n\n</think>\n\n";
    }
    return out;
}

// Check if a UTF-8 buffer ends with an incomplete multibyte sequence
size_t complete_utf8_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    // Scan back at most 3 bytes for a lead byte
    size_t i = n;
    size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
        ++cont;
    }
    if (i == 0) return n;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0x00) expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return n; // invalid byte, flush as-is
    if (cont + 1 < expected) {
        return i - 1;
    }
    return n;
}

const char kWebUiHtml[] = R"HTML(<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bonsai-780M · Radeon 780M</title>
<style>
:root{--bg:#2E3440;--bg2:#3B4252;--bg3:#434C5E;--fg:#ECEFF4;--fg2:#D8DEE9;--muted:#9AA5B8;--accent:#88C0D0;--green:#A3BE8C;--red:#BF616A;--border:#4C566A}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--fg);font:15px/1.55 "Inter","JetBrains Mono",system-ui,sans-serif;height:100vh;display:flex;flex-direction:column}
header{background:var(--bg2);border-bottom:1px solid var(--border);padding:10px 18px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.brand{display:flex;align-items:center;gap:10px;font-weight:600;color:var(--accent)}
.pill{background:var(--bg3);color:var(--fg2);font:12px/1 "JetBrains Mono",monospace;padding:5px 9px;border-radius:6px;border:1px solid var(--border)}
.controls{display:flex;align-items:center;gap:10px}
label.chk{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--fg2);cursor:pointer;user-select:none}
button{background:var(--bg3);color:var(--fg);border:1px solid var(--border);padding:6px 12px;border-radius:6px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--accent);color:var(--accent)}
button.primary{background:var(--accent);color:#2E3440;border-color:var(--accent);font-weight:600}
button.primary:hover{opacity:.9;color:#2E3440}
button.danger{border-color:var(--red);color:var(--red)}
#chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:14px;max-width:920px;width:100%;margin:0 auto}
.msg{padding:12px 16px;border-radius:10px;white-space:pre-wrap;word-wrap:break-word;max-width:88%}
.msg.user{align-self:flex-end;background:#434C5E;border:1px solid #5E81AC}
.msg.assistant{align-self:flex-start;background:var(--bg2);border:1px solid var(--border);width:100%;max-width:100%}
.think{background:#272C36;border-left:3px solid var(--accent);padding:8px 12px;margin-bottom:10px;border-radius:6px;color:var(--muted);font-size:13px}
.think summary{cursor:pointer;color:var(--accent);font-weight:500;margin-bottom:4px}
.meta{margin-top:8px;font:11.5px "JetBrains Mono",monospace;color:var(--muted)}
footer{background:var(--bg2);border-top:1px solid var(--border);padding:12px 18px}
form{max-width:920px;margin:0 auto;display:flex;gap:10px}
textarea{flex:1;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:10px 12px;font:15px/1.4 inherit;resize:none;min-height:46px;max-height:180px;outline:none}
textarea:focus{border-color:var(--accent)}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Bonsai-780M</span>
    <span class="pill">27B PTQ1_0 · RDNA3 sdot4+WMMA</span>
  </div>
  <div class="controls">
    <span class="pill" id="stats">ready</span>
    <label class="chk"><input type="checkbox" id="think" checked> Think</label>
    <button id="clearBtn" type="button">Clear</button>
  </div>
</header>
<div id="chat"></div>
<footer>
  <form id="form">
    <textarea id="input" rows="1" placeholder="Напиши запрос... (Enter — отправить, Shift+Enter — перенос)"></textarea>
    <button id="sendBtn" class="primary" type="submit">Send</button>
    <button id="stopBtn" class="danger" type="button" style="display:none">Stop</button>
  </form>
</footer>
<script>
const chat=document.getElementById('chat'),input=document.getElementById('input'),form=document.getElementById('form'),
      sendBtn=document.getElementById('sendBtn'),stopBtn=document.getElementById('stopBtn'),
      clearBtn=document.getElementById('clearBtn'),thinkChk=document.getElementById('think'),statsEl=document.getElementById('stats');
let messages=[], controller=null;

function renderAssistant(el, raw, enableThink){
  el.innerHTML='';
  let thinkText='', bodyText=raw;
  if(enableThink){
    const idx=raw.indexOf('</think>');
    if(idx>=0){
      thinkText=raw.slice(0,idx).replace(/^<think>\s*/,'');
      bodyText=raw.slice(idx+8).replace(/^\s+/,'');
    }else{
      thinkText=raw.replace(/^<think>\s*/,'');
      bodyText='';
    }
  }
  if(thinkText){
    const d=document.createElement('details'); d.className='think';
    if(!bodyText) d.open=true;
    const s=document.createElement('summary'); s.textContent='Thinking';
    const p=document.createElement('div'); p.textContent=thinkText;
    d.append(s,p); el.appendChild(d);
  }
  const b=document.createElement('div'); b.textContent=bodyText;
  el.appendChild(b);
}

clearBtn.onclick=()=>{ if(controller) controller.abort(); messages=[]; chat.innerHTML=''; statsEl.textContent='cleared'; };
stopBtn.onclick=()=>{ if(controller) controller.abort(); };
input.addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); form.requestSubmit(); }});

form.onsubmit=async(e)=>{
  e.preventDefault();
  const text=input.value.trim(); if(!text||controller) return;
  input.value='';
  messages.push({role:'user',content:text});
  const uEl=document.createElement('div'); uEl.className='msg user'; uEl.textContent=text; chat.appendChild(uEl);
  const aEl=document.createElement('div'); aEl.className='msg assistant';
  const bodyEl=document.createElement('div'); const metaEl=document.createElement('div'); metaEl.className='meta';
  aEl.append(bodyEl,metaEl); chat.appendChild(aEl); chat.scrollTop=chat.scrollHeight;

  controller=new AbortController();
  sendBtn.style.display='none'; stopBtn.style.display='';
  statsEl.textContent='prefill...';
  const enableThink=thinkChk.checked;
  let full='';
  try{
    const resp=await fetch('/v1/chat/completions',{
      method:'POST',headers:{'Content-Type':'application/json'},signal:controller.signal,
      body:JSON.stringify({model:'bonsai-780m',messages,stream:true,enable_thinking:enableThink,max_tokens:2048})
    });
    const reader=resp.body.getReader(), dec=new TextDecoder();
    let buf='';
    while(true){
      const {done,value}=await reader.read(); if(done) break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split('\n'); buf=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data: ')) continue;
        const payload=line.slice(6).trim();
        if(payload==='[DONE]') continue;
        const j=JSON.parse(payload);
        const delta=j.choices?.[0]?.delta?.content||'';
        if(delta){ full+=delta; renderAssistant(bodyEl,full,enableThink); chat.scrollTop=chat.scrollHeight; }
        if(j.timings){
          const t=`pp ${j.timings.prompt_per_second.toFixed(1)} t/s · tg ${j.timings.predicted_per_second.toFixed(1)} t/s`;
          statsEl.textContent=t; metaEl.textContent=t;
        }
      }
    }
  }catch(err){ if(err.name!=='AbortError') bodyEl.textContent+='\n[error: '+err.message+']'; }
  finally{
    let clean=full;
    const idx=clean.indexOf('</think>');
    if(idx>=0) clean=clean.slice(idx+8).trim();
    if(clean) messages.push({role:'assistant',content:clean});
    controller=null; sendBtn.style.display=''; stopBtn.style.display='none';
  }
};
</script>
</body>
</html>
)HTML";

void send_http_response(int fd, int code, const char* status, const char* ctype, std::string_view body) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n",
        code, status, ctype, body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    if (!body.empty()) send_str(fd, body);
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024 * 1024) return false;
    }

    size_t line_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    method = req_line.substr(0, sp1);
    path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    // Parse Content-Length (case-insensitive)
    std::string hdrs = raw.substr(line_end + 2, hdr_end - (line_end + 2));
    std::string hdrs_low = hdrs;
    for (char& c : hdrs_low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    size_t cl_pos = hdrs_low.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }

    body = raw.substr(hdr_end + 4);
    while (body.size() < content_len) {
        ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    return true;
}

} // namespace

int run_http_server(Engine& engine, const Tokenizer& tok, const ServerConfig& cfg) {
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // No SA_RESTART so accept() unblocks immediately on SIGTERM/SIGINT
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        std::perror("socket");
        return 1;
    }
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "Invalid host: %s\n", cfg.host.c_str());
        ::close(sfd);
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 16) < 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }
    g_listen_fd.store(sfd, std::memory_order_relaxed);

    std::fprintf(stderr, "[bonsai-780m] HTTP server listening on http://%s:%d (ctx=%d, graph=%d)\n",
                 cfg.host.c_str(), cfg.port, engine.max_ctx(), engine.using_graph() ? 1 : 0);
    std::fflush(stderr);

    uint64_t req_counter = 0;

    while (!g_stop_server.load(std::memory_order_relaxed)) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (g_stop_server.load(std::memory_order_relaxed)) break;
            continue;
        }
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            ::close(cfd);
            continue;
        }

        if (method == "OPTIONS") {
            send_http_response(cfd, 204, "No Content", "text/plain", "");
            ::close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/" || path == "/index.html")) {
            send_http_response(cfd, 200, "OK", "text/html; charset=utf-8", kWebUiHtml);
            ::close(cfd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            send_http_response(cfd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
            ::close(cfd);
            continue;
        }

        if (method == "GET" && path == "/v1/models") {
            std::string json = "{\"object\":\"list\",\"data\":[{\"id\":\"bonsai-780m\",\"object\":\"model\",\"owned_by\":\"local\"}]}";
            send_http_response(cfd, 200, "OK", "application/json", json);
            ::close(cfd);
            continue;
        }

        if (method == "POST" && path == "/v1/chat/completions") {
            JsonVal root;
            JsonParser jp{body.data(), body.data() + body.size()};
            if (!jp.parse_value(root) || root.type != JsonVal::Obj) {
                send_http_response(cfd, 400, "Bad Request", "application/json",
                                   "{\"error\":{\"message\":\"Invalid JSON\"}}");
                ::close(cfd);
                continue;
            }

            std::vector<ChatMessage> msgs;
            if (const JsonVal* mv = root.get("messages"); mv && mv->type == JsonVal::Arr) {
                for (const auto& item : mv->arr) {
                    const JsonVal* r = item.get("role");
                    const JsonVal* c = item.get("content");
                    if (r && r->type == JsonVal::Str && c && c->type == JsonVal::Str) {
                        msgs.push_back({r->str, c->str});
                    }
                }
            }
            if (msgs.empty()) {
                send_http_response(cfd, 400, "Bad Request", "application/json",
                                   "{\"error\":{\"message\":\"messages[] required\"}}");
                ::close(cfd);
                continue;
            }

            bool stream = false;
            if (const JsonVal* v = root.get("stream"); v && v->type == JsonVal::Bool) stream = v->b;

            bool enable_thinking = cfg.default_thinking;
            if (const JsonVal* v = root.get("enable_thinking"); v && v->type == JsonVal::Bool) {
                enable_thinking = v->b;
            }

            SamplingParams sp = cfg.default_sampling;
            if (const JsonVal* v = root.get("temperature"); v && v->type == JsonVal::Num) sp.temp = static_cast<float>(v->num);
            if (const JsonVal* v = root.get("top_p");       v && v->type == JsonVal::Num) sp.top_p = static_cast<float>(v->num);
            if (const JsonVal* v = root.get("top_k");       v && v->type == JsonVal::Num) sp.top_k = static_cast<int32_t>(v->num);
            if (const JsonVal* v = root.get("min_p");       v && v->type == JsonVal::Num) sp.min_p = static_cast<float>(v->num);
            if (const JsonVal* v = root.get("seed");        v && v->type == JsonVal::Num) sp.seed = static_cast<uint64_t>(v->num);

            int32_t max_tokens = cfg.default_max_tokens;
            if (const JsonVal* v = root.get("max_tokens"); v && v->type == JsonVal::Num) {
                max_tokens = std::max<int32_t>(1, static_cast<int32_t>(v->num));
            }

            std::string prompt = build_qwen35_chat_prompt(msgs, enable_thinking);
            std::vector<int32_t> prompt_ids = tok.encode(prompt, tok.add_bos_default(), true);
            if (prompt_ids.empty()) prompt_ids.push_back(tok.bos_id());

            if (static_cast<int32_t>(prompt_ids.size()) >= engine.max_ctx() - 1) {
                send_http_response(cfd, 400, "Bad Request", "application/json",
                                   "{\"error\":{\"message\":\"Prompt exceeds max_ctx\"}}");
                ::close(cfd);
                continue;
            }

            const std::string cid = "chatcmpl-" + std::to_string(++req_counter);
            const long long created = static_cast<long long>(std::time(nullptr));

            engine.reset_state();
            std::string err;
            std::mt19937_64 rng(sp.seed ^ (req_counter * 0x9e3779b97f4a7c15ULL));

            if (stream) {
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_str(cfd, sse_hdr)) { ::close(cfd); continue; }
            }

            const auto t_pf0 = Clock::now();
            if (!engine.forward(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), &err)) {
                if (!stream) {
                    send_http_response(cfd, 500, "Internal Server Error", "application/json",
                                       "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                }
                ::close(cfd);
                continue;
            }
            int32_t next_tok = engine.sample(sp, rng);
            const auto t_pf1 = Clock::now();
            const double pf_sec = elapsed_sec(t_pf0, t_pf1);
            const double pf_tps = pf_sec > 0.0 ? static_cast<double>(prompt_ids.size()) / pf_sec : 0.0;

            int32_t n_gen = 0;
            int32_t n_dec = 0;
            std::string utf8_pending;
            std::string full_out;
            bool client_alive = true;
            const auto t_dec0 = Clock::now();

            while (n_gen < max_tokens && client_alive) {
                if (tok.is_eog(next_tok)) break;

                std::string piece = tok.decode_token(next_tok, false);
                utf8_pending += piece;
                size_t ready = complete_utf8_prefix_len(utf8_pending);
                if (ready > 0) {
                    std::string chunk = utf8_pending.substr(0, ready);
                    utf8_pending.erase(0, ready);
                    if (stream) {
                        std::string ev = "data: {\"id\":\"" + cid +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                            json_escape(chunk) + "\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(cfd, ev)) { client_alive = false; break; }
                    } else {
                        full_out += chunk;
                    }
                }
                ++n_gen;

                if (n_gen >= max_tokens || engine.pos() >= engine.max_ctx()) break;
                if (!engine.forward(&next_tok, 1, &err)) break;
                next_tok = engine.sample(sp, rng);
                ++n_dec;
            }

            if (!utf8_pending.empty()) {
                if (stream && client_alive) {
                    std::string ev = "data: {\"id\":\"" + cid +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                        json_escape(utf8_pending) + "\"},\"finish_reason\":null}]}\n\n";
                    send_str(cfd, ev);
                } else {
                    full_out += utf8_pending;
                }
            }

            const auto t_dec1 = Clock::now();
            const double dec_sec = elapsed_sec(t_dec0, t_dec1);
            const double dec_tps = (n_dec > 0 && dec_sec > 0.0) ? static_cast<double>(n_dec) / dec_sec : 0.0;

            std::fprintf(stderr, "[req #%llu] pp=%zu (%.1f t/s) | tg=%d (%.1f t/s)\n",
                         static_cast<unsigned long long>(req_counter), prompt_ids.size(), pf_tps, n_gen, dec_tps);
            std::fflush(stderr);

            char timing_buf[256];
            std::snprintf(timing_buf, sizeof(timing_buf),
                "{\"prompt_n\":%zu,\"prompt_per_second\":%.2f,\"predicted_n\":%d,\"predicted_per_second\":%.2f}",
                prompt_ids.size(), pf_tps, n_gen, dec_tps);

            if (stream) {
                if (client_alive) {
                    std::string done_ev = "data: {\"id\":\"" + cid +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":" +
                        timing_buf + "}\n\ndata: [DONE]\n\n";
                    send_str(cfd, done_ev);
                }
            } else {
                std::string resp = "{\"id\":\"" + cid +
                    "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                    ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                    json_escape(full_out) + "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" +
                    std::to_string(prompt_ids.size()) + ",\"completion_tokens\":" + std::to_string(n_gen) +
                    ",\"total_tokens\":" + std::to_string(prompt_ids.size() + n_gen) +
                    "},\"timings\":" + timing_buf + "}";
                send_http_response(cfd, 200, "OK", "application/json", resp);
            }
            ::close(cfd);
            continue;
        }

        send_http_response(cfd, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"Not found\"}}");
        ::close(cfd);
    }

    int fd = g_listen_fd.exchange(-1, std::memory_order_relaxed);
    if (fd >= 0) ::close(fd);
    return 0;
}

} // namespace bonsai
