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
#include <filesystem>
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

uint64_t hash_tokens_fnv1a(const int32_t* toks, size_t n) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const uint8_t*>(toks);
    const size_t nbytes = n * sizeof(int32_t);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string sys_snap_disk_path(const std::string& cache_dir, uint64_t hash) {
    char name[48];
    std::snprintf(name, sizeof(name), "sys_%016llx.bin", static_cast<unsigned long long>(hash));
    return (std::filesystem::path(cache_dir) / name).string();
}

void prune_disk_cache(const std::string& cache_dir, size_t max_files) {
    std::error_code ec;
    if (!std::filesystem::exists(cache_dir, ec)) return;

    struct Entry {
        std::filesystem::path path;
        std::filesystem::file_time_type mtime;
    };
    std::vector<Entry> files;
    for (const auto& de : std::filesystem::directory_iterator(cache_dir, ec)) {
        if (!de.is_regular_file(ec)) continue;
        const std::string fn = de.path().filename().string();
        if (fn.size() > 8 && fn.compare(0, 4, "sys_") == 0 &&
            fn.compare(fn.size() - 4, 4, ".bin") == 0) {
            files.push_back(Entry{de.path(), de.last_write_time(ec)});
        }
    }
    if (files.size() <= max_files) return;

    std::sort(files.begin(), files.end(), [](const Entry& a, const Entry& b) {
        return a.mtime > b.mtime;
    });
    for (size_t i = max_files; i < files.size(); ++i) {
        std::filesystem::remove(files[i].path, ec);
    }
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

std::string trim_ws(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return std::string(s.substr(a, b - a));
}

// Minimal JSON DOM supporting OpenAI /v1/chat/completions (messages, tools, tool_calls)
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

void json_serialize(const JsonVal& v, std::string& out) {
    switch (v.type) {
        case JsonVal::Null: out += "null"; break;
        case JsonVal::Bool: out += (v.b ? "true" : "false"); break;
        case JsonVal::Num: {
            char buf[64];
            if (v.num == static_cast<double>(static_cast<long long>(v.num))) {
                std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.num));
            } else {
                std::snprintf(buf, sizeof(buf), "%.12g", v.num);
            }
            out += buf;
            break;
        }
        case JsonVal::Str:
            out.push_back('"');
            out += json_escape(v.str);
            out.push_back('"');
            break;
        case JsonVal::Arr:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                json_serialize(v.arr[i], out);
            }
            out.push_back(']');
            break;
        case JsonVal::Obj:
            out.push_back('{');
            for (size_t i = 0; i < v.keys.size(); ++i) {
                if (i) out.push_back(',');
                out.push_back('"');
                out += json_escape(v.keys[i]);
                out += "\":";
                json_serialize(v.vals[i], out);
            }
            out.push_back('}');
            break;
    }
}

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

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<ToolCallSpec> tool_calls;
};

std::string extract_content_text(const JsonVal* cv) {
    if (!cv) return {};
    if (cv->type == JsonVal::Str) return cv->str;
    if (cv->type == JsonVal::Arr) {
        std::string out;
        for (const auto& part : cv->arr) {
            if (const JsonVal* t = part.get("text"); t && t->type == JsonVal::Str) {
                out += t->str;
            }
        }
        return out;
    }
    return {};
}

// Render Qwen3.5 native ChatML + <tools> + <tool_call> + <tool_response>
std::string build_qwen35_chat_prompt(const std::vector<ChatMessage>& msgs,
                                     const JsonVal* tools_arr,
                                     bool enable_thinking) {
    std::string out;
    out.reserve(2048);

    const bool has_tools = (tools_arr && tools_arr->type == JsonVal::Arr && !tools_arr->arr.empty());
    size_t start_idx = 0;

    if (has_tools) {
        out += "<|im_start|>system\n";
        if (!msgs.empty() && msgs[0].role == "system") {
            out += msgs[0].content;
            out += "\n\n";
            start_idx = 1;
        }
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& t : tools_arr->arr) {
            out += "\n";
            json_serialize(t, out);
        }
        out += "\n</tools>\n\n"
               "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n"
               "<function=example_function_name>\n"
               "<parameter=example_parameter_1>\n"
               "value_1\n"
               "</parameter>\n"
               "</function>\n"
               "</tool_call>\n\n"
               "<IMPORTANT>\n"
               "Reminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "</IMPORTANT><|im_end|>\n";
    }

    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "tool") {
            out += "<|im_start|>user\n<tool_response>\n";
            out += m.content;
            out += "\n</tool_response><|im_end|>\n";
        } else if (m.role == "assistant") {
            out += "<|im_start|>assistant\n";
            if (!m.content.empty()) out += m.content;
            for (const auto& tc : m.tool_calls) {
                if (!m.content.empty()) out += "\n";
                out += "<tool_call>\n<function=";
                out += tc.name;
                out += ">\n";
                JsonVal args_obj;
                JsonParser ap{tc.arguments_json.data(), tc.arguments_json.data() + tc.arguments_json.size()};
                if (ap.parse_value(args_obj) && args_obj.type == JsonVal::Obj) {
                    for (size_t k = 0; k < args_obj.keys.size(); ++k) {
                        out += "<parameter=";
                        out += args_obj.keys[k];
                        out += ">\n";
                        if (args_obj.vals[k].type == JsonVal::Str) {
                            out += args_obj.vals[k].str;
                        } else {
                            json_serialize(args_obj.vals[k], out);
                        }
                        out += "\n</parameter>\n";
                    }
                }
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>";
            out += m.role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
    }

    out += "<|im_start|>assistant\n";
    if (enable_thinking) {
        out += "<think>\n";
    } else {
        out += "<think>\n\n</think>\n\n";
    }
    return out;
}

// Parse one <tool_call>...</tool_call> inner block (Qwen3.5 XML or JSON fallback)
bool parse_tool_call_block(std::string_view inner, ToolCallSpec& tc) {
    std::string body = trim_ws(inner);
    if (body.empty()) return false;

    // Format 1: Qwen3.5 XML <function=NAME> <parameter=K>V</parameter> </function>
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_end = body.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        tc.name = trim_ws(std::string_view(body).substr(fn_pos + 10, fn_end - (fn_pos + 10)));

        std::string args = "{";
        bool first = true;
        size_t cur = fn_end + 1;
        while (true) {
            size_t p_start = body.find("<parameter=", cur);
            if (p_start == std::string::npos) break;
            size_t p_gt = body.find('>', p_start + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = trim_ws(std::string_view(body).substr(p_start + 11, p_gt - (p_start + 11)));
            size_t p_close = body.find("</parameter>", p_gt + 1);
            if (p_close == std::string::npos) break;
            std::string pval = body.substr(p_gt + 1, p_close - (p_gt + 1));
            // Strip single leading/trailing newline per Qwen3.5 template
            if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
            if (!pval.empty() && pval.back() == '\n') pval.pop_back();

            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args += json_escape(pname);
            args += "\":";

            // Preserve JSON literals (numbers/bools/objects/arrays) when valid JSON, else quote as string
            std::string tval = trim_ws(pval);
            JsonVal parsed;
            JsonParser vp{tval.data(), tval.data() + tval.size()};
            bool is_structured = !tval.empty() &&
                (tval[0] == '{' || tval[0] == '[' || tval == "true" || tval == "false" || tval == "null" ||
                 tval[0] == '-' || (tval[0] >= '0' && tval[0] <= '9')) &&
                vp.parse_value(parsed) && (vp.skip_ws(), vp.p == vp.end);
            if (is_structured) {
                args += tval;
            } else {
                args.push_back('"');
                args += json_escape(pval);
                args.push_back('"');
            }
            cur = p_close + 12;
        }
        args.push_back('}');
        tc.arguments_json = std::move(args);
        return !tc.name.empty();
    }

    // Format 2: JSON fallback {"name": "...", "arguments": {...}}
    JsonVal obj;
    JsonParser jp{body.data(), body.data() + body.size()};
    if (jp.parse_value(obj) && obj.type == JsonVal::Obj) {
        const JsonVal* nv = obj.get("name");
        const JsonVal* av = obj.get("arguments");
        if (nv && nv->type == JsonVal::Str) {
            tc.name = nv->str;
            if (av && av->type == JsonVal::Str) {
                tc.arguments_json = av->str;
            } else if (av) {
                tc.arguments_json.clear();
                json_serialize(*av, tc.arguments_json);
            } else {
                tc.arguments_json = "{}";
            }
            return true;
        }
    }
    return false;
}

size_t complete_utf8_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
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
    else return n;
    if (cont + 1 < expected) return i - 1;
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

function renderAssistant(el, thinkText, bodyText){
  el.innerHTML='';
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
  let thinkText='', bodyText='';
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
        const d=j.choices?.[0]?.delta;
        if(d?.reasoning_content){ thinkText+=d.reasoning_content; renderAssistant(bodyEl,thinkText,bodyText); chat.scrollTop=chat.scrollHeight; }
        if(d?.content){ bodyText+=d.content; renderAssistant(bodyEl,thinkText,bodyText); chat.scrollTop=chat.scrollHeight; }
        if(j.timings){
          const t=`pp ${j.timings.prompt_per_second.toFixed(1)} t/s · tg ${j.timings.predicted_per_second.toFixed(1)} t/s`;
          statsEl.textContent=t; metaEl.textContent=t;
        }
      }
    }
  }catch(err){ if(err.name!=='AbortError') bodyEl.textContent+='\n[error: '+err.message+']'; }
  finally{
    if(bodyText.trim()) messages.push({role:'assistant',content:bodyText.trim()});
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
    raw.reserve(8192);
    char buf[8192];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 16 * 1024 * 1024) return false;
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

    std::string hdrs = raw.substr(line_end + 2, hdr_end - (line_end + 2));
    std::string hdrs_low = hdrs;
    for (char& c : hdrs_low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const bool is_chunked = (hdrs_low.find("transfer-encoding: chunked") != std::string::npos);
    size_t cl_pos = hdrs_low.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }

    body = raw.substr(hdr_end + 4);
    if (is_chunked) {
        std::string decoded;
        std::string pending = std::move(body);
        while (true) {
            size_t crlf = pending.find("\r\n");
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                pending.append(buf, static_cast<size_t>(n));
                crlf = pending.find("\r\n");
            }
            if (crlf == std::string::npos) break;
            size_t chunk_sz = static_cast<size_t>(std::strtoull(pending.c_str(), nullptr, 16));
            pending.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            while (pending.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                pending.append(buf, static_cast<size_t>(n));
            }
            if (pending.size() < chunk_sz) break;
            decoded.append(pending.data(), chunk_sz);
            pending.erase(0, std::min(pending.size(), chunk_sz + 2));
        }
        body = std::move(decoded);
    } else {
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), content_len - body.size()), 0);
            if (n <= 0) break;
            body.append(buf, static_cast<size_t>(n));
        }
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

    std::fprintf(stderr, "[bonsai-780m] HTTP server listening on http://%s:%d (ctx=%d, graph=%d, cache=%s)\n",
                 cfg.host.c_str(), cfg.port, engine.max_ctx(), engine.using_graph() ? 1 : 0,
                 cfg.cache_dir.empty() ? "off" : cfg.cache_dir.c_str());
    std::fflush(stderr);

    uint64_t req_counter = 0;
    uint64_t tc_counter  = 0;
    std::vector<int32_t> cached_tokens;
    Engine::StateSnapshot sys_snap;
    Engine::StateSnapshot last_long_snap;

    while (!g_stop_server.load(std::memory_order_relaxed)) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (g_stop_server.load(std::memory_order_relaxed)) break;
            continue;
        }
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        timeval rcv_to{15, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));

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
                    if (!r || r->type != JsonVal::Str) continue;
                    ChatMessage cm;
                    cm.role    = r->str;
                    cm.content = extract_content_text(item.get("content"));
                    if (const JsonVal* tcs = item.get("tool_calls"); tcs && tcs->type == JsonVal::Arr) {
                        for (const auto& tci : tcs->arr) {
                            const JsonVal* fn = tci.get("function");
                            if (!fn || fn->type != JsonVal::Obj) continue;
                            ToolCallSpec tc;
                            if (const JsonVal* idv = tci.get("id"); idv && idv->type == JsonVal::Str) tc.id = idv->str;
                            if (const JsonVal* nv = fn->get("name"); nv && nv->type == JsonVal::Str) tc.name = nv->str;
                            if (const JsonVal* av = fn->get("arguments"); av) {
                                if (av->type == JsonVal::Str) tc.arguments_json = av->str;
                                else json_serialize(*av, tc.arguments_json);
                            }
                            if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                        }
                    }
                    msgs.push_back(std::move(cm));
                }
            }
            if (msgs.empty()) {
                send_http_response(cfd, 400, "Bad Request", "application/json",
                                   "{\"error\":{\"message\":\"messages[] required\"}}");
                ::close(cfd);
                continue;
            }

            const JsonVal* tools_arr = root.get("tools");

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
            } else if (const JsonVal* v2 = root.get("max_completion_tokens"); v2 && v2->type == JsonVal::Num) {
                max_tokens = std::max<int32_t>(1, static_cast<int32_t>(v2->num));
            }

            std::string prompt = build_qwen35_chat_prompt(msgs, tools_arr, enable_thinking);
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

            // Find end of first system message (<|im_end|>) for cross-session system-prompt snapshot
            size_t sys_prefix_n = 0;
            if (prompt_ids.size() >= 1024) {
                for (size_t i = 0; i < prompt_ids.size(); ++i) {
                    if (prompt_ids[i] == tok.eos_id()) {
                        sys_prefix_n = i + 1;
                        break;
                    }
                }
                if (sys_prefix_n < 1024 || sys_prefix_n >= prompt_ids.size()) sys_prefix_n = 0;
            }

            // Pick the longest strict-prefix match among: live GPU cache, last_long_snap, sys_snap
            auto is_strict_prefix = [&](const std::vector<int32_t>& pref) -> bool {
                return !pref.empty() &&
                       prompt_ids.size() > pref.size() &&
                       std::memcmp(prompt_ids.data(), pref.data(), pref.size() * sizeof(int32_t)) == 0;
            };

            size_t reuse_n = 0;
            const bool live_ok = is_strict_prefix(cached_tokens) &&
                                 engine.pos() == static_cast<int32_t>(cached_tokens.size());
            const bool long_ok = is_strict_prefix(last_long_snap.tokens);
            const bool sys_ok  = is_strict_prefix(sys_snap.tokens);

            size_t best_live = live_ok ? cached_tokens.size() : 0;
            size_t best_long = long_ok ? last_long_snap.tokens.size() : 0;
            size_t best_sys  = sys_ok  ? sys_snap.tokens.size() : 0;

            // Cold-start NVMe disk cache lookup for system prompt prefix
            if (!cfg.cache_dir.empty() && sys_prefix_n >= 1024 &&
                best_live < sys_prefix_n && best_long < sys_prefix_n && best_sys < sys_prefix_n) {
                const uint64_t sys_hash = hash_tokens_fnv1a(prompt_ids.data(), sys_prefix_n);
                const std::string snap_path = sys_snap_disk_path(cfg.cache_dir, sys_hash);
                std::error_code ec;
                if (std::filesystem::exists(snap_path, ec)) {
                    const auto t_ld0 = Clock::now();
                    Engine::StateSnapshot disk_snap;
                    if (Engine::load_snapshot_file(disk_snap, snap_path, engine.model_sig()) &&
                        disk_snap.tokens.size() == sys_prefix_n &&
                        std::memcmp(disk_snap.tokens.data(), prompt_ids.data(),
                                    sys_prefix_n * sizeof(int32_t)) == 0) {
                        sys_snap = std::move(disk_snap);
                        best_sys = sys_snap.tokens.size();
                        const double ld_ms = elapsed_sec(t_ld0, Clock::now()) * 1000.0;
                        std::fprintf(stderr, "[req #%llu] loaded sys_snap from NVMe (%zu tokens in %.1f ms)\n",
                                     static_cast<unsigned long long>(req_counter), best_sys, ld_ms);
                        std::fflush(stderr);
                    }
                }
            }

            if (best_live >= best_long && best_live >= best_sys && best_live > 0) {
                reuse_n = best_live;
            } else if (best_long >= best_sys && best_long > 0 && engine.restore_snapshot(last_long_snap)) {
                reuse_n = best_long;
                cached_tokens = last_long_snap.tokens;
            } else if (best_sys > 0 && engine.restore_snapshot(sys_snap)) {
                reuse_n = best_sys;
                cached_tokens = sys_snap.tokens;
            } else {
                engine.reset_state();
                cached_tokens.clear();
            }

            const int32_t new_prompt_n = static_cast<int32_t>(prompt_ids.size() - reuse_n);
            std::fprintf(stderr, "[req #%llu] START pp=%d (total=%zu, reused=%zu, stream=%d, think=%d)\n",
                         static_cast<unsigned long long>(req_counter), new_prompt_n, prompt_ids.size(),
                         reuse_n, stream ? 1 : 0, enable_thinking ? 1 : 0);
            std::fflush(stderr);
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
            bool pf_ok = true;
            bool pf_aborted = false;
            constexpr int32_t kKeepaliveChunk = 256;
            int32_t pf_done = 0;
            const bool want_sys_snap = (sys_prefix_n >= 1024 && reuse_n < sys_prefix_n);
            bool saved_sys_snap = false;
            while (pf_done < new_prompt_n) {
                int32_t step = std::min(kKeepaliveChunk, new_prompt_n - pf_done);
                if (want_sys_snap && !saved_sys_snap) {
                    int32_t rem_to_sys = static_cast<int32_t>(sys_prefix_n - (reuse_n + pf_done));
                    if (rem_to_sys > 0 && rem_to_sys < step) step = rem_to_sys;
                }
                if (!engine.forward(prompt_ids.data() + reuse_n + pf_done, step, &err)) {
                    pf_ok = false;
                    break;
                }
                pf_done += step;
                if (want_sys_snap && !saved_sys_snap && reuse_n + static_cast<size_t>(pf_done) == sys_prefix_n) {
                    std::vector<int32_t> sp_toks(prompt_ids.begin(), prompt_ids.begin() + sys_prefix_n);
                    if (engine.save_snapshot(sys_snap, sp_toks)) {
                        std::fprintf(stderr, "[req #%llu] saved sys_snap (%zu tokens)\n",
                                     static_cast<unsigned long long>(req_counter), sys_prefix_n);
                        if (!cfg.cache_dir.empty()) {
                            std::error_code ec;
                            std::filesystem::create_directories(cfg.cache_dir, ec);
                            const uint64_t sys_hash = hash_tokens_fnv1a(sp_toks.data(), sp_toks.size());
                            const std::string snap_path = sys_snap_disk_path(cfg.cache_dir, sys_hash);
                            const auto t_sv0 = Clock::now();
                            if (Engine::save_snapshot_file(sys_snap, snap_path, engine.model_sig())) {
                                prune_disk_cache(cfg.cache_dir, 2);
                                const double sv_ms = elapsed_sec(t_sv0, Clock::now()) * 1000.0;
                                std::fprintf(stderr, "[req #%llu] flushed sys_snap to NVMe (%s, %.1f ms)\n",
                                             static_cast<unsigned long long>(req_counter), snap_path.c_str(), sv_ms);
                            }
                        }
                        std::fflush(stderr);
                    }
                    saved_sys_snap = true;
                }
                if (stream && pf_done < new_prompt_n) {
                    if (!send_str(cfd, ": ping\n\n")) {
                        pf_aborted = true;
                        break;
                    }
                }
            }
            if (!pf_ok || pf_aborted) {
                cached_tokens.clear();
                engine.reset_state();
                if (pf_aborted) {
                    std::fprintf(stderr, "[req #%llu] ABORTED during prefill at %d/%d tokens\n",
                                 static_cast<unsigned long long>(req_counter), pf_done, new_prompt_n);
                    std::fflush(stderr);
                } else if (!stream) {
                    send_http_response(cfd, 500, "Internal Server Error", "application/json",
                                       "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                }
                ::close(cfd);
                continue;
            }
            cached_tokens = prompt_ids;

            int32_t next_tok = engine.sample(sp, rng);
            const auto t_pf1 = Clock::now();
            const double pf_sec = elapsed_sec(t_pf0, t_pf1);
            const double pf_tps = pf_sec > 0.0 ? static_cast<double>(new_prompt_n) / pf_sec : 0.0;

            int32_t n_gen = 0;
            bool in_think     = enable_thinking;
            bool in_tool_call = false;
            std::string utf8_pending;
            std::string tag_buf;
            std::string tool_buf;
            std::string full_reasoning;
            std::string full_content;
            std::vector<ToolCallSpec> parsed_tool_calls;
            bool client_alive = true;

            auto emit_sse_delta = [&](const char* field, std::string_view text) {
                if (text.empty() || !client_alive) return;
                if (stream) {
                    std::string ev = "data: {\"id\":\"" + cid +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" +
                        json_escape(text) + "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, ev)) client_alive = false;
                } else {
                    if (std::strcmp(field, "reasoning_content") == 0) full_reasoning += text;
                    else full_content += text;
                }
            };

            auto process_text = [&](std::string_view piece) {
                tag_buf += piece;
                while (!tag_buf.empty() && client_alive) {
                    if (in_think) {
                        size_t end_t = tag_buf.find("</think>");
                        if (end_t != std::string::npos) {
                            emit_sse_delta("reasoning_content", std::string_view(tag_buf).substr(0, end_t));
                            tag_buf.erase(0, end_t + 8);
                            in_think = false;
                            // Strip leading newlines right after </think>
                            while (!tag_buf.empty() && (tag_buf[0] == '\n' || tag_buf[0] == '\r')) tag_buf.erase(0, 1);
                            continue;
                        }
                        // Hold back up to 7 chars in case "</think>" is split across tokens, aligned to UTF-8
                        if (tag_buf.size() > 7) {
                            size_t safe = complete_utf8_prefix_len(tag_buf.substr(0, tag_buf.size() - 7));
                            if (safe > 0) {
                                emit_sse_delta("reasoning_content", std::string_view(tag_buf).substr(0, safe));
                                tag_buf.erase(0, safe);
                            }
                        }
                        break;
                    }
                    if (in_tool_call) {
                        size_t end_tc = tag_buf.find("</tool_call>");
                        if (end_tc != std::string::npos) {
                            tool_buf += tag_buf.substr(0, end_tc);
                            tag_buf.erase(0, end_tc + 12);
                            in_tool_call = false;
                            ToolCallSpec tc;
                            if (parse_tool_call_block(tool_buf, tc)) {
                                tc.id = "call_" + std::to_string(++tc_counter);
                                parsed_tool_calls.push_back(std::move(tc));
                            }
                            tool_buf.clear();
                            continue;
                        }
                        if (tag_buf.size() > 11) {
                            size_t safe = tag_buf.size() - 11;
                            tool_buf.append(tag_buf.data(), safe);
                            tag_buf.erase(0, safe);
                        }
                        break;
                    }
                    // Normal content mode: watch for "<tool_call>"
                    size_t start_tc = tag_buf.find("<tool_call>");
                    if (start_tc != std::string::npos) {
                        emit_sse_delta("content", std::string_view(tag_buf).substr(0, start_tc));
                        tag_buf.erase(0, start_tc + 11);
                        in_tool_call = true;
                        tool_buf.clear();
                        continue;
                    }
                    if (tag_buf.size() > 10) {
                        size_t safe = complete_utf8_prefix_len(tag_buf.substr(0, tag_buf.size() - 10));
                        if (safe > 0) {
                            emit_sse_delta("content", std::string_view(tag_buf).substr(0, safe));
                            tag_buf.erase(0, safe);
                        }
                    }
                    break;
                }
            };

            const auto t_dec0 = Clock::now();
            const bool use_mtp = (cfg.mtp_draft > 0 && engine.has_mtp());
            int32_t mtp_drafted = 0;
            int32_t mtp_accepted = 0;
            std::vector<int32_t> step_toks;

            auto emit_gen_tok = [&](int32_t t) -> bool {
                if (tok.is_eog(t)) return false;
                std::string piece = tok.decode_token(t, false);
                utf8_pending += piece;
                size_t ready = complete_utf8_prefix_len(utf8_pending);
                if (ready > 0) {
                    std::string chunk = utf8_pending.substr(0, ready);
                    utf8_pending.erase(0, ready);
                    process_text(chunk);
                }
                ++n_gen;
                return client_alive;
            };

            while (n_gen < max_tokens && client_alive) {
                if (!emit_gen_tok(next_tok)) break;
                if (n_gen >= max_tokens || engine.pos() >= engine.max_ctx()) break;

                if (use_mtp) {
                    int32_t d = 0, a = 0;
                    if (!engine.mtp_step(next_tok, cfg.mtp_draft, sp, rng, step_toks, d, a, &err)) break;
                    mtp_drafted  += d;
                    mtp_accepted += a;
                    cached_tokens.push_back(next_tok);
                    for (size_t i = 0; i + 1 < step_toks.size(); ++i) {
                        cached_tokens.push_back(step_toks[i]);
                    }

                    bool stop = false;
                    for (size_t i = 0; i + 1 < step_toks.size(); ++i) {
                        if (n_gen >= max_tokens || !emit_gen_tok(step_toks[i])) {
                            stop = true;
                            break;
                        }
                    }
                    if (stop || n_gen >= max_tokens || !client_alive) break;
                    next_tok = step_toks.back();
                } else {
                    if (!engine.forward(&next_tok, 1, &err)) break;
                    cached_tokens.push_back(next_tok);
                    next_tok = engine.sample(sp, rng);
                }
            }

            if (!utf8_pending.empty()) process_text(utf8_pending);
            if (!tag_buf.empty()) {
                if (in_think) emit_sse_delta("reasoning_content", tag_buf);
                else if (in_tool_call) {
                    tool_buf += tag_buf;
                    ToolCallSpec tc;
                    if (parse_tool_call_block(tool_buf, tc)) {
                        tc.id = "call_" + std::to_string(++tc_counter);
                        parsed_tool_calls.push_back(std::move(tc));
                    }
                } else {
                    emit_sse_delta("content", tag_buf);
                }
            }

            const auto t_dec1 = Clock::now();
            const double dec_sec = elapsed_sec(t_dec0, t_dec1);
            const int32_t n_dec_eff = std::max<int32_t>(0, n_gen - 1);
            const double dec_tps = (n_dec_eff > 0 && dec_sec > 0.0) ? static_cast<double>(n_dec_eff) / dec_sec : 0.0;

            if (cached_tokens.size() >= 1024 && engine.pos() == static_cast<int32_t>(cached_tokens.size())) {
                (void)engine.save_snapshot(last_long_snap, cached_tokens);
            }

            if (use_mtp && mtp_drafted > 0) {
                std::fprintf(stderr, "[req #%llu] pp=%d (reused=%zu, %.1f t/s) | tg=%d (%.1f t/s, mtp=%.0f%%) | tools=%zu\n",
                             static_cast<unsigned long long>(req_counter), new_prompt_n, reuse_n, pf_tps,
                             n_gen, dec_tps, 100.0 * mtp_accepted / mtp_drafted, parsed_tool_calls.size());
            } else {
                std::fprintf(stderr, "[req #%llu] pp=%d (reused=%zu, %.1f t/s) | tg=%d (%.1f t/s) | tools=%zu\n",
                             static_cast<unsigned long long>(req_counter), new_prompt_n, reuse_n, pf_tps,
                             n_gen, dec_tps, parsed_tool_calls.size());
            }
            std::fflush(stderr);

            const char* finish_reason = parsed_tool_calls.empty() ? "stop" : "tool_calls";
            char usage_buf[192];
            std::snprintf(usage_buf, sizeof(usage_buf),
                "{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}",
                prompt_ids.size(), n_gen, prompt_ids.size() + static_cast<size_t>(n_gen));
            char timing_buf[256];
            std::snprintf(timing_buf, sizeof(timing_buf),
                "{\"prompt_n\":%d,\"prompt_per_second\":%.2f,\"predicted_n\":%d,\"predicted_per_second\":%.2f}",
                new_prompt_n, pf_tps, n_gen, dec_tps);

            if (stream) {
                if (client_alive && !parsed_tool_calls.empty()) {
                    for (size_t idx = 0; idx < parsed_tool_calls.size(); ++idx) {
                        const auto& tc = parsed_tool_calls[idx];
                        std::string tc_ev = "data: {\"id\":\"" + cid +
                            "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                            std::to_string(idx) + ",\"id\":\"" + tc.id +
                            "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.name) +
                            "\",\"arguments\":\"" + json_escape(tc.arguments_json) +
                            "\"}}]},\"finish_reason\":null}]}\n\n";
                        if (!send_str(cfd, tc_ev)) { client_alive = false; break; }
                    }
                }
                if (client_alive) {
                    std::string done_ev = "data: {\"id\":\"" + cid +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                        finish_reason + "\"}],\"usage\":" + usage_buf + ",\"timings\":" + timing_buf +
                        "}\n\ndata: [DONE]\n\n";
                    send_str(cfd, done_ev);
                }
            } else {
                std::string tc_json;
                if (!parsed_tool_calls.empty()) {
                    tc_json = ",\"tool_calls\":[";
                    for (size_t idx = 0; idx < parsed_tool_calls.size(); ++idx) {
                        if (idx) tc_json.push_back(',');
                        const auto& tc = parsed_tool_calls[idx];
                        tc_json += "{\"id\":\"" + tc.id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                   json_escape(tc.name) + "\",\"arguments\":\"" + json_escape(tc.arguments_json) + "\"}}";
                    }
                    tc_json.push_back(']');
                }
                std::string r_json;
                if (!full_reasoning.empty()) {
                    r_json = ",\"reasoning_content\":\"" + json_escape(full_reasoning) + "\"";
                }
                std::string resp = "{\"id\":\"" + cid +
                    "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                    ",\"model\":\"bonsai-780m\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                    json_escape(full_content) + "\"" + r_json + tc_json + "},\"finish_reason\":\"" +
                    finish_reason + "\"}],\"usage\":" + usage_buf + ",\"timings\":" + timing_buf + "}";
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
