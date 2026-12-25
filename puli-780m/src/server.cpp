#include "server.hpp"
#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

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

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) b--;
    return s.substr(a, b - a);
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string atem_esc(const std::string& v) {
    std::string s = replace_all(v, "<|", "< |");
    s = replace_all(s, "<image>", "< image>");
    s = replace_all(s, "<video>", "< video>");
    return s;
}

std::string atem_esc_header(const std::string& v) {
    std::string s = atem_esc(v);
    for (char& c : s) if (c == '\r' || c == '\n') c = ' ';
    return s;
}

std::string atem_esc_attr(const std::string& v) {
    std::string s = atem_esc_header(v);
    s = replace_all(s, "&", "&amp;");
    s = replace_all(s, "\"", "&quot;");
    s = replace_all(s, "'", "&#39;");
    s = replace_all(s, "<", "&lt;");
    s = replace_all(s, ">", "&gt;");
    return s;
}

std::string xml_unescape_attr(std::string s) {
    s = replace_all(s, "&quot;", "\"");
    s = replace_all(s, "&#39;", "'");
    s = replace_all(s, "&lt;", "<");
    s = replace_all(s, "&gt;", ">");
    s = replace_all(s, "&amp;", "&");
    return s;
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
    std::string capture_raw_value() {
        ws();
        size_t start = p;
        skip_value();
        return std::string(s + start, p - start);
    }
};

struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;
    std::unordered_map<std::string, std::string> param_types; // param_name -> JSONSchema type
};

struct ToolCallIn {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMsg {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCallIn> tool_calls;
};

struct ChatReq {
    std::vector<ChatMsg> messages;
    std::vector<ToolDef> tools;
    int max_tokens = 1024;
    float temperature = 0.6f; // recommended default for Puli to prevent greedy thought loops
    bool stream = false;
    std::string strength = "low";
};

// Extract {"properties": {"foo": {"type": "integer"}, ...}} from a tool's JSONSchema
void extract_param_types(const std::string& schema_json, std::unordered_map<std::string, std::string>& out) {
    JsonCursor jc{schema_json.data(), schema_json.size(), 0};
    if (!jc.eat('{') || jc.eat('}')) return;
    while (jc.p < jc.n) {
        std::string k = jc.parse_string();
        if (!jc.eat(':')) break;
        if (k == "properties" && jc.peek() == '{') {
            jc.eat('{');
            if (!jc.eat('}')) {
                while (jc.p < jc.n) {
                    std::string pname = jc.parse_string();
                    if (!jc.eat(':')) break;
                    if (jc.peek() == '{') {
                        jc.eat('{');
                        if (!jc.eat('}')) {
                            while (jc.p < jc.n) {
                                std::string fk = jc.parse_string();
                                if (!jc.eat(':')) break;
                                if (fk == "type" && jc.peek() == '"') {
                                    out[pname] = jc.parse_string();
                                } else {
                                    jc.skip_value();
                                }
                                if (!jc.eat(',')) break;
                            }
                            jc.eat('}');
                        }
                    } else {
                        jc.skip_value();
                    }
                    if (!jc.eat(',')) break;
                }
                jc.eat('}');
            }
        } else {
            jc.skip_value();
        }
        if (!jc.eat(',')) break;
    }
}

std::string parse_content_value(JsonCursor& jc) {
    char c = jc.peek();
    if (c == '"') return jc.parse_string();
    if (c == '[') {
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

ToolDef parse_tool_fn_obj(JsonCursor& jc) {
    ToolDef td;
    if (!jc.eat('{') || jc.eat('}')) return td;
    while (jc.p < jc.n) {
        std::string k = jc.parse_string();
        if (!jc.eat(':')) break;
        if (k == "name" && jc.peek() == '"') td.name = jc.parse_string();
        else if (k == "description" && jc.peek() == '"') td.description = jc.parse_string();
        else if (k == "parameters" && jc.peek() == '{') td.parameters_json = jc.capture_raw_value();
        else jc.skip_value();
        if (!jc.eat(',')) break;
    }
    jc.eat('}');
    if (!td.parameters_json.empty()) extract_param_types(td.parameters_json, td.param_types);
    return td;
}

std::vector<ToolCallIn> parse_tool_calls_array(JsonCursor& jc) {
    std::vector<ToolCallIn> res;
    if (!jc.eat('[') || jc.eat(']')) return res;
    while (jc.p < jc.n) {
        if (jc.eat('{')) {
            ToolCallIn tc;
            if (!jc.eat('}')) {
                while (jc.p < jc.n) {
                    std::string k = jc.parse_string();
                    if (!jc.eat(':')) break;
                    if (k == "id" && jc.peek() == '"') tc.id = jc.parse_string();
                    else if (k == "function" && jc.peek() == '{') {
                        jc.eat('{');
                        if (!jc.eat('}')) {
                            while (jc.p < jc.n) {
                                std::string fk = jc.parse_string();
                                if (!jc.eat(':')) break;
                                if (fk == "name" && jc.peek() == '"') tc.name = jc.parse_string();
                                else if (fk == "arguments") {
                                    if (jc.peek() == '"') tc.arguments_json = jc.parse_string();
                                    else tc.arguments_json = jc.capture_raw_value();
                                } else jc.skip_value();
                                if (!jc.eat(',')) break;
                            }
                            jc.eat('}');
                        }
                    } else {
                        jc.skip_value();
                    }
                    if (!jc.eat(',')) break;
                }
                jc.eat('}');
            }
            if (!tc.name.empty()) res.push_back(std::move(tc));
        } else {
            jc.skip_value();
        }
        if (!jc.eat(',')) break;
    }
    jc.eat(']');
    return res;
}

ChatReq parse_chat_req(const std::string& body) {
    ChatReq req;
    JsonCursor jc{body.data(), body.size(), 0};
    if (!jc.eat('{') || jc.eat('}')) return req;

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
        } else if (key == "reasoning_strength" || key == "reasoning_effort") {
            if (jc.peek() == '"') req.strength = jc.parse_string();
            else jc.skip_value();
        } else if (key == "tools" && jc.peek() == '[') {
            jc.eat('[');
            if (!jc.eat(']')) {
                while (jc.p < jc.n) {
                    if (jc.eat('{')) {
                        ToolDef td;
                        if (!jc.eat('}')) {
                            while (jc.p < jc.n) {
                                std::string tk = jc.parse_string();
                                if (!jc.eat(':')) break;
                                if (tk == "function" && jc.peek() == '{') {
                                    td = parse_tool_fn_obj(jc);
                                } else if (tk == "name" && jc.peek() == '"' && td.name.empty()) {
                                    td.name = jc.parse_string();
                                } else if (tk == "description" && jc.peek() == '"' && td.description.empty()) {
                                    td.description = jc.parse_string();
                                } else if (tk == "parameters" && jc.peek() == '{' && td.parameters_json.empty()) {
                                    td.parameters_json = jc.capture_raw_value();
                                    extract_param_types(td.parameters_json, td.param_types);
                                } else {
                                    jc.skip_value();
                                }
                                if (!jc.eat(',')) break;
                            }
                            jc.eat('}');
                        }
                        if (!td.name.empty()) req.tools.push_back(std::move(td));
                    } else {
                        jc.skip_value();
                    }
                    if (!jc.eat(',')) break;
                }
                jc.eat(']');
            }
        } else if (key == "messages" && jc.peek() == '[') {
            jc.eat('[');
            if (!jc.eat(']')) {
                while (jc.p < jc.n) {
                    if (jc.eat('{')) {
                        ChatMsg m;
                        if (!jc.eat('}')) {
                            while (jc.p < jc.n) {
                                std::string mk = jc.parse_string();
                                jc.eat(':');
                                if (mk == "role" && jc.peek() == '"') m.role = jc.parse_string();
                                else if (mk == "content") m.content = parse_content_value(jc);
                                else if ((mk == "reasoning_content" || mk == "reasoning") && jc.peek() == '"') m.reasoning_content = jc.parse_string();
                                else if (mk == "name" && jc.peek() == '"') m.name = jc.parse_string();
                                else if (mk == "tool_call_id" && jc.peek() == '"') m.tool_call_id = jc.parse_string();
                                else if (mk == "tool_calls" && jc.peek() == '[') m.tool_calls = parse_tool_calls_array(jc);
                                else jc.skip_value();
                                if (!jc.eat(',')) break;
                            }
                            jc.eat('}');
                        }
                        if (!m.role.empty()) {
                            req.messages.push_back(std::move(m));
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

// Render an assistant's previous tool call JSON object into Puli 1.5 ATEM XML format
std::string render_atem_call_from_json(const ToolCallIn& tc) {
    std::ostringstream oss;
    oss << "<atem:function_calls>\n<atem:invoke name=\"" << atem_esc_attr(tc.name) << "\">\n";
    JsonCursor jc{tc.arguments_json.data(), tc.arguments_json.size(), 0};
    if (jc.eat('{') && !jc.eat('}')) {
        while (jc.p < jc.n) {
            std::string k = jc.parse_string();
            if (!jc.eat(':')) break;
            std::string val;
            if (jc.peek() == '"') {
                val = jc.parse_string();
            } else {
                val = jc.capture_raw_value();
            }
            oss << "<atem:parameter name=\"" << atem_esc_attr(k) << "\">" << atem_esc(val) << "</atem:parameter>\n";
            if (!jc.eat(',')) break;
        }
    }
    oss << "</atem:invoke>\n</atem:function_calls>";
    return oss.str();
}

// Exact Loyal-Puli-1.5-30B chat_template.jinja renderer (with full ATEM tools support!)
std::string format_puli15_prompt(const ChatReq& req) {
    std::string rs = req.strength;
    if      (rs == "low")    rs = "8";
    else if (rs == "medium") rs = "32";
    else if (rs == "high")   rs = "256";
    else if (rs == "xhigh")  rs = "512";

    size_t start_idx = 0;
    std::string instructions;
    if (!req.messages.empty() && (req.messages[0].role == "system" || req.messages[0].role == "developer")) {
        instructions = atem_esc(req.messages[0].content);
        instructions = replace_all(instructions, "Reasoning effort", "Reasoning strength");
        instructions = replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all(instructions, "reasoning effort", "reasoning strength");
        instructions = replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        start_idx = 1;
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!instructions.empty()) sys_parts.push_back(instructions);

    if (!req.tools.empty()) {
        std::ostringstream td;
        td << "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
           << "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
           << "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
           << "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
           << "Here are the functions available in JSONSchema format:\n"
           << "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const auto& t : req.tools) {
            std::string p = trim_ws(t.parameters_json);
            if (p.empty() || p == "{}") {
                p = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
            } else if (p.find("\"additionalProperties\"") == std::string::npos && p.back() == '}') {
                p = p.substr(0, p.size() - 1) + ", \"additionalProperties\": false}";
            }
            td << "\n{\"name\": \"" << atem_esc(json_escape(t.name))
               << "\", \"description\": \"" << atem_esc(json_escape(t.description))
               << "\", \"parameters\": " << atem_esc(p) << "}";
        }
        td << "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
           << "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
           << "to=example_tool_name_1.example_function_name_1\n\n"
           << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
           << "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
           << "</atem:invoke>\n</atem:function_calls>\n\n"
           << "to=example_tool_name_2.example_function_name_2\n\n"
           << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
           << "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
           << "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
           << "</atem:invoke>\n</atem:function_calls>\n\n"
           << "Tool Use Constraints:\n"
           << "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
        sys_parts.push_back(td.str());
    }

    // Add reasoning strength if not already specified in instructions
    std::string inst_lo = instructions;
    for (char& c : inst_lo) c = (char)std::tolower((unsigned char)c);
    if (inst_lo.find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + rs + ".");
    }

    // Valid recipients block
    {
        std::ostringstream vr;
        vr << "Use the appropriate recipient for each message:\n\n"
           << "- \"self\": private reasoning and tool planning.\n"
           << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        if (!req.tools.empty()) {
            vr << "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        }
        vr << "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
           << "# Valid recipients: \"self\", \"commentary\"";
        if (!req.tools.empty()) {
            vr << ", \"[func_name] (e.g., " << atem_esc_header(req.tools[0].name) << ")\"";
        }
        vr << ", \"user\".";
        sys_parts.push_back(vr.str());
    }

    std::ostringstream oss;
    oss << "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) oss << "\n\n";
        oss << sys_parts[i];
    }
    oss << "<|eot|>";

    // Map tool_call_id -> tool_name for role=="tool" messages
    std::unordered_map<std::string, std::string> id_to_name;
    for (const auto& m : req.messages) {
        for (const auto& tc : m.tool_calls) {
            if (!tc.id.empty() && !tc.name.empty()) id_to_name[tc.id] = tc.name;
        }
    }

    for (size_t i = start_idx; i < req.messages.size(); ++i) {
        const auto& m = req.messages[i];
        bool same_next = (i + 1 < req.messages.size() && req.messages[i + 1].role == m.role);
        const char* end_tok = same_next ? "<|eom|>" : "<|eot|>";

        if (m.role == "system" || m.role == "developer") {
            oss << "<|start|>" << m.role << "<|message|>" << atem_esc(m.content) << "<|eot|>";
        } else if (m.role == "user") {
            oss << "<|start|>user<|message|>" << atem_esc(m.content) << "<|eot|>";
        } else if (m.role == "tool") {
            std::string tname = m.name;
            if (tname.empty() && !m.tool_call_id.empty()) {
                auto it = id_to_name.find(m.tool_call_id);
                if (it != id_to_name.end()) tname = it->second;
            }
            if (tname.empty()) tname = "tool";
            oss << "<|start|>tool " << atem_esc_header(tname) << "<|message|><tool_output name=\""
                << atem_esc_attr(tname) << "\">\n" << atem_esc(m.content) << "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                oss << "<|start|>assistant to=self<|message|>" << atem_esc(m.reasoning_content) << "<|eom|>";
            }
            if (!m.tool_calls.empty()) {
                if (!m.content.empty()) {
                    oss << "<|start|>assistant to=commentary<|message|>" << atem_esc(m.content) << "<|eom|>";
                }
                for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    oss << "<|start|>assistant to=" << atem_esc_header(tc.name) << "<|message|>"
                        << render_atem_call_from_json(tc)
                        << ((j + 1 == m.tool_calls.size()) ? end_tok : "<|eom|>");
                }
            } else if (!m.content.empty() || m.reasoning_content.empty()) {
                oss << "<|start|>assistant to=user<|message|>" << atem_esc(m.content) << "<|eot|>";
            }
        }
    }
    oss << "<|start|>assistant";
    return oss.str();
}

bool is_valid_json_number(const std::string& s) {
    if (s.empty()) return false;
    char* end = nullptr;
    (void)std::strtod(s.c_str(), &end);
    return end && end == s.c_str() + s.size();
}

std::string format_param_json_value(const std::string& raw_val, const std::string& schema_type) {
    if (schema_type == "string") {
        return "\"" + json_escape(raw_val) + "\"";
    }
    // Trim whitespace for non-string JSON literals
    size_t a = 0, b = raw_val.size();
    while (a < b && (raw_val[a] == ' ' || raw_val[a] == '\t' || raw_val[a] == '\n' || raw_val[a] == '\r')) a++;
    while (b > a && (raw_val[b - 1] == ' ' || raw_val[b - 1] == '\t' || raw_val[b - 1] == '\n' || raw_val[b - 1] == '\r')) b--;
    std::string tr = raw_val.substr(a, b - a);

    if (schema_type == "boolean") {
        if (tr == "true" || tr == "false") return tr;
    } else if (schema_type == "integer" || schema_type == "number") {
        if (is_valid_json_number(tr)) return tr;
    } else if (schema_type == "array") {
        if (tr.size() >= 2 && tr.front() == '[' && tr.back() == ']') return tr;
    } else if (schema_type == "object") {
        if (tr.size() >= 2 && tr.front() == '{' && tr.back() == '}') return tr;
    } else if (schema_type.empty()) {
        // Fallback auto-detection when schema type wasn't provided
        if (tr == "true" || tr == "false" || tr == "null") return tr;
        if ((tr.size() >= 2 && tr.front() == '[' && tr.back() == ']') ||
            (tr.size() >= 2 && tr.front() == '{' && tr.back() == '}')) return tr;
    }
    return "\"" + json_escape(raw_val) + "\"";
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Parse <atem:invoke name="FN"><atem:parameter name="K">V</atem:parameter>...</atem:invoke>
bool parse_atem_tool_call(
    const std::string& body,
    const std::string& fallback_name,
    const std::vector<ToolDef>& tools,
    int call_index,
    ParsedToolCall& out
) {
    std::string fn_name = fallback_name;
    size_t inv = body.find("<atem:invoke");
    size_t scan_pos = 0;
    if (inv != std::string::npos) {
        size_t q1 = body.find("name=\"", inv);
        if (q1 != std::string::npos) {
            q1 += 6;
            size_t q2 = body.find('"', q1);
            if (q2 != std::string::npos) {
                fn_name = xml_unescape_attr(body.substr(q1, q2 - q1));
                scan_pos = q2 + 1;
            }
        }
    }
    if (fn_name.empty()) return false;

    const ToolDef* matched_td = nullptr;
    for (const auto& t : tools) {
        if (t.name == fn_name) { matched_td = &t; break; }
    }

    std::ostringstream args;
    args << "{";
    bool first = true;
    const std::string p_open = "<atem:parameter";
    const std::string p_close = "</atem:parameter>";
    while (true) {
        size_t ps = body.find(p_open, scan_pos);
        if (ps == std::string::npos) break;
        size_t n1 = body.find("name=\"", ps);
        if (n1 == std::string::npos) break;
        n1 += 6;
        size_t n2 = body.find('"', n1);
        if (n2 == std::string::npos) break;
        std::string pname = xml_unescape_attr(body.substr(n1, n2 - n1));
        size_t gt = body.find('>', n2);
        if (gt == std::string::npos) break;
        size_t vs = gt + 1;
        size_t pe = body.find(p_close, vs);
        if (pe == std::string::npos) break;
        std::string pval = body.substr(vs, pe - vs);
        scan_pos = pe + p_close.size();

        std::string stype;
        if (matched_td) {
            auto it = matched_td->param_types.find(pname);
            if (it != matched_td->param_types.end()) stype = it->second;
        }
        if (!first) args << ",";
        first = false;
        args << "\"" << json_escape(pname) << "\":" << format_param_json_value(pval, stype);
    }
    args << "}";

    out.id = "call_puli_" + std::to_string(call_index);
    out.name = fn_name;
    out.arguments_json = args.str();
    return true;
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

    std::fprintf(stderr, "puli-780m: OpenAI HTTP server listening on http://%s:%d/v1 (ATEM tools + multithreaded)\n", host.c_str(), port);
    std::mutex eng_mtx;
    std::atomic<int> active_conns{0};
    constexpr int MAX_CONNS = 32;

    auto handle_client = [&](int cli) {
        struct ConnGuard {
            int fd;
            std::atomic<int>& cnt;
            ~ConnGuard() { ::close(fd); cnt.fetch_sub(1, std::memory_order_relaxed); }
        } guard{cli, active_conns};

        timeval tv{};
        tv.tv_sec = 15;
        tv.tv_usec = 0;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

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

        if (raw.empty()) return;

        if (raw.rfind("OPTIONS ", 0) == 0) {
            std::string opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            (void)send_all(cli, opt);
            return;
        }
        if (raw.rfind("GET /health", 0) == 0) {
            send_json(cli, 200, "{\"status\":\"ok\",\"model\":\"loyal-puli-30b\"}");
            return;
        }
        if (raw.rfind("GET /v1/models", 0) == 0) {
            send_json(cli, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"loyal-puli-30b\",\"object\":\"model\"}]}");
            return;
        }
        if (raw.rfind("POST /v1/chat/completions", 0) != 0 || header_end == std::string::npos) {
            send_json(cli, 404, "{\"error\":\"not found\"}");
            return;
        }

        std::string body = raw.substr(header_end + 4);
        if (is_chunked) body = decode_chunked(body);

        ChatReq req = parse_chat_req(body);
        std::string prompt = format_puli15_prompt(req);
        std::vector<int> ids = tok.encode(prompt);

        std::lock_guard<std::mutex> lk(eng_mtx);
        GenerateParams gp;
        gp.max_tokens = req.max_tokens;
        gp.temperature = req.temperature;
        gp.seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() | 1ULL;

        bool aborted = false;
        GenerateStats st;
        int tool_call_count = 0;
        std::string channels_log;
        std::string tool_debug_tail;

        const std::string tok_msg = "<|message|>";
        const std::string tok_eom = "<|eom|>";
        const std::string tok_eot = "<|eot|>";

        if (req.stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(cli, hdr)) {
                return;
            }

            // Multi-channel ATEM streaming state machine:
            // 0 = HEADER (waiting for "to=<recipient><|message|>")
            // 1 = REASONING (to=self -> delta.reasoning_content)
            // 2 = CONTENT   (to=user or to=commentary -> delta.content)
            // 3 = TOOL      (to=<fn_name> -> buffer <atem:function_calls> -> delta.tool_calls)
            int state = 0;
            std::string cur_recip;
            std::string buf_str;

            auto emit_text_delta = [&](const char* field, const std::string& text) -> bool {
                if (text.empty()) return true;
                std::string ev = std::string("data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"")
                    + field + "\":\"" + json_escape(text) + "\"}}]}\n\n";
                if (!send_all(cli, ev)) { aborted = true; return false; }
                return true;
            };

            auto emit_tool_call = [&](const ParsedToolCall& tc, int idx) -> bool {
                std::ostringstream ev;
                ev << "data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{"
                   << "\"tool_calls\":[{\"index\":" << idx
                   << ",\"id\":\"" << json_escape(tc.id)
                   << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tc.name)
                   << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}}]}}]}\n\n";
                if (!send_all(cli, ev.str())) { aborted = true; return false; }
                return true;
            };

            auto find_end_marker = [&](const std::string& s, size_t& mlen) -> size_t {
                size_t pe = s.find(tok_eom);
                size_t pt = s.find(tok_eot);
                if (pe == std::string::npos && pt == std::string::npos) return std::string::npos;
                if (pt == std::string::npos || (pe != std::string::npos && pe < pt)) { mlen = tok_eom.size(); return pe; }
                mlen = tok_eot.size();
                return pt;
            };

            auto pump_buffer = [&](bool final_flush) -> bool {
                while (!buf_str.empty()) {
                    if (state == 0) {
                        size_t pm = buf_str.find(tok_msg);
                        if (pm == std::string::npos) break;
                        std::string hdr_part = buf_str.substr(0, pm);
                        buf_str.erase(0, pm + tok_msg.size());
                        size_t pto = hdr_part.rfind("to=");
                        if (pto != std::string::npos) {
                            cur_recip = trim_ws(hdr_part.substr(pto + 3));
                        } else {
                            cur_recip = "user";
                        }
                        if (!channels_log.empty()) channels_log.push_back(',');
                        channels_log += cur_recip;
                        if (cur_recip == "self") state = 1;
                        else if (cur_recip == "user" || cur_recip == "commentary") state = 2;
                        else state = 3;
                    } else if (state == 1 || state == 2) {
                        const char* field = (state == 1) ? "reasoning_content" : "content";
                        // Fallback: if model emits <atem:function_calls> inside content/commentary, switch to TOOL state!
                        if (state == 2) {
                            size_t pat = buf_str.find("<atem:function_calls>");
                            if (pat != std::string::npos) {
                                std::string before = buf_str.substr(0, pat);
                                buf_str.erase(0, pat);
                                if (!emit_text_delta(field, before)) return false;
                                cur_recip.clear();
                                state = 3;
                                continue;
                            }
                        }
                        size_t mlen = 0;
                        size_t pe = find_end_marker(buf_str, mlen);
                        if (pe != std::string::npos) {
                            std::string seg = buf_str.substr(0, pe);
                            buf_str.erase(0, pe + mlen);
                            if (!emit_text_delta(field, seg)) return false;
                            state = 0;
                            continue;
                        }
                        if (final_flush) {
                            std::string seg = buf_str;
                            buf_str.clear();
                            if (!emit_text_delta(field, seg)) return false;
                            break;
                        }
                        // Pass 16: Zero-delay smart SSE flush — only hold back from '<' in trailing 24 bytes!
                        constexpr size_t KEEP = 24;
                        size_t tail_start = (buf_str.size() > KEEP) ? (buf_str.size() - KEEP) : 0;
                        size_t lt_pos = buf_str.find('<', tail_start);
                        size_t safe = (lt_pos != std::string::npos) ? lt_pos : buf_str.size();
                        // Never split a multi-byte UTF-8 sequence at the end of safe
                        if (safe > 0 && safe == buf_str.size()) {
                            size_t c = safe;
                            while (c > 0 && ((unsigned char)buf_str[c - 1] & 0xC0) == 0x80) c--;
                            if (c > 0) {
                                unsigned char lead = (unsigned char)buf_str[c - 1];
                                size_t need = (lead < 0x80) ? 1 : ((lead & 0xE0) == 0xC0) ? 2 : ((lead & 0xF0) == 0xE0) ? 3 : 4;
                                if (safe - (c - 1) < need) safe = c - 1;
                            }
                        } else {
                            while (safe > 0 && ((unsigned char)buf_str[safe] & 0xC0) == 0x80) safe--;
                        }
                        if (safe > 0) {
                            std::string seg = buf_str.substr(0, safe);
                            buf_str.erase(0, safe);
                            if (!emit_text_delta(field, seg)) return false;
                        }
                        break;
                    } else { // state == 3 (TOOL)
                        size_t mlen = 0;
                        size_t pe = find_end_marker(buf_str, mlen);
                        if (pe != std::string::npos) {
                            std::string seg = buf_str.substr(0, pe);
                            buf_str.erase(0, pe + mlen);
                            ParsedToolCall ptc;
                            if (parse_atem_tool_call(seg, cur_recip, req.tools, tool_call_count, ptc)) {
                                if (!emit_tool_call(ptc, tool_call_count)) return false;
                                tool_call_count++;
                            } else {
                                tool_debug_tail = seg.substr(0, 160);
                            }
                            state = 0;
                            continue;
                        }
                        if (final_flush) {
                            ParsedToolCall ptc;
                            if (buf_str.find("<atem:invoke") != std::string::npos &&
                                parse_atem_tool_call(buf_str, cur_recip, req.tools, tool_call_count, ptc)) {
                                if (!emit_tool_call(ptc, tool_call_count)) return false;
                                tool_call_count++;
                            } else if (!buf_str.empty()) {
                                tool_debug_tail = buf_str.substr(0, 160);
                            }
                            buf_str.clear();
                            break;
                        }
                        break;
                    }
                }
                return true;
            };

            st = engine.generate(ids, gp, [&](int tid) -> bool {
                buf_str += tok.decode_token(tid);
                return pump_buffer(false);
            });

            if (!aborted) {
                (void)pump_buffer(true);
                const char* finish_reason = (tool_call_count > 0) ? "tool_calls" : "stop";
                std::ostringstream fin;
                fin << "data: {\"id\":\"puli\",\"object\":\"chat.completion.chunk\","
                    << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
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
            std::string reason, content;
            std::vector<ParsedToolCall> tcs;

            size_t pos = 0;
            while (pos < full.size()) {
                size_t pm = full.find(tok_msg, pos);
                if (pm == std::string::npos) break;
                std::string hdr_part = full.substr(pos, pm - pos);
                std::string recip = "user";
                size_t pto = hdr_part.rfind("to=");
                if (pto != std::string::npos) recip = trim_ws(hdr_part.substr(pto + 3));
                size_t body_start = pm + tok_msg.size();
                size_t pe = full.find(tok_eom, body_start);
                size_t pt = full.find(tok_eot, body_start);
                size_t end_p = std::string::npos;
                size_t mlen = 0;
                if (pe != std::string::npos && (pt == std::string::npos || pe < pt)) { end_p = pe; mlen = tok_eom.size(); }
                else if (pt != std::string::npos) { end_p = pt; mlen = tok_eot.size(); }
                std::string seg = (end_p == std::string::npos) ? full.substr(body_start) : full.substr(body_start, end_p - body_start);
                pos = (end_p == std::string::npos) ? full.size() : (end_p + mlen);

                if (recip == "self") {
                    if (!reason.empty()) reason.push_back('\n');
                    reason += seg;
                } else if (recip == "user" || recip == "commentary") {
                    if (!content.empty()) content.push_back('\n');
                    content += seg;
                } else {
                    ParsedToolCall ptc;
                    if (parse_atem_tool_call(seg, recip, req.tools, (int)tcs.size(), ptc)) {
                        tcs.push_back(std::move(ptc));
                    }
                }
            }
            tool_call_count = (int)tcs.size();
            const char* finish_reason = (tool_call_count > 0) ? "tool_calls" : "stop";

            std::ostringstream resp;
            resp << "{\"id\":\"puli\",\"object\":\"chat.completion\",\"model\":\"loyal-puli-30b\","
                 << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                 << "\"reasoning_content\":\"" << json_escape(reason) << "\","
                 << "\"content\":\"" << json_escape(content) << "\"";
            if (!tcs.empty()) {
                resp << ",\"tool_calls\":[";
                for (size_t i = 0; i < tcs.size(); ++i) {
                    if (i > 0) resp << ",";
                    resp << "{\"id\":\"" << json_escape(tcs[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tcs[i].name)
                         << "\",\"arguments\":\"" << json_escape(tcs[i].arguments_json) << "\"}}";
                }
                resp << "]";
            }
            resp << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                 << ",\"completion_tokens\":" << st.generated_tokens
                 << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}";
            send_json(cli, 200, resp.str());
        }

        int new_toks = st.prompt_tokens - st.cached_tokens;
        double ptps = (st.prefill_ms > 0) ? (new_toks * 1000.0 / st.prefill_ms) : 0.0;
        double dtps = (st.decode_ms > 0)  ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
        std::fprintf(stderr,
            "puli-780m: req msgs=%zu tools=%zu prompt=%d (cached=%d, new=%d in %.0f ms, %.1f tok/s) gen=%d (%.0f ms, %.1f tok/s) tc=%d ch=[%s] aborted=%d\n",
            req.messages.size(), req.tools.size(), st.prompt_tokens, st.cached_tokens, new_toks, st.prefill_ms, ptps,
            st.generated_tokens, st.decode_ms, dtps, tool_call_count, channels_log.c_str(), aborted ? 1 : 0);
        if (!tool_debug_tail.empty()) {
            std::fprintf(stderr, "puli-780m: tool_parse_miss: %s\n", tool_debug_tail.c_str());
        }
        std::fflush(stderr);
    };

    while (true) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        if (active_conns.fetch_add(1, std::memory_order_relaxed) >= MAX_CONNS) {
            active_conns.fetch_sub(1, std::memory_order_relaxed);
            send_json(cli, 503, "{\"error\":\"too many concurrent connections\"}");
            ::close(cli);
            continue;
        }
        std::thread(handle_client, cli).detach();
    }
    return 0;
}
