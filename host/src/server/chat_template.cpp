// TritFabric server — Qwen4 chat template rendering and generated-output parsing. See chat_template.hpp.
#include "chat_template.hpp"

#include "tritfabric/state_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>

namespace tritfabric::srv {

namespace {

constexpr std::string_view kWs = " \t\n\r\f\v";

std::string_view trim(std::string_view s) {
    const size_t b = s.find_first_not_of(kWs);
    if (b == std::string_view::npos) return {};
    const size_t e = s.find_last_not_of(kWs);
    return s.substr(b, e - b + 1);
}

bool is_ws(char c) { return kWs.find(c) != std::string_view::npos; }

// Collects template output: text runs are BPE-encoded between control tokens.
class Builder {
public:
    Builder(const Tokenizer& tok, RenderedPrompt& out) : tok_(tok), out_(out) {}
    void text(std::string_view s) {
        run_ += s;
        out_.flat += s;
    }
    void special(std::string_view name) {
        flush();
        const int32_t id = tok_.token_id(name);
        if (id < 0) throw std::runtime_error("chat template: the vocabulary has no " + std::string(name) + " token");
        out_.tokens.push_back(id);
        out_.flat += name;
    }
    int32_t mark() {
        flush();
        return static_cast<int32_t>(out_.tokens.size());
    }
    // the template's '<|vision_start|><|image_pad|><|vision_end|>', the pad being the image's cells
    void image(const ImageInfo& im) {
        if (im.nx <= 0 || im.ny <= 0) throw std::runtime_error("chat template: an image resolved to no tokens");
        special("<|vision_start|>");
        PromptImage p;
        p.cell0 = static_cast<int32_t>(out_.tokens.size());
        p.nx = im.nx;
        p.ny = im.ny;
        p.id = im.id;
        p.index = static_cast<int>(out_.images.size());
        for (int32_t i = 0; i < p.n_cells(); ++i) out_.tokens.push_back(StateCache::image_key(im.id, im.nx, im.ny, i));
        out_.images.push_back(p);
        out_.flat += "<|image_pad|>";
        special("<|vision_end|>");
    }

private:
    void flush() {
        if (run_.empty()) return;
        const std::vector<int32_t> ids = tok_.encode(run_, false);
        out_.tokens.insert(out_.tokens.end(), ids.begin(), ids.end());
        run_.clear();
    }
    const Tokenizer& tok_;
    RenderedPrompt& out_;
    std::string run_;
};

std::string role_of(const js::Value& m) {
    const js::Value* r = m.get("role");
    if (!r || !r->is_str()) throw BadRequest("every message needs a string \"role\"");
    return r->str;
}

// render_content macro
std::string render_content(const js::Value* c) {
    if (!c || c->is_null()) return {};
    if (c->is_str()) return c->str;
    if (c->is_arr()) {
        std::string o;
        for (const js::Value& item : c->arr) {
            if (item.is_str()) {
                o += item.str;
                continue;
            }
            const std::string type = item.str_or("type", "");
            if (type == "text") {
                o += item.str_or("text", "");
            } else if (type == "image" || type == "image_url") {
                throw BadRequest("content part type '" + type + "' is supported in user and tool messages only");
            } else if (type == "video" || type == "video_url" || type == "audio" || type == "audio_url") {
                throw BadRequest("content part type '" + type + "' is not supported: this engine takes text and images");
            } else {
                throw BadRequest("Unexpected content part type " + type + ". Supported types are text, image and image_url.");
            }
        }
        return o;
    }
    return js::dumps(*c, true);
}

// render_content straight into the builder, for the roles whose content may hold images
void emit_content(Builder& b, const js::Value* c, const ImageResolver* images) {
    if (!c || c->is_null()) return;
    if (!c->is_arr()) {
        b.text(render_content(c));
        return;
    }
    for (const js::Value& item : c->arr) {
        const std::string type = item.is_str() ? std::string() : item.str_or("type", "");
        if (type != "image" && type != "image_url") {
            js::Value one = js::Value::array();
            one.arr.push_back(item);
            b.text(render_content(&one));  // text parts, and the refusals of everything else
            continue;
        }
        if (!images || !*images)
            throw BadRequest("content part type '" + type + "' is not supported: this server was started without a vision projector (--mmproj)");
        b.image((*images)(item));
    }
}

// render_reasoning macro
std::string render_reasoning(const js::Value* r) {
    if (!r || r->is_null()) return {};
    if (r->is_str()) return r->str;
    if (r->is_arr()) {
        std::string o;
        for (const js::Value& item : r->arr) {
            if (item.is_str()) {
                o += item.str;
                continue;
            }
            const js::Value* type = item.get_nn("type");
            if (item.is_obj() && (!type || (type->is_str() && type->str == "text"))) o += item.str_or("text", "");
            else js::dump(item, o, true);
        }
        return o;
    }
    return js::dumps(*r, true);
}

// render_tools macro
void render_tools(Builder& b, const js::Value& tools) {
    b.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const js::Value& tool : tools.arr) {
        if (!tool.is_obj()) throw BadRequest("Unexpected tool spec. Expected a function schema object.");
        const js::Value* fn = tool.get("function");
        if (fn && tool.str_or("type", "") == "function") {
            b.text(js::dumps(tool, true));
        } else {
            js::Value w = js::Value::object();
            w.set("type", js::Value::string("function"));
            w.set("function", fn ? *fn : tool);
            b.text(js::dumps(w, true));
        }
        b.text("\n");
    }
    b.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    b.special("<tool_call>");
    b.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    b.special("</tool_call>");
}

// render_tool_calls macro. OpenAI clients send function.arguments as a JSON string; the template reads a
// mapping, so the string is parsed first (as llama.cpp's OpenAI layer does).
void render_tool_calls(Builder& b, const js::Value& calls) {
    if (!calls.is_arr()) throw BadRequest("\"tool_calls\" must be an array");
    for (const js::Value& call : calls.arr) {
        const js::Value* fn = call.get("function");
        const js::Value& src = fn && fn->is_obj() ? *fn : call;
        const std::string name = src.str_or("name", "");
        const js::Value* args = src.get_nn("arguments");
        js::Value parsed;
        if (args && args->is_str()) {
            if (trim(args->str).empty()) {
                args = nullptr;
            } else {
                try {
                    parsed = js::parse(args->str);
                } catch (const std::exception&) {
                    throw BadRequest("tool call '" + name + "': \"arguments\" is not valid JSON");
                }
                args = &parsed;
            }
        }
        if (args && !args->is_obj()) throw BadRequest("tool call '" + name + "': \"arguments\" must be a JSON object");
        b.special("<tool_call>");
        b.text("\n<function=" + name + ">\n");
        if (args)
            for (const auto& kv : args->obj) {
                b.text("<parameter=" + kv.first + ">\n");
                b.text(kv.second.is_str() ? kv.second.str : js::dumps(kv.second, true));
                b.text("\n</parameter>\n");
            }
        b.text("</function>\n");
        b.special("</tool_call>");
    }
}

std::string id_string(const js::Value& v) { return v.is_str() ? v.str : js::dumps(v, true); }

// The template's tool-result ordering: a run of tool messages is sorted by the position of its
// tool_call_id in the preceding assistant message's tool_calls, if every one of them resolves.
std::vector<const js::Value*> order_messages(const js::Value& messages) {
    struct Pending {
        int position;
        const js::Value* message;
    };
    std::vector<const js::Value*> ordered;
    std::vector<std::string> call_ids;
    std::vector<Pending> pending;
    bool unresolved = false;
    const auto flush = [&] {
        if (!unresolved) std::stable_sort(pending.begin(), pending.end(), [](const Pending& a, const Pending& c) { return a.position < c.position; });
        for (const Pending& p : pending) ordered.push_back(p.message);
        pending.clear();
        unresolved = false;
    };
    for (const js::Value& m : messages.arr) {
        if (!m.is_obj()) throw BadRequest("every message must be an object");
        const std::string role = role_of(m);
        if (role != "tool") {
            flush();
            if (role == "assistant") {
                call_ids.clear();
                if (const js::Value* calls = m.get_nn("tool_calls"); calls && calls->is_arr())
                    for (const js::Value& call : calls->arr)
                        if (const js::Value* id = call.get_nn("id")) call_ids.push_back(id_string(*id));
            }
            ordered.push_back(&m);
            continue;
        }
        const js::Value* content = m.get("content");
        if (content && content->is_arr()) {
            for (const js::Value& part : content->arr)
                if (!part.is_str() && (!part.is_obj() || part.str_or("type", "") != "text")) unresolved = true;
        } else if (content && !content->is_null() && !content->is_str()) {
            unresolved = true;
        }
        int position = -1;
        if (const js::Value* cid = m.get_nn("tool_call_id")) {
            const std::string want = id_string(*cid);
            for (size_t i = 0; i < call_ids.size() && position < 0; ++i)
                if (call_ids[i] == want) position = static_cast<int>(i);
        }
        if (position < 0) unresolved = true;
        pending.push_back(Pending{position, &m});
    }
    flush();
    return ordered;
}

}  // namespace

const char* effort_name(Effort e) {
    switch (e) {
        case Effort::Off: return "off";
        case Effort::Low: return "low";
        case Effort::High: return "high";
        case Effort::XHigh: return "xhigh";
    }
    return "high";
}

bool parse_effort(std::string_view s, Effort& out) {
    if (s == "off" || s == "none" || s == "minimal" || s == "disabled" || s == "false") out = Effort::Off;
    else if (s == "low") out = Effort::Low;
    else if (s == "high" || s == "medium" || s == "on" || s == "enabled" || s == "true") out = Effort::High;
    else if (s == "xhigh" || s == "max" || s == "maximum") out = Effort::XHigh;
    else return false;
    return true;
}

const PromptImage* RenderedPrompt::image_at(int32_t cell) const {
    for (const PromptImage& im : images)
        if (im.cell0 == cell) return &im;
    return nullptr;
}

int32_t RenderedPrompt::snap(int32_t cell) const {
    for (const PromptImage& im : images)
        if (cell > im.cell0 && cell < im.end()) return im.cell0;
    return cell;
}

int32_t RenderedPrompt::next_image(int32_t cell) const {
    for (const PromptImage& im : images)
        if (im.cell0 >= cell) return im.cell0;
    return static_cast<int32_t>(tokens.size());
}

RenderedPrompt render_chat(const Tokenizer& tok, const js::Value& messages, const js::Value* tools, Effort effort,
                           bool preserve_thinking, const ImageResolver* images) {
    if (!messages.is_arr() || messages.arr.empty()) throw BadRequest("\"messages\" must be a non-empty array");
    if (tools && (tools->is_null() || (tools->is_arr() && tools->arr.empty()))) tools = nullptr;
    if (tools && !tools->is_arr()) throw BadRequest("\"tools\" must be an array");

    RenderedPrompt out;
    Builder b(tok, out);
    const bool off = effort == Effort::Off;

    b.special("<|im_start|>");
    b.text(std::string("system\nReasoning effort is set to ") + effort_name(effort) + ".");
    if (tools) {
        b.text("\n\n");
        render_tools(b, *tools);
    }
    b.special("<|im_end|>");
    b.text("\n");
    out.system_end = b.mark();

    const std::vector<const js::Value*> ordered = order_messages(messages);
    int last_user = -1;
    if (!preserve_thinking)
        for (size_t i = 0; i < ordered.size(); ++i)
            if (role_of(*ordered[i]) == "user") last_user = static_cast<int>(i);

    bool leading_system = true;
    for (size_t i = 0; i < ordered.size(); ++i) {
        const js::Value& m = *ordered[i];
        std::string role = role_of(m);
        if (role == "developer") role = "system";
        if (role == "system") {
            b.special("<|im_start|>");
            b.text(role + "\n" + render_content(m.get("content")));
            b.special("<|im_end|>");
            b.text("\n");
        } else if (role == "user") {
            b.special("<|im_start|>");
            b.text("user\n");
            emit_content(b, m.get("content"), images);
            b.special("<|im_end|>");
            b.text("\n");
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve_thinking && static_cast<int>(i) < last_user) reasoning.clear();
            else if (m.get("reasoning_content")) reasoning = std::string(trim(render_reasoning(m.get("reasoning_content"))));
            else if (m.get("reasoning")) reasoning = std::string(trim(render_reasoning(m.get("reasoning"))));
            const std::string content_raw = render_content(m.get("content"));
            b.special("<|im_start|>");
            b.text("assistant\n");
            b.special("<think>");
            if (!(off && reasoning.empty())) b.text(reasoning);
            b.special("</think>");
            b.text(trim(content_raw));
            if (const js::Value* calls = m.get_nn("tool_calls"); calls && !(calls->is_arr() && calls->arr.empty()))
                render_tool_calls(b, *calls);
            b.special("<|im_end|>");
            b.text("\n");
        } else if (role == "tool") {
            b.special("<|im_start|>");
            b.text("tool\n");
            emit_content(b, m.get("content"), images);
            b.text("\n");
            b.special("<|im_end|>");
            b.text("\n");
        } else {
            throw BadRequest("Unexpected message role " + role + ". Supported roles are system, developer, user, assistant and tool.");
        }
        const int32_t end = b.mark();
        out.msg_ends.push_back(end);
        if (leading_system && role == "system") out.system_end = end;
        else leading_system = false;
    }

    b.special("<|im_start|>");
    b.text("assistant\n");
    b.special("<think>");
    if (off) b.special("</think>");
    b.mark();
    out.thinking = !off;
    return out;
}

// ---------------------------------------------------------------------------------------------
// Generated output
// ---------------------------------------------------------------------------------------------

namespace {

std::string new_call_id() {
    static std::atomic<uint64_t> counter{0};
    uint64_t x = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                 (counter.fetch_add(1) * 0x9E3779B97F4A7C15ull);
    static const char* const kAlpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id = "call_";
    for (int i = 0; i < 24; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        id.push_back(kAlpha[x % 62]);
    }
    return id;
}

// JSON Schema "type" of a tool parameter ("" when unknown); *is_string when the schema says string.
bool param_is_string(const js::Value* tools, std::string_view fn_name, std::string_view key, bool& known) {
    known = false;
    if (!tools || !tools->is_arr()) return false;
    for (const js::Value& tool : tools->arr) {
        const js::Value* fn = tool.get("function");
        const js::Value& f = fn && fn->is_obj() ? *fn : tool;
        if (f.str_or("name", "") != fn_name) continue;
        const js::Value* params = f.get("parameters");
        const js::Value* props = params ? params->get("properties") : nullptr;
        const js::Value* p = props ? props->get(key) : nullptr;
        const js::Value* type = p ? p->get("type") : nullptr;
        if (!type) return false;
        if (type->is_str()) {
            known = true;
            return type->str == "string";
        }
        if (type->is_arr()) {  // e.g. ["string", "null"]
            bool has_string = false, has_other = false;
            for (const js::Value& t : type->arr) {
                if (t.is_str() && t.str == "string") has_string = true;
                else if (!(t.is_str() && t.str == "null")) has_other = true;
            }
            known = !(has_string && has_other);
            return has_string && !has_other;
        }
        return false;
    }
    return false;
}

// Parameter names of a tool in its JSON Schema, in schema order (empty when the tool or its schema is unknown).
std::vector<std::string> tool_param_names(const js::Value* tools, std::string_view fn_name) {
    std::vector<std::string> names;
    if (!tools || !tools->is_arr()) return names;
    for (const js::Value& tool : tools->arr) {
        const js::Value* fn = tool.get("function");
        const js::Value& f = fn && fn->is_obj() ? *fn : tool;
        if (f.str_or("name", "") != fn_name) continue;
        const js::Value* params = f.get("parameters");
        const js::Value* props = params ? params->get("properties") : nullptr;
        if (props && props->is_obj())
            for (const auto& kv : props->obj) names.push_back(kv.first);
        break;
    }
    return names;
}

bool looks_like_json(std::string_view v) {
    if (v.empty()) return false;
    const char c = v.front();
    return c == '{' || c == '[' || c == '-' || (c >= '0' && c <= '9') || v == "true" || v == "false" || v == "null";
}

}  // namespace

bool parse_tool_call(std::string_view body, const js::Value* tools, ToolCall& out) {
    out = ToolCall{};
    const size_t f = body.find("<function=");
    if (f == std::string_view::npos) {
        // JSON form: {"name": "...", "arguments": {...}}
        try {
            const js::Value j = js::parse(trim(body));
            const js::Value* name = j.get("name");
            if (!name || !name->is_str() || name->str.empty()) return false;
            out.name = name->str;
            const js::Value* args = j.get_nn("arguments");
            out.arguments = args && args->is_obj() ? js::dumps(*args) : std::string("{}");
            out.id = new_call_id();
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }
    const size_t name_b = f + 10;
    const size_t name_e = body.find('>', name_b);
    if (name_e == std::string_view::npos) return false;
    out.name = std::string(trim(body.substr(name_b, name_e - name_b)));
    if (out.name.empty()) return false;
    size_t end = body.rfind("</function>");
    if (end == std::string_view::npos || end < name_e) end = body.size();

    js::Value args = js::Value::object();
    // An opener is "<parameter=KEY>" or, to recover from a slip the model makes in long calls, a bare "<KEY>" naming a
    // parameter of this tool's schema that has no value yet: "<parameter=path>\nindex.html\n</parameter>\n<content>\n...".
    // Without the recovery the whole file lands in "path", "content" is missing, and an agent retries the same call.
    const std::vector<std::string> names = tool_param_names(tools, out.name);
    struct Opener {
        size_t at = std::string_view::npos;
        size_t val_b = 0;
        std::string key;
        bool bare = false;
    };
    const auto bare_key_at = [&](size_t r) -> const std::string* {
        if (r >= end || body[r] != '<') return nullptr;
        for (const std::string& n : names) {
            if (r + n.size() + 2 <= end && body.compare(r + 1, n.size(), n) == 0 && body[r + 1 + n.size()] == '>' && !args.get(n)) return &n;
        }
        return nullptr;
    };
    const auto next_opener = [&](size_t from) {
        Opener o;
        const size_t p = body.find("<parameter=", from);
        if (p != std::string_view::npos && p < end) {
            const size_t key_e = body.find('>', p + 11);
            if (key_e != std::string_view::npos && key_e < end) {
                o.at = p;
                o.key = std::string(trim(body.substr(p + 11, key_e - p - 11)));
                o.val_b = key_e + 1;
            }
        }
        // a bare opener counts only where a parameter may start: right after the function tag or a closing tag
        size_t r = from;
        while (r < end && is_ws(body[r])) ++r;
        if (r < o.at) {
            if (const std::string* n = bare_key_at(r)) {
                o.at = r;
                o.key = *n;
                o.val_b = r + n->size() + 2;
                o.bare = true;
            }
        }
        return o;
    };
    size_t pos = name_e + 1;
    for (;;) {
        const Opener op = next_opener(pos);
        if (op.at == std::string_view::npos) break;
        const std::string& key = op.key;
        const size_t val_b = op.val_b;
        // The closing tag is the first </parameter> (or </KEY> after a bare opener) followed by another parameter,
        // </function> or the end.
        size_t close = std::string_view::npos;
        size_t close_len = 12;
        const std::string bare_close = "</" + key + ">";
        for (size_t q = val_b; q < end; ++q) {
            size_t len = 0;
            if (body.compare(q, 12, "</parameter>") == 0) len = 12;
            else if (op.bare && body.compare(q, bare_close.size(), bare_close) == 0) len = bare_close.size();
            else continue;
            size_t r = q + len;
            while (r < end && is_ws(body[r])) ++r;
            if (r >= end || body.compare(r, 11, "<parameter=") == 0 || bare_key_at(r)) {
                close = q;
                close_len = len;
                break;
            }
        }
        const size_t val_e = close == std::string_view::npos ? end : close;
        std::string_view val = body.substr(val_b, val_e - val_b);
        if (!val.empty() && val.front() == '\n') val.remove_prefix(1);
        if (!val.empty() && val.back() == '\n') val.remove_suffix(1);

        bool known = false;
        const bool is_string = param_is_string(tools, out.name, key, known);
        js::Value v;
        bool done = false;
        if (!(known && is_string)) {
            const std::string_view t = trim(val);
            if (known || looks_like_json(t)) {
                try {
                    v = js::parse(t);
                    done = true;
                } catch (const std::exception&) {
                }
            }
        }
        if (!done) v = js::Value::string(std::string(val));
        if (!key.empty()) args.set(key, std::move(v));
        pos = close == std::string_view::npos ? end : close + close_len;
    }
    out.arguments = js::dumps(args);
    out.id = new_call_id();
    return true;
}

void OutputParser::Channel::push(std::string_view s, std::string& out) {
    for (const char c : s) {
        if (is_ws(c)) {
            if (started) held_ws.push_back(c);
        } else {
            started = true;
            out += held_ws;
            held_ws.clear();
            out.push_back(c);
        }
    }
}

OutputParser::OutputParser(const Tokenizer& tok, bool thinking, const js::Value* tools)
    : tok_(tok),
      tools_(tools),
      st_(thinking ? St::Think : St::Content),
      id_think_open_(tok.token_id("<think>")),
      id_think_close_(tok.token_id("</think>")),
      id_tool_open_(tok.token_id("<tool_call>")),
      id_tool_close_(tok.token_id("</tool_call>")) {}

// Releases pend_ up to the last complete UTF-8 character (everything with all = true).
void OutputParser::flush_bytes(Delta& out, bool all) {
    size_t n = pend_.size();
    if (!all) {
        for (size_t back = 1; back <= 3 && back <= pend_.size(); ++back) {
            const unsigned char c = static_cast<unsigned char>(pend_[pend_.size() - back]);
            if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking for its lead byte
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (need > back) n = pend_.size() - back;
            break;
        }
    }
    if (n == 0) return;
    const std::string_view s(pend_.data(), n);
    if (st_ == St::Think) reasoning_.push(s, out.reasoning);
    else if (st_ == St::Content) content_.push(s, out.content);
    else tool_buf_ += s;
    pend_.erase(0, n);
}

void OutputParser::text(std::string_view piece, Delta& out) {
    pend_ += piece;
    flush_bytes(out, false);
}

void OutputParser::end_tool(Delta& out) {
    ToolCall call;
    if (parse_tool_call(tool_buf_, tools_, call)) {
        call.raw = tool_buf_;
        out.tool_calls.push_back(std::move(call));
        ++n_calls_;
    } else if (!trim(tool_buf_).empty()) {
        content_.push(tool_buf_, out.content);  // not a call after all: show what the model wrote
    }
    tool_buf_.clear();
}

void OutputParser::feed(int32_t token, Delta& out) {
    if (token == id_think_close_) {
        flush_bytes(out, true);
        if (st_ == St::Think) {
            reasoning_.held_ws.clear();
            st_ = St::Content;
        }
        return;
    }
    if (token == id_tool_open_) {
        flush_bytes(out, true);
        if (st_ == St::Tool) end_tool(out);
        reasoning_.held_ws.clear();
        content_.held_ws.clear();
        st_ = St::Tool;
        return;
    }
    if (token == id_tool_close_) {
        flush_bytes(out, true);
        if (st_ == St::Tool) {
            end_tool(out);
            st_ = St::Content;
        }
        return;
    }
    if (token == id_think_open_) return;
    if (st_ == St::Think) ++n_reasoning_;
    const std::string piece = tok_.decode(token, false);  // other control tokens decode to nothing
    if (!piece.empty()) text(piece, out);
}

void OutputParser::finish(Delta& out) {
    flush_bytes(out, true);
    if (st_ == St::Tool) {
        end_tool(out);
        st_ = St::Content;
    }
}

}  // namespace tritfabric::srv
