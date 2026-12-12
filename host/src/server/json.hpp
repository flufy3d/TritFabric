// TritFabric server — order-preserving JSON value, parser and writer (header-only).
//
// Unlike json_lite.hpp (reader for oracle manifests, std::map objects) this DOM keeps object keys in input
// order and numbers as their source text: the Qwen4 chat template renders tool schemas and tool-call
// arguments with `tojson`, and both the model (trained on insertion-ordered JSON) and the prefix cache
// (identical requests must render to identical tokens) need a faithful round trip.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tritfabric::srv::js {

struct Value {
    enum class Kind : uint8_t { Null, Bool, Num, Str, Arr, Obj };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0;
    std::string str;  // Str: the text; Num: the number as written in the source
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;

    Value() = default;
    static Value boolean(bool v) {
        Value x;
        x.kind = Kind::Bool;
        x.b = v;
        return x;
    }
    static Value string(std::string s) {
        Value x;
        x.kind = Kind::Str;
        x.str = std::move(s);
        return x;
    }
    static Value number(double d) {
        Value x;
        x.kind = Kind::Num;
        x.num = d;
        char buf[40];
        if (d == static_cast<double>(static_cast<long long>(d)) && d > -9e15 && d < 9e15)
            std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(d));
        else
            for (int prec = 1; prec <= 17; ++prec) {  // shortest text that reads back as d
                std::snprintf(buf, sizeof(buf), "%.*g", prec, d);
                if (std::strtod(buf, nullptr) == d) break;
            }
        x.str = buf;
        return x;
    }
    static Value array() {
        Value x;
        x.kind = Kind::Arr;
        return x;
    }
    static Value object() {
        Value x;
        x.kind = Kind::Obj;
        return x;
    }

    bool is_null() const { return kind == Kind::Null; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_num() const { return kind == Kind::Num; }
    bool is_str() const { return kind == Kind::Str; }
    bool is_arr() const { return kind == Kind::Arr; }
    bool is_obj() const { return kind == Kind::Obj; }

    // Object member (first match) or nullptr; nullptr for non-objects.
    const Value* get(std::string_view k) const {
        if (kind != Kind::Obj) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    // Member that is present and not null.
    const Value* get_nn(std::string_view k) const {
        const Value* v = get(k);
        return v && !v->is_null() ? v : nullptr;
    }
    Value& set(std::string k, Value v) {
        obj.emplace_back(std::move(k), std::move(v));
        return obj.back().second;
    }
    std::string str_or(std::string_view k, std::string_view dflt) const {
        const Value* v = get(k);
        return v && v->is_str() ? v->str : std::string(dflt);
    }
    double num_or(std::string_view k, double dflt) const {
        const Value* v = get(k);
        return v && v->is_num() ? v->num : dflt;
    }
    bool bool_or(std::string_view k, bool dflt) const {
        const Value* v = get(k);
        return v && v->is_bool() ? v->b : dflt;
    }
};

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}
    Value parse() {
        Value v = value(0);
        ws();
        if (i_ != s_.size()) fail("trailing data");
        return v;
    }

private:
    static constexpr int kMaxDepth = 256;
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("json: ") + what + " at offset " + std::to_string(i_));
    }
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool lit(std::string_view w) {
        if (s_.compare(i_, w.size(), w) != 0) return false;
        i_ += w.size();
        return true;
    }
    Value value(int depth) {
        if (depth > kMaxDepth) fail("nesting too deep");
        ws();
        const char c = peek();
        if (c == '{') return object(depth);
        if (c == '[') return array(depth);
        if (c == '"') return Value::string(string());
        if (lit("true")) return Value::boolean(true);
        if (lit("false")) return Value::boolean(false);
        if (lit("null")) return Value{};
        return number();
    }
    Value object(int depth) {
        Value o = Value::object();
        ++i_;
        ws();
        if (peek() == '}') {
            ++i_;
            return o;
        }
        for (;;) {
            ws();
            std::string k = string();
            ws();
            if (peek() != ':') fail("expected ':'");
            ++i_;
            o.obj.emplace_back(std::move(k), value(depth + 1));
            ws();
            if (peek() == ',') {
                ++i_;
                continue;
            }
            if (peek() != '}') fail("expected ',' or '}'");
            ++i_;
            return o;
        }
    }
    Value array(int depth) {
        Value a = Value::array();
        ++i_;
        ws();
        if (peek() == ']') {
            ++i_;
            return a;
        }
        for (;;) {
            a.arr.push_back(value(depth + 1));
            ws();
            if (peek() == ',') {
                ++i_;
                continue;
            }
            if (peek() != ']') fail("expected ',' or ']'");
            ++i_;
            return a;
        }
    }
    static void utf8(uint32_t c, std::string& o) {
        if (c < 0x80) {
            o.push_back(static_cast<char>(c));
        } else if (c < 0x800) {
            o.push_back(static_cast<char>(0xC0 | (c >> 6)));
            o.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            o.push_back(static_cast<char>(0xE0 | (c >> 12)));
            o.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            o.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            o.push_back(static_cast<char>(0xF0 | (c >> 18)));
            o.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
            o.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            o.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }
    uint32_t hex4() {
        if (i_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }
    std::string string() {
        if (peek() != '"') fail("expected string");
        ++i_;
        std::string o;
        for (;;) {
            if (i_ >= s_.size()) fail("unterminated string");
            const char c = s_[i_++];
            if (c == '"') return o;
            if (c != '\\') {
                o.push_back(c);
                continue;
            }
            if (i_ >= s_.size()) fail("unterminated escape");
            const char e = s_[i_++];
            switch (e) {
                case '"': o.push_back('"'); break;
                case '\\': o.push_back('\\'); break;
                case '/': o.push_back('/'); break;
                case 'b': o.push_back('\b'); break;
                case 'f': o.push_back('\f'); break;
                case 'n': o.push_back('\n'); break;
                case 'r': o.push_back('\r'); break;
                case 't': o.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && s_.compare(i_, 2, "\\u") == 0) {
                        const size_t save = i_;
                        i_ += 2;
                        const uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else i_ = save;
                    }
                    if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;  // lone surrogate
                    utf8(cp, o);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
    Value number() {
        const size_t b = i_;
        if (peek() == '-') ++i_;
        while (i_ < s_.size() && ((s_[i_] >= '0' && s_[i_] <= '9') || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' || s_[i_] == '+' ||
                                  s_[i_] == '-'))
            ++i_;
        if (i_ == b) fail("bad value");
        Value v;
        v.kind = Value::Kind::Num;
        v.str.assign(s_.substr(b, i_ - b));
        char* e = nullptr;
        v.num = std::strtod(v.str.c_str(), &e);
        if (e == v.str.c_str() || *e) fail("bad number");
        return v;
    }

    std::string_view s_;
    size_t i_ = 0;
};

inline Value parse(std::string_view s) { return Parser(s).parse(); }

// `s` if it is valid UTF-8; otherwise a copy in `buf` with every maximal invalid subpart replaced by U+FFFD (the
// Unicode / WHATWG decoder convention). The model can generate byte tokens that do not form a character (a lead byte
// followed by an ASCII digit was seen), and JSON text must be valid UTF-8.
inline std::string_view utf8_sanitized(std::string_view s, std::string& buf) {
    // length of the valid sequence at s[i], 0 if invalid; *bad = bytes to replace by one U+FFFD (>= 1)
    auto seq = [&](size_t i, size_t* bad) -> size_t {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) return 1;
        size_t len = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) len = 2;
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
        else { *bad = 1; return 0; }
        size_t k = 1;
        for (; k < len && i + k < s.size(); ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + k]);
            if (d < (k == 1 ? lo : 0x80) || d > (k == 1 ? hi : 0xBF)) break;
        }
        if (k == len) return len;
        *bad = k;
        return 0;
    };
    size_t i = 0, bad = 0;
    while (i < s.size()) {
        const size_t n = seq(i, &bad);
        if (n == 0) break;
        i += n;
    }
    if (i == s.size()) return s;
    buf.assign(s.data(), i);
    while (i < s.size()) {
        const size_t n = seq(i, &bad);
        if (n) {
            buf.append(s.data() + i, n);
            i += n;
        } else {
            buf += "\xEF\xBF\xBD";
            i += bad;
        }
    }
    return buf;
}

// JSON string literal, non-ASCII bytes passed through (Python json.dumps(ensure_ascii=False) escapes); invalid UTF-8
// becomes U+FFFD.
inline void quote(std::string_view raw, std::string& out) {
    std::string fixed;
    const std::string_view s = utf8_sanitized(raw, fixed);
    out.push_back('"');
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
        }
    }
    out.push_back('"');
}

inline std::string quoted(std::string_view s) {
    std::string o;
    quote(s, o);
    return o;
}

// pythonic = true: ", " / ": " separators (json.dumps defaults, what the chat template's tojson emits);
// false: compact wire format.
inline void dump(const Value& v, std::string& out, bool pythonic = false) {
    switch (v.kind) {
        case Value::Kind::Null: out += "null"; break;
        case Value::Kind::Bool: out += v.b ? "true" : "false"; break;
        case Value::Kind::Num: out += v.str; break;
        case Value::Kind::Str: quote(v.str, out); break;
        case Value::Kind::Arr:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += pythonic ? ", " : ",";
                dump(v.arr[i], out, pythonic);
            }
            out.push_back(']');
            break;
        case Value::Kind::Obj:
            out.push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += pythonic ? ", " : ",";
                quote(v.obj[i].first, out);
                out += pythonic ? ": " : ":";
                dump(v.obj[i].second, out, pythonic);
            }
            out.push_back('}');
            break;
    }
}

inline std::string dumps(const Value& v, bool pythonic = false) {
    std::string o;
    dump(v, o, pythonic);
    return o;
}

}  // namespace tritfabric::srv::js
