// TritFabric — minimal header-only JSON reader (objects, arrays, strings with \u escapes and
// surrogate pairs, numbers, bools, null). Used by the CLI (--tokens-file) and the WP-1.5 tests to
// read oracle manifests; not a general-purpose library (no writer, throws on malformed input).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace tritfabric::json {

struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct Value {
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v;

    bool is_obj() const { return std::holds_alternative<Object>(v); }
    bool is_arr() const { return std::holds_alternative<Array>(v); }
    bool is_num() const { return std::holds_alternative<double>(v); }
    bool is_str() const { return std::holds_alternative<std::string>(v); }
    const Object& obj() const { return std::get<Object>(v); }
    const Array& arr() const { return std::get<Array>(v); }
    double num() const { return std::get<double>(v); }
    const std::string& str() const { return std::get<std::string>(v); }
    const Value* get(const std::string& k) const {
        if (!is_obj()) return nullptr;
        const auto it = obj().find(k);
        return it == obj().end() ? nullptr : &it->second;
    }
    // Array of integers (throws if this is not one).
    std::vector<int32_t> ints() const {
        std::vector<int32_t> out;
        for (const Value& e : arr()) out.push_back(static_cast<int32_t>(e.num()));
        return out;
    }
};

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s) {}
    Value parse() {
        Value j = value();
        ws();
        if (i_ != s_.size()) fail("trailing data");
        return j;
    }

private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("json: ") + what + " at offset " + std::to_string(i_));
    }
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    void expect(char c) {
        ws();
        if (peek() != c) fail("unexpected character");
        ++i_;
    }
    Value value() {
        ws();
        const char c = peek();
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return Value{string()};
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            return Value{true};
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            return Value{false};
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            return Value{nullptr};
        }
        return number();
    }
    Value object() {
        Object o;
        expect('{');
        ws();
        if (peek() == '}') {
            ++i_;
            return Value{std::move(o)};
        }
        for (;;) {
            ws();
            std::string k = string();
            expect(':');
            o.emplace(std::move(k), value());
            ws();
            if (peek() == ',') {
                ++i_;
                continue;
            }
            expect('}');
            return Value{std::move(o)};
        }
    }
    Value array() {
        Array a;
        expect('[');
        ws();
        if (peek() == ']') {
            ++i_;
            return Value{std::move(a)};
        }
        for (;;) {
            a.push_back(value());
            ws();
            if (peek() == ',') {
                ++i_;
                continue;
            }
            expect(']');
            return Value{std::move(a)};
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
                        if (lo >= 0xDC00 && lo < 0xE000)
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else
                            i_ = save;
                    }
                    utf8(cp, o);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
    Value number() {
        const char* b = s_.c_str() + i_;
        char* e = nullptr;
        const double d = std::strtod(b, &e);
        if (e == b) fail("bad value");
        i_ += static_cast<size_t>(e - b);
        return Value{d};
    }

    const std::string& s_;
    size_t i_ = 0;
};

inline std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline Value parse_file(const std::filesystem::path& p) {
    const std::string text = read_file(p);
    return Parser(text).parse();
}

}  // namespace tritfabric::json
