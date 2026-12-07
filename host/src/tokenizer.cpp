// TritFabric — WP-1.5 standalone Qwen4 byte-level BPE tokenizer. See tokenizer.hpp.
#include "tritfabric/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <string>

#include "tritfabric/gguf_loader.hpp"

namespace tritfabric {

namespace {

#include "unicode_flags.inc"

// ---- code point classification (oracle unicode_cpt_flags subset) ----------------------------
struct CptFlags {
    bool num = false, letter = false, accent = false, ws = false, any = false;
};

constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;

CptFlags flags_of(uint32_t cpt) {
    CptFlags f;
    if (cpt == kOutOfRange) return f;  // outside the fragment: no flag at all
    if (cpt >= kUniMaxCpt) {           // UNDEFINED
        f.any = true;
        return f;
    }
    size_t lo = 0, hi = std::size(kUniRanges);
    while (hi - lo > 1) {  // last range whose start <= cpt
        const size_t mid = (lo + hi) / 2;
        if (kUniRanges[mid][0] <= cpt)
            lo = mid;
        else
            hi = mid;
    }
    const uint32_t v = kUniRanges[lo][1];
    f.num = (v & 1u) != 0;
    f.letter = (v & 2u) != 0;
    f.accent = (v & 4u) != 0;
    f.any = (v & 8u) != 0;
    f.ws = std::binary_search(std::begin(kUniWhitespace), std::end(kUniWhitespace), cpt);
    if (f.ws) f.any = true;
    return f;
}

uint32_t to_lower_ascii(uint32_t cpt) {  // unicode_tolower restricted to the contraction letters
    for (const auto& e : kUniLowerAscii)
        if (e[0] == cpt) return e[1];
    return cpt;
}

// ---- UTF-8 (oracle unicode_cpt_from_utf8 / unicode_cpts_from_utf8 / unicode_cpt_to_utf8) ------
bool cpt_from_utf8(std::string_view s, size_t& off, uint32_t& out) {
    const auto b = [&](size_t i) { return static_cast<uint8_t>(s[off + i]); };
    const auto cont = [&](size_t i) { return (b(i) & 0xC0) == 0x80; };
    const uint8_t c = b(0);
    if (!(c & 0x80)) {
        out = c;
        off += 1;
        return true;
    }
    if (!(c & 0x40)) return false;
    if (!(c & 0x20)) {
        if (off + 1 >= s.size() || !cont(1)) return false;
        out = (static_cast<uint32_t>(c & 0x1F) << 6) | (b(1) & 0x3Fu);
        if (out < 0x80) return false;
        off += 2;
        return true;
    }
    if (!(c & 0x10)) {
        if (off + 2 >= s.size() || !cont(1) || !cont(2)) return false;
        out = (static_cast<uint32_t>(c & 0x0F) << 12) | ((b(1) & 0x3Fu) << 6) | (b(2) & 0x3Fu);
        if (out < 0x800) return false;
        off += 3;
        return true;
    }
    if (!(c & 0x08)) {
        if (off + 3 >= s.size() || !cont(1) || !cont(2) || !cont(3)) return false;
        out = (static_cast<uint32_t>(c & 0x07) << 18) | ((b(1) & 0x3Fu) << 12) | ((b(2) & 0x3Fu) << 6) | (b(3) & 0x3Fu);
        if (out < 0x10000 || out > 0x10FFFF) return false;
        off += 4;
        return true;
    }
    return false;
}

std::vector<uint32_t> cpts_from_utf8(std::string_view s) {
    std::vector<uint32_t> r;
    r.reserve(s.size());
    size_t off = 0;
    while (off < s.size()) {
        uint32_t c;
        if (cpt_from_utf8(s, off, c)) {
            r.push_back(c);
        } else {  // invalid byte: skipped, replaced by U+FFFD
            ++off;
            r.push_back(0xFFFD);
        }
    }
    return r;
}

void append_utf8(uint32_t c, std::string& out) {
    if (c <= 0x7F) {
        out.push_back(static_cast<char>(c));
    } else if (c <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (c >> 6)));
        out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else if (c <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (c >> 12)));
        out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (c >> 18)));
        out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
}

size_t utf8_len(char lead) {
    static constexpr size_t lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return lookup[static_cast<uint8_t>(lead) >> 4];
}

// ---- QWEN35 pre-tokenizer (unicode_regex_split_custom_qwen35, one fragment) -----------------
std::vector<size_t> split_qwen35(const std::vector<uint32_t>& cpts) {
    std::vector<size_t> lens;
    const size_t n = cpts.size();
    const auto get = [&](size_t p) { return p < n ? cpts[p] : kOutOfRange; };
    const auto fl = [&](size_t p) { return flags_of(get(p)); };
    size_t prev_end = 0;
    const auto add = [&](size_t end) {
        const size_t len = end - prev_end;
        if (len > 0) lens.push_back(len);
        prev_end = end;
        return len;
    };
    for (size_t pos = 0; pos < n;) {
        const uint32_t cpt = get(pos);
        const CptFlags f = fl(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < n) {
            const uint32_t c1 = to_lower_ascii(get(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += add(pos + 2);
                continue;
            }
            if (pos + 2 < n) {
                const uint32_t c2 = to_lower_ascii(get(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += add(pos + 3);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || f.num)) {
            const CptFlags f1 = fl(pos + 1);
            if (f.letter || f.accent || f1.accent || f1.letter) {
                ++pos;
                for (CptFlags fp = fl(pos); fp.letter || fp.accent; fp = fl(pos)) ++pos;
                add(pos);
                continue;
            }
        }
        // \p{N}
        if (f.num) {
            ++pos;
            add(pos);
            continue;
        }
        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        CptFlags f2 = cpt == ' ' ? fl(pos + 1) : f;
        if (!(f2.ws || f2.letter || f2.accent || f2.num) && f.any) {
            pos += cpt == ' ' ? 1 : 0;
            while (!(f2.ws || f2.letter || f2.accent || f2.num) && f2.any) f2 = fl(++pos);
            uint32_t c2 = get(pos);
            while (c2 == '\r' || c2 == '\n') c2 = get(++pos);
            add(pos);
            continue;
        }
        size_t n_ws = 0, last_rn = 0;
        while (fl(pos + n_ws).ws) {
            const uint32_t c2 = get(pos + n_ws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + n_ws + 1;
            ++n_ws;
        }
        // \s*[\r\n]+
        if (last_rn > 0) {
            pos = last_rn;
            add(pos);
            continue;
        }
        // \s+(?!\S)
        if (n_ws > 1 && get(pos + n_ws) != kOutOfRange) {
            pos += n_ws - 1;
            add(pos);
            continue;
        }
        // \s+
        if (n_ws > 0) {
            pos += n_ws;
            add(pos);
            continue;
        }
        add(++pos);  // no match
    }
    return lens;
}

// ---- GGUF string arrays ---------------------------------------------------------------------
std::vector<std::string_view> read_str_array(const GgufFile& g, std::string_view key) {
    const GgufKV* kv = g.find_kv(key);
    if (!kv || kv->type != GgufValueType::ARRAY || kv->arr_type != GgufValueType::STRING)
        throw std::runtime_error("Tokenizer: GGUF key " + std::string(key) + " missing or not a string array");
    std::vector<std::string_view> out;
    out.reserve(static_cast<size_t>(kv->arr_n));
    const uint8_t* p = kv->value;
    for (uint64_t i = 0; i < kv->arr_n; ++i) {
        uint64_t len;
        std::memcpy(&len, p, sizeof(len));
        p += sizeof(len);
        out.emplace_back(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
        p += len;
    }
    return out;
}

struct Symbol {
    int prev, next;
    const char* text;
    size_t n;
};

struct Bigram {
    int left, right;
    int rank;
    size_t size;
};

struct BigramCmp {  // llm_bigram_bpe::comparator: lowest rank first, then leftmost
    bool operator()(const Bigram& l, const Bigram& r) const { return l.rank > r.rank || (l.rank == r.rank && l.left > r.left); }
};

}  // namespace

// ---------------------------------------------------------------------------------------------

Tokenizer::Tokenizer(const GgufFile& g) {
    const auto model = g.get_str("tokenizer.ggml.model");
    const auto pre = g.get_str("tokenizer.ggml.pre");
    if (!model || *model != "gpt2") throw std::runtime_error("Tokenizer: tokenizer.ggml.model must be gpt2");
    if (!pre || (*pre != "qwen4" && *pre != "qwen35"))
        throw std::runtime_error("Tokenizer: unsupported pre-tokenizer " + std::string(pre ? *pre : "(none)"));

    text_ = read_str_array(g, "tokenizer.ggml.tokens");
    type_.assign(text_.size(), kNormal);
    if (!g.get_arr("tokenizer.ggml.token_type", type_.data(), type_.size()))
        throw std::runtime_error("Tokenizer: bad tokenizer.ggml.token_type");
    to_id_.reserve(text_.size() * 2);
    for (size_t i = 0; i < text_.size(); ++i) to_id_.emplace(text_[i], static_cast<int32_t>(i));

    const std::vector<std::string_view> merges = read_str_array(g, "tokenizer.ggml.merges");
    merge_rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        const size_t sp = merges[i].find(' ', 1);
        if (sp == std::string_view::npos) throw std::runtime_error("Tokenizer: malformed merge " + std::string(merges[i]));
        merge_rank_.emplace(merges[i], static_cast<int32_t>(i));
    }

    eos_ = static_cast<int32_t>(g.get_u32("tokenizer.ggml.eos_token_id").value_or(0xFFFFFFFFu));
    pad_ = static_cast<int32_t>(g.get_u32("tokenizer.ggml.padding_token_id").value_or(0xFFFFFFFFu));
    if (g.get_bool("tokenizer.ggml.add_bos_token").value_or(false) || g.get_bool("tokenizer.ggml.add_eos_token").value_or(false))
        throw std::runtime_error("Tokenizer: add_bos / add_eos vocabularies are not supported");

    for (size_t i = 0; i < text_.size(); ++i)
        if (type_[i] == kControl) control_by_len_.push_back(static_cast<int32_t>(i));
    std::stable_sort(control_by_len_.begin(), control_by_len_.end(),
                     [&](int32_t a, int32_t b) { return text_[static_cast<size_t>(a)].size() > text_[static_cast<size_t>(b)].size(); });

    if (eos_ >= 0) eog_.push_back(eos_);
    for (const char* t : {"<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>", "<|fim_pad|>",
                          "<|repo_name|>", "<|file_sep|>"}) {
        const int32_t id = token_id(t);
        if (id >= 0 && std::find(eog_.begin(), eog_.end(), id) == eog_.end()) eog_.push_back(id);
    }

    // GPT-2 bytes_to_unicode
    int n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        const bool keep = (ch >= 0x21 && ch <= 0x7E) || (ch >= 0xA1 && ch <= 0xAC) || (ch >= 0xAE && ch <= 0xFF);
        const uint32_t cp = keep ? static_cast<uint32_t>(ch) : static_cast<uint32_t>(256 + n++);
        append_utf8(cp, byte_enc_[ch]);
        byte_dec_[cp] = static_cast<uint8_t>(ch);
    }
}

int32_t Tokenizer::token_id(std::string_view text) const {
    const auto it = to_id_.find(text);
    return it == to_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_eog(int32_t id) const { return std::find(eog_.begin(), eog_.end(), id) != eog_.end(); }

int Tokenizer::rank(std::string_view left, std::string_view right) const {
    thread_local std::string key;
    key.assign(left);
    key.push_back(' ');
    key.append(right);
    const auto it = merge_rank_.find(key);
    return it == merge_rank_.end() ? -1 : it->second;
}

std::vector<std::string> Tokenizer::pre_tokenize(std::string_view text) const {
    const std::vector<uint32_t> cpts = cpts_from_utf8(text);
    const std::vector<size_t> lens = split_qwen35(cpts);
    std::vector<std::string> words;
    words.reserve(lens.size());
    size_t start = 0;
    for (const size_t len : lens) {
        std::string& w = words.emplace_back();
        for (size_t i = start; i < start + len; ++i) append_utf8(cpts[i], w);
        start += len;
    }
    return words;
}

void Tokenizer::bpe_word(const std::string& word, std::vector<int32_t>& out) const {
    std::vector<Symbol> sym;
    sym.reserve(word.size());
    for (size_t off = 0; off < word.size();) {
        const size_t len = std::min(word.size() - off, utf8_len(word[off]));
        const int idx = static_cast<int>(sym.size());
        sym.push_back(Symbol{idx - 1, off + len == word.size() ? -1 : idx + 1, word.data() + off, len});
        off += len;
    }
    std::priority_queue<Bigram, std::vector<Bigram>, BigramCmp> q;
    const auto add_bigram = [&](int l, int r) {
        if (l == -1 || r == -1) return;
        const Symbol& a = sym[static_cast<size_t>(l)];
        const Symbol& b = sym[static_cast<size_t>(r)];
        const int rk = rank(std::string_view(a.text, a.n), std::string_view(b.text, b.n));
        if (rk < 0) return;
        q.push(Bigram{l, r, rk, a.n + b.n});
    };
    for (int i = 1; i < static_cast<int>(sym.size()); ++i) add_bigram(i - 1, i);
    while (!q.empty()) {
        const Bigram bg = q.top();
        q.pop();
        Symbol& l = sym[static_cast<size_t>(bg.left)];
        Symbol& r = sym[static_cast<size_t>(bg.right)];
        if (l.n == 0 || r.n == 0 || l.n + r.n != bg.size) continue;  // stale pair
        l.n += r.n;
        r.n = 0;
        l.next = r.next;
        if (r.next >= 0) sym[static_cast<size_t>(r.next)].prev = bg.left;
        add_bigram(l.prev, bg.left);
        add_bigram(bg.left, l.next);
    }
    for (const Symbol& s : sym) {
        if (s.n == 0) continue;
        const std::string_view piece(s.text, s.n);
        const int32_t id = token_id(piece);
        if (id >= 0) {
            out.push_back(id);
            continue;
        }
        for (const char c : piece) {  // byte fallback (never needed by a complete merge table)
            const int32_t b = token_id(std::string_view(&c, 1));
            if (b >= 0) out.push_back(b);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    // 1. fragments: raw text pieces and special ids
    struct Frag {
        int32_t id;  // >= 0: special token
        std::string_view raw;
    };
    std::vector<Frag> frags{{-1, text}};
    if (parse_special) {
        for (const int32_t sid : control_by_len_) {
            const std::string_view st = text_[static_cast<size_t>(sid)];
            if (st.empty()) continue;
            std::vector<Frag> next;
            for (const Frag& f : frags) {
                if (f.id >= 0) {
                    next.push_back(f);
                    continue;
                }
                size_t pos = 0;
                for (;;) {
                    const size_t hit = f.raw.find(st, pos);
                    if (hit == std::string_view::npos) break;
                    if (hit > pos) next.push_back({-1, f.raw.substr(pos, hit - pos)});
                    next.push_back({sid, {}});
                    pos = hit + st.size();
                }
                if (pos < f.raw.size()) next.push_back({-1, f.raw.substr(pos)});
            }
            frags.swap(next);
        }
    }
    // 2. pre-tokenize + byte-encode + BPE each raw fragment
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    std::string enc;
    for (const Frag& f : frags) {
        if (f.id >= 0) {
            out.push_back(f.id);
            continue;
        }
        if (f.raw.empty()) continue;
        for (const std::string& w : pre_tokenize(f.raw)) {
            enc.clear();
            for (const char c : w) enc += byte_enc_[static_cast<uint8_t>(c)];
            bpe_word(enc, out);
        }
    }
    return out;
}

std::string Tokenizer::decode(int32_t id, bool special) const {
    if (id < 0 || id >= n_vocab()) return {};
    const int32_t ty = type_[static_cast<size_t>(id)];
    const std::string_view t = text_[static_cast<size_t>(id)];
    if (ty == kControl || ty == kUnknown || ty == kUserDefined) return special || ty == kUserDefined ? std::string(t) : std::string();
    if (ty != kNormal) return {};  // UNUSED / BYTE (not produced by this vocab)
    std::string out;
    out.reserve(t.size());
    for (const uint32_t c : cpts_from_utf8(t)) {  // llama_decode_text
        const auto it = byte_dec_.find(c);
        if (it != byte_dec_.end())
            out.push_back(static_cast<char>(it->second));
        else
            append_utf8(c, out);
    }
    return out;
}

std::string Tokenizer::decode(std::span<const int32_t> ids, bool special) const {
    std::string s;
    for (const int32_t id : ids) s += decode(id, special);
    return s;
}

}  // namespace tritfabric
