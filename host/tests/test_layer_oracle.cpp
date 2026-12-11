// WP-1.2 acceptance test: layer-by-layer numerical parity + greedy token parity of the
// TritFabric Qwen4 engine against llama.cpp oracle dumps (tools/oracle_dumper).
//
// For every oracle directory (runs/oracle/<case>/manifest.json + <step>/<tensor>.bin):
//   1. prefill the manifest prompt in n_batch chunks, capture every hooked tensor at the
//      last prompt position and compare with prefill_last/*.bin
//        f32 tensors        rel L2 = ||a-b|| / (||b|| + 1e-12) <= 1e-4 (gate), max |a-b|
//        ffn_moe_topk-*     top-8 expert id sets identical
//        indexer_sel-*      kept-cell sets identical (0 vs -inf mask)
//        result_output      argmax identical, oracle top-32 logits within 1e-3
//   2. decode the first greedy token with capture (decode_0/*.bin) and keep decoding
//      greedily for n_gen tokens; every token must equal manifest generated_tokens.
//
// Usage: test_layer_oracle [--model PATH] [--oracle-dir DIR]... [--threads N] [--chunk N]
//                          [--optional] [--gate X] [--verbose]
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/engine.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_ORACLE_ROOT
#define TRITFABRIC_ORACLE_ROOT "E:/Projects/TritFabric/runs/oracle"
#endif

using namespace tritfabric;
namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Minimal JSON (objects, arrays, strings, numbers, bools, null)
// ---------------------------------------------------------------------------

struct Json;
using JsonObj = std::map<std::string, Json>;
using JsonArr = std::vector<Json>;

struct Json {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj> v;

    bool is_obj() const { return std::holds_alternative<JsonObj>(v); }
    bool is_arr() const { return std::holds_alternative<JsonArr>(v); }
    bool is_num() const { return std::holds_alternative<double>(v); }
    bool is_str() const { return std::holds_alternative<std::string>(v); }
    const JsonObj& obj() const { return std::get<JsonObj>(v); }
    const JsonArr& arr() const { return std::get<JsonArr>(v); }
    double num() const { return std::get<double>(v); }
    const std::string& str() const { return std::get<std::string>(v); }
    const Json* get(const std::string& k) const {
        if (!is_obj()) return nullptr;
        auto it = obj().find(k);
        return it == obj().end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    Json parse() {
        Json j = value();
        ws();
        if (i_ != s_.size()) fail("trailing data");
        return j;
    }

private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("json: ") + what + " at offset " + std::to_string(i_));
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    Json value() {
        ws();
        if (i_ >= s_.size()) fail("unexpected end");
        const char c = s_[i_];
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return Json{string()};
        if (c == 't' && s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            return Json{true};
        }
        if (c == 'f' && s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            return Json{false};
        }
        if (c == 'n' && s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            return Json{nullptr};
        }
        return number();
    }
    Json object() {
        JsonObj o;
        ++i_;
        ws();
        if (s_[i_] == '}') {
            ++i_;
            return Json{std::move(o)};
        }
        for (;;) {
            ws();
            std::string k = string();
            ws();
            if (s_[i_] != ':') fail("expected ':'");
            ++i_;
            o.emplace(std::move(k), value());
            ws();
            if (s_[i_] == ',') {
                ++i_;
                continue;
            }
            if (s_[i_] == '}') {
                ++i_;
                break;
            }
            fail("expected ',' or '}'");
        }
        return Json{std::move(o)};
    }
    Json array() {
        JsonArr a;
        ++i_;
        ws();
        if (s_[i_] == ']') {
            ++i_;
            return Json{std::move(a)};
        }
        for (;;) {
            a.push_back(value());
            ws();
            if (s_[i_] == ',') {
                ++i_;
                continue;
            }
            if (s_[i_] == ']') {
                ++i_;
                break;
            }
            fail("expected ',' or ']'");
        }
        return Json{std::move(a)};
    }
    std::string string() {
        if (s_[i_] != '"') fail("expected string");
        ++i_;
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c == '\\') {
                const char e = s_[i_++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': out += '?'; i_ += 4; break;
                    default: out += e; break;
                }
            } else {
                out += c;
            }
        }
        if (i_ >= s_.size()) fail("unterminated string");
        ++i_;
        return out;
    }
    Json number() {
        const char* begin = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(begin, &end);
        if (end == begin) fail("bad number");
        i_ += static_cast<size_t>(end - begin);
        return Json{d};
    }

    const std::string& s_;
    size_t i_ = 0;
};

std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

template <class T>
bool read_bin(const fs::path& p, std::vector<T>& out, size_t n) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize(n);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(T)));
    return static_cast<size_t>(f.gcount()) == n * sizeof(T);
}

std::vector<int32_t> int_array(const Json* j) {
    std::vector<int32_t> v;
    if (!j || !j->is_arr()) return v;
    for (const Json& e : j->arr()) v.push_back(static_cast<int32_t>(e.num()));
    return v;
}

double now_ms() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * 1e3 / static_cast<double>(f.QuadPart);
}

double peak_ws_mib() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
}

// ---------------------------------------------------------------------------
// Capture hook: keep the row at one target position for every hooked tensor
// ---------------------------------------------------------------------------

struct Capture {
    int32_t target_pos = -1;
    std::unordered_map<std::string, std::vector<float>> f32;
    std::unordered_map<std::string, std::vector<int32_t>> i32;
};

void capture_fn(void* user, const HookTensor& t) {
    auto* c = static_cast<Capture*>(user);
    if (c->target_pos < t.pos0 || c->target_pos > t.pos0 + t.n_rows - 1) return;
    const int64_t row = c->target_pos - t.pos0;
    if (t.dtype == HookDType::F32) {
        const float* p = static_cast<const float*>(t.data) + row * t.row_stride;
        c->f32[t.name].assign(p, p + t.row_elems);
    } else {
        const int32_t* p = static_cast<const int32_t*>(t.data) + row * t.row_stride;
        c->i32[t.name].assign(p, p + t.row_elems);
    }
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

struct Options {
    fs::path model = TRITFABRIC_MODEL_GGUF;
    std::vector<fs::path> oracle_dirs;
    int threads = 6;
    int chunk = 0;  // 0 = manifest n_batch
    bool optional = false;
    bool verbose = false;
    double gate = 1e-4;
};

struct TensorResult {
    std::string name;
    std::string kind;
    double rel_l2 = 0;
    double max_abs = 0;
    bool pass = true;
    std::string note;
};

std::string kind_of(const std::string& name) {
    // "hc_mixed-12_0" -> "hc_mixed-N_0"
    std::string k;
    for (size_t i = 0; i < name.size(); ++i) {
        k += name[i];
        if (name[i] == '-' && i + 1 < name.size() && std::isdigit(static_cast<unsigned char>(name[i + 1]))) {
            k += 'N';
            while (i + 1 < name.size() && std::isdigit(static_cast<unsigned char>(name[i + 1]))) ++i;
        }
    }
    return k;
}

struct CaseSummary {
    std::string name;
    bool ran = false;
    int n_prompt = 0;
    double prefill_ms = 0;
    std::vector<TensorResult> results;
    int tok_match = 0;
    int tok_total = 0;
    int first_mismatch = -1;
    std::vector<double> decode_ms;
    bool pass = true;
};

std::vector<TensorResult> compare_step(const Json& manifest, const fs::path& dir, const std::string& step,
                                       const Capture& cap, double gate, const Json* top32, bool verbose) {
    std::vector<TensorResult> out;
    const Json* tensors = manifest.get("tensors");
    if (!tensors || !tensors->is_arr()) return out;
    for (const Json& e : tensors->arr()) {
        const Json* jstep = e.get("step");
        if (!jstep || jstep->str() != step) continue;
        const std::string name = e.get("name")->str();
        const std::string dtype = e.get("dtype")->str();
        const size_t n = static_cast<size_t>(e.get("n_elems")->num());
        const fs::path file = dir / e.get("file")->str();
        TensorResult r;
        r.name = name;
        r.kind = kind_of(name);

        if (dtype == "i32") {
            std::vector<int32_t> ref;
            if (!read_bin(file, ref, n)) {
                r.pass = false;
                r.note = "missing oracle file";
                out.push_back(r);
                continue;
            }
            auto it = cap.i32.find(name);
            if (it == cap.i32.end()) {
                r.pass = false;
                r.note = "not captured";
                out.push_back(r);
                continue;
            }
            std::vector<int32_t> a = it->second, b = ref;
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            r.pass = a == b;
            int common = 0;
            for (int32_t x : a)
                if (std::binary_search(b.begin(), b.end(), x)) ++common;
            r.rel_l2 = r.pass ? 0.0 : 1.0;
            r.note = "topk " + std::to_string(common) + "/" + std::to_string(b.size());
            out.push_back(r);
            continue;
        }

        std::vector<float> ref;
        if (!read_bin(file, ref, n)) {
            r.pass = false;
            r.note = "missing oracle file";
            out.push_back(r);
            continue;
        }
        auto it = cap.f32.find(name);
        if (it == cap.f32.end()) {
            r.pass = false;
            r.note = "not captured";
            out.push_back(r);
            continue;
        }
        const std::vector<float>& a = it->second;

        if (r.kind == "indexer_sel-N") {
            // kept cells: 0 in the mask; the oracle row is padded to a multiple of 256
            size_t mism = 0, kept_ref = 0, kept_ours = 0;
            for (size_t c = 0; c < ref.size(); ++c) {
                const bool kr = ref[c] == 0.0f;
                const bool ko = c < a.size() ? a[c] == 0.0f : false;
                kept_ref += kr;
                kept_ours += ko;
                mism += kr != ko;
            }
            r.pass = mism == 0;
            r.rel_l2 = static_cast<double>(mism);
            r.note = "kept " + std::to_string(kept_ours) + "/" + std::to_string(kept_ref) + " mism " + std::to_string(mism);
            out.push_back(r);
            continue;
        }

        if (a.size() != ref.size()) {
            r.pass = false;
            r.note = "size " + std::to_string(a.size()) + " vs " + std::to_string(ref.size());
            out.push_back(r);
            continue;
        }
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * ref[i];
            mx = std::max(mx, std::fabs(d));
        }
        r.rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-12);
        r.max_abs = mx;
        r.pass = r.rel_l2 <= gate;

        if (name == "result_output") {
            const size_t am = static_cast<size_t>(std::max_element(a.begin(), a.end()) - a.begin());
            const size_t bm = static_cast<size_t>(std::max_element(ref.begin(), ref.end()) - ref.begin());
            double top_dev = 0;
            if (top32 && top32->is_arr()) {
                for (const Json& t : top32->arr()) {
                    const size_t id = static_cast<size_t>(t.get("id")->num());
                    const double lg = t.get("logit")->num();
                    top_dev = std::max(top_dev, std::fabs(static_cast<double>(a[id]) - lg));
                }
            }
            char buf[160];
            std::snprintf(buf, sizeof(buf), "argmax %zu/%zu top32 max|dlogit| %.3g", am, bm, top_dev);
            r.note = buf;
            r.pass = r.pass && am == bm && top_dev <= 1e-3;
        }
        if (verbose) std::printf("    %-28s relL2 %.3e max_abs %.3e %s\n", name.c_str(), r.rel_l2, r.max_abs, r.note.c_str());
        out.push_back(r);
    }
    return out;
}

void print_step_report(const std::string& step, const std::vector<TensorResult>& rs, double gate) {
    std::map<std::string, std::vector<const TensorResult*>> by_kind;
    for (const auto& r : rs) by_kind[r.kind].push_back(&r);
    std::printf("  [%s] %zu tensors\n", step.c_str(), rs.size());
    std::printf("    %-26s %4s %12s %12s %12s  %s\n", "kind", "n", "max relL2", "median", "max |d|", "worst");
    for (auto& [kind, v] : by_kind) {
        std::vector<double> rel;
        double mabs = 0;
        const TensorResult* worst = v.front();
        for (const auto* r : v) {
            rel.push_back(r->rel_l2);
            mabs = std::max(mabs, r->max_abs);
            if (r->rel_l2 > worst->rel_l2) worst = r;
        }
        std::sort(rel.begin(), rel.end());
        const double med = rel[rel.size() / 2];
        if (kind == "ffn_moe_topk-N" || kind == "indexer_sel-N") {
            int ok = 0;
            for (const auto* r : v) ok += r->pass;
            std::printf("    %-26s %4zu %9d/%-3zu %12s %12s  %s %s\n", kind.c_str(), v.size(), ok, v.size(), "-", "-",
                        worst->name.c_str(), worst->note.c_str());
        } else {
            std::printf("    %-26s %4zu %12.3e %12.3e %12.3e  %s %s\n", kind.c_str(), v.size(), rel.back(), med, mabs,
                        worst->name.c_str(), worst->note.c_str());
        }
    }
    int fails = 0;
    for (const auto& r : rs)
        if (!r.pass) {
            if (fails < 40)
                std::printf("    FAIL %-28s relL2 %.3e max_abs %.3e %s (gate %.1e)\n", r.name.c_str(), r.rel_l2, r.max_abs,
                            r.note.c_str(), gate);
            ++fails;
        }
    if (fails) std::printf("    %d tensors over gate\n", fails);
}

int argmax(std::span<const float> v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

double top2_gap(std::span<const float> v) {
    float a = -INFINITY, b = -INFINITY;
    for (float x : v) {
        if (x > a) {
            b = a;
            a = x;
        } else if (x > b) {
            b = x;
        }
    }
    return static_cast<double>(a) - b;
}

CaseSummary run_case(const Qwen4Model& model, const fs::path& dir, const Options& opt) {
    CaseSummary cs;
    cs.name = dir.filename().string();
    const fs::path mpath = dir / "manifest.json";
    if (!fs::exists(mpath)) {
        std::printf("[%s] manifest.json not found in %s%s\n", cs.name.c_str(), dir.string().c_str(),
                    opt.optional ? " (optional: skipped)" : "");
        cs.pass = opt.optional;
        return cs;
    }
    const std::string text = read_text(mpath);
    const Json m = JsonParser(text).parse();

    const std::vector<int32_t> prompt = int_array(m.get("prompt_tokens"));
    const std::vector<int32_t> ref_gen = int_array(m.get("generated_tokens"));
    const int n_ctx = static_cast<int>(m.get("n_ctx")->num());
    const int n_batch = static_cast<int>(m.get("n_batch")->num());
    const int n_gen = static_cast<int>(ref_gen.size());
    const std::string commit = m.get("oracle_commit") ? m.get("oracle_commit")->str() : "?";
    cs.n_prompt = static_cast<int>(prompt.size());
    cs.ran = true;

    EngineOptions eo;
    eo.max_ctx = ((n_ctx + 3) / 4) * 4;
    eo.max_chunk = opt.chunk > 0 ? opt.chunk : n_batch;
    eo.n_threads = opt.threads;
    eo.max_logit_rows = 1;
    Qwen4Engine eng(model, eo);
    std::printf("[%s] oracle %s, prompt %d tokens, n_ctx %d, chunk %d, n_gen %d, threads %d, workspace %.1f MiB, state %.1f MiB\n",
                cs.name.c_str(), commit.c_str(), cs.n_prompt, n_ctx, eo.max_chunk, n_gen, eo.n_threads,
                static_cast<double>(eng.workspace_bytes()) / 1048576.0, static_cast<double>(eng.state_bytes()) / 1048576.0);
    std::fflush(stdout);

    // ---- prefill with capture at the last prompt position
    Capture cap;
    cap.target_pos = cs.n_prompt - 1;
    OracleHook hook{capture_fn, &cap};
    const double t0 = now_ms();
    std::span<const float> logits;
    if (const Json* segs = m.get("segments"); segs && segs->is_arr()) {
        // a vision dump (oracle_dumper --mmproj --image): text / image / text, each segment its own run of ubatches
        // as in the oracle. The image cells are fed the oracle's own embeddings (image_<k>.embd.bin), so this is the
        // trunk's side of image input; test_vision checks that the host tower reproduces those embeddings.
        int32_t cell = 0;
        int n_img = 0;
        for (const Json& sg : segs->arr()) {
            const int n = static_cast<int>(sg.get("n")->num());
            if (sg.get("type")->str() != "image") {
                logits = eng.forward(std::span<const int32_t>(prompt.data() + cell, static_cast<size_t>(n)), cell, false, &hook);
            } else {
                const int nx = static_cast<int>(sg.get("nx")->num()), ny = static_cast<int>(sg.get("ny")->num());
                std::vector<float> embd;
                if (nx * ny != n || !read_bin(dir / sg.get("embd")->str(), embd, static_cast<size_t>(n) * cfg::N_EMBD)) {
                    std::printf("  cannot read the embeddings of image %d\n", n_img);
                    cs.pass = false;
                    return cs;
                }
                Capture icap;
                icap.target_pos = cell + n - 1;
                OracleHook ihook{capture_fn, &icap};
                const bool one_ubatch = n <= eo.max_chunk;  // the oracle dumps the image batch only when it is one ubatch
                logits = eng.forward_image(embd, nx, ny, static_cast<uint64_t>(n_img) + 1, one_ubatch ? &ihook : nullptr);
                std::printf("  image %d: %d x %d = %d cells at cell %d, position %d (next text position %d)\n", n_img, nx, ny, n, cell,
                            eng.state().pos_of(cell).t, eng.state().pos_of(cell + n).t);
                if (one_ubatch) {
                    const std::string step = "image_" + std::to_string(n_img);
                    auto irs = compare_step(m, dir, step, icap, opt.gate, nullptr, opt.verbose);
                    print_step_report(step, irs, opt.gate);
                    for (auto& r : irs) cs.results.push_back(r);
                }
                ++n_img;
            }
            cell += n;
        }
    } else {
        logits = eng.forward(prompt, 0, false, &hook);
    }
    cs.prefill_ms = now_ms() - t0;
    std::printf("  prefill: %d tokens in %.1f ms (%.2f tok/s, capture hook on)\n", cs.n_prompt, cs.prefill_ms,
                1000.0 * cs.n_prompt / cs.prefill_ms);

    auto rs = compare_step(m, dir, "prefill_last", cap, opt.gate, m.get("prefill_last_top32"), opt.verbose);
    print_step_report("prefill_last", rs, opt.gate);
    for (auto& r : rs) cs.results.push_back(r);

    // ---- greedy decode (free-running); capture the first decode step
    std::vector<int32_t> gen;
    gen.push_back(argmax(logits));
    cs.tok_total = n_gen;
    double gap0 = top2_gap(logits);
    if (opt.verbose) std::printf("  gen[0]=%d (oracle %d) top2 gap %.4f\n", gen[0], ref_gen.empty() ? -1 : ref_gen[0], gap0);

    bool diverged = false;
    for (int i = 1; i < n_gen; ++i) {
        const int32_t tok = gen.back();
        const int32_t pos = cs.n_prompt + i - 1;
        Capture dcap;
        dcap.target_pos = pos;
        OracleHook dhook{capture_fn, &dcap};
        const double ts = now_ms();
        logits = eng.forward(std::span<const int32_t>(&tok, 1), pos, false, i == 1 ? &dhook : nullptr);
        const double dt = now_ms() - ts;
        if (i > 1) cs.decode_ms.push_back(dt);
        gen.push_back(argmax(logits));
        if (i == 1) {
            auto drs = compare_step(m, dir, "decode_0", dcap, opt.gate, m.get("decode_0_top32"), opt.verbose);
            print_step_report("decode_0", drs, opt.gate);
            for (auto& r : drs) cs.results.push_back(r);
        }
        if (!diverged && gen[static_cast<size_t>(i)] != ref_gen[static_cast<size_t>(i)] && gen[static_cast<size_t>(i - 1)] == ref_gen[static_cast<size_t>(i - 1)]) {
            // first divergence: report the margin
            std::printf("  token %d diverged: ours %d vs oracle %d (our top-2 gap %.4f)\n", i, gen[static_cast<size_t>(i)],
                        ref_gen[static_cast<size_t>(i)], top2_gap(logits));
        }
        if (gen[static_cast<size_t>(i)] != ref_gen[static_cast<size_t>(i)]) diverged = true;
    }
    for (int i = 0; i < n_gen; ++i) {
        if (gen[static_cast<size_t>(i)] == ref_gen[static_cast<size_t>(i)]) {
            if (cs.first_mismatch < 0) ++cs.tok_match;
        } else if (cs.first_mismatch < 0) {
            cs.first_mismatch = i;
        }
    }
    if (cs.first_mismatch == 0)
        std::printf("  token 0 diverged: ours %d vs oracle %d (top-2 gap %.4f)\n", gen[0], ref_gen[0], gap0);

    std::vector<double> d = cs.decode_ms;
    std::sort(d.begin(), d.end());
    const double med = d.empty() ? 0 : d[d.size() / 2];
    double mean = 0;
    for (double x : d) mean += x;
    if (!d.empty()) mean /= static_cast<double>(d.size());
    std::printf("  greedy: %d/%d tokens identical%s\n", cs.tok_match, cs.tok_total,
                cs.first_mismatch >= 0 ? (" (first mismatch at " + std::to_string(cs.first_mismatch) + ")").c_str() : "");
    std::printf("  decode: %zu uncaptured steps, median %.1f ms/token (%.2f tok/s), mean %.1f ms, min %.1f, max %.1f\n",
                d.size(), med, med > 0 ? 1000.0 / med : 0.0, mean, d.empty() ? 0 : d.front(), d.empty() ? 0 : d.back());
    if (opt.verbose) {
        std::printf("  per-token decode ms:");
        for (double x : cs.decode_ms) std::printf(" %.1f", x);
        std::printf("\n");
    }

    for (const auto& r : cs.results) cs.pass = cs.pass && r.pass;
    cs.pass = cs.pass && cs.tok_match == cs.tok_total;
    std::printf("  peak working set %.1f MiB\n", peak_ws_mib());
    std::fflush(stdout);
    return cs;
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (a == "--model") {
            const char* v = next();
            if (!v) return false;
            o.model = v;
        } else if (a == "--oracle-dir") {
            const char* v = next();
            if (!v) return false;
            o.oracle_dirs.emplace_back(v);
        } else if (a == "--threads") {
            const char* v = next();
            if (!v) return false;
            o.threads = std::atoi(v);
        } else if (a == "--chunk") {
            const char* v = next();
            if (!v) return false;
            o.chunk = std::atoi(v);
        } else if (a == "--gate") {
            const char* v = next();
            if (!v) return false;
            o.gate = std::atof(v);
        } else if (a == "--optional") {
            o.optional = true;
        } else if (a == "--verbose" || a == "-v") {
            o.verbose = true;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return false;
        }
    }
    if (o.oracle_dirs.empty()) o.oracle_dirs.emplace_back(fs::path(TRITFABRIC_ORACLE_ROOT) / "short");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        std::fprintf(stderr,
                     "usage: test_layer_oracle [--model PATH] [--oracle-dir DIR]... [--threads N] [--chunk N] [--gate X]"
                     " [--optional] [--verbose]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    try {
        const double tl = now_ms();
        Qwen4Model model(opt.model);
        std::printf("model %s: %u tensors bound in %.0f ms\n", opt.model.string().c_str(), model.w.n_bound, now_ms() - tl);

        std::vector<CaseSummary> all;
        for (const auto& d : opt.oracle_dirs) all.push_back(run_case(model, d, opt));

        std::printf("\n==== WP-1.2 oracle parity summary (gate rel L2 <= %.1e) ====\n", opt.gate);
        bool ok = true;
        for (const auto& cs : all) {
            if (!cs.ran) {
                std::printf("  %-8s skipped\n", cs.name.c_str());
                ok = ok && cs.pass;
                continue;
            }
            std::vector<double> rel;
            double max_rel = 0;
            std::string worst;
            int fails = 0;
            for (const auto& r : cs.results) {
                if (r.kind == "ffn_moe_topk-N" || r.kind == "indexer_sel-N") {
                    fails += !r.pass;
                    continue;
                }
                rel.push_back(r.rel_l2);
                if (r.rel_l2 > max_rel) {
                    max_rel = r.rel_l2;
                    worst = r.name;
                }
                fails += !r.pass;
            }
            std::sort(rel.begin(), rel.end());
            std::vector<double> d = cs.decode_ms;
            std::sort(d.begin(), d.end());
            const double med = d.empty() ? 0 : d[d.size() / 2];
            std::printf("  %-8s tensors %zu  relL2 max %.3e (%s) median %.3e  fails %d  greedy %d/%d  prefill %.2f tok/s"
                        "  decode %.2f tok/s  => %s\n",
                        cs.name.c_str(), cs.results.size(), max_rel, worst.c_str(), rel.empty() ? 0.0 : rel[rel.size() / 2],
                        fails, cs.tok_match, cs.tok_total, 1000.0 * cs.n_prompt / cs.prefill_ms, med > 0 ? 1000.0 / med : 0.0,
                        cs.pass ? "PASS" : "FAIL");
            ok = ok && cs.pass;
        }
        std::printf("%s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
