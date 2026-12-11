// TritFabric WP-0.2b / WP-0.3 oracle tooling.
//
// oracle_dumper links against the llama.cpp oracle build (llama.dll / ggml*.dll)
// and uses the public C API only. Two modes:
//
//   --mode hotness : exact routed-expert activation counts (ffn_moe_topk-<il>)
//                    over prefill + greedy decode, coverage / hit-rate analysis.
//   --mode oracle  : deterministic greedy decode, dumps last-token slices of the
//                    named intermediate tensors at prefill_last and decode_0.
//
// The context is always Q8_0 K/V + flash attention (TritFabric invariant).
//
// Vision (--mode oracle --mmproj <gguf> --image <file>): the prompt holds one media marker
// ("<__media__>"); the oracle's mtmd library decodes and preprocesses the image, runs the vision
// tower and feeds its embeddings as an embd batch between the text chunks, exactly as llama-server
// does. The dump then also holds the image embeddings (image_0.embd.bin), the tower's intermediate
// tensors (vit/*.bin, with --vit-dump) and a "segments" list in the manifest.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char * kOracleCommitDefault = "104431274";

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

std::string jstr(const std::string & s) { return "\"" + json_escape(s) + "\""; }

std::string jnum(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

template <typename T>
std::string jarr_int(const std::vector<T> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s + "]";
}

std::string jarr_num(const std::vector<double> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += jnum(v[i]);
    }
    return s + "]";
}

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool write_text(const fs::path & path, const std::string & text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(f);
}

bool starts_with(const char * s, const char * prefix) {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Args {
    std::string mode;
    std::string model;
    std::vector<std::string> prompt_files;
    std::string prompt;
    bool        has_prompt = false;
    int         n_ctx = 4096;
    int         n_gen = 64;
    int         n_batch = 512;
    int         threads = 6;
    int         threads_batch = 8;
    std::string out;        // hotness json
    std::string out_dir;    // oracle dir
    std::string dump_layers = "all";
    std::string oracle_commit = kOracleCommitDefault;
    bool        full_prefill_last_layer = true;  // hotness: make the last layer route every prefill token
    bool        ignore_eos = false;
    bool        verbose = false;
    // vision (oracle mode)
    std::string mmproj;
    std::string image;
    int         image_min_tokens = 0;  // 0 = the mmproj's default
    int         image_max_tokens = 0;
    bool        vit_dump = false;
};

void usage() {
    std::fprintf(stderr,
        "usage:\n"
        "  oracle_dumper --mode hotness --model <gguf> --prompt-file <f> [--prompt-file <f2> ...]\n"
        "                --n-ctx N --n-gen N --out <json>\n"
        "  oracle_dumper --mode oracle  --model <gguf> (--prompt <str> | --prompt-file <f>)\n"
        "                --n-ctx N --n-gen N --out-dir <dir> [--dump-layers all|sample|i,j,k]\n"
        "common options:\n"
        "  --threads N (6)  --threads-batch N (8)  --n-batch N (512, also n_ubatch)\n"
        "  --ignore-eos  --verbose  --oracle-commit <sha>\n"
        "  --no-full-prefill-last-layer  (hotness: allow llama.cpp to crop the last layer to output rows)\n");
}

bool parse_int(const char * s, int & out) {
    char * end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0 || v > 1000000000L) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_args(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s expects a value\n", what);
                return nullptr;
            }
            return argv[++i];
        };
        auto need_int = [&](const char * what, int & dst) -> bool {
            const char * v = need(what);
            if (!v || !parse_int(v, dst)) {
                std::fprintf(stderr, "error: bad integer for %s\n", what);
                return false;
            }
            return true;
        };
        const char * v = nullptr;
        if (k == "--mode")               { if (!(v = need("--mode"))) return false; a.mode = v; }
        else if (k == "--model" || k == "-m") { if (!(v = need("--model"))) return false; a.model = v; }
        else if (k == "--prompt-file")   { if (!(v = need("--prompt-file"))) return false; a.prompt_files.emplace_back(v); }
        else if (k == "--prompt" || k == "-p") { if (!(v = need("--prompt"))) return false; a.prompt = v; a.has_prompt = true; }
        else if (k == "--n-ctx")         { if (!need_int("--n-ctx", a.n_ctx)) return false; }
        else if (k == "--n-gen")         { if (!need_int("--n-gen", a.n_gen)) return false; }
        else if (k == "--n-batch")       { if (!need_int("--n-batch", a.n_batch)) return false; }
        else if (k == "--threads" || k == "-t") { if (!need_int("--threads", a.threads)) return false; }
        else if (k == "--threads-batch") { if (!need_int("--threads-batch", a.threads_batch)) return false; }
        else if (k == "--out")           { if (!(v = need("--out"))) return false; a.out = v; }
        else if (k == "--out-dir")       { if (!(v = need("--out-dir"))) return false; a.out_dir = v; }
        else if (k == "--dump-layers")   { if (!(v = need("--dump-layers"))) return false; a.dump_layers = v; }
        else if (k == "--oracle-commit") { if (!(v = need("--oracle-commit"))) return false; a.oracle_commit = v; }
        else if (k == "--no-full-prefill-last-layer") { a.full_prefill_last_layer = false; }
        else if (k == "--ignore-eos")    { a.ignore_eos = true; }
        else if (k == "--mmproj")        { if (!(v = need("--mmproj"))) return false; a.mmproj = v; }
        else if (k == "--image")         { if (!(v = need("--image"))) return false; a.image = v; }
        else if (k == "--image-min-tokens") { if (!need_int("--image-min-tokens", a.image_min_tokens)) return false; }
        else if (k == "--image-max-tokens") { if (!need_int("--image-max-tokens", a.image_max_tokens)) return false; }
        else if (k == "--vit-dump")      { a.vit_dump = true; }
        else if (k == "--verbose" || k == "-v") { a.verbose = true; }
        else if (k == "--help" || k == "-h") { usage(); std::exit(0); }
        else {
            std::fprintf(stderr, "error: unknown argument '%s'\n", k.c_str());
            return false;
        }
    }
    if (a.mode != "hotness" && a.mode != "oracle") {
        std::fprintf(stderr, "error: --mode must be hotness or oracle\n");
        return false;
    }
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return false;
    }
    if (a.n_batch < 1 || a.n_ctx < 16 || a.threads < 1 || a.threads_batch < 1) {
        std::fprintf(stderr, "error: invalid numeric argument\n");
        return false;
    }
    if (a.mode == "hotness") {
        if (a.prompt_files.empty() || a.out.empty()) {
            std::fprintf(stderr, "error: hotness mode needs --prompt-file and --out\n");
            return false;
        }
    } else {
        if (a.has_prompt == !a.prompt_files.empty() || a.prompt_files.size() > 1) {
            std::fprintf(stderr, "error: oracle mode needs exactly one of --prompt / --prompt-file\n");
            return false;
        }
        if (a.out_dir.empty()) {
            std::fprintf(stderr, "error: oracle mode needs --out-dir\n");
            return false;
        }
        if (a.n_gen < 2) {
            std::fprintf(stderr, "error: oracle mode needs --n-gen >= 2 (decode_0 must exist)\n");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// eval-callback state
// ---------------------------------------------------------------------------

struct CapturedTensor {
    std::string step;
    std::string name;         // disambiguated name (file stem)
    std::string src_name;     // ggml tensor name
    std::string dtype;        // "f32" | "i32"
    std::string src_type;     // ggml type name
    std::array<int64_t, 4> ne{};      // dumped (sliced) shape
    std::array<int64_t, 4> src_ne{};  // full tensor shape
    int token_dim = -1;               // dim sliced to the last token, -1 = dumped whole
    std::string alias_of;             // non-empty: same ggml node as this captured name
    std::vector<uint8_t> data;
};

struct CallbackState {
    bool hotness = false;

    // hotness
    int n_layer = 0;
    int n_expert = 0;
    int phase = 0;  // 0 = prefill, 1 = decode
    std::vector<uint64_t> * counts[2] = { nullptr, nullptr };       // [n_layer * n_expert]
    std::vector<uint64_t> * tok_seen[2] = { nullptr, nullptr };     // [n_layer]
    int     n_expert_used_seen = -1;
    int64_t bad_ids = 0;

    // oracle
    bool capture = false;
    std::string step;
    int64_t ubatch_tokens = 0;
    std::unordered_set<std::string> wanted;
    std::unordered_set<std::string> dual;        // names that occur twice per layer (_0/_1)
    std::unordered_map<std::string, int> occ;
    std::vector<CapturedTensor> captured;
    std::vector<std::string> skipped;            // unsupported dtypes

    std::vector<uint8_t> scratch;
    std::string error;
};

int layer_of(const char * name, const char * prefix) {
    // name = prefix + "<il>"
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) {
        return -1;
    }
    char * end = nullptr;
    const long il = std::strtol(name + n, &end, 10);
    if (end == name + n || *end != '\0') {
        return -1;
    }
    return static_cast<int>(il);
}

const uint8_t * fetch(ggml_tensor * t, CallbackState & st) {
    const size_t nbytes = ggml_nbytes(t);
    if (t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
        return static_cast<const uint8_t *>(t->data);
    }
    st.scratch.resize(nbytes);
    ggml_backend_tensor_get(t, st.scratch.data(), 0, nbytes);
    return st.scratch.data();
}

void accumulate_topk(ggml_tensor * t, int il, CallbackState & st) {
    if (t->type != GGML_TYPE_I32) {
        st.error = std::string("unexpected type for ") + t->name + ": " + ggml_type_name(t->type);
        return;
    }
    if (il < 0 || il >= st.n_layer) {
        st.error = std::string("layer index out of range: ") + t->name;
        return;
    }
    const uint8_t * base = fetch(t, st);
    const int64_t k  = t->ne[0];
    const int64_t nt = t->ne[1] * t->ne[2] * t->ne[3];
    if (t->ne[2] != 1 || t->ne[3] != 1) {
        st.error = std::string("unexpected topk rank for ") + t->name;
        return;
    }
    st.n_expert_used_seen = static_cast<int>(k);
    std::vector<uint64_t> & c = *st.counts[st.phase];
    for (int64_t tok = 0; tok < nt; ++tok) {
        for (int64_t j = 0; j < k; ++j) {
            int32_t e;
            std::memcpy(&e, base + j * t->nb[0] + tok * t->nb[1], sizeof(e));
            if (e < 0 || e >= st.n_expert) {
                ++st.bad_ids;
                continue;
            }
            ++c[static_cast<size_t>(il) * static_cast<size_t>(st.n_expert) + static_cast<size_t>(e)];
        }
    }
    (*st.tok_seen[st.phase])[static_cast<size_t>(il)] += static_cast<uint64_t>(nt);
}

float read_as_f32(const uint8_t * p, ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: { float v; std::memcpy(&v, p, 4); return v; }
        case GGML_TYPE_F16: { ggml_fp16_t h; std::memcpy(&h, p, 2); return ggml_fp16_to_fp32(h); }
        case GGML_TYPE_BF16: { ggml_bf16_t h; std::memcpy(&h, p, 2); return ggml_bf16_to_fp32(h); }
        default: return 0.0f;
    }
}

void capture_tensor(ggml_tensor * t, CallbackState & st) {
    const ggml_type type = t->type;
    const bool is_float = type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    const bool is_int = type == GGML_TYPE_I32;

    // occurrence disambiguation
    const std::string src = t->name;
    const int occ = st.occ[src]++;
    std::string name = src;
    if (st.dual.count(src)) {
        name += "_" + std::to_string(occ);
    } else if (occ > 0) {
        name += "_" + std::to_string(occ);
    }

    if (!is_float && !is_int) {
        st.skipped.push_back(st.step + "/" + name + " (" + ggml_type_name(type) + ")");
        return;
    }

    const uint8_t * base = fetch(t, st);

    // the token dimension is the highest dim whose extent equals the ubatch size
    int token_dim = -1;
    if (st.ubatch_tokens > 1) {
        for (int d = 3; d >= 0; --d) {
            if (t->ne[d] == st.ubatch_tokens) {
                token_dim = d;
                break;
            }
        }
    }

    CapturedTensor ct;
    ct.step = st.step;
    ct.name = name;
    ct.src_name = src;
    ct.src_type = ggml_type_name(type);
    ct.dtype = is_int ? "i32" : "f32";
    ct.token_dim = token_dim;
    std::array<int64_t, 4> lo{ 0, 0, 0, 0 };
    for (int d = 0; d < 4; ++d) {
        ct.src_ne[static_cast<size_t>(d)] = t->ne[d];
        ct.ne[static_cast<size_t>(d)] = t->ne[d];
    }
    if (token_dim >= 0) {
        lo[static_cast<size_t>(token_dim)] = t->ne[token_dim] - 1;
        ct.ne[static_cast<size_t>(token_dim)] = 1;
    }
    const int64_t n = ct.ne[0] * ct.ne[1] * ct.ne[2] * ct.ne[3];
    ct.data.resize(static_cast<size_t>(n) * 4);
    uint8_t * dst = ct.data.data();
    for (int64_t i3 = 0; i3 < ct.ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < ct.ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < ct.ne[1]; ++i1) {
                const uint8_t * row = base + (i3 + lo[3]) * t->nb[3] + (i2 + lo[2]) * t->nb[2] + (i1 + lo[1]) * t->nb[1];
                for (int64_t i0 = 0; i0 < ct.ne[0]; ++i0) {
                    const uint8_t * p = row + (i0 + lo[0]) * t->nb[0];
                    if (is_int) {
                        std::memcpy(dst, p, 4);
                    } else {
                        const float v = read_as_f32(p, type);
                        std::memcpy(dst, &v, 4);
                    }
                    dst += 4;
                }
            }
        }
    }
    // build_hc_combine's FFN-side output is renamed "l_last-<il>" by the layer epilogue,
    // so hc_combine-<il>_1 is that very node: emit it as an explicit alias
    const int il = layer_of(src.c_str(), "l_last-");
    if (il >= 0 && st.dual.count("hc_combine-" + std::to_string(il))) {
        CapturedTensor alias = ct;
        alias.name = "hc_combine-" + std::to_string(il) + "_1";
        alias.alias_of = ct.name;
        st.captured.push_back(std::move(ct));
        st.captured.push_back(std::move(alias));
    } else {
        st.captured.push_back(std::move(ct));
    }
}

bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto & st = *static_cast<CallbackState *>(ud);
    const char * name = t->name;
    if (st.hotness) {
        const bool want = starts_with(name, "ffn_moe_topk-");
        if (ask) {
            return want;
        }
        if (want && st.error.empty()) {
            accumulate_topk(t, layer_of(name, "ffn_moe_topk-"), st);
        }
        return true;
    }
    if (!st.capture) {
        return false;  // ask == false is never delivered for nodes we declined
    }
    const bool want = st.wanted.count(name) != 0;
    if (ask) {
        return want;
    }
    if (want && st.error.empty()) {
        capture_tensor(t, st);
    }
    return true;
}

void log_cb(ggml_log_level level, const char * text, void * ud) {
    const bool verbose = ud != nullptr && *static_cast<const bool *>(ud);
    if (verbose || level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

// ---------------------------------------------------------------------------
// llama helpers
// ---------------------------------------------------------------------------

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;
    int n_vocab = 0;
    int n_layer = 0;
    int n_expert = 0;
    llama_pos n_past = 0;

    ~Engine() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};

int meta_int(const llama_model * model, const std::string & key, int fallback) {
    char buf[256];
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return fallback;
    }
    int v = 0;
    return parse_int(buf, v) ? v : fallback;
}

bool init_engine(const Args & a, CallbackState & st, Engine & e) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    e.model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!e.model) {
        std::fprintf(stderr, "error: failed to load model %s\n", a.model.c_str());
        return false;
    }
    e.vocab = llama_model_get_vocab(e.model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_layer = llama_model_n_layer(e.model);

    char arch[128] = {};
    llama_model_meta_val_str(e.model, "general.architecture", arch, sizeof(arch));
    e.n_expert = meta_int(e.model, std::string(arch) + ".expert_count", 0);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = static_cast<uint32_t>(a.n_ctx);
    cp.n_batch         = static_cast<uint32_t>(a.n_batch);
    cp.n_ubatch        = static_cast<uint32_t>(a.n_batch);
    cp.n_seq_max       = 1;
    cp.n_threads       = a.threads;
    cp.n_threads_batch = a.threads_batch;
    cp.type_k          = GGML_TYPE_Q8_0;
    cp.type_v          = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval           = eval_cb;
    cp.cb_eval_user_data = &st;
    cp.no_perf         = false;
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) {
        std::fprintf(stderr, "error: failed to create context\n");
        return false;
    }
    e.batch = llama_batch_ext_init(e.ctx);
    if (!e.batch) {
        std::fprintf(stderr, "error: failed to create batch\n");
        return false;
    }
    std::fprintf(stderr, "[oracle_dumper] arch=%s n_layer=%d n_expert=%d n_vocab=%d n_ctx=%u n_batch=%u n_ubatch=%u threads=%d/%d kv=q8_0 fa=on\n",
        arch, e.n_layer, e.n_expert, e.n_vocab, llama_n_ctx(e.ctx), llama_n_batch(e.ctx), llama_n_ubatch(e.ctx),
        a.threads, a.threads_batch);
    return true;
}

std::vector<llama_token> tokenize(const Engine & e, const std::string & text) {
    const int32_t len = static_cast<int32_t>(text.size());
    int32_t n = llama_tokenize(e.vocab, text.data(), len, nullptr, 0, /*add_special=*/true, /*parse_special=*/false);
    if (n == INT32_MIN) {
        return {};
    }
    if (n < 0) n = -n;
    std::vector<llama_token> toks(static_cast<size_t>(n) + 1);
    n = llama_tokenize(e.vocab, text.data(), len, toks.data(), static_cast<int32_t>(toks.size()), true, false);
    if (n < 0) {
        return {};
    }
    toks.resize(static_cast<size_t>(n));
    return toks;
}

std::string piece(const Engine & e, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(e.vocab, tok, buf, sizeof(buf), 0, false);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        n = llama_token_to_piece(e.vocab, tok, big.data(), static_cast<int32_t>(big.size()), 0, false);
        return n > 0 ? big.substr(0, static_cast<size_t>(n)) : std::string();
    }
    return std::string(buf, static_cast<size_t>(n));
}

// decode tokens[off, off+n) at the running position; output logits for the last one (or all)
bool run_batch(Engine & e, const llama_token * toks, int n, bool all_outputs) {
    llama_batch_ext_clear(e.batch);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(e.batch, 0, toks[i]);
        if (idx != i) {
            std::fprintf(stderr, "error: llama_batch_ext_add_token failed (%d)\n", idx);
            return false;
        }
        const llama_pos pos[GGML_MROPE_SECTIONS] = { e.n_past + i, 0, 0, 0 };
        llama_batch_ext_set_pos(e.batch, idx, pos);
        if (all_outputs || i == n - 1) {
            llama_batch_ext_set_output_logits(e.batch, idx, true);
        }
    }
    const int32_t ret = llama_process(e.ctx, LLAMA_PROCESS_TYPE_DECODE, e.batch);
    if (ret != 0) {
        std::fprintf(stderr, "error: llama_process returned %d\n", ret);
        return false;
    }
    e.n_past += n;
    return true;
}

llama_token argmax_last(Engine & e) {
    const float * logits = llama_get_logits_ith(e.ctx, -1);
    if (!logits) {
        return LLAMA_TOKEN_NULL;
    }
    int best = 0;
    for (int i = 1; i < e.n_vocab; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

std::vector<std::pair<int, float>> topn_last(Engine & e, int n) {
    std::vector<std::pair<int, float>> out;
    const float * logits = llama_get_logits_ith(e.ctx, -1);
    if (!logits) {
        return out;
    }
    std::vector<int> idx(static_cast<size_t>(e.n_vocab));
    std::iota(idx.begin(), idx.end(), 0);
    const int k = std::min(n, e.n_vocab);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int x, int y) {
        return logits[x] > logits[y] || (logits[x] == logits[y] && x < y);
    });
    for (int i = 0; i < k; ++i) {
        out.emplace_back(idx[static_cast<size_t>(i)], logits[idx[static_cast<size_t>(i)]]);
    }
    return out;
}

void reset_memory(Engine & e) {
    llama_memory_clear(llama_get_memory(e.ctx), true);
    e.n_past = 0;
}

// ---------------------------------------------------------------------------
// hotness analysis
// ---------------------------------------------------------------------------

using Counts = std::vector<uint64_t>;  // [n_layer * n_expert]
using HotSet = std::vector<uint8_t>;   // [n_layer * n_expert]

const std::vector<int> kPcts = { 10, 20, 30, 40, 50, 55, 60, 70, 80, 90 };

int experts_for_pct(int pct, int n_expert) {
    // ceil(pct% * n_expert): 55% of 256 -> 141
    return static_cast<int>((static_cast<int64_t>(pct) * n_expert + 99) / 100);
}

std::vector<int> sorted_experts(const Counts & c, int il, int n_expert) {
    std::vector<int> ids(static_cast<size_t>(n_expert));
    std::iota(ids.begin(), ids.end(), 0);
    const size_t off = static_cast<size_t>(il) * static_cast<size_t>(n_expert);
    std::stable_sort(ids.begin(), ids.end(), [&](int x, int y) {
        return c[off + static_cast<size_t>(x)] > c[off + static_cast<size_t>(y)];
    });
    return ids;
}

HotSet hot_uniform(const Counts & c, int n_layer, int n_expert, int k) {
    HotSet h(c.size(), 0);
    for (int il = 0; il < n_layer; ++il) {
        const auto ids = sorted_experts(c, il, n_expert);
        for (int j = 0; j < k && j < n_expert; ++j) {
            h[static_cast<size_t>(il) * static_cast<size_t>(n_expert) + static_cast<size_t>(ids[static_cast<size_t>(j)])] = 1;
        }
    }
    return h;
}

HotSet hot_global(const Counts & c, size_t k) {
    std::vector<size_t> ids(c.size());
    std::iota(ids.begin(), ids.end(), size_t{ 0 });
    std::stable_sort(ids.begin(), ids.end(), [&](size_t x, size_t y) { return c[x] > c[y]; });
    HotSet h(c.size(), 0);
    for (size_t j = 0; j < k && j < ids.size(); ++j) {
        h[ids[j]] = 1;
    }
    return h;
}

uint64_t sum_all(const Counts & c) {
    return std::accumulate(c.begin(), c.end(), uint64_t{ 0 });
}

double hit_rate(const HotSet & h, const Counts & c) {
    uint64_t hit = 0, tot = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        tot += c[i];
        if (h[i]) hit += c[i];
    }
    return tot ? static_cast<double>(hit) / static_cast<double>(tot) : std::nan("");
}

Counts add_counts(const Counts & a, const Counts & b) {
    Counts r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i];
    return r;
}

std::string counts_matrix_json(const Counts & c, int n_layer, int n_expert) {
    std::string s = "[";
    for (int il = 0; il < n_layer; ++il) {
        if (il) s += ",";
        s += "[";
        for (int e = 0; e < n_expert; ++e) {
            if (e) s += ",";
            s += std::to_string(c[static_cast<size_t>(il) * static_cast<size_t>(n_expert) + static_cast<size_t>(e)]);
        }
        s += "]";
    }
    return s + "]";
}

struct CoverageResult {
    std::vector<std::vector<double>> per_layer;  // [layer][pct]
    std::vector<double> mean_over_layers;
    std::vector<double> aggregate;
};

CoverageResult coverage(const Counts & c, int n_layer, int n_expert) {
    CoverageResult r;
    r.per_layer.assign(static_cast<size_t>(n_layer), std::vector<double>(kPcts.size(), std::nan("")));
    std::vector<uint64_t> agg_hit(kPcts.size(), 0);
    uint64_t agg_tot = 0;
    for (int il = 0; il < n_layer; ++il) {
        const size_t off = static_cast<size_t>(il) * static_cast<size_t>(n_expert);
        const auto ids = sorted_experts(c, il, n_expert);
        std::vector<uint64_t> prefix(static_cast<size_t>(n_expert) + 1, 0);
        for (int j = 0; j < n_expert; ++j) {
            prefix[static_cast<size_t>(j) + 1] = prefix[static_cast<size_t>(j)] + c[off + static_cast<size_t>(ids[static_cast<size_t>(j)])];
        }
        const uint64_t tot = prefix.back();
        agg_tot += tot;
        for (size_t p = 0; p < kPcts.size(); ++p) {
            const int k = experts_for_pct(kPcts[p], n_expert);
            agg_hit[p] += prefix[static_cast<size_t>(k)];
            if (tot) {
                r.per_layer[static_cast<size_t>(il)][p] = static_cast<double>(prefix[static_cast<size_t>(k)]) / static_cast<double>(tot);
            }
        }
    }
    r.mean_over_layers.assign(kPcts.size(), 0.0);
    r.aggregate.assign(kPcts.size(), std::nan(""));
    for (size_t p = 0; p < kPcts.size(); ++p) {
        double s = 0.0;
        int nl = 0;
        for (int il = 0; il < n_layer; ++il) {
            const double v = r.per_layer[static_cast<size_t>(il)][p];
            if (std::isfinite(v)) { s += v; ++nl; }
        }
        r.mean_over_layers[p] = nl ? s / nl : std::nan("");
        if (agg_tot) r.aggregate[p] = static_cast<double>(agg_hit[p]) / static_cast<double>(agg_tot);
    }
    return r;
}

std::string coverage_json(const CoverageResult & r) {
    std::string s = "{\"per_layer\":[";
    for (size_t il = 0; il < r.per_layer.size(); ++il) {
        if (il) s += ",";
        s += jarr_num(r.per_layer[il]);
    }
    s += "],\"mean_over_layers\":" + jarr_num(r.mean_over_layers);
    s += ",\"aggregate\":" + jarr_num(r.aggregate) + "}";
    return s;
}

struct PromptStats {
    std::string file;
    int n_prompt = 0;
    int n_decode = 0;
    bool stopped_eog = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string generated_text;
    Counts c[2];
    std::vector<uint64_t> tok[2];
};

int run_hotness(const Args & a) {
    CallbackState st;
    st.hotness = true;
    Engine e;
    if (!init_engine(a, st, e)) {
        return 1;
    }
    if (e.n_expert <= 0) {
        std::fprintf(stderr, "error: could not read <arch>.expert_count from the model\n");
        return 1;
    }
    st.n_layer = e.n_layer;
    st.n_expert = e.n_expert;
    const size_t cells = static_cast<size_t>(e.n_layer) * static_cast<size_t>(e.n_expert);

    std::vector<PromptStats> prompts;
    for (const auto & pf : a.prompt_files) {
        PromptStats ps;
        ps.file = pf;
        for (int ph = 0; ph < 2; ++ph) {
            ps.c[ph].assign(cells, 0);
            ps.tok[ph].assign(static_cast<size_t>(e.n_layer), 0);
        }
        std::string text;
        if (!read_file(pf, text)) {
            std::fprintf(stderr, "error: cannot read prompt file %s\n", pf.c_str());
            return 1;
        }
        const auto toks = tokenize(e, text);
        if (toks.empty()) {
            std::fprintf(stderr, "error: tokenization failed for %s\n", pf.c_str());
            return 1;
        }
        if (static_cast<int>(toks.size()) + a.n_gen > a.n_ctx) {
            std::fprintf(stderr, "error: %s has %zu tokens + n_gen %d > n_ctx %d\n", pf.c_str(), toks.size(), a.n_gen, a.n_ctx);
            return 1;
        }
        ps.n_prompt = static_cast<int>(toks.size());
        reset_memory(e);

        st.counts[0] = &ps.c[0]; st.counts[1] = &ps.c[1];
        st.tok_seen[0] = &ps.tok[0]; st.tok_seen[1] = &ps.tok[1];

        // prefill
        st.phase = 0;
        double t0 = now_ms();
        for (int off = 0; off < ps.n_prompt; off += a.n_batch) {
            const int n = std::min(a.n_batch, ps.n_prompt - off);
            if (!run_batch(e, toks.data() + off, n, a.full_prefill_last_layer) || !st.error.empty()) {
                std::fprintf(stderr, "error: prefill failed %s\n", st.error.c_str());
                return 1;
            }
        }
        ps.prefill_ms = now_ms() - t0;

        // greedy decode: every generated token is fed back (n_gen decode steps)
        st.phase = 1;
        t0 = now_ms();
        llama_token tok = argmax_last(e);
        for (int i = 0; i < a.n_gen; ++i) {
            if (!a.ignore_eos && llama_vocab_is_eog(e.vocab, tok)) {
                ps.stopped_eog = true;
                break;
            }
            ps.generated_text += piece(e, tok);
            if (!run_batch(e, &tok, 1, false) || !st.error.empty()) {
                std::fprintf(stderr, "error: decode failed %s\n", st.error.c_str());
                return 1;
            }
            ++ps.n_decode;
            tok = argmax_last(e);
        }
        ps.decode_ms = now_ms() - t0;
        std::fprintf(stderr, "[hotness] %s: prompt=%d tok (%.1f ms, %.2f tok/s)  decode=%d tok (%.1f ms, %.2f tok/s)%s\n",
            pf.c_str(), ps.n_prompt, ps.prefill_ms, ps.n_prompt / (ps.prefill_ms / 1000.0),
            ps.n_decode, ps.decode_ms, ps.n_decode ? ps.n_decode / (ps.decode_ms / 1000.0) : 0.0,
            ps.stopped_eog ? " [eog]" : "");
        prompts.push_back(std::move(ps));
    }

    const int L = e.n_layer, E = e.n_expert;
    const int K = st.n_expert_used_seen;
    Counts cp(cells, 0), cd(cells, 0);
    uint64_t pre_tok = 0, dec_tok = 0;
    std::vector<uint64_t> layer_tok_pre(static_cast<size_t>(L), 0), layer_tok_dec(static_cast<size_t>(L), 0);
    for (const auto & ps : prompts) {
        for (size_t i = 0; i < cells; ++i) { cp[i] += ps.c[0][i]; cd[i] += ps.c[1][i]; }
        for (size_t il = 0; il < static_cast<size_t>(L); ++il) {
            layer_tok_pre[il] += ps.tok[0][il];
            layer_tok_dec[il] += ps.tok[1][il];
        }
        pre_tok += static_cast<uint64_t>(ps.n_prompt);
        dec_tok += static_cast<uint64_t>(ps.n_decode);
    }
    const Counts ct = add_counts(cp, cd);

    bool layers_complete = true;
    for (size_t il = 0; il < static_cast<size_t>(L); ++il) {
        if (layer_tok_pre[il] != pre_tok || layer_tok_dec[il] != dec_tok) layers_complete = false;
    }

    const CoverageResult cov_p = coverage(cp, L, E);
    const CoverageResult cov_d = coverage(cd, L, E);
    const CoverageResult cov_t = coverage(ct, L, E);

    const int k55 = experts_for_pct(55, E);
    const size_t g55 = static_cast<size_t>((static_cast<uint64_t>(cells) * 55 + 99) / 100);

    const HotSet hu_t = hot_uniform(ct, L, E, k55), hg_t = hot_global(ct, g55);
    const HotSet hu_p = hot_uniform(cp, L, E, k55), hg_p = hot_global(cp, g55);
    const HotSet hu_d = hot_uniform(cd, L, E, k55), hg_d = hot_global(cd, g55);

    std::vector<int> global_per_layer(static_cast<size_t>(L), 0);
    for (size_t i = 0; i < cells; ++i) {
        if (hg_t[i]) ++global_per_layer[i / static_cast<size_t>(E)];
    }

    // cross-prompt generalization
    const size_t P = prompts.size();
    std::vector<Counts> ptot(P);
    for (size_t i = 0; i < P; ++i) ptot[i] = add_counts(prompts[i].c[0], prompts[i].c[1]);
    std::vector<std::vector<double>> cross_u(P, std::vector<double>(P)), cross_g(P, std::vector<double>(P));
    std::vector<double> loo_u(P, std::nan("")), loo_g(P, std::nan(""));
    for (size_t i = 0; i < P; ++i) {
        const HotSet hu = hot_uniform(ptot[i], L, E, k55), hg = hot_global(ptot[i], g55);
        for (size_t j = 0; j < P; ++j) {
            cross_u[i][j] = hit_rate(hu, ptot[j]);
            cross_g[i][j] = hit_rate(hg, ptot[j]);
        }
        if (P > 1) {
            Counts rest(cells, 0);
            for (size_t j = 0; j < P; ++j) {
                if (j != i) rest = add_counts(rest, ptot[j]);
            }
            loo_u[i] = hit_rate(hot_uniform(rest, L, E, k55), ptot[i]);
            loo_g[i] = hit_rate(hot_global(rest, g55), ptot[i]);
        }
    }

    // ---- console summary
    std::printf("\n=== hotness summary ===\n");
    std::printf("prompts=%zu  prefill_tokens=%" PRIu64 "  decode_tokens=%" PRIu64 "  n_layer=%d n_expert=%d top_k=%d\n",
        P, pre_tok, dec_tok, L, E, K);
    std::printf("invocations: prefill=%" PRIu64 " decode=%" PRIu64 " total=%" PRIu64 "  (expected %d*%d*tokens=%" PRIu64 ")\n",
        sum_all(cp), sum_all(cd), sum_all(ct), L, K, static_cast<uint64_t>(L) * static_cast<uint64_t>(K > 0 ? K : 0) * (pre_tok + dec_tok));
    std::printf("all layers routed every token: %s   bad expert ids: %" PRId64 "\n", layers_complete ? "yes" : "NO", st.bad_ids);
    std::printf("coverage (aggregate over layers, per-layer uniform top-K%%):\n  K%%      ");
    for (int p : kPcts) std::printf("%7d", p);
    std::printf("\n  prefill ");
    for (double v : cov_p.aggregate) std::printf("%7.4f", v);
    std::printf("\n  decode  ");
    for (double v : cov_d.aggregate) std::printf("%7.4f", v);
    std::printf("\n  total   ");
    for (double v : cov_t.aggregate) std::printf("%7.4f", v);
    std::printf("\nbudget 55%%: uniform %d/layer (%d total) cover=%.4f | global %zu total cover=%.4f\n",
        k55, k55 * L, hit_rate(hu_t, ct), g55, hit_rate(hg_t, ct));
    std::printf("hit rates (55%%, hot set from total): prefill uniform=%.4f global=%.4f | decode uniform=%.4f global=%.4f\n",
        hit_rate(hu_t, cp), hit_rate(hg_t, cp), hit_rate(hu_t, cd), hit_rate(hg_t, cd));
    std::printf("hot set from prefill -> decode: uniform=%.4f global=%.4f\n", hit_rate(hu_p, cd), hit_rate(hg_p, cd));
    if (P > 1) {
        std::printf("leave-one-out (uniform55 / global55):\n");
        for (size_t i = 0; i < P; ++i) std::printf("  %s: %.4f / %.4f\n", prompts[i].file.c_str(), loo_u[i], loo_g[i]);
    }

    // ---- JSON
    std::string j = "{\n";
    j += "\"tool\":\"oracle_dumper\",\"mode\":\"hotness\",\n";
    j += "\"model\":" + jstr(a.model) + ",\"oracle_commit\":" + jstr(a.oracle_commit) + ",\n";
    j += "\"config\":{\"n_ctx\":" + std::to_string(a.n_ctx) + ",\"n_batch\":" + std::to_string(a.n_batch) +
         ",\"n_ubatch\":" + std::to_string(a.n_batch) + ",\"threads\":" + std::to_string(a.threads) +
         ",\"threads_batch\":" + std::to_string(a.threads_batch) + ",\"n_gen\":" + std::to_string(a.n_gen) +
         ",\"type_k\":\"q8_0\",\"type_v\":\"q8_0\",\"flash_attn\":true,\"sampling\":\"greedy\",\"ignore_eos\":" +
         (a.ignore_eos ? "true" : "false") + ",\"full_prefill_last_layer\":" + (a.full_prefill_last_layer ? "true" : "false") +
         ",\"decode_definition\":\"each generated token is fed back; decode_tokens = decode steps\"},\n";
    j += "\"n_layer\":" + std::to_string(L) + ",\"n_expert\":" + std::to_string(E) + ",\"n_expert_used\":" + std::to_string(K) + ",\n";
    j += "\"totals\":{\"prefill_tokens\":" + std::to_string(pre_tok) + ",\"decode_tokens\":" + std::to_string(dec_tok) +
         ",\"prefill_invocations\":" + std::to_string(sum_all(cp)) + ",\"decode_invocations\":" + std::to_string(sum_all(cd)) +
         ",\"total_invocations\":" + std::to_string(sum_all(ct)) + ",\"all_layers_routed_every_token\":" +
         (layers_complete ? "true" : "false") + ",\"bad_expert_ids\":" + std::to_string(st.bad_ids) +
         ",\"layer_tokens_prefill\":" + jarr_int(layer_tok_pre) + ",\"layer_tokens_decode\":" + jarr_int(layer_tok_dec) + "},\n";
    std::vector<int> kexp;
    for (int p : kPcts) kexp.push_back(experts_for_pct(p, E));
    j += "\"coverage\":{\"k_pct\":" + jarr_int(kPcts) + ",\"k_experts_per_layer\":" + jarr_int(kexp) +
         ",\"prefill\":" + coverage_json(cov_p) + ",\n\"decode\":" + coverage_json(cov_d) + ",\n\"total\":" + coverage_json(cov_t) + "},\n";
    j += "\"budget_55\":{\"per_layer_uniform\":{\"experts_per_layer\":" + std::to_string(k55) +
         ",\"total_experts\":" + std::to_string(k55 * L) +
         ",\"coverage_total\":" + jnum(hit_rate(hu_t, ct)) + ",\"coverage_prefill\":" + jnum(hit_rate(hu_t, cp)) +
         ",\"coverage_decode\":" + jnum(hit_rate(hu_t, cd)) + "},\n";
    j += "  \"global_nonuniform\":{\"total_experts\":" + std::to_string(g55) +
         ",\"coverage_total\":" + jnum(hit_rate(hg_t, ct)) + ",\"coverage_prefill\":" + jnum(hit_rate(hg_t, cp)) +
         ",\"coverage_decode\":" + jnum(hit_rate(hg_t, cd)) + ",\"experts_per_layer\":" + jarr_int(global_per_layer) + "}},\n";
    j += "\"hit_rates_55\":{\"hot_from_total\":{\"on_prefill\":{\"uniform\":" + jnum(hit_rate(hu_t, cp)) + ",\"global\":" + jnum(hit_rate(hg_t, cp)) +
         "},\"on_decode\":{\"uniform\":" + jnum(hit_rate(hu_t, cd)) + ",\"global\":" + jnum(hit_rate(hg_t, cd)) + "}},\n" +
         "  \"hot_from_prefill\":{\"on_decode\":{\"uniform\":" + jnum(hit_rate(hu_p, cd)) + ",\"global\":" + jnum(hit_rate(hg_p, cd)) + "}},\n" +
         "  \"hot_from_decode\":{\"on_prefill\":{\"uniform\":" + jnum(hit_rate(hu_d, cp)) + ",\"global\":" + jnum(hit_rate(hg_d, cp)) + "}}},\n";
    j += "\"cross_prompt_55\":{\"note\":\"row = prompt the hot set is picked from (prefill+decode), col = prompt evaluated\",\"files\":[";
    for (size_t i = 0; i < P; ++i) j += (i ? "," : "") + jstr(prompts[i].file);
    j += "],\"uniform\":[";
    for (size_t i = 0; i < P; ++i) j += (i ? "," : "") + jarr_num(cross_u[i]);
    j += "],\"global\":[";
    for (size_t i = 0; i < P; ++i) j += (i ? "," : "") + jarr_num(cross_g[i]);
    j += "],\"leave_one_out_uniform\":" + jarr_num(loo_u) + ",\"leave_one_out_global\":" + jarr_num(loo_g) + "},\n";
    j += "\"prompts\":[\n";
    for (size_t i = 0; i < P; ++i) {
        const auto & ps = prompts[i];
        j += std::string(i ? ",\n" : "") + "{\"file\":" + jstr(ps.file) + ",\"n_prompt_tokens\":" + std::to_string(ps.n_prompt) +
             ",\"n_decode_tokens\":" + std::to_string(ps.n_decode) + ",\"stopped_eog\":" + (ps.stopped_eog ? "true" : "false") +
             ",\"prefill_ms\":" + jnum(ps.prefill_ms) + ",\"decode_ms\":" + jnum(ps.decode_ms) +
             ",\"generated_text\":" + jstr(ps.generated_text) +
             ",\"counts_prefill\":" + counts_matrix_json(ps.c[0], L, E) +
             ",\"counts_decode\":" + counts_matrix_json(ps.c[1], L, E) + "}";
    }
    j += "\n],\n";
    j += "\"counts\":{\"prefill\":" + counts_matrix_json(cp, L, E) + ",\n\"decode\":" + counts_matrix_json(cd, L, E) +
         ",\n\"total\":" + counts_matrix_json(ct, L, E) + "}\n}\n";

    const fs::path outp(a.out);
    if (outp.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(outp.parent_path(), ec);
    }
    if (!write_text(outp, j)) {
        std::fprintf(stderr, "error: cannot write %s\n", a.out.c_str());
        return 1;
    }
    std::printf("wrote %s\n", a.out.c_str());
    return layers_complete && st.bad_ids == 0 ? 0 : 2;
}

// ---------------------------------------------------------------------------
// oracle mode
// ---------------------------------------------------------------------------

std::vector<int> parse_layers(const std::string & spec, int n_layer) {
    std::vector<int> out;
    if (spec == "all") {
        for (int i = 0; i < n_layer; ++i) out.push_back(i);
    } else if (spec == "sample") {
        std::set<int> s;
        for (int i = 0; i < 4 && i < n_layer; ++i) s.insert(i);
        s.insert(n_layer / 2 - 1);
        s.insert(n_layer / 2);
        for (int i = std::max(0, n_layer - 4); i < n_layer; ++i) s.insert(i);
        for (int i : s) if (i >= 0 && i < n_layer) out.push_back(i);
    } else {
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ',')) {
            int v = 0;
            if (parse_int(item.c_str(), v) && v < n_layer) out.push_back(v);
        }
    }
    return out;
}

std::string top_json(const std::vector<std::pair<int, float>> & top) {
    std::string s = "[";
    for (size_t i = 0; i < top.size(); ++i) {
        if (i) s += ",";
        s += "{\"id\":" + std::to_string(top[i].first) + ",\"logit\":" + jnum(top[i].second) + "}";
    }
    return s + "]";
}

std::string ne_json(const std::array<int64_t, 4> & ne) {
    return "[" + std::to_string(ne[0]) + "," + std::to_string(ne[1]) + "," + std::to_string(ne[2]) + "," + std::to_string(ne[3]) + "]";
}

// ---------------------------------------------------------------------------
// vision tower dump (mtmd cb_eval): whole tensors, logical element order, as f32
// ---------------------------------------------------------------------------

struct VitState {
    bool enabled = false;
    fs::path dir;
    std::unordered_set<std::string> wanted;
    std::unordered_map<std::string, int> occ;
    std::string json;
    size_t n = 0;
    std::vector<uint8_t> scratch;
    std::string error;
};

bool vit_cb(ggml_tensor * t, bool ask, void * ud) {
    auto & vs = *static_cast<VitState *>(ud);
    if (!vs.enabled) {
        return false;
    }
    const bool want = vs.wanted.count(t->name) != 0;
    if (ask) {
        return want;
    }
    if (!want || !vs.error.empty()) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        return true;
    }
    const uint8_t * base;
    if (t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
        base = static_cast<const uint8_t *>(t->data);
    } else {
        vs.scratch.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, vs.scratch.data(), 0, ggml_nbytes(t));
        base = vs.scratch.data();
    }
    std::string name = t->name;
    const int occ = vs.occ[name]++;
    if (occ > 0) {
        name += "_" + std::to_string(occ);
    }
    std::vector<float> out(static_cast<size_t>(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]));
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const uint8_t * row = base + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    out[k++] = read_as_f32(row + i0 * t->nb[0], t->type);
                }
            }
        }
    }
    std::ofstream f(vs.dir / (name + ".bin"), std::ios::binary);
    if (!f) {
        vs.error = "cannot write vit/" + name + ".bin";
        return true;
    }
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    vs.json += std::string(vs.n ? ",\n  " : "\n  ") + "{\"name\":" + jstr(name) + ",\"file\":" + jstr("vit/" + name + ".bin") +
        ",\"src_type\":" + jstr(ggml_type_name(t->type)) + ",\"ne\":" + ne_json({ t->ne[0], t->ne[1], t->ne[2], t->ne[3] }) + "}";
    ++vs.n;
    return true;
}

// one stretch of the prompt: text tokens, or the cells of one image
struct Segment {
    bool image = false;
    std::vector<llama_token> toks;  // text
    const mtmd_input_chunk * chunk = nullptr;
    int n = 0, nx = 0, ny = 0;
    double encode_ms = 0.0;
    std::string embd_file;
};

int run_oracle(const Args & a) {
    CallbackState st;
    st.hotness = false;
    Engine e;
    if (!init_engine(a, st, e)) {
        return 1;
    }

    const char * globals[] = { "model.input_embed", "ple_embd", "hc_init", "h_nextn", "result_output", "result_norm" };
    // note: the head mixer's hc_mixed (il = -1) is renamed "result_norm" in the graph
    const char * per_layer[] = {
        "ple_conv_out", "hc_mixed", "hc_combine", "linear_attn_out", "indexer_sel", "kqv_out",
        "ffn_moe_topk", "ffn_moe_weights_norm", "ffn_moe_out", "ffn_out", "l_last",
    };
    for (const char * g : globals) st.wanted.insert(g);
    const std::vector<int> layers = parse_layers(a.dump_layers, e.n_layer);
    for (int il : layers) {
        for (const char * p : per_layer) st.wanted.insert(std::string(p) + "-" + std::to_string(il));
        st.dual.insert("hc_mixed-" + std::to_string(il));
        st.dual.insert("hc_combine-" + std::to_string(il));
    }

    std::string text = a.prompt;
    if (!a.has_prompt && !read_file(a.prompt_files[0], text)) {
        std::fprintf(stderr, "error: cannot read prompt file %s\n", a.prompt_files[0].c_str());
        return 1;
    }
    const fs::path out_dir(a.out_dir);
    std::error_code ec;
    fs::create_directories(out_dir / "prefill_last", ec);
    fs::create_directories(out_dir / "decode_0", ec);

    // ---- the prompt as segments: one text run, or text / image / text through the oracle's mtmd
    std::vector<Segment> segs;
    std::vector<llama_token> toks;  // every cell; an image cell shows as the PLE image token
    VitState vs;
    mtmd_context * mctx = nullptr;
    mtmd_input_chunks * chunks = nullptr;
    mtmd_helper_bitmap_wrapper bw{ nullptr, nullptr };
    const bool vision = !a.mmproj.empty();
    if (vision) {
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu = false;
        mp.print_timings = false;
        mp.n_threads = a.threads_batch;
        mp.warmup = false;
        if (a.image_min_tokens > 0) mp.image_min_tokens = a.image_min_tokens;
        if (a.image_max_tokens > 0) mp.image_max_tokens = a.image_max_tokens;
        mp.cb_eval = vit_cb;
        mp.cb_eval_user_data = &vs;
        mctx = mtmd_init_from_file(a.mmproj.c_str(), e.model, mp);
        if (!mctx) {
            std::fprintf(stderr, "error: cannot load mmproj %s\n", a.mmproj.c_str());
            return 1;
        }
        bw = mtmd_helper_bitmap_init_from_file(mctx, a.image.c_str(), false, mtmd_helper_init_opt_default());
        if (!bw.bitmap) {
            std::fprintf(stderr, "error: cannot read image %s\n", a.image.c_str());
            return 1;
        }
        const mtmd_input_text it{ text.c_str(), text.size(), /*add_special=*/true, /*parse_special=*/true };
        chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bitmaps[1] = { bw.bitmap };
        const int32_t rc = mtmd_tokenize(mctx, chunks, &it, bitmaps, 1);
        if (rc != 0) {
            std::fprintf(stderr, "error: mtmd_tokenize returned %d (the prompt needs exactly one %s marker)\n", rc, mtmd_default_marker());
            return 1;
        }
        char arch[128] = {};
        llama_model_meta_val_str(e.model, "general.architecture", arch, sizeof(arch));
        const int image_tok = meta_int(e.model, std::string(arch) + ".ple.image_token_id", 0);
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
            Segment sg;
            sg.chunk = c;
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n = 0;
                const llama_token * tt = mtmd_input_chunk_get_tokens_text(c, &n);
                sg.toks.assign(tt, tt + n);
                sg.n = static_cast<int>(n);
                toks.insert(toks.end(), sg.toks.begin(), sg.toks.end());
            } else if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                const mtmd_image_tokens * im = mtmd_input_chunk_get_tokens_image(c);
                sg.image = true;
                sg.n = static_cast<int>(mtmd_input_chunk_get_n_tokens(c));
                // raster order: x wraps to 0 at the start of the second row
                sg.nx = sg.n;
                for (int k = 1; k < sg.n; ++k) {
                    if (mtmd_image_tokens_get_decoder_pos(im, 0, static_cast<size_t>(k)).x == 0) {
                        sg.nx = k;
                        break;
                    }
                }
                sg.ny = sg.n / sg.nx;
                if (sg.nx * sg.ny != sg.n || mtmd_input_chunk_get_n_pos(c) != std::max(sg.nx, sg.ny)) {
                    std::fprintf(stderr, "error: unexpected image token layout (%d tokens, nx %d)\n", sg.n, sg.nx);
                    return 1;
                }
                toks.insert(toks.end(), static_cast<size_t>(sg.n), static_cast<llama_token>(image_tok));
            } else {
                std::fprintf(stderr, "error: unsupported chunk type\n");
                return 1;
            }
            segs.push_back(std::move(sg));
        }
        if (a.vit_dump) {
            vs.dir = out_dir / "vit";
            fs::create_directories(vs.dir, ec);
            for (const char * g : { "patch_bias", "inp_pos_emb" }) vs.wanted.insert(g);
            for (int il = 0; il < 64; ++il) {
                const std::string sfx = "-" + std::to_string(il);
                vs.wanted.insert("layer_out" + sfx);
                if (il == 0 || il == 13) {
                    for (const char * p : { "ln1", "Qcur", "Kcur", "Vcur", "Qcur_rope", "Kcur_rope", "kqv_out", "attn_out", "ffn_inp",
                                            "ffn_inp_normed", "ffn_up", "ffn_up_b", "ffn_gelu", "ffn_out" }) {
                        vs.wanted.insert(p + sfx);
                    }
                }
            }
        }
    } else {
        toks = tokenize(e, text);
        Segment sg;
        sg.toks = toks;
        sg.n = static_cast<int>(toks.size());
        segs.push_back(std::move(sg));
    }
    if (toks.empty()) {
        std::fprintf(stderr, "error: tokenization failed\n");
        return 1;
    }
    const int n_prompt = static_cast<int>(toks.size());
    if (n_prompt + a.n_gen > a.n_ctx) {
        std::fprintf(stderr, "error: prompt %d + n_gen %d > n_ctx %d\n", n_prompt, a.n_gen, a.n_ctx);
        return 1;
    }
    reset_memory(e);

    // prefill: capture only on the final ubatch (n_batch == n_ubatch, so one call = one ubatch)
    double t0 = now_ms();
    int n_image = 0;
    for (size_t si = 0; si < segs.size(); ++si) {
        Segment & sg = segs[si];
        if (sg.image) {
            const double te = now_ms();
            vs.enabled = a.vit_dump;
            const int32_t rc = mtmd_encode_chunk(mctx, sg.chunk);
            vs.enabled = false;
            if (rc != 0 || !vs.error.empty()) {
                std::fprintf(stderr, "error: mtmd_encode_chunk failed (%d) %s\n", rc, vs.error.c_str());
                return 1;
            }
            sg.encode_ms = now_ms() - te;
            float * embd = mtmd_get_output_embd(mctx);
            const size_t n_embd = static_cast<size_t>(llama_model_n_embd_inp(e.model));
            sg.embd_file = "image_" + std::to_string(n_image) + ".embd.bin";
            {
                std::ofstream f(out_dir / sg.embd_file, std::ios::binary);
                f.write(reinterpret_cast<const char *>(embd), static_cast<std::streamsize>(static_cast<size_t>(sg.n) * n_embd * sizeof(float)));
                if (!f) {
                    std::fprintf(stderr, "error: cannot write %s\n", sg.embd_file.c_str());
                    return 1;
                }
            }
            // the trunk's intermediates of the image batch, when it is one ubatch
            st.capture = sg.n <= a.n_batch;
            st.step = "image_" + std::to_string(n_image);
            st.ubatch_tokens = sg.n;
            st.occ.clear();
            fs::create_directories(out_dir / st.step, ec);
            llama_pos new_past = e.n_past;
            const int32_t rd = mtmd_helper_decode_image_chunk(mctx, e.ctx, sg.chunk, embd, e.n_past, 0, a.n_batch, &new_past, nullptr, nullptr);
            st.capture = false;
            if (rd != 0 || !st.error.empty()) {
                std::fprintf(stderr, "error: decoding the image chunk failed (%d) %s\n", rd, st.error.c_str());
                return 1;
            }
            e.n_past = new_past;
            ++n_image;
            continue;
        }
        for (int off = 0; off < sg.n; off += a.n_batch) {
            const int n = std::min(a.n_batch, sg.n - off);
            const bool last = si + 1 == segs.size() && off + n >= sg.n;
            st.capture = last;
            st.step = "prefill_last";
            st.ubatch_tokens = n;
            st.occ.clear();
            if (!run_batch(e, sg.toks.data() + off, n, false) || !st.error.empty()) {
                std::fprintf(stderr, "error: prefill failed %s\n", st.error.c_str());
                return 1;
            }
        }
    }
    st.capture = false;
    const double prefill_ms = now_ms() - t0;
    const auto prefill_top = topn_last(e, 32);

    std::vector<llama_token> gen;
    gen.push_back(argmax_last(e));
    std::vector<std::pair<int, float>> decode0_top;
    bool stopped_eog = false;
    double decode_ms = 0.0, decode_ms_uncaptured = 0.0;
    int decode_steps = 0, decode_steps_uncaptured = 0;
    while (static_cast<int>(gen.size()) < a.n_gen) {
        const llama_token tok = gen.back();
        if (!a.ignore_eos && llama_vocab_is_eog(e.vocab, tok)) {
            stopped_eog = true;
            break;
        }
        const bool cap = decode_steps == 0;
        st.capture = cap;
        st.step = "decode_0";
        st.ubatch_tokens = 1;
        st.occ.clear();
        const double ts = now_ms();
        llama_token in = tok;
        if (!run_batch(e, &in, 1, false) || !st.error.empty()) {
            std::fprintf(stderr, "error: decode failed %s\n", st.error.c_str());
            return 1;
        }
        const llama_token next = argmax_last(e);
        const double dt = now_ms() - ts;
        decode_ms += dt;
        if (!cap) { decode_ms_uncaptured += dt; ++decode_steps_uncaptured; }
        if (cap) decode0_top = topn_last(e, 32);
        st.capture = false;
        ++decode_steps;
        gen.push_back(next);
    }

    std::string gen_text;
    for (llama_token t : gen) gen_text += piece(e, t);

    // write tensors
    std::string tensors_json = "[";
    size_t written = 0;
    for (const auto & ct : st.captured) {
        const fs::path rel = fs::path(ct.step) / (ct.name + ".bin");
        std::ofstream f(out_dir / rel, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "error: cannot write %s\n", (out_dir / rel).string().c_str());
            return 1;
        }
        f.write(reinterpret_cast<const char *>(ct.data.data()), static_cast<std::streamsize>(ct.data.size()));
        tensors_json += std::string(written ? ",\n  " : "\n  ") + "{\"step\":" + jstr(ct.step) + ",\"name\":" + jstr(ct.name) +
            ",\"src_name\":" + jstr(ct.src_name) + ",\"file\":" + jstr(rel.generic_string()) + ",\"dtype\":" + jstr(ct.dtype) +
            ",\"src_type\":" + jstr(ct.src_type) + ",\"ne\":" + ne_json(ct.ne) + ",\"src_ne\":" + ne_json(ct.src_ne) +
            ",\"token_dim\":" + std::to_string(ct.token_dim) +
            (ct.alias_of.empty() ? std::string() : ",\"alias_of\":" + jstr(ct.alias_of)) +
            ",\"n_elems\":" + std::to_string(ct.ne[0] * ct.ne[1] * ct.ne[2] * ct.ne[3]) + "}";
        ++written;
    }
    tensors_json += "\n]";

    // which requested names never appeared
    std::map<std::string, std::set<std::string>> seen;
    for (const auto & ct : st.captured) seen[ct.step].insert(ct.src_name);
    std::vector<std::string> missing;
    for (const char * step : { "prefill_last", "decode_0" }) {
        for (const auto & w : st.wanted) {
            if (!seen[step].count(w)) missing.push_back(std::string(step) + "/" + w);
        }
    }
    std::sort(missing.begin(), missing.end());

    const int n_gen_tokens = static_cast<int>(gen.size());
    const double tps = decode_steps_uncaptured ? decode_steps_uncaptured / (decode_ms_uncaptured / 1000.0) : std::nan("");

    std::string m = "{\n";
    m += "\"tool\":\"oracle_dumper\",\"mode\":\"oracle\",\n";
    m += "\"model\":" + jstr(a.model) + ",\n\"oracle_commit\":" + jstr(a.oracle_commit) + ",\n";
    m += "\"n_ctx\":" + std::to_string(a.n_ctx) + ",\"n_batch\":" + std::to_string(a.n_batch) + ",\"n_ubatch\":" + std::to_string(a.n_batch) +
         ",\"threads\":" + std::to_string(a.threads) + ",\"threads_batch\":" + std::to_string(a.threads_batch) +
         ",\"type_k\":\"q8_0\",\"type_v\":\"q8_0\",\"flash_attn\":true,\"sampling\":\"greedy\",\"dump_layers\":" + jstr(a.dump_layers) + ",\n";
    m += "\"prompt\":" + jstr(text) + ",\n";
    m += "\"prompt_tokens\":" + jarr_int(toks) + ",\n";
    if (vision) {
        m += "\"mmproj\":" + jstr(a.mmproj) + ",\"image\":" + jstr(a.image) + ",\"image_min_tokens\":" + std::to_string(a.image_min_tokens) +
             ",\"image_max_tokens\":" + std::to_string(a.image_max_tokens) + ",\n\"segments\":[";
        for (size_t i = 0; i < segs.size(); ++i) {
            const Segment & sg = segs[i];
            m += i ? ",\n  " : "\n  ";
            if (sg.image) {
                m += "{\"type\":\"image\",\"n\":" + std::to_string(sg.n) + ",\"nx\":" + std::to_string(sg.nx) + ",\"ny\":" + std::to_string(sg.ny) +
                     ",\"embd\":" + jstr(sg.embd_file) + ",\"encode_ms\":" + jnum(sg.encode_ms) + "}";
            } else {
                m += "{\"type\":\"text\",\"n\":" + std::to_string(sg.n) + "}";
            }
        }
        m += "\n],\n\"vit_tensors\":[" + vs.json + "\n],\n";
    }
    m += "\"n_gen\":" + std::to_string(a.n_gen) + ",\"stopped_eog\":" + (stopped_eog ? "true" : "false") + ",\n";
    m += "\"generated_tokens\":" + jarr_int(gen) + ",\n";
    m += "\"generated_text\":" + jstr(gen_text) + ",\n";
    m += "\"prefill_ms\":" + jnum(prefill_ms) + ",\"decode_ms\":" + jnum(decode_ms) + ",\"decode_steps\":" + std::to_string(decode_steps) +
         ",\"decode_ms_uncaptured\":" + jnum(decode_ms_uncaptured) + ",\"tok_per_s\":" + jnum(tps) +
         ",\"timing_note\":\"prefill_ms includes capture overhead on the last ubatch; tok_per_s excludes the captured decode_0 step\",\n";
    m += "\"prefill_last_top32\":" + top_json(prefill_top) + ",\n";
    m += "\"decode_0_top32\":" + top_json(decode0_top) + ",\n";
    m += "\"missing\":[";
    for (size_t i = 0; i < missing.size(); ++i) m += (i ? "," : "") + jstr(missing[i]);
    m += "],\n\"skipped_unsupported_dtype\":[";
    for (size_t i = 0; i < st.skipped.size(); ++i) m += (i ? "," : "") + jstr(st.skipped[i]);
    m += "],\n\"tensors\":" + tensors_json + "\n}\n";
    if (!write_text(out_dir / "manifest.json", m)) {
        std::fprintf(stderr, "error: cannot write manifest\n");
        return 1;
    }

    std::printf("\n=== oracle summary ===\n");
    std::printf("prompt_tokens=%d generated=%d%s\n", n_prompt, n_gen_tokens, stopped_eog ? " (eog)" : "");
    std::printf("generated_text: \"%s\"\n", json_escape(gen_text).c_str());
    std::printf("prefill_ms=%.1f decode_ms=%.1f (%d steps) tok/s(uncaptured)=%.2f\n", prefill_ms, decode_ms, decode_steps, tps);
    std::printf("captured tensors=%zu  missing(requested-but-absent)=%zu  skipped dtype=%zu\n", written, missing.size(), st.skipped.size());
    std::printf("wrote %s\n", (out_dir / "manifest.json").string().c_str());
    if (chunks) mtmd_input_chunks_free(chunks);
    if (bw.bitmap) mtmd_bitmap_free(bw.bitmap);
    if (mctx) mtmd_free(mctx);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    Args a;
    if (!parse_args(argc, argv, a)) {
        usage();
        return 1;
    }
    llama_log_set(log_cb, &a.verbose);
    mtmd_helper_log_set(log_cb, &a.verbose);
    llama_backend_init();
    const int rc = a.mode == "hotness" ? run_hotness(a) : run_oracle(a);
    llama_backend_free();
    return rc;
}
