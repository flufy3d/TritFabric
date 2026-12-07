// TritFabric — WP-1.5 standalone CLI (tritfabric.exe): no llama / ggml linkage.
//
//   tritfabric [--model <gguf>] (--prompt <str> | --prompt-file <path> | --tokens-file <json>)
//              [--n-ctx 8192] [--n-gen 64] [--threads 6] [--threads-prefill N] [--chunk 512]
//              [--spec-ngram [K]] [--spec-fixed] [--snapshot-save <path>] [--snapshot-load <path>]
//              [--profile] [--special] [--no-stop] [--priority high|normal] [--quiet]
//
// Flow: map the GGUF, build the tokenizer from its metadata, tokenize the prompt (or read token
// ids), optionally restore a TFSS prefix snapshot (the prompt, if any, is then appended after the
// snapshot's tokens), prefill, optionally save a snapshot, then greedy-decode n-gen tokens with
// B = 1 steps or zero-memory n-gram speculative decoding (K drafts -> B = K + 1 verify batches,
// bit-identical output). Every run reports tok/s together with bytes/token and peak RSS.
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "tritfabric/engine.hpp"
#include "tritfabric/json_lite.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/speculative.hpp"
#include "tritfabric/tokenizer.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif

// default --model, relative to the repository root; when absent there, the build-time absolute
// path of the same file is used (so the exe also runs from the build directory)
constexpr const char* kDefaultModel = "models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf";

using namespace tritfabric;
namespace fs = std::filesystem;

namespace {

struct Options {
    std::string model = kDefaultModel;
    std::string prompt;
    std::string prompt_file;
    std::string tokens_file;
    int n_ctx = 8192;
    int n_gen = 64;
    int threads = 6;
    int threads_prefill = 0;  // 0 = --threads
    int chunk = 512;
    int spec_k = 0;           // 0 = off
    bool spec_fixed = false;  // verify every draft (no cost-aware k selection)
    std::string snap_save;
    std::string snap_load;
    bool profile = false;
    bool qsa_overlap = false;
    bool host_for32 = true;
    bool fast_math = false;
    bool special = false;
    bool stop_at_eog = true;
    bool high_priority = false;
    bool quiet = false;
};

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

double peak_rss_mib() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
}

void usage() {
    std::fprintf(stderr,
                 "usage: tritfabric [--model <gguf>] (--prompt <str> | --prompt-file <path> | --tokens-file <json>)\n"
                 "                  [--n-ctx 8192] [--n-gen 64] [--threads 6] [--threads-prefill N] [--chunk 512]\n"
                 "                  [--spec-ngram [K=3]] [--spec-fixed] [--snapshot-save <path>] [--snapshot-load <path>]\n"
                 "                  [--profile] [--qsa-overlap] [--no-for32] [--fast-math] [--special] [--no-stop] [--priority high|normal] [--quiet]\n"
                 "  --tokens-file: a JSON array of token ids, or an object with \"prompt_tokens\" (oracle manifest)\n"
                 "  --spec-ngram:  zero-memory prompt/suffix n-gram drafts, K per B = K + 1 verify batch (output\n"
                 "                 identical to B = 1); k <= K is chosen per step from measured verify cost and\n"
                 "                 learned acceptance unless --spec-fixed (always verify the full K-token draft)\n"
                 "  --special:     parse control tokens (<|im_start|> ...) in the prompt text\n"
                 "  --no-stop:     do not stop at end-of-generation tokens\n");
}

bool parse_int(const char* s, int& out) {
    char* e = nullptr;
    const long v = std::strtol(s, &e, 10);
    if (!s[0] || *e) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--model" && (v = next())) o.model = v;
        else if (a == "--prompt" && (v = next())) o.prompt = v;
        else if (a == "--prompt-file" && (v = next())) o.prompt_file = v;
        else if (a == "--tokens-file" && (v = next())) o.tokens_file = v;
        else if (a == "--n-ctx" && (v = next())) { if (!parse_int(v, o.n_ctx)) return false; }
        else if (a == "--n-gen" && (v = next())) { if (!parse_int(v, o.n_gen)) return false; }
        else if (a == "--threads" && (v = next())) { if (!parse_int(v, o.threads)) return false; }
        else if (a == "--threads-prefill" && (v = next())) { if (!parse_int(v, o.threads_prefill)) return false; }
        else if (a == "--chunk" && (v = next())) { if (!parse_int(v, o.chunk)) return false; }
        else if (a == "--spec-ngram") {
            o.spec_k = 3;
            if (i + 1 < argc && parse_int(argv[i + 1], o.spec_k)) ++i;
        }
        else if (a == "--spec-fixed") o.spec_fixed = true;
        else if (a == "--snapshot-save" && (v = next())) o.snap_save = v;
        else if (a == "--snapshot-load" && (v = next())) o.snap_load = v;
        else if (a == "--profile") o.profile = true;
        else if (a == "--qsa-overlap") { o.qsa_overlap = true; o.profile = true; }
        else if (a == "--no-for32") o.host_for32 = false;
        else if (a == "--fast-math") o.fast_math = true;
        else if (a == "--special") o.special = true;
        else if (a == "--no-stop") o.stop_at_eog = false;
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--priority" && (v = next())) o.high_priority = std::string(v) == "high";
        else if (a == "-h" || a == "--help") return false;
        else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", a.c_str());
            return false;
        }
    }
    if (o.threads_prefill <= 0) o.threads_prefill = o.threads;
    if (o.n_ctx < 16 || o.n_ctx % 4 != 0 || o.n_gen < 0 || o.threads < 1 || o.chunk < 1 || o.spec_k < 0 || o.spec_k > 15) {
        std::fprintf(stderr, "invalid numeric option (n-ctx must be a multiple of 4, spec-ngram K in 1..15)\n");
        return false;
    }
    return true;
}

void print_profile(const char* what, const ProfileStats& p, int64_t n_tokens) {
    const double tot = p.total_ms();
    std::printf("\n  %s per-op QPC profile (%lld engine calls, %lld tokens processed, %.1f ms):\n", what,
                static_cast<long long>(p.n_steps), static_cast<long long>(p.n_tokens), tot);
    std::printf("    %-15s %10s %8s %7s %12s %8s\n", "op", "ms", "ms/tok", "share", "MB", "GB/s");
    const double per = n_tokens > 0 ? 1.0 / static_cast<double>(n_tokens) : 0.0;
    for (int i = 0; i < kProfOps; ++i) {
        const double ms = qpc_to_ms(p.ticks[i]);
        const double mb = static_cast<double>(p.bytes[i]) / 1e6;
        std::printf("    %-15s %10.2f %8.3f %6.1f%% %12.1f %8.2f\n", kProfOpNames[i], ms, ms * per,
                    tot > 0 ? 100.0 * ms / tot : 0.0, mb, ms > 0 ? mb / ms : 0.0);
    }
    std::printf("    %-15s %10.2f %8.3f %6.1f%%\n", "(gap)", p.gap_ms(), p.gap_ms() * per, tot > 0 ? 100.0 * p.gap_ms() / tot : 0.0);
    std::printf("    QSA: %llu selections, %llu pools scored, %llu rows attended, %llu Top-K replays\n",
                static_cast<unsigned long long>(p.qsa_selects), static_cast<unsigned long long>(p.qsa_pools_scored),
                static_cast<unsigned long long>(p.qsa_rows), static_cast<unsigned long long>(p.qsa_topk_fallbacks));
    if (p.track_qsa_overlap && p.qsa_jaccard_pairs > 0) {
        const double j_mean = p.qsa_jaccard_sum / static_cast<double>(p.qsa_jaccard_pairs);
        const double r16 = p.qsa_w16_uniq ? static_cast<double>(p.qsa_w16_refs) / static_cast<double>(p.qsa_w16_uniq) : 0.0;
        const double r32 = p.qsa_w32_uniq ? static_cast<double>(p.qsa_w32_refs) / static_cast<double>(p.qsa_w32_uniq) : 0.0;
        const double r64 = p.qsa_w64_uniq ? static_cast<double>(p.qsa_w64_refs) / static_cast<double>(p.qsa_w64_uniq) : 0.0;
        std::printf("    QSA pool overlap: adj-Jaccard %.3f (%llu pairs) | unique-pool reuse: W16 %.2fx, W32 %.2fx, W64 %.2fx\n",
                    j_mean, static_cast<unsigned long long>(p.qsa_jaccard_pairs), r16, r32, r64);
    }
}

int run(const Options& o) {
    if (o.high_priority) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetConsoleOutputCP(CP_UTF8);

    std::string model_path = o.model;
    if (model_path == kDefaultModel && !fs::exists(model_path)) model_path = TRITFABRIC_MODEL_GGUF;
    double t0 = now_ms();
    Qwen4Model model(model_path);
    const uint64_t model_hash = model_fingerprint(*model.gguf);
    Tokenizer tok(*model.gguf);
    const double load_ms = now_ms() - t0;

    // ---- prompt tokens
    std::vector<int32_t> prompt;
    if (!o.tokens_file.empty()) {
        const json::Value j = json::parse_file(o.tokens_file);
        const json::Value* arr = j.is_arr() ? &j : j.get("prompt_tokens");
        if (!arr || !arr->is_arr()) throw std::runtime_error("--tokens-file: expected an array or {\"prompt_tokens\": [...]}");
        prompt = arr->ints();
    } else if (!o.prompt_file.empty()) {
        prompt = tok.encode(json::read_file(o.prompt_file), o.special);
    } else if (!o.prompt.empty()) {
        prompt = tok.encode(o.prompt, o.special);
    }
    for (const int32_t t : prompt)
        if (t < 0 || t >= tok.n_vocab()) throw std::runtime_error("prompt token id out of range");
    if (prompt.empty() && o.snap_load.empty()) throw std::runtime_error("no prompt: use --prompt, --prompt-file, --tokens-file or --snapshot-load");

    EngineOptions eo;
    eo.max_ctx = o.n_ctx;
    eo.max_chunk = o.chunk;
    eo.max_logit_rows = 1;
    eo.max_verify = o.spec_k > 0 ? o.spec_k + 1 : 0;
    eo.n_threads = std::max(o.threads, o.threads_prefill);
    eo.host_for32 = o.host_for32;
    eo.fast_math = o.fast_math;
    t0 = now_ms();
    Qwen4Engine eng(model, eo);
    const double engine_ms = now_ms() - t0;
    std::printf("[tritfabric] model %s: mapped + tokenizer in %.0f ms (vocab %d, %zu eog ids), engine %.0f ms "
                "(state %.0f MiB incl. KV %.0f MiB, workspace %.0f MiB, for32 %.0f MiB), n_ctx %d, threads %d / prefill %d\n",
                model_path.c_str(), load_ms, tok.n_vocab(), tok.eog().size(), engine_ms,
                static_cast<double>(eng.state_bytes()) / 1048576.0, static_cast<double>(eng.state().kv_bytes()) / 1048576.0,
                static_cast<double>(eng.workspace_bytes()) / 1048576.0,
                static_cast<double>(eng.for32_bytes()) / 1048576.0, o.n_ctx, o.threads, o.threads_prefill);

    std::vector<float> last_logits;
    // ---- optional snapshot restore
    if (!o.snap_load.empty()) {
        SnapshotMeta meta;
        const SnapshotIoStats st = eng.state().load_snapshot(o.snap_load, model_hash, &meta);
        std::printf("[tritfabric] snapshot loaded: %s, %d tokens, %.1f MB in %.1f ms (%.2f GB/s)\n", o.snap_load.c_str(),
                    eng.n_past(), static_cast<double>(st.file_bytes) / 1e6, st.ms,
                    st.ms > 0 ? static_cast<double>(st.file_bytes) / 1e6 / st.ms : 0.0);
        last_logits = std::move(meta.logits);
        if (prompt.empty() && last_logits.empty()) throw std::runtime_error("snapshot holds no logits row and no prompt follows");
    }
    if (eng.n_past() + static_cast<int>(prompt.size()) + o.n_gen > o.n_ctx)
        throw std::runtime_error("context overflow: " + std::to_string(eng.n_past()) + " cached + " +
                                 std::to_string(prompt.size()) + " prompt + " + std::to_string(o.n_gen) +
                                 " generated tokens > --n-ctx " + std::to_string(o.n_ctx));

    // ---- prefill
    ProfileStats pprof;
    pprof.track_qsa_overlap = o.qsa_overlap;
    double prefill_ms = 0;
    if (!prompt.empty()) {
        eng.pool().set_active(o.threads_prefill);
        t0 = now_ms();
        const std::span<const float> lg = eng.forward(prompt, eng.n_past(), false, nullptr, &pprof);
        prefill_ms = now_ms() - t0;
        last_logits.assign(lg.begin(), lg.end());
        std::printf("[tritfabric] prefill: %zu tokens in %.1f ms = %.2f tok/s (%.2f GB/token touched)\n", prompt.size(),
                    prefill_ms, 1000.0 * static_cast<double>(prompt.size()) / prefill_ms,
                    static_cast<double>(pprof.total_bytes()) / 1e9 / static_cast<double>(prompt.size()));
        if (o.profile) print_profile("prefill", pprof, static_cast<int64_t>(prompt.size()));
    }
    if (!o.snap_save.empty()) {
        SnapshotMeta meta;
        meta.model_hash = model_hash;
        meta.logits = last_logits;
        meta.next_token = spec::argmax(last_logits);
        const SnapshotIoStats st = eng.state().save_snapshot(o.snap_save, meta);
        std::printf("[tritfabric] snapshot saved: %s, %d tokens, %.1f MB in %.1f ms (%.2f GB/s)\n", o.snap_save.c_str(),
                    eng.n_past(), static_cast<double>(st.file_bytes) / 1e6, st.ms,
                    st.ms > 0 ? static_cast<double>(st.file_bytes) / 1e6 / st.ms : 0.0);
    }

    // ---- decode
    if (o.n_gen == 0) return 0;
    eng.pool().set_active(o.threads);
    spec::NgramDrafter drafter(std::max(o.n_ctx, 64));
    drafter.push(std::span<const int32_t>(eng.state().tokens(), static_cast<size_t>(eng.n_past())));
    ProfileStats dprof;
    spec::GenOptions go;
    go.n_gen = o.n_gen;
    go.spec_k = o.spec_k;
    go.adaptive = !o.spec_fixed;
    go.stop_at_eog = o.stop_at_eog;
    go.eog = tok.eog();
    go.prof = &dprof;
    if (!o.quiet) {
        std::printf("\n");
        go.on_token = [&](int32_t t) {
            const std::string piece = tok.decode(t);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        };
    }
    const spec::GenResult r = spec::generate(eng, last_logits, &drafter, go);
    const double ntok = static_cast<double>(r.tokens.size());
    std::printf("\n\n[tritfabric] decode: %zu tokens in %.1f ms = %.2f tok/s, %.3f GB/token, peak RSS %.0f MiB%s\n",
                r.tokens.size(), r.ms, r.tok_per_s(), ntok > 0 ? static_cast<double>(dprof.total_bytes()) / 1e9 / ntok : 0.0,
                peak_rss_mib(), r.hit_eog ? " (stopped at EOG)" : "");
    if (o.spec_k > 0) {
        std::printf("[tritfabric] spec-ngram K=%d (B<=%d, %s): %d verify + %d B=1 steps, drafted %lld, accepted %lld "
                    "(acceptance %.1f%%), %.2f tokens/step, %.2f accepted drafts/verify, %d drafts skipped, %d rollbacks "
                    "(%.1f ms)\n",
                    o.spec_k, o.spec_k + 1, o.spec_fixed ? "fixed" : "cost-aware", r.steps_verify, r.steps_b1,
                    static_cast<long long>(r.drafted), static_cast<long long>(r.accepted), 100.0 * r.acceptance(),
                    r.tokens_per_step(), r.steps_verify ? static_cast<double>(r.accepted) / r.steps_verify : 0.0,
                    r.skipped_drafts, r.rollbacks, r.rollback_ms);
        std::printf("[tritfabric] accepted drafts per verify step m:");
        for (int m = 0; m <= o.spec_k; ++m) std::printf(" m=%d:%lld", m, static_cast<long long>(r.accept_hist[static_cast<size_t>(m)]));
        std::printf("\n[tritfabric] steps by batch size B (measured cost vs B=1):");
        for (int B = 1; B <= o.spec_k + 1; ++B)
            std::printf(" B=%d:%lld (%.2fx)", B, static_cast<long long>(r.steps_by_b[static_cast<size_t>(B)]),
                        r.cost_ratio[static_cast<size_t>(B)]);
        std::printf("\n");
    }
    if (o.profile) print_profile("decode", dprof, static_cast<int64_t>(r.tokens.size()));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, o)) {
        usage();
        return 2;
    }
    try {
        return run(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tritfabric: error: %s\n", e.what());
        return 1;
    }
}
