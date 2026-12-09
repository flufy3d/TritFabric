// TritFabric — WP-1.5 standalone CLI (tritfabric.exe): no llama / ggml linkage.
//
//   tritfabric [--model <gguf>] (--prompt <str> | --prompt-file <path> | --tokens-file <json>)
//              [--n-ctx 8192] [--n-gen 64] [--threads 6] [--threads-prefill N] [--chunk 512]
//              [--spec-ngram [K]] [--spec-fixed] [--snapshot-save <path>] [--snapshot-load <path>]
//              [--append-prompt-file <path>]
//              [--profile] [--special] [--no-stop] [--priority high|normal] [--quiet]
//              [--trace-out <file>] [--trace-ref <file>] [--fpga | --fpga-mock ...]
//
// Flow: map the GGUF, build the tokenizer from its metadata, tokenize the prompt (or read token
// ids), optionally restore a TFSS prefix snapshot (the prompt, if any, is then appended after the
// snapshot's tokens), prefill, optionally save a snapshot, optionally prefill a second segment
// (--append-prompt-file, a separate forward() call after the snapshot point), then greedy-decode
// n-gen tokens with B = 1 steps or zero-memory n-gram speculative decoding (K drafts -> B = K + 1
// verify batches, bit-identical output). Every run reports tok/s together with bytes/token and peak RSS.
//
// M6 (WP-4.0): `--prompt-file P --snapshot-save S --append-prompt-file Q` runs exactly the forward() calls of
// `--prompt-file P --snapshot-save S` followed, in a new process, by `--snapshot-load S --prompt-file Q`, so the
// two traces (--trace-out / --trace-ref) prove that answering from a restored snapshot is bit-identical to
// continuing directly.
//
// WP-3.1b: --fpga (live FPGA 1768) / --fpga-mock run the same flow on the heterogeneous engine
// (trunk / lm_head row split + Hit/Miss MoE, fpga_session.hpp); the DDR4 map comes from
// --fpga-images DIR (pre-packed, skipped when already resident) or live packing. FPGA telemetry
// (fpga_wait, pcie_sync, device busy, descriptors, hot-expert share, PCIe / DDR4 bytes, die
// temperature start / peak / end) is printed for prefill and decode. --trace-out writes the emitted
// tokens + every logits row (first step = the prefill / snapshot row); --trace-ref compares this run
// against such a trace (greedy agreement, per-row rel L2 / max |d| / bit-identical rows).
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tritfabric/engine.hpp"
#include "tritfabric/xbyak_trunk.hpp"
#include "tritfabric/fpga_session.hpp"
#include "tritfabric/json_lite.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/speculative.hpp"
#include "tritfabric/tokenizer.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_ORACLE_ROOT
#define TRITFABRIC_ORACLE_ROOT "runs/oracle"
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
    std::string append_file;  // M6: second prompt segment, prefilled after --snapshot-save
    bool profile = false;
    bool qsa_overlap = false;
    bool host_for32 = true;
    bool fast_math = false;
    bool special = false;
    bool stop_at_eog = true;
    bool high_priority = false;
    bool quiet = false;
    std::string trace_out;  // WP-3.1b parity traces
    std::string trace_ref;
    bool trace_strict = false;  // M6: exit code 3 unless the run equals --trace-ref token for token and row for row
    bool prefault_experts = false;  // map every routed-expert page before decoding (fresh-process soft faults)
    bool ppl = false;               // WP-3.1b teacher-forced quality evaluation over the prompt
    int ppl_max = 0;                // evaluate at most this many prompt tokens (0 = all)
    std::string ppl_out, ppl_ref;
    int prefill_mb = 0;       // WP-3.3: 0 auto / 1 off / 2 on (EngineOptions::prefill_mb)
    int prefill_mb_min = 128;
    int prefill_gemm = -1;    // WP-3.3 xjit::trunk::Options (-1 = default)
    int tb_group = -1;
    int tb_kc = -1;
    fpga::FpgaCliOptions fpga;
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

// M6: peak working set (resident pages: private + mapped GGUF pages) and peak private commit (KV / state, workspace,
// pinned FPGA buffers, RAM trunk images; the read-only GGUF mapping is never commit-charged)
void print_memory(const Qwen4Engine& eng) {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    std::printf("[tritfabric] memory: peak working set %.0f MiB, peak private commit %.0f MiB (state %.0f MiB incl. full Q8 KV "
                "%.0f MiB at n_ctx %d, workspace %.0f MiB, host FOR-32 %.0f MiB)\n",
                static_cast<double>(pmc.PeakWorkingSetSize) / 1048576.0, static_cast<double>(pmc.PeakPagefileUsage) / 1048576.0,
                static_cast<double>(eng.state_bytes()) / 1048576.0, static_cast<double>(eng.state().kv_bytes()) / 1048576.0,
                eng.options().max_ctx, static_cast<double>(eng.workspace_bytes()) / 1048576.0,
                static_cast<double>(eng.for32_bytes()) / 1048576.0);
}

void usage() {
    std::fprintf(stderr,
                 "usage: tritfabric [--model <gguf>] (--prompt <str> | --prompt-file <path> | --tokens-file <json>)\n"
                 "                  [--n-ctx 8192] [--n-gen 64] [--threads 6] [--threads-prefill N] [--chunk 512]\n"
                 "                  [--spec-ngram [K=3]] [--spec-fixed] [--snapshot-save <path>] [--snapshot-load <path>]\n"
                 "                  [--append-prompt-file <path>]\n"
                 "                  [--profile] [--qsa-overlap] [--no-for32] [--fast-math] [--special] [--no-stop] [--priority high|normal] [--quiet]\n"
                 "                  [--trace-out <file>] [--trace-ref <file>] [--prefault-experts] [--fpga | --fpga-mock | --fpga-mock-dsp ...]\n"
                 "                  [--prefill-mb 0|1|2] [--prefill-mb-min N] [--prefill-gemm 0|1] [--tb-group N] [--tb-kc N]\n"
                 "  --tokens-file: a JSON array of token ids, or an object with \"prompt_tokens\" (oracle manifest)\n"
                 "  --spec-ngram:  zero-memory prompt/suffix n-gram drafts, K per B = K + 1 verify batch (output\n"
                 "                 identical to B = 1); k <= K is chosen per step from measured verify cost and\n"
                 "                 learned acceptance unless --spec-fixed (always verify the full K-token draft)\n"
                 "  --append-prompt-file: after the prompt's prefill and --snapshot-save, prefill this text as a second, separate\n"
                 "                 segment (the forward() calls of a new process running --snapshot-load <snapshot> --prompt-file <it>),\n"
                 "                 then decode; compare the two runs with --trace-out / --trace-ref (M6 snapshot bit-identity)\n"
                 "  --special:     parse control tokens (<|im_start|> ...) in the prompt text\n"
                 "  --no-stop:     do not stop at end-of-generation tokens\n"
                 "  --trace-out:   write the emitted tokens and every logits row (binary TFTRACE1)\n"
                 "  --trace-ref:   compare tokens / logits rows with a TFTRACE1 file (greedy agreement, rel L2, bit-identical rows)\n"
                 "  --trace-strict: with --trace-ref, exit with code 3 unless every token and every logits row is bit-identical\n"
                 "  --prefault-experts: touch every page of the 120 routed-expert tensors (6.56 GiB) once at startup, so the\n"
                 "                 decode never takes first-touch soft faults on the mapped weights (a fresh process otherwise pays\n"
                 "                 ~0.1 ms per first-used expert)\n"
                 "  --ppl [--ppl-max N] [--ppl-out <file>] [--ppl-ref <file>]: teacher-forced evaluation of the prompt instead of\n"
                 "                 generation (chunks of --chunk with every logits row): per position the NLL of the next prompt\n"
                 "                 token and the argmax; --ppl-ref pairs the positions with another run (mean dNLL +- 95%% CI,\n"
                 "                 argmax agreement)\n"
                 "  --prefill-mb:  WP-3.3 interleaved micro-batch prefill (Host || FPGA): 0 = auto (on with a device backend\n"
                 "                 whose map keeps the HC / router / shared-expert stages host-only, i.e. the ADR 0007 prefill\n"
                 "                 map), 1 = off (serial layer order), 2 = on with any device backend; chunks of at least\n"
                 "                 --prefill-mb-min tokens (128) run layers 0..38 as two interleaved micro-batches (bit-identical)\n"
                 "  --prefill-gemm 0|1, --tb-group N, --tb-kc N: WP-3.3 batched BF16 / F32 GEMM kernels (1 = 2 x 6 tiles,\n"
                 "                 default; 0 = WP-1.3c 4 x 3), token tiles per weight pass (2) and k block (512); same results\n");
    std::fprintf(stderr, "%s", fpga::fpga_options_usage());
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
        try {
            if (fpga::parse_fpga_option(argc, argv, i, o.fpga)) continue;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return false;
        }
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
        else if (a == "--append-prompt-file" && (v = next())) o.append_file = v;
        else if (a == "--profile") o.profile = true;
        else if (a == "--qsa-overlap") { o.qsa_overlap = true; o.profile = true; }
        else if (a == "--no-for32") o.host_for32 = false;
        else if (a == "--fast-math") o.fast_math = true;
        else if (a == "--special") o.special = true;
        else if (a == "--no-stop") o.stop_at_eog = false;
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--priority" && (v = next())) o.high_priority = std::string(v) == "high";
        else if (a == "--trace-out" && (v = next())) o.trace_out = v;
        else if (a == "--trace-ref" && (v = next())) o.trace_ref = v;
        else if (a == "--trace-strict") o.trace_strict = true;
        else if (a == "--prefault-experts") o.prefault_experts = true;
        else if (a == "--ppl") o.ppl = true;
        else if (a == "--ppl-max" && (v = next())) { if (!parse_int(v, o.ppl_max)) return false; }
        else if (a == "--ppl-out" && (v = next())) o.ppl_out = v;
        else if (a == "--ppl-ref" && (v = next())) o.ppl_ref = v;
        else if (a == "--prefill-mb" && (v = next())) { if (!parse_int(v, o.prefill_mb) || o.prefill_mb < 0 || o.prefill_mb > 2) return false; }
        else if (a == "--prefill-mb-min" && (v = next())) { if (!parse_int(v, o.prefill_mb_min)) return false; }
        else if (a == "--prefill-gemm" && (v = next())) { if (!parse_int(v, o.prefill_gemm)) return false; }
        else if (a == "--tb-group" && (v = next())) { if (!parse_int(v, o.tb_group)) return false; }
        else if (a == "--tb-kc" && (v = next())) { if (!parse_int(v, o.tb_kc)) return false; }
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
    if (o.fpga.any_given && !o.fpga.active()) {
        std::fprintf(stderr, "--fpga-* options need --fpga (live board) or --fpga-mock\n");
        return false;
    }
    if (!o.append_file.empty() && o.ppl) {
        std::fprintf(stderr, "--append-prompt-file cannot be combined with --ppl\n");
        return false;
    }
    if (o.trace_strict && o.trace_ref.empty()) {
        std::fprintf(stderr, "--trace-strict needs --trace-ref\n");
        return false;
    }
    return true;
}

void print_profile(const char* what, const ProfileStats& p, int64_t n_tokens, double clk_hz) {
    const double tot = p.total_ms();
    std::printf("\n  %s per-op QPC profile (%lld engine calls, %lld tokens processed, %.1f ms):\n", what,
                static_cast<long long>(p.n_steps), static_cast<long long>(p.n_tokens), tot);
    const bool acc = ProfileStats::sum_of(p.acc_descs) > 0;
    std::printf("    %-15s %10s %8s %7s %12s %8s", "op", "ms", "ms/tok", "share", "MB", "GB/s");
    if (acc) std::printf(" %10s %10s %10s %9s %10s", "fpga_wait", "pcie_sync", "dev_busy", "desc", "dev MB");
    std::printf("\n");
    const double per = n_tokens > 0 ? 1.0 / static_cast<double>(n_tokens) : 0.0;
    for (int i = 0; i < kProfOps; ++i) {
        const double ms = qpc_to_ms(p.ticks[i]);
        const double mb = static_cast<double>(p.bytes[i]) / 1e6;
        std::printf("    %-15s %10.2f %8.3f %6.1f%% %12.1f %8.2f", kProfOpNames[i], ms, ms * per,
                    tot > 0 ? 100.0 * ms / tot : 0.0, mb, ms > 0 ? mb / ms : 0.0);
        if (acc)
            std::printf(" %10.2f %10.2f %10.2f %9llu %10.1f", qpc_to_ms(p.acc_wait_ticks[i]), qpc_to_ms(p.acc_link_ticks[i]),
                        clk_hz > 0 ? static_cast<double>(p.acc_cycles[i]) / clk_hz * 1e3 : 0.0,
                        static_cast<unsigned long long>(p.acc_descs[i]), static_cast<double>(p.acc_ddr_bytes[i]) / 1e6);
        std::printf("\n");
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

// ---- WP-3.1b parity traces (TFTRACE1) ------------------------------------------------------------
struct Trace {
    std::vector<int32_t> tokens;
    std::vector<float> logits;  // rows of N_VOCAB: row k is the distribution token k was chosen from
    size_t rows() const { return logits.size() / static_cast<size_t>(cfg::N_VOCAB); }
    const float* row(size_t k) const { return logits.data() + k * static_cast<size_t>(cfg::N_VOCAB); }
};

void write_trace(const std::string& path, const Trace& t) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint32_t hdr[4] = {static_cast<uint32_t>(cfg::N_VOCAB), static_cast<uint32_t>(t.tokens.size()), static_cast<uint32_t>(t.rows()), 0};
    std::fwrite("TFTRACE1", 1, 8, f);
    std::fwrite(hdr, sizeof(hdr), 1, f);
    if (!t.tokens.empty()) std::fwrite(t.tokens.data(), sizeof(int32_t), t.tokens.size(), f);
    if (!t.logits.empty()) std::fwrite(t.logits.data(), sizeof(float), t.logits.size(), f);
    std::fclose(f);
}

Trace read_trace(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    char magic[8];
    uint32_t hdr[4];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "TFTRACE1", 8) != 0 || std::fread(hdr, sizeof(hdr), 1, f) != 1 ||
        hdr[0] != static_cast<uint32_t>(cfg::N_VOCAB)) {
        std::fclose(f);
        throw std::runtime_error(path + " is not a TFTRACE1 file of this model");
    }
    Trace t;
    t.tokens.resize(hdr[1]);
    t.logits.resize(static_cast<size_t>(hdr[2]) * cfg::N_VOCAB);
    const bool ok = (t.tokens.empty() || std::fread(t.tokens.data(), sizeof(int32_t), t.tokens.size(), f) == t.tokens.size()) &&
                    (t.logits.empty() || std::fread(t.logits.data(), sizeof(float), t.logits.size(), f) == t.logits.size());
    std::fclose(f);
    if (!ok) throw std::runtime_error(path + " is truncated");
    return t;
}

// Returns true when the run equals the reference exactly: the same tokens and every logits row bit-identical.
bool compare_trace(const Trace& run, const Trace& ref, const std::string& ref_path) {
    const size_t nt = std::min(run.tokens.size(), ref.tokens.size());
    size_t prefix = 0, equal = 0;
    while (prefix < nt && run.tokens[prefix] == ref.tokens[prefix]) ++prefix;
    for (size_t k = 0; k < nt; ++k) equal += run.tokens[k] == ref.tokens[k];
    // rows 0 .. prefix share the same token history (row k picks token k)
    const size_t nr = std::min({run.rows(), ref.rows(), prefix + 1});
    double first = -1, worst = 0, sum = 0, worst_abs = 0;
    size_t bit_rows = 0, argmax_eq = 0;
    std::vector<double> rels;
    for (size_t k = 0; k < nr; ++k) {
        const float* a = run.row(k);
        const float* b = ref.row(k);
        double num = 0, den = 0, mx = 0;
        bool bit = true;
        for (int i = 0; i < cfg::N_VOCAB; ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            mx = std::max(mx, std::fabs(d));
            bit = bit && std::memcmp(&a[i], &b[i], 4) == 0;
        }
        const double rel = std::sqrt(num / std::max(den, 1e-300));
        if (k == 0) first = rel;
        worst = std::max(worst, rel);
        worst_abs = std::max(worst_abs, mx);
        sum += rel;
        rels.push_back(rel);
        bit_rows += bit;
        argmax_eq += spec::argmax(std::span<const float>(a, cfg::N_VOCAB)) == spec::argmax(std::span<const float>(b, cfg::N_VOCAB));
    }
    std::sort(rels.begin(), rels.end());
    std::printf("[trace] vs %s: greedy tokens %zu / %zu identical (common prefix %zu%s), logits rows compared %zu: bit-identical %zu, "
                "argmax equal %zu, rel L2 first step %.3e, median %.3e, max %.3e (mean %.3e), max |d| %.4g\n",
                ref_path.c_str(), equal, nt, prefix, prefix == nt ? ", no divergence" : "", nr, bit_rows, argmax_eq, first,
                rels.empty() ? 0.0 : rels[rels.size() / 2], worst, nr ? sum / static_cast<double>(nr) : 0.0, worst_abs);
    if (prefix < nt && prefix < ref.rows() && prefix < run.rows()) {
        // the reference's top-2 margin at the divergence row (a near-tie flips under tiny numeric drift)
        const float* b = ref.row(prefix);
        const float* a = run.row(prefix);
        int i1 = 0, i2 = -1;
        for (int i = 1; i < cfg::N_VOCAB; ++i) {
            if (b[i] > b[i1]) {
                i2 = i1;
                i1 = i;
            } else if (i2 < 0 || b[i] > b[i2]) {
                i2 = i;
            }
        }
        std::printf("[trace]   first divergence at token %zu: run %d vs ref %d; ref top-2 %d (%.5f) / %d (%.5f), margin %.5f; run logits of "
                    "those: %.5f / %.5f\n",
                    prefix, run.tokens[prefix], ref.tokens[prefix], i1, b[i1], i2, b[i2], b[i1] - b[i2], a[i1], a[i2]);
    }
    const bool identical = run.tokens == ref.tokens && run.rows() == ref.rows() && bit_rows == run.rows();
    std::printf("[trace] verdict: %s (%zu tokens, %zu / %zu logits rows bit-identical)\n", identical ? "BIT-IDENTICAL" : "DIFFERS",
                run.tokens.size(), bit_rows, run.rows());
    return identical;
}

// ---- WP-3.1b teacher-forced evaluation records (TFPPL1: u32 n, then n x {f64 nll, i32 argmax}) -----------
struct PplRec {
    std::vector<double> nll;
    std::vector<int32_t> argmax;
};

void write_ppl(const std::string& path, const PplRec& r) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint32_t n = static_cast<uint32_t>(r.nll.size());
    std::fwrite("TFPPL1\0\0", 1, 8, f);
    std::fwrite(&n, 4, 1, f);
    std::fwrite(r.nll.data(), sizeof(double), n, f);
    std::fwrite(r.argmax.data(), sizeof(int32_t), n, f);
    std::fclose(f);
}

PplRec read_ppl(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    char magic[8];
    uint32_t n = 0;
    PplRec r;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "TFPPL1", 6) == 0 && std::fread(&n, 4, 1, f) == 1;
    if (ok) {
        r.nll.resize(n);
        r.argmax.resize(n);
        ok = std::fread(r.nll.data(), sizeof(double), n, f) == n && std::fread(r.argmax.data(), sizeof(int32_t), n, f) == n;
    }
    std::fclose(f);
    if (!ok) throw std::runtime_error(path + " is not a TFPPL1 file");
    return r;
}

// Touches one byte per 4 KiB page of every routed-expert tensor on the pool (maps the file pages into the
// working set; reads them from disk if they are not in the OS file cache). Returns {bytes, ms}.
std::pair<uint64_t, double> prefault_experts(const Qwen4Model& m, ThreadPool& pool) {
    struct Piece {
        const volatile uint8_t* p;
        size_t n;
    };
    std::vector<Piece> pieces;
    uint64_t total = 0;
    for (const LayerWeights& lw : m.w.layers)
        for (const TensorView* t : {lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps}) {
            if (!t) continue;
            const auto* base = static_cast<const volatile uint8_t*>(t->data);
            for (size_t off = 0; off < t->nbytes; off += size_t{4} << 20)
                pieces.push_back(Piece{base + off, std::min<size_t>(size_t{4} << 20, t->nbytes - off)});
            total += t->nbytes;
        }
    const double t0 = now_ms();
    std::vector<uint64_t> sink(static_cast<size_t>(pool.n_threads()) * 8, 0);
    pool.parallel_for(static_cast<int64_t>(pieces.size()), [&](int64_t b, int64_t e, int tid) {
        uint64_t s = 0;
        for (int64_t i = b; i < e; ++i)
            for (size_t off = 0; off < pieces[static_cast<size_t>(i)].n; off += 4096) s += pieces[static_cast<size_t>(i)].p[off];
        sink[static_cast<size_t>(tid) * 8] += s;
    });
    return {total, now_ms() - t0};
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
    // M6: the second segment, prefilled by its own forward() call after the snapshot point
    std::vector<int32_t> appended;
    if (!o.append_file.empty()) {
        appended = tok.encode(json::read_file(o.append_file), o.special);
        if (appended.empty()) throw std::runtime_error("--append-prompt-file: " + o.append_file + " encodes to no tokens");
    }

    // ---- WP-3.1b FPGA session (declared before the engine: it must outlive it)
    std::unique_ptr<fpga::FpgaSession> fsess;
    if (o.fpga.active()) {
        const double tf = now_ms();
        const fs::path hot = o.fpga.hotness.empty() ? fpga::default_hotness_path(TRITFABRIC_ORACLE_ROOT) : o.fpga.hotness;
        fpga::FpgaCliOptions fo = o.fpga;
        fo.fast_math = o.fast_math;  // selects the measured prefill-map defaults of this numerics mode
        fsess = std::make_unique<fpga::FpgaSession>(fo, model, model_path, hot, std::max(o.threads, o.threads_prefill));
        std::printf("[tritfabric] FPGA ready in %.0f ms: %s\n", now_ms() - tf, fsess->describe().c_str());
        std::fflush(stdout);
    }
    const double clk = fsess ? fsess->clk_hz() : 0.0;

    if (o.prefill_gemm >= 0 || o.tb_group > 0 || o.tb_kc > 0) {  // WP-3.3 kernel options (before any kernel runs)
        xjit::trunk::Options to = xjit::trunk::options();
        if (o.prefill_gemm >= 0) to.prefill_gemm = o.prefill_gemm;
        if (o.tb_group > 0) to.tb_group = o.tb_group;
        if (o.tb_kc > 0) to.tb_kc = o.tb_kc;
        xjit::trunk::set_options(to);
    }
    EngineOptions eo;
    eo.max_ctx = o.n_ctx;
    eo.max_chunk = o.chunk;
    eo.prefill_mb = o.prefill_mb;
    eo.prefill_mb_min = o.prefill_mb_min;
    eo.max_logit_rows = o.ppl ? o.chunk : 1;
    eo.max_verify = o.spec_k > 0 ? o.spec_k + 1 : 0;
    eo.n_threads = std::max(o.threads, o.threads_prefill);
    eo.host_for32 = o.host_for32;
    eo.fast_math = o.fast_math;
    eo.accel = fsess ? fsess->accel() : nullptr;
    t0 = now_ms();
    Qwen4Engine eng(model, eo);
    const double engine_ms = now_ms() - t0;
    std::printf("[tritfabric] model %s: mapped + tokenizer in %.0f ms (vocab %d, %zu eog ids), engine %.0f ms "
                "(state %.0f MiB incl. KV %.0f MiB, workspace %.0f MiB, for32 %.0f MiB), n_ctx %d, threads %d / prefill %d%s\n",
                model_path.c_str(), load_ms, tok.n_vocab(), tok.eog().size(), engine_ms,
                static_cast<double>(eng.state_bytes()) / 1048576.0, static_cast<double>(eng.state().kv_bytes()) / 1048576.0,
                static_cast<double>(eng.workspace_bytes()) / 1048576.0,
                static_cast<double>(eng.for32_bytes()) / 1048576.0, o.n_ctx, o.threads, o.threads_prefill,
                fsess ? (", FPGA device rows of " + std::to_string(fsess->backend().device_matrices()) + " matrices").c_str() : "");

    if (o.prefault_experts) {
        const auto pf = prefault_experts(model, eng.pool());
        std::printf("[tritfabric] prefaulted %.2f GiB of routed-expert pages in %.0f ms\n", static_cast<double>(pf.first) / (1ull << 30), pf.second);
    }
    if (fsess) fsess->backend().set_pool(&eng.pool());
    // WP-3.2 (ADR 0007): long prefills run on the prefill map; the switch back happens before anything else
    const auto phase_switch = [&](bool to_prefill) -> double {
        if (!fsess) return 0.0;
        const double ts = now_ms();
        fsess->enter(to_prefill ? fpga::FpgaSession::Phase::Prefill : fpga::FpgaSession::Phase::Decode, eng);
        return now_ms() - ts;
    };

    // ---- WP-3.1b teacher-forced evaluation (replaces prefill + decode)
    if (o.ppl) {
        if (prompt.size() < 2) throw std::runtime_error("--ppl needs a prompt of at least 2 tokens");
        const size_t n = o.ppl_max > 0 ? std::min(prompt.size(), static_cast<size_t>(o.ppl_max)) : prompt.size();
        if (static_cast<int>(n) > o.n_ctx) throw std::runtime_error("--ppl: prompt longer than --n-ctx");
        eng.pool().set_active(o.threads_prefill);
        PplRec rec;
        rec.nll.resize(n - 1);
        rec.argmax.resize(n - 1);
        ProfileStats pp;
        const bool pf_map = fsess && fsess->want_prefill(static_cast<int64_t>(n));
        const double sw_in_ms = pf_map ? phase_switch(true) : 0.0;
        fpga::FpgaWindow w0;
        if (fsess) {
            fsess->backend().set_profile(&pp);
            w0 = fsess->window();
        }
        if (fsess) fsess->start_temp_sampler();
        const double tp0 = now_ms();
        double fwd_ms = 0;
        for (size_t done = 0; done < n;) {
            const size_t T = std::min(static_cast<size_t>(o.chunk), n - done);
            const double tf0 = now_ms();
            const std::span<const float> lg =
                eng.forward(std::span<const int32_t>(prompt.data() + done, T), static_cast<int32_t>(done), true, nullptr, &pp);
            fwd_ms += now_ms() - tf0;
            eng.pool().parallel_for(static_cast<int64_t>(T), [&](int64_t b, int64_t e, int) {
                for (int64_t r = b; r < e; ++r) {
                    const size_t p = done + static_cast<size_t>(r);
                    if (p + 1 >= n) continue;
                    const float* row = lg.data() + static_cast<size_t>(r) * cfg::N_VOCAB;
                    int best = 0;
                    for (int i = 1; i < cfg::N_VOCAB; ++i)
                        if (row[i] > row[best]) best = i;
                    double s = 0;
                    for (int i = 0; i < cfg::N_VOCAB; ++i) s += std::exp(static_cast<double>(row[i]) - static_cast<double>(row[best]));
                    rec.nll[p] = static_cast<double>(row[best]) + std::log(s) - static_cast<double>(row[prompt[p + 1]]);
                    rec.argmax[p] = best;
                }
            });
            done += T;
        }
        const double total_ms = now_ms() - tp0;
        if (fsess) fsess->stop_temp_sampler();
        double sum = 0;
        size_t hit = 0;
        for (size_t p = 0; p + 1 < n; ++p) {
            sum += rec.nll[p];
            hit += rec.argmax[p] == prompt[p + 1];
        }
        const double mean = sum / static_cast<double>(n - 1);
        std::printf("[ppl] %zu tokens (%zu predictions) in chunks of %d: mean NLL %.6f nats, PPL %.4f, argmax == next token %.2f%%; "
                    "forward %.1f ms (%.2f tok/s), total %.1f ms\n",
                    n, n - 1, o.chunk, mean, std::exp(mean), 100.0 * static_cast<double>(hit) / static_cast<double>(n - 1), fwd_ms,
                    1000.0 * static_cast<double>(n) / fwd_ms, total_ms);
        if (eng.mb_chunks() > 0)
            std::printf("[tritfabric] WP-3.3 interleaved micro-batches: %llu of the ppl chunks (u0 / u1 Host || FPGA pipeline)\n",
                        static_cast<unsigned long long>(eng.mb_chunks()));
        if (fsess) {
            fsess->backend().set_profile(nullptr);
            const fpga::FpgaWindow w1 = fsess->window();
            fsess->sample_temp(static_cast<int64_t>(n));
            fsess->print_stats("ppl prefill", fsess->stats(w0, w1, static_cast<double>(n)), static_cast<double>(pp.total_bytes()) / 1e6 / static_cast<double>(n));
            fsess->print_classes("ppl prefill", w0, w1, static_cast<double>(n));
            if (pf_map) {
                const double sw_out_ms = phase_switch(false);
                std::printf("[fpga] ADR 0007 phase switches around the ppl prefill: in %.1f ms + out %.1f ms\n", sw_in_ms, sw_out_ms);
            }
        }
        if (o.profile) print_profile("ppl prefill", pp, static_cast<int64_t>(n), clk);
        if (!o.ppl_out.empty()) {
            write_ppl(o.ppl_out, rec);
            std::printf("[ppl] wrote %s\n", o.ppl_out.c_str());
        }
        if (!o.ppl_ref.empty()) {
            const PplRec ref = read_ppl(o.ppl_ref);
            const size_t m = std::min(ref.nll.size(), rec.nll.size());
            double sd = 0, sr = 0, sa = 0, mx = 0;
            size_t agree = 0, exact = 0;
            for (size_t p = 0; p < m; ++p) {
                const double d = rec.nll[p] - ref.nll[p];
                sd += d;
                sr += ref.nll[p];
                sa += rec.nll[p];
                mx = std::max(mx, std::fabs(d));
                agree += rec.argmax[p] == ref.argmax[p];
                exact += d == 0.0;
            }
            const double md = sd / static_cast<double>(m);
            double var = 0;
            for (size_t p = 0; p < m; ++p) {
                const double d = rec.nll[p] - ref.nll[p] - md;
                var += d * d;
            }
            const double se = std::sqrt(var / static_cast<double>(m > 1 ? m - 1 : 1) / static_cast<double>(m));
            std::printf("[ppl] vs %s over %zu positions: mean NLL %.6f vs ref %.6f (PPL %.4f vs %.4f), paired dNLL %+.6f nats "
                        "(95%% CI %+.6f .. %+.6f), max |dNLL| %.4f, identical NLL %zu, argmax agreement %.2f%% (%zu / %zu)\n",
                        o.ppl_ref.c_str(), m, sa / static_cast<double>(m), sr / static_cast<double>(m), std::exp(sa / static_cast<double>(m)),
                        std::exp(sr / static_cast<double>(m)), md, md - 1.96 * se, md + 1.96 * se, mx, exact,
                        100.0 * static_cast<double>(agree) / static_cast<double>(m), agree, m);
        }
        return 0;
    }

    Trace trace;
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
    if (eng.n_past() + static_cast<int>(prompt.size()) + static_cast<int>(appended.size()) + o.n_gen > o.n_ctx)
        throw std::runtime_error("context overflow: " + std::to_string(eng.n_past()) + " cached + " +
                                 std::to_string(prompt.size()) + " prompt + " + std::to_string(appended.size()) +
                                 " appended + " + std::to_string(o.n_gen) + " generated tokens > --n-ctx " + std::to_string(o.n_ctx));

    // ---- prefill of one segment: the prompt, then (M6) the --append-prompt-file segment after the snapshot point.
    //      Each segment is one forward() call with its own ADR 0007 map decision, FPGA telemetry and profile.
    const auto prefill_segment = [&](const std::vector<int32_t>& seg, const char* what) {
        ProfileStats pprof;
        pprof.track_qsa_overlap = o.qsa_overlap;
        eng.pool().set_active(o.threads_prefill);
        const uint64_t mb0 = eng.mb_chunks();
        // WP-3.2 (ADR 0007): a long cold prefill switches the device to the prefill map (~0.1 s each way)
        const bool pf_map = fsess && fsess->want_prefill(static_cast<int64_t>(seg.size()));
        const double sw_in_ms = pf_map ? phase_switch(true) : 0.0;
        fpga::FpgaWindow w0;
        if (fsess) {
            fsess->backend().set_profile(&pprof);
            w0 = fsess->window();
        }
        if (fsess) fsess->start_temp_sampler();  // 1 Hz die temperature through the whole prefill
        const double ts = now_ms();
        const std::span<const float> lg = eng.forward(seg, eng.n_past(), false, nullptr, &pprof);
        const double seg_ms = now_ms() - ts;
        if (fsess) fsess->stop_temp_sampler();
        last_logits.assign(lg.begin(), lg.end());
        std::printf("[tritfabric] %s: %zu tokens in %.1f ms = %.2f tok/s (%.2f GB/token touched on the host)\n", what, seg.size(), seg_ms,
                    1000.0 * static_cast<double>(seg.size()) / seg_ms,
                    static_cast<double>(pprof.total_bytes()) / 1e9 / static_cast<double>(seg.size()));
        if (eng.mb_chunks() > mb0)
            std::printf("[tritfabric] WP-3.3 interleaved micro-batches: %llu of the %s chunks (u0 / u1 Host || FPGA pipeline)\n",
                        static_cast<unsigned long long>(eng.mb_chunks() - mb0), what);
        std::fflush(stdout);
        if (fsess) {
            fsess->backend().set_profile(nullptr);
            const fpga::FpgaWindow w1 = fsess->window();
            fsess->sample_temp(static_cast<int64_t>(seg.size()));
            const double n = static_cast<double>(seg.size());
            fsess->print_stats(what, fsess->stats(w0, w1, n), static_cast<double>(pprof.total_bytes()) / 1e6 / n);
            fsess->print_classes(what, w0, w1, n);
            if (pf_map) {
                const double sw_out_ms = phase_switch(false);
                const double all_ms = sw_in_ms + seg_ms + sw_out_ms;  // excludes the telemetry prints above
                std::printf("[tritfabric] %s incl. ADR 0007 phase switches: %zu tokens in %.1f ms = %.2f tok/s (switch in %.1f ms + out %.1f ms), "
                            "peak RSS %.0f MiB\n",
                            what, seg.size(), all_ms, 1000.0 * n / all_ms, sw_in_ms, sw_out_ms, peak_rss_mib());
                if (fsess->temp_samples() > 0)
                    std::printf("[fpga] die temperature (session so far, 1 Hz through the %s): start %.1f C, peak %.1f C, now %.1f C "
                                "(%llu samples)\n",
                                what, fsess->temp_start(), fsess->temp_peak(), fsess->temp_last(),
                                static_cast<unsigned long long>(fsess->temp_samples()));
            }
        }
        if (o.profile) print_profile(what, pprof, static_cast<int64_t>(seg.size()), clk);
    };
    if (!prompt.empty()) prefill_segment(prompt, "prefill");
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
    if (!appended.empty()) prefill_segment(appended, "append prefill");

    // ---- decode
    if (o.n_gen == 0) {
        print_memory(eng);
        return 0;
    }
    const bool tracing = !o.trace_out.empty() || !o.trace_ref.empty();
    if (tracing && last_logits.size() >= static_cast<size_t>(cfg::N_VOCAB))
        trace.logits.assign(last_logits.begin(), last_logits.begin() + cfg::N_VOCAB);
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
    int64_t n_emitted = 0;
    if (!o.quiet || fsess) {
        if (!o.quiet) std::printf("\n");
        go.on_token = [&](int32_t t) {
            ++n_emitted;
            if (fsess) fsess->sample_temp(n_emitted);  // one BAR0 read per token (~3 us)
            if (o.quiet) return;
            const std::string piece = tok.decode(t);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        };
    }
    if (tracing)
        go.on_step = [&](const spec::StepInfo& s) {
            trace.logits.insert(trace.logits.end(), s.logits, s.logits + static_cast<size_t>(s.n_fed) * cfg::N_VOCAB);
        };
    fpga::FpgaWindow d0;
    if (fsess) {
        fsess->backend().set_profile(&dprof);
        d0 = fsess->window();
    }
    const spec::GenResult r = spec::generate(eng, last_logits, &drafter, go);
    fpga::FpgaWindow d1;
    if (fsess) {
        fsess->backend().set_profile(nullptr);
        d1 = fsess->window();
        fsess->sample_temp(n_emitted);
    }
    const double ntok = static_cast<double>(r.tokens.size());
    std::printf("\n\n[tritfabric] decode: %zu tokens in %.1f ms = %.2f tok/s, %.3f GB/token on the host, peak RSS %.0f MiB%s\n",
                r.tokens.size(), r.ms, r.tok_per_s(), ntok > 0 ? static_cast<double>(dprof.total_bytes()) / 1e9 / ntok : 0.0,
                peak_rss_mib(), r.hit_eog ? " (stopped at EOG)" : "");
    if (fsess && ntok > 0) {
        fsess->print_stats("decode", fsess->stats(d0, d1, ntok), static_cast<double>(dprof.total_bytes()) / 1e6 / ntok);
        fsess->print_classes("decode", d0, d1, ntok);
        std::printf("[fpga] die temperature over the run: start %.1f C, min %.1f C, peak %.1f C, end %.1f C (%llu samples)\n", fsess->temp_start(),
                    fsess->temp_min(), fsess->temp_peak(), fsess->temp_last(), static_cast<unsigned long long>(fsess->temp_samples()));
    }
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
    if (o.profile) print_profile("decode", dprof, static_cast<int64_t>(r.tokens.size()), clk);
    if (tracing) {
        trace.tokens = r.tokens;
        // keep exactly one row per emitted token (a final verify may compute rows past n_gen)
        if (trace.rows() > trace.tokens.size()) trace.logits.resize(trace.tokens.size() * static_cast<size_t>(cfg::N_VOCAB));
        if (!o.trace_out.empty()) {
            write_trace(o.trace_out, trace);
            std::printf("[trace] wrote %s: %zu tokens, %zu logits rows\n", o.trace_out.c_str(), trace.tokens.size(), trace.rows());
        }
        if (!o.trace_ref.empty() && !compare_trace(trace, read_trace(o.trace_ref), o.trace_ref) && o.trace_strict) {
            print_memory(eng);
            std::fprintf(stderr, "tritfabric: --trace-strict: the run differs from %s\n", o.trace_ref.c_str());
            return 3;
        }
    }
    print_memory(eng);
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
