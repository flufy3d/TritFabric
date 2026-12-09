// WP-1.3a decode benchmark: per-op QPC breakdown of single-token decode at long context
// on the real AitherZeal-35B-v2-PTQ1_0-MoTE weights.
//
// For every context length n_kv:
//   1. reset the engine and prefill a short real prompt (n_pre tokens) so the GDN / conv /
//      PLE recurrent state is a genuine model state;
//   2. fill the 10 QSA layers' Q8_0 K/V cache, raw indexer keys and pooled indexer keys
//      for cells [n_pre, n_kv) with normalized random activations (unit-variance
//      Irwin-Hall samples, quantized with the engine's own Q8_0 quantizer) and random
//      token history, then set n_past = n_kv;
//   3. snapshot the recurrent state, run an unmeasured warm-up, then `reps` repetitions
//      of `steps` greedy decode steps, each repetition restored to the identical state
//      (so every repetition replays the same tokens, experts and kv_rows);
//   4. report median ms/token, tok/s, bytes/token and the full per-op breakdown
//      (total_step - sum(buckets) = unaccounted gap).
//
// Statistics: every decode step is profiled separately, so each bucket is reported as the
// median over all reps x steps samples (robust against bursts of foreign load on the
// pinned cores), next to the per-repetition medians of the step time. The unaccounted gap
// is computed per step (total_step - sum of that step's buckets) before taking its median.
// By default the process runs at HIGH_PRIORITY_CLASS (--priority normal to disable).
//
// WP-1.3c --prefill N: additionally profiles a prefill of N random tokens from an empty context in
// ubatches of --chunk C (default 512, the oracle's n_ubatch), after one unmeasured warm-up pass
// over the same tokens (PLE table pages resident), --prefill-reps times, and prints the per-op
// breakdown (median ms over reps, share, GB/s) and prefill tok/s.
//
// WP-3.1b --fpga / --fpga-mock [--fpga-images DIR ...] (fpga_session.hpp): the same protocol on the
// heterogeneous engine (FPGA 1768 trunk / lm_head row split + Hit/Miss MoE). Every step's FPGA link
// time (staging + doorbell + copy-out = pcie_sync), blocked wait (fpga_wait), device busy time
// (completion-record cycles), descriptors and DDR4 / PCIe bytes are attributed to the profiler bucket
// that issued them; the die temperature is read after every step (outside the timed region).
//
// Usage: bench_decode_profile [--model PATH] [--ctx 2048,8192,16384,32768,65536] [--steps 32]
//                             [--reps 3] [--warmup 8] [--threads 6] [--seed N] [--csv FILE]
//                             [--priority high|normal] [--prefill N] [--chunk 512] [--prefill-reps 2]
//                             [--fpga | --fpga-mock ...]
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <memory>

#include "tritfabric/config.hpp"
#include "tritfabric/engine.hpp"
#include "tritfabric/fpga_session.hpp"
#include "tritfabric/profiler.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_ORACLE_ROOT
#define TRITFABRIC_ORACLE_ROOT "E:/Projects/TritFabric/runs/oracle"
#endif

using namespace tritfabric;

namespace {

struct Options {
    std::filesystem::path model = TRITFABRIC_MODEL_GGUF;
    std::vector<int> ctx = {2048, 8192, 16384, 32768, 65536};
    int steps = 32;
    int reps = 3;
    int warmup = 8;
    int threads = 6;
    uint64_t seed = 0x5eed2026u;
    std::string csv;
    bool high_priority = true;
    int prefill = 0;       // tokens of the profiled cold prefill (0 = skip)
    int chunk = 512;       // its ubatch
    int prefill_reps = 2;
    bool host_for32 = true;
    bool fast_math = false;
    fpga::FpgaCliOptions fpga;  // WP-3.1b
};

constexpr int kPre = 16;

fpga::FpgaSession* g_fpga = nullptr;  // WP-3.1b: the FPGA session of this run (nullptr = host only)  // real prefill length (multiple of the pool size 4)

// xoshiro256** (deterministic, per work item)
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        uint64_t z = seed;
        for (auto& v : s) {  // splitmix64
            z += 0x9e3779b97f4a7c15ull;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            v = x ^ (x >> 31);
        }
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }
    // unit-variance Irwin-Hall(4) sample from one 64-bit draw
    float gauss() {
        const uint64_t r = next();
        const float u = static_cast<float>(r & 0xffff) + static_cast<float>((r >> 16) & 0xffff) +
                        static_cast<float>((r >> 32) & 0xffff) + static_cast<float>(r >> 48);
        return (u * (1.0f / 65536.0f) - 2.0f) * 1.7320508f;
    }
};

double now_ms() { return qpc_to_ms(qpc_now()); }

double peak_ws_mib() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
}

// M6: peak private commit (KV / state for the whole max_ctx, workspace, FPGA pinned buffers; the mapped GGUF is not
// commit-charged), next to the peak working set (resident private + mapped weight pages)
double peak_commit_mib() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return static_cast<double>(pmc.PeakPagefileUsage) / (1024.0 * 1024.0);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int argmax(std::span<const float> v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

// Synthetic long-context fill of every QSA layer for cells [c0, c1).
void synthetic_fill(Qwen4Engine& eng, int c0, int c1, uint64_t seed) {
    StateCache& st = eng.state();
    constexpr int kChunk = 1024;
    const int n_chunks = (c1 - c0 + kChunk - 1) / kChunk;
    const int64_t items = static_cast<int64_t>(cfg::N_QSA_LAYERS) * n_chunks;
    eng.pool().parallel_for(items, [&](int64_t ib, int64_t ie, int) {
        alignas(32) float buf[cfg::HEAD_DIM];
        for (int64_t it = ib; it < ie; ++it) {
            const int L = static_cast<int>(it / n_chunks);
            const int ch = static_cast<int>(it % n_chunks);
            const int a = c0 + ch * kChunk;
            const int b = std::min(c1, a + kChunk);
            Rng rng(seed ^ (static_cast<uint64_t>(L) << 40) ^ (static_cast<uint64_t>(ch) * 0x9e3779b97f4a7c15ull));
            for (int c = a; c < b; ++c) {
                for (int h = 0; h < cfg::N_KV_HEADS; ++h) {
                    for (float& x : buf) x = rng.gauss();
                    kern::quantize_row_q8_0(buf, st.k_cell(L, c) + h * StateCache::kKvBlocksPerHead, cfg::HEAD_DIM);
                    for (float& x : buf) x = rng.gauss();
                    kern::quantize_row_q8_0(buf, st.v_cell(L, c) + h * StateCache::kKvBlocksPerHead, cfg::HEAD_DIM);
                }
                for (int i = 0; i < cfg::QSA_IDX_DIM; ++i) buf[i] = rng.gauss();
                kern::quantize_row_q8_0(buf, st.idx_raw(L, c), cfg::QSA_IDX_DIM);
                if (c % cfg::QSA_COMPRESS == 0) {  // pooled key of the block starting at c
                    for (int i = 0; i < cfg::QSA_IDX_DIM; ++i) buf[i] = rng.gauss();
                    kern::quantize_row_q8_0(buf, st.idx_pooled(L, c / cfg::QSA_COMPRESS), cfg::QSA_IDX_DIM);
                }
            }
        }
    });
    Rng rng(seed ^ 0xabcdefull);
    int32_t* hist = st.tokens();
    for (int c = c0; c < c1; ++c) hist[c] = static_cast<int32_t>(rng.next() % 200000u) + 1000;
}

struct RepResult {
    std::vector<double> step_ms;          // wall time of each forward() (QPC, caller side)
    std::vector<ProfileStats> step_prof;  // per-step profile
    std::vector<int32_t> tokens;
    std::vector<double> temp;             // FPGA die temperature after each step (WP-3.1b)
};

struct CtxResult {
    int n_kv = 0;
    std::vector<RepResult> reps;
    double fill_ms = 0;
    bool replay_identical = true;
    fpga::FpgaWindow w0, w1;  // FPGA telemetry around the measured repetitions

    template <class F>
    std::vector<double> samples(F&& f) const {  // one value per profiled step, all reps
        std::vector<double> v;
        for (const auto& rr : reps)
            for (const auto& p : rr.step_prof) v.push_back(f(p));
        return v;
    }
    double op_ms(int i) const {
        return median(samples([i](const ProfileStats& p) { return qpc_to_ms(p.ticks[i]); }));
    }
    double total_ms() const {
        return median(samples([](const ProfileStats& p) { return p.total_ms(); }));
    }
    double gap_ms() const {
        return median(samples([](const ProfileStats& p) { return p.gap_ms(); }));
    }
    double step_ms() const {  // median over every decode step of every repetition
        std::vector<double> v;
        for (const auto& rr : reps) v.insert(v.end(), rr.step_ms.begin(), rr.step_ms.end());
        return median(v);
    }
    double bytes(int i) const {  // replays are identical, so bytes/step is deterministic
        return median(samples([i](const ProfileStats& p) { return static_cast<double>(p.bytes[i]); }));
    }
    double total_bytes() const {
        return median(samples([](const ProfileStats& p) { return static_cast<double>(p.total_bytes()); }));
    }
    // WP-3.1b per-step medians of the accelerator attribution (whole step, or one bucket)
    double acc_wait_ms(int i = -1) const {
        return median(samples([i](const ProfileStats& p) { return i < 0 ? p.acc_wait_ms() : qpc_to_ms(p.acc_wait_ticks[i]); }));
    }
    double acc_link_ms(int i = -1) const {
        return median(samples([i](const ProfileStats& p) { return i < 0 ? p.acc_link_ms() : qpc_to_ms(p.acc_link_ticks[i]); }));
    }
    double acc_busy_ms(double clk, int i = -1) const {
        return clk > 0 ? median(samples([i, clk](const ProfileStats& p) {
                   return static_cast<double>(i < 0 ? ProfileStats::sum_of(p.acc_cycles) : p.acc_cycles[i]) / clk * 1e3;
               }))
                       : 0.0;
    }
    double acc_descs(int i = -1) const {
        return median(samples([i](const ProfileStats& p) {
            return static_cast<double>(i < 0 ? ProfileStats::sum_of(p.acc_descs) : p.acc_descs[i]);
        }));
    }
    double acc_doorbells() const {
        return median(samples([](const ProfileStats& p) { return static_cast<double>(ProfileStats::sum_of(p.acc_doorbells)); }));
    }
    double acc_ddr_mb(int i = -1) const {
        return median(samples([i](const ProfileStats& p) {
                   return static_cast<double>(i < 0 ? ProfileStats::sum_of(p.acc_ddr_bytes) : p.acc_ddr_bytes[i]);
               })) /
               1e6;
    }
    double acc_pcie_mb() const {
        return median(samples([](const ProfileStats& p) { return static_cast<double>(ProfileStats::sum_of(p.acc_pcie_bytes)); })) / 1e6;
    }
};

double sum_of_op_medians(const CtxResult& r) {
    double s = 0;
    for (int i = 0; i < kProfOps; ++i) s += r.op_ms(i);
    return s;
}

double idx_topk_ms(const CtxResult& r) {
    return median(r.samples([](const ProfileStats& p) {
        return qpc_to_ms(p.ticks[static_cast<int>(ProfOp::qsa_indexer)] + p.ticks[static_cast<int>(ProfOp::qsa_topk)]);
    }));
}

void print_ctx(const CtxResult& r, int steps) {
    std::vector<double> rep_med;
    for (const auto& rr : r.reps) rep_med.push_back(median(rr.step_ms));
    const double ms = r.step_ms();
    const double tot = r.total_ms();
    const double bytes = r.total_bytes();
    uint64_t rows = 0, pools = 0, fb = 0, sel = 0, n = 0;
    for (const auto& rr : r.reps)
        for (const auto& p : rr.step_prof) {
            rows += p.qsa_rows;
            pools += p.qsa_pools_scored;
            fb += p.qsa_topk_fallbacks;
            sel += p.qsa_selects;
            n += static_cast<uint64_t>(p.n_steps);
        }
    std::printf("\n=== n_kv %d (pools %d): %zu reps x %d steps, fill %.0f ms, replay %s ===\n", r.n_kv,
                r.n_kv / cfg::QSA_COMPRESS, r.reps.size(), steps, r.fill_ms, r.replay_identical ? "identical" : "DIFFERS");
    std::printf("  decode median %.2f ms/tok (%.2f tok/s)  [rep medians:", ms, 1000.0 / ms);
    for (double x : rep_med) std::printf(" %.2f", x);
    std::printf("]  bytes/tok %.1f MB (%.2f GB/s effective)\n", bytes / 1e6, bytes / (ms * 1e6));
    std::printf("  kv_rows/layer %.1f  pools scored/layer %.0f  topk fallbacks %llu/%llu\n",
                static_cast<double>(rows) / static_cast<double>(n * cfg::N_QSA_LAYERS),
                static_cast<double>(pools) / static_cast<double>(n * cfg::N_QSA_LAYERS),
                static_cast<unsigned long long>(fb), static_cast<unsigned long long>(sel));
    const double clk = g_fpga ? g_fpga->clk_hz() : 0.0;
    std::printf("  %-16s %9s %7s %10s %8s %9s", "op (median)", "ms/tok", "%", "MB/tok", "GB/s", "calls/tok");
    if (g_fpga) std::printf(" %10s %10s %10s %8s %10s", "fpga_wait", "pcie_sync", "dev_busy", "desc", "dev MB");
    std::printf("\n");
    const ProfileStats& p0 = r.reps.front().step_prof.front();
    for (int i = 0; i < kProfOps; ++i) {
        const double m = r.op_ms(i);
        const double mb = r.bytes(i) / 1e6;
        std::printf("  %-16s %9.3f %6.1f%% %10.2f %8.2f %9.1f", kProfOpNames[i], m, 100.0 * m / tot, mb,
                    m > 0 ? mb / m : 0.0, static_cast<double>(p0.calls[i]));
        if (g_fpga)
            std::printf(" %10.3f %10.3f %10.3f %8.1f %10.2f", r.acc_wait_ms(i), r.acc_link_ms(i), r.acc_busy_ms(clk, i), r.acc_descs(i),
                        r.acc_ddr_mb(i));
        std::printf("\n");
    }
    std::printf("  %-16s %9.3f\n", "sum(medians)", sum_of_op_medians(r));
    std::printf("  %-16s %9.3f\n", "total_step", tot);
    std::printf("  %-16s %9.3f (%.2f%%, median of per-step total - sum)\n", "unaccounted_gap", r.gap_ms(),
                100.0 * r.gap_ms() / tot);
    std::printf("  qsa_indexer+qsa_topk %.3f ms   qsa_fa %.3f ms   peak working set %.0f MiB   peak private commit %.0f MiB\n",
                idx_topk_ms(r), r.op_ms(static_cast<int>(ProfOp::qsa_fa)), peak_ws_mib(), peak_commit_mib());
    if (g_fpga) {
        double tmin = 1e9, tmax = -1e9, tfirst = 0, tlast = 0;
        for (const auto& rr : r.reps)
            for (double t : rr.temp) {
                if (tmin > 1e8) tfirst = t;
                tmin = std::min(tmin, t);
                tmax = std::max(tmax, t);
                tlast = t;
            }
        std::printf("  FPGA per step (medians): fpga_wait %.3f ms | pcie_sync %.3f ms | dev_busy %.3f ms | %.1f desc, %.1f doorbells | "
                    "dev DDR %.1f MB | PCIe %.2f MB\n",
                    r.acc_wait_ms(), r.acc_link_ms(), r.acc_busy_ms(clk), r.acc_descs(), r.acc_doorbells(), r.acc_ddr_mb(), r.acc_pcie_mb());
        const double n = static_cast<double>(r.reps.size() * static_cast<size_t>(steps));
        const fpga::FpgaPhaseStats fs = g_fpga->stats(r.w0, r.w1, n);
        g_fpga->print_stats("window mean", fs, r.total_bytes() / 1e6);
        g_fpga->print_classes("window", r.w0, r.w1, n);
        std::printf("  FPGA TEMP over the measured steps: first %.1f C, min %.1f C, peak %.1f C, last %.1f C\n", tfirst, tmin, tmax, tlast);
    }
    std::fflush(stdout);
}

void print_summary(const std::vector<CtxResult>& all, const Options& o) {
    std::printf("\n==== WP-1.3a decode profile summary (median over %d reps x %d steps, %d threads, QPC %.3f MHz) ====\n",
                o.reps, o.steps, o.threads, static_cast<double>(qpc_freq()) / 1e6);
    std::printf("  %-18s", "ms/token");
    for (const auto& r : all) std::printf(" %10d", r.n_kv);
    std::printf("\n");
    auto row = [&](const char* name, auto&& f) {
        std::printf("  %-18s", name);
        for (const auto& r : all) std::printf(" %10.3f", f(r));
        std::printf("\n");
    };
    for (int i = 0; i < kProfOps; ++i) row(kProfOpNames[i], [i](const CtxResult& r) { return r.op_ms(i); });
    row("sum(medians)", sum_of_op_medians);
    row("total_step", [](const CtxResult& r) { return r.total_ms(); });
    row("unaccounted_gap", [](const CtxResult& r) { return r.gap_ms(); });
    row("idx+topk", idx_topk_ms);
    row("median ms/tok", [](const CtxResult& r) { return r.step_ms(); });
    row("tok/s", [](const CtxResult& r) { return 1000.0 / r.step_ms(); });
    row("MB/tok", [](const CtxResult& r) { return r.total_bytes() / 1e6; });
    row("qsa MB/tok (idx)", [](const CtxResult& r) { return r.bytes(static_cast<int>(ProfOp::qsa_indexer)) / 1e6; });
    row("qsa MB/tok (fa)", [](const CtxResult& r) { return r.bytes(static_cast<int>(ProfOp::qsa_fa)) / 1e6; });
    if (g_fpga) {
        const double clk = g_fpga->clk_hz();
        row("fpga_wait ms", [](const CtxResult& r) { return r.acc_wait_ms(); });
        row("pcie_sync ms", [](const CtxResult& r) { return r.acc_link_ms(); });
        row("dev_busy ms", [clk](const CtxResult& r) { return r.acc_busy_ms(clk); });
        row("desc/tok", [](const CtxResult& r) { return r.acc_descs(); });
        row("FPGA DDR MB/tok", [](const CtxResult& r) { return r.acc_ddr_mb(); });
        row("PCIe MB/tok", [](const CtxResult& r) { return r.acc_pcie_mb(); });
        row("all MB/tok", [](const CtxResult& r) { return r.total_bytes() / 1e6 + r.acc_ddr_mb() + r.acc_pcie_mb(); });
        row("hot_hit %", [](const CtxResult& r) {
            return g_fpga->stats(r.w0, r.w1, static_cast<double>(r.reps.size() * r.reps.front().step_ms.size())).hot_hit_pct;
        });
        std::printf("  FPGA: %s; TEMP start %.1f C, peak %.1f C, last %.1f C\n", g_fpga->describe().c_str(), g_fpga->temp_start(),
                    g_fpga->temp_peak(), g_fpga->temp_last());
    }
    std::fflush(stdout);
}

void write_csv(const std::vector<CtxResult>& all, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return;
    }
    std::fprintf(f, "n_kv,rep,step,token,wall_ms,total_step_ms");
    for (int i = 0; i < kProfOps; ++i) std::fprintf(f, ",%s_ms", kProfOpNames[i]);
    std::fprintf(f, ",gap_ms,bytes,qsa_rows,topk_fallbacks,fpga_wait_ms,pcie_sync_ms,dev_busy_ms,descs,doorbells,dev_ddr_bytes,pcie_bytes,temp_c\n");
    const double clk = g_fpga ? g_fpga->clk_hz() : 0.0;
    for (const auto& r : all)
        for (size_t k = 0; k < r.reps.size(); ++k) {
            const auto& rr = r.reps[k];
            for (size_t s = 0; s < rr.step_ms.size(); ++s) {
                const ProfileStats& p = rr.step_prof[s];
                std::fprintf(f, "%d,%zu,%zu,%d,%.4f,%.4f", r.n_kv, k, s, rr.tokens[s], rr.step_ms[s], p.total_ms());
                for (int i = 0; i < kProfOps; ++i) std::fprintf(f, ",%.4f", qpc_to_ms(p.ticks[i]));
                std::fprintf(f, ",%.4f,%llu,%llu,%llu", p.gap_ms(), static_cast<unsigned long long>(p.total_bytes()),
                             static_cast<unsigned long long>(p.qsa_rows),
                             static_cast<unsigned long long>(p.qsa_topk_fallbacks));
                std::fprintf(f, ",%.4f,%.4f,%.4f,%llu,%llu,%llu,%llu,%.2f\n", p.acc_wait_ms(), p.acc_link_ms(),
                             clk > 0 ? static_cast<double>(ProfileStats::sum_of(p.acc_cycles)) / clk * 1e3 : 0.0,
                             static_cast<unsigned long long>(ProfileStats::sum_of(p.acc_descs)),
                             static_cast<unsigned long long>(ProfileStats::sum_of(p.acc_doorbells)),
                             static_cast<unsigned long long>(ProfileStats::sum_of(p.acc_ddr_bytes)),
                             static_cast<unsigned long long>(ProfileStats::sum_of(p.acc_pcie_bytes)),
                             s < rr.temp.size() ? rr.temp[s] : 0.0);
            }
        }
    std::fclose(f);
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
        if (a == "--model" && (v = next())) {
            o.model = v;
        } else if (a == "--ctx" && (v = next())) {
            o.ctx.clear();
            std::string s = v;
            size_t p = 0;
            while (p < s.size()) {
                const size_t q = s.find(',', p);
                o.ctx.push_back(std::atoi(s.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        } else if (a == "--steps" && (v = next())) {
            o.steps = std::atoi(v);
        } else if (a == "--reps" && (v = next())) {
            o.reps = std::atoi(v);
        } else if (a == "--warmup" && (v = next())) {
            o.warmup = std::atoi(v);
        } else if (a == "--threads" && (v = next())) {
            o.threads = std::atoi(v);
        } else if (a == "--seed" && (v = next())) {
            o.seed = std::strtoull(v, nullptr, 0);
        } else if (a == "--csv" && (v = next())) {
            o.csv = v;
        } else if (a == "--priority" && (v = next())) {
            const std::string p = v;
            if (p != "high" && p != "normal") return false;
            o.high_priority = p == "high";
        } else if (a == "--prefill" && (v = next())) {
            o.prefill = std::atoi(v);
        } else if (a == "--chunk" && (v = next())) {
            o.chunk = std::atoi(v);
        } else if (a == "--prefill-reps" && (v = next())) {
            o.prefill_reps = std::atoi(v);
        } else if (a == "--no-for32") {
            o.host_for32 = false;
        } else if (a == "--fast-math") {
            o.fast_math = true;
        } else {
            std::fprintf(stderr, "bad argument %s\n", a.c_str());
            return false;
        }
    }
    for (int c : o.ctx)
        if (c < 4 * kPre || c % 4 != 0) {
            std::fprintf(stderr, "--ctx values must be multiples of 4 and >= %d\n", 4 * kPre);
            return false;
        }
    if (o.fpga.any_given && !o.fpga.active()) {
        std::fprintf(stderr, "--fpga-* options need --fpga (live board) or --fpga-mock\n");
        return false;
    }
    return o.steps > 0 && o.reps > 0 && !o.ctx.empty() && o.prefill >= 0 && o.chunk > 0 && o.prefill_reps > 0;
}

// Cold prefill of n random tokens (ubatches of the engine's max_chunk), profiled per op.
void profile_prefill(Qwen4Engine& eng, const Options& o) {
    std::vector<int32_t> toks(static_cast<size_t>(o.prefill));
    Rng r(o.seed ^ 0x9e11u);
    for (auto& t : toks) t = static_cast<int32_t>(r.next() % 150000u) + 1000;
    std::vector<ProfileStats> ps(static_cast<size_t>(o.prefill_reps));
    std::vector<double> wall;
    // WP-3.2 (ADR 0007): a long prefill runs on the prefill map (switch outside the timed reps, reported)
    const bool pf_map = g_fpga && g_fpga->want_prefill(o.prefill);
    if (pf_map) g_fpga->enter(fpga::FpgaSession::Phase::Prefill, eng);
    {  // unmeasured warm-up: random tokens touch random rows of the 13 GiB demand-paged PLE table,
       // whose first-touch page faults would otherwise dominate (the same tokens are replayed)
        eng.reset();
        const double t0 = now_ms();
        eng.forward(toks, 0);
        std::printf("\n  prefill warm-up (PLE pages faulted in): %.1f ms\n", now_ms() - t0);
    }
    fpga::FpgaWindow w0, w1;
    if (g_fpga) w0 = g_fpga->window();
    for (int k = 0; k < o.prefill_reps; ++k) {
        eng.reset();
        if (g_fpga) g_fpga->backend().set_profile(&ps[static_cast<size_t>(k)]);
        const double t0 = now_ms();
        eng.forward(toks, 0, false, nullptr, &ps[static_cast<size_t>(k)]);
        wall.push_back(now_ms() - t0);
        if (g_fpga) {
            g_fpga->backend().set_profile(nullptr);
            g_fpga->sample_temp();
        }
    }
    if (g_fpga) w1 = g_fpga->window();
    if (pf_map) g_fpga->enter(fpga::FpgaSession::Phase::Decode, eng);
    const double ms = median(wall);
    std::printf("\n=== prefill %d tokens, ubatch %d, %d reps%s: median %.1f ms = %.2f tok/s  [reps:", o.prefill,
                eng.options().max_chunk, o.prefill_reps, pf_map ? " (ADR 0007 prefill map)" : "", ms, 1000.0 * o.prefill / ms);
    for (double w : wall) std::printf(" %.1f", w);
    std::printf("]\n");
    if (g_fpga) {
        const double n = static_cast<double>(o.prefill) * o.prefill_reps;
        uint64_t hb = 0;
        for (const auto& p : ps) hb += p.total_bytes();
        g_fpga->print_stats("prefill reps", g_fpga->stats(w0, w1, n), static_cast<double>(hb) / 1e6 / n);
        g_fpga->print_classes("prefill reps", w0, w1, n);
    }
    std::printf("  %-16s %10s %7s %10s %8s\n", "op (median)", "ms", "%", "MB", "GB/s");
    double sum = 0;
    for (int i = 0; i < kProfOps; ++i) {
        std::vector<double> v;
        for (const auto& p : ps) v.push_back(qpc_to_ms(p.ticks[i]));
        const double m = median(v);
        const double mb = static_cast<double>(ps.front().bytes[i]) / 1e6;
        sum += m;
        std::printf("  %-16s %10.1f %6.1f%% %10.1f %8.2f", kProfOpNames[i], m, 100.0 * m / ms, mb, m > 0 ? mb / m : 0.0);
        if (g_fpga) {
            std::vector<double> wv, lv, bv;
            for (const auto& p : ps) {
                wv.push_back(qpc_to_ms(p.acc_wait_ticks[i]));
                lv.push_back(qpc_to_ms(p.acc_link_ticks[i]));
                bv.push_back(static_cast<double>(p.acc_cycles[i]) / g_fpga->clk_hz() * 1e3);
            }
            std::printf("  fpga_wait %9.1f  pcie_sync %8.1f  dev_busy %9.1f", median(wv), median(lv), median(bv));
        }
        std::printf("\n");
    }
    std::printf("  %-16s %10.1f\n  %-16s %10.1f\n", "sum(medians)", sum, "wall", ms);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        std::fprintf(stderr,
                     "usage: bench_decode_profile [--model PATH] [--ctx 2048,8192,...] [--steps 32] [--reps 3]"
                     " [--warmup 8] [--threads 6] [--seed N] [--csv FILE] [--priority high|normal]"
                     " [--prefill N] [--chunk 512] [--prefill-reps 2] [--no-for32] [--fast-math] [--fpga | --fpga-mock ...]\n%s",
                     fpga::fpga_options_usage());
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    if (opt.high_priority && !SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS))
        std::fprintf(stderr, "warning: SetPriorityClass(HIGH_PRIORITY_CLASS) failed\n");
    try {
        const double tl = now_ms();
        Qwen4Model model(opt.model);
        std::printf("model %s: %u tensors bound in %.0f ms\n", opt.model.string().c_str(), model.w.n_bound, now_ms() - tl);

        // WP-3.1b FPGA session (declared before the engine: it must outlive it)
        std::unique_ptr<fpga::FpgaSession> fsess;
        if (opt.fpga.active()) {
            const double tf = now_ms();
            const std::filesystem::path hot =
                opt.fpga.hotness.empty() ? fpga::default_hotness_path(TRITFABRIC_ORACLE_ROOT) : opt.fpga.hotness;
            opt.fpga.fast_math = opt.fast_math;  // selects the measured prefill-map defaults of this numerics mode
            fsess = std::make_unique<fpga::FpgaSession>(opt.fpga, model, opt.model, hot, opt.threads);
            g_fpga = fsess.get();
            std::printf("fpga: ready in %.0f ms: %s\n", now_ms() - tf, fsess->describe().c_str());
        }

        const int max_kv = std::max(*std::max_element(opt.ctx.begin(), opt.ctx.end()), opt.prefill);
        EngineOptions eo;
        eo.max_ctx = ((max_kv + std::max(opt.steps, opt.warmup) + 8 + 3) / 4) * 4;
        eo.max_chunk = opt.prefill > 0 ? std::max(kPre, opt.chunk) : kPre;
        eo.max_logit_rows = 1;
        eo.n_threads = opt.threads;
        eo.host_for32 = opt.host_for32;
        eo.fast_math = opt.fast_math;
        eo.accel = fsess ? fsess->accel() : nullptr;
        const double te = now_ms();
        Qwen4Engine eng(model, eo);
        std::printf("engine: max_ctx %d, threads %d, workspace %.1f MiB, state %.1f MiB (KV %.1f MiB), "
                    "for32 %.1f MiB (init %.0f ms), fast_math %s, QPC %.3f MHz, priority %s\n",
                    eo.max_ctx, eo.n_threads, static_cast<double>(eng.workspace_bytes()) / 1048576.0,
                    static_cast<double>(eng.state_bytes()) / 1048576.0,
                    static_cast<double>(eng.state().kv_bytes()) / 1048576.0,
                    static_cast<double>(eng.for32_bytes()) / 1048576.0, now_ms() - te,
                    eo.fast_math ? "on" : "off", static_cast<double>(qpc_freq()) / 1e6,
                    opt.high_priority ? "high" : "normal");

        std::vector<int32_t> prompt(kPre);
        {
            Rng r(opt.seed ^ 0x1234u);
            for (auto& t : prompt) t = static_cast<int32_t>(r.next() % 150000u) + 1000;
        }
        if (fsess) fsess->backend().set_pool(&eng.pool());
        if (opt.prefill > 0) profile_prefill(eng, opt);

        std::vector<float> snap(StateCache::kRecurrentFloats);
        std::vector<CtxResult> all;

        for (int n_kv : opt.ctx) {
            CtxResult cr;
            cr.n_kv = n_kv;
            eng.reset();
            std::span<const float> lg = eng.forward(prompt, 0);
            const int32_t tok0 = static_cast<int32_t>(argmax(lg));
            const double tf = now_ms();
            synthetic_fill(eng, kPre, n_kv, opt.seed + static_cast<uint64_t>(n_kv));
            eng.state().set_n_past(n_kv);
            cr.fill_ms = now_ms() - tf;
            eng.state().save_recurrent(snap.data());

            auto run = [&](int steps, RepResult* rr) {
                eng.state().load_recurrent(snap.data());
                eng.state().set_n_past(n_kv);
                int32_t tok = tok0;
                for (int s = 0; s < steps; ++s) {
                    ProfileStats ps;
                    if (g_fpga) g_fpga->backend().set_profile(rr ? &ps : nullptr);
                    const double t0 = now_ms();
                    std::span<const float> l =
                        eng.forward(std::span<const int32_t>(&tok, 1), n_kv + s, false, nullptr, rr ? &ps : nullptr);
                    const double dt = now_ms() - t0;
                    double temp = 0;
                    if (g_fpga) {
                        g_fpga->backend().set_profile(nullptr);
                        temp = g_fpga->sample_temp(s);  // one BAR0 read, outside the timed region
                    }
                    tok = static_cast<int32_t>(argmax(l));
                    if (rr) {
                        rr->step_ms.push_back(dt);
                        rr->step_prof.push_back(ps);
                        rr->tokens.push_back(tok);
                        if (g_fpga) rr->temp.push_back(temp);
                    }
                }
            };
            if (opt.warmup > 0) run(opt.warmup, nullptr);
            if (g_fpga) cr.w0 = g_fpga->window();
            for (int r = 0; r < opt.reps; ++r) {
                RepResult rr;
                run(opt.steps, &rr);
                if (!cr.reps.empty() && rr.tokens != cr.reps.front().tokens) cr.replay_identical = false;
                cr.reps.push_back(std::move(rr));
            }
            if (g_fpga) cr.w1 = g_fpga->window();
            print_ctx(cr, opt.steps);
            all.push_back(std::move(cr));
        }
        print_summary(all, opt);
        if (!opt.csv.empty()) write_csv(all, opt.csv);
        bool ok = true;
        for (const auto& r : all) ok = ok && r.replay_identical;
        std::printf("%s\n", ok ? "BENCH OK" : "BENCH WARNING: repetitions did not replay identically");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
