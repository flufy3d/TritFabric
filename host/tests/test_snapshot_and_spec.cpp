// TritFabric — WP-1.5 tests: standalone tokenizer parity, TFSS prefix snapshots, and lossless
// B = K + 1 n-gram speculative decoding with exact rollback.
//
//   1. tokenizer   encode the oracle manifests' prompt text ({short,ctx4k,ctx8k}) == their prompt_tokens,
//                  decode(generated_tokens) == generated_text, decode(encode(x)) == x.
//   2. per case (short, ctx4k from the oracle manifests; a ~512-token code-editing prompt):
//      a. prefill on engine A, save runs/snapshots/test_<case>.tfss;
//      b. B = 1 greedy reference (64 tokens) on A, recording after every step the state digest
//         (KV / indexer slices, GDN banks, conv, PLE history, tokens) and the logits row of every
//         position; short / ctx4k must equal the oracle's generated_tokens;
//      c. a fresh engine B loads the snapshot (timed; ctx4k must load in < 1 s): digest and logits
//         equal A's post-prefill state, and its B = 1 decode equals the reference;
//      d. n-gram speculative K = 3 (B = 4) on B from the snapshot: identical tokens, every verify
//         row's logits bit-identical to the reference row of that position, and the state digest
//         after every accept() identical to the reference at that n_past;
//      e. forced partial rejections: drafts = the reference continuation with a wrong token at
//         position m (m cycling 0, 1, 2, 3 = none), so every acceptance count m in {0..3} occurs;
//         same token / logits / digest checks;
//      f. timing: B = 1 vs spec, interleaved, --reps repetitions (median tok/s, bytes/token).
//   3. synthetic 64k snapshot: fill a 65536-token state, save, scramble, load: digest round trip,
//      file size and save / load times; M6 --only snap128k: the same at 131,072 tokens (the full 128k
//      Q8 KV slice) plus the refusal of a cache whose max_ctx is smaller than the snapshot.
//
//   test_snapshot_and_spec [--model <gguf>] [--only tokenizer|spec|snap64k|snap128k] [--cases short,ctx4k,code]
//                          [--threads 6] [--reps 3] [--n-gen 64] [--skip-64k] [--priority high|normal]
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cstdarg>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/engine.hpp"
#include "tritfabric/json_lite.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/speculative.hpp"
#include "tritfabric/tokenizer.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_ORACLE_ROOT
#define TRITFABRIC_ORACLE_ROOT "E:/Projects/TritFabric/runs/oracle"
#endif
#ifndef TRITFABRIC_SNAPSHOT_DIR
#define TRITFABRIC_SNAPSHOT_DIR "E:/Projects/TritFabric/runs/snapshots"
#endif

using namespace tritfabric;
namespace fs = std::filesystem;

namespace {

constexpr size_t NV = static_cast<size_t>(cfg::N_VOCAB);

struct Options {
    std::string model = TRITFABRIC_MODEL_GGUF;
    std::string only;
    std::vector<std::string> cases = {"short", "ctx4k", "code"};
    int threads = 6;
    int reps = 3;
    int n_gen = 64;
    bool skip_64k = false;
    bool high_priority = true;
};

int g_failures = 0;

void check(bool ok, const char* fmt, ...) {
    if (ok) return;
    ++g_failures;
    va_list ap;
    va_start(ap, fmt);
    std::printf("  FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

double peak_rss_mib() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// A realistic code-editing prompt (~500 tokens): a source file, then the start of an edited copy
// of its function. A faithful continuation mostly repeats the original, so prompt n-grams hit.
const char* kCodePrompt = R"CODE(// ring_buffer.cpp - fixed-capacity single-producer ring buffer used by the telemetry exporter.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

struct Sample {
    uint64_t timestamp_ns;
    uint32_t sensor_id;
    float value;
};

class RingBuffer {
public:
    explicit RingBuffer(size_t capacity) : data_(capacity), capacity_(capacity) {}

    // Appends one sample; returns false (and drops the sample) when the buffer is full.
    bool push(const Sample& s) {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t tail = tail_.load(std::memory_order_acquire);
        if (head - tail == capacity_) {
            dropped_count_ += 1;
            return false;
        }
        data_[head % capacity_] = s;
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    // Copies up to max_count samples into out and returns how many were copied.
    size_t pop_many(Sample* out, size_t max_count) {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        const size_t head = head_.load(std::memory_order_acquire);
        size_t count = head - tail;
        if (count > max_count) count = max_count;
        for (size_t i = 0; i < count; ++i) out[i] = data_[(tail + i) % capacity_];
        tail_.store(tail + count, std::memory_order_release);
        return count;
    }

    uint64_t dropped() const { return dropped_count_; }

private:
    std::vector<Sample> data_;
    size_t capacity_;
    std::atomic<size_t> head_{0};
    std::atomic<size_t> tail_{0};
    uint64_t dropped_count_ = 0;
};

// Code review: rename `count` to `n_copied` and `max_count` to `max_samples` in pop_many, and make
// push() report drops through a std::atomic<uint64_t> counter. The rest of the class is unchanged.
// Updated class:

class RingBuffer {
public:
    explicit RingBuffer(size_t capacity) : data_(capacity), capacity_(capacity) {}
)CODE";

// ---------------------------------------------------------------------------------------------
// 1. tokenizer
// ---------------------------------------------------------------------------------------------

void test_tokenizer(const Tokenizer& tok) {
    std::printf("\n=== tokenizer (GGUF metadata only: %d tokens, eos %d, %zu eog ids) ===\n", tok.n_vocab(), tok.eos(),
                tok.eog().size());
    for (const char* name : {"short", "ctx4k", "ctx8k"}) {
        const fs::path mp = fs::path(TRITFABRIC_ORACLE_ROOT) / name / "manifest.json";
        if (!fs::exists(mp)) {
            std::printf("  [%s] skipped (no oracle manifest)\n", name);
            continue;
        }
        const json::Value m = json::parse_file(mp);
        const json::Value* prompt = m.get("prompt");  // the text the oracle tokenized (oracle_dumper writes it)
        if (!prompt || !prompt->is_str() || !m.get("prompt_tokens")) {
            std::printf("  [%s] skipped (manifest without prompt text)\n", name);
            continue;
        }
        const std::string& text = prompt->str();
        const std::vector<int32_t> ref = m.get("prompt_tokens")->ints();
        const double t0 = now_ms();
        const std::vector<int32_t> ids = tok.encode(text);
        const double enc_ms = now_ms() - t0;
        size_t same = 0;
        for (size_t i = 0; i < std::min(ids.size(), ref.size()); ++i) same += ids[i] == ref[i];
        size_t first_diff = 0;
        while (first_diff < std::min(ids.size(), ref.size()) && ids[first_diff] == ref[first_diff]) ++first_diff;
        const bool exact = ids == ref;
        std::printf("  [%s] encode %zu bytes -> %zu tokens in %.2f ms; oracle prompt_tokens %zu: %zu/%zu identical %s\n",
                    name, text.size(), ids.size(), enc_ms, ref.size(), same, ref.size(), exact ? "(EXACT)" : "");
        check(exact, "[%s] prompt tokens differ from the oracle (first difference at %zu)", name, first_diff);
        check(m.get("prompt")->str() == text, "[%s] prompt file differs from the manifest prompt", name);
        check(tok.decode(ids) == text, "[%s] decode(encode(prompt)) != prompt", name);
        const std::vector<int32_t> gen = m.get("generated_tokens")->ints();
        const std::string gtxt = tok.decode(gen);
        const bool gen_ok = gtxt == m.get("generated_text")->str();
        std::printf("  [%s] decode(%zu generated_tokens) == oracle generated_text: %s\n", name, gen.size(), gen_ok ? "yes" : "NO");
        check(gen_ok, "[%s] decoded generated tokens differ from the oracle generated_text", name);
        // the oracle's generated text re-encodes to tokens that decode back to it
        check(tok.decode(tok.encode(gtxt)) == gtxt, "[%s] generated text round trip", name);
    }
    // code prompt, special-token parsing and multilingual round trips
    const std::vector<int32_t> code = tok.encode(kCodePrompt);
    check(tok.decode(code) == kCodePrompt, "code prompt round trip");
    std::printf("  [code] %zu tokens, round trip ok\n", code.size());
    const std::string chat = "<|im_start|>user\nHi there<|im_end|>\n";
    const std::vector<int32_t> cs = tok.encode(chat, true);
    const std::vector<int32_t> cn = tok.encode(chat, false);
    check(!cs.empty() && cs[0] == tok.token_id("<|im_start|>"), "parse_special: <|im_start|> not recognized");
    check(tok.decode(cs, true) == chat && tok.decode(cn, true) == chat, "special-token round trip");
    check(std::find(cn.begin(), cn.end(), tok.token_id("<|im_start|>")) == cn.end(), "special token parsed without parse_special");
    check(tok.is_eog(cfg::EOS_TOKEN), "EOS is not an EOG token");
    std::printf("  [special] parse_special %zu tokens vs plain %zu tokens; eog:", cs.size(), cn.size());
    for (const int32_t e : tok.eog()) std::printf(" %d", e);
    std::printf("\n");
}

// ---------------------------------------------------------------------------------------------
// 2. snapshots + speculative decoding
// ---------------------------------------------------------------------------------------------

struct Case {
    std::string name;
    std::vector<int32_t> prompt;
    std::vector<int32_t> oracle_gen;  // empty: no oracle
};

// Reference B = 1 trace: logits row per fed position and state digest per n_past.
struct Trace {
    std::map<int32_t, std::vector<float>> logits;  // position of the fed token -> logits row
    std::map<int32_t, uint64_t> digest;            // n_past after a step -> state digest
};

struct Engines {
    std::unique_ptr<Qwen4Engine> a, b;
};

EngineOptions engine_opts(int max_ctx, int threads, int max_verify) {
    EngineOptions eo;
    eo.max_ctx = max_ctx;
    eo.max_chunk = 512;
    eo.max_logit_rows = 1;
    eo.max_verify = max_verify;
    eo.n_threads = threads;
    return eo;
}

struct SpecCheck {
    SpecCheck(const Trace* r, Qwen4Engine* e) : ref(r), eng(e) {}
    const Trace* ref = nullptr;
    Qwen4Engine* eng = nullptr;
    int rows_checked = 0, rows_bad = 0, digests_checked = 0, digests_bad = 0;
    std::vector<int> m_seen;  // accepted drafts per verify step
    void on_step(const spec::StepInfo& s) {
        for (int i = 0; i < s.n_fed; ++i) {
            const auto it = ref->logits.find(s.pos_first + i);
            if (it == ref->logits.end()) continue;
            ++rows_checked;
            if (std::memcmp(it->second.data(), s.logits + static_cast<size_t>(i) * NV, NV * sizeof(float)) != 0) ++rows_bad;
        }
        if (s.n_drafted > 0) m_seen.push_back(s.n_fed - 1);
        const auto d = ref->digest.find(eng->n_past());
        if (d != ref->digest.end()) {
            ++digests_checked;
            if (d->second != eng->state().digest()) ++digests_bad;
        }
    }
};

SnapshotMeta load_snap(Qwen4Engine& e, const fs::path& p, uint64_t hash, SnapshotIoStats* st = nullptr) {
    SnapshotMeta meta;
    e.reset();
    const SnapshotIoStats s = e.state().load_snapshot(p, hash, &meta);
    if (st) *st = s;
    return meta;
}

spec::NgramDrafter drafter_of(Qwen4Engine& e) {
    spec::NgramDrafter d(e.options().max_ctx);
    d.push(std::span<const int32_t>(e.state().tokens(), static_cast<size_t>(e.n_past())));
    return d;
}

void print_gen(const char* what, const spec::GenResult& r, const ProfileStats* p) {
    const double ntok = static_cast<double>(r.tokens.size());
    std::printf("    %-22s %3zu tok %8.1f ms %6.2f tok/s", what, r.tokens.size(), r.ms, r.tok_per_s());
    if (p) std::printf("  %.3f GB/token", static_cast<double>(p->total_bytes()) / 1e9 / ntok);
    if (r.steps_verify > 0)
        std::printf("  | %d verify + %d B=1 steps (B=2/3/4: %lld/%lld/%lld, %d drafts skipped), accept %.1f%% (%lld/%lld), "
                    "%.2f tok/step, m-hist [%lld %lld %lld %lld], %d rollbacks %.1f ms",
                    r.steps_verify, r.steps_b1, static_cast<long long>(r.steps_by_b[2]), static_cast<long long>(r.steps_by_b[3]),
                    static_cast<long long>(r.steps_by_b[4]), r.skipped_drafts, 100.0 * r.acceptance(),
                    static_cast<long long>(r.accepted), static_cast<long long>(r.drafted), r.tokens_per_step(),
                    static_cast<long long>(r.accept_hist[0]), static_cast<long long>(r.accept_hist[1]),
                    static_cast<long long>(r.accept_hist[2]), static_cast<long long>(r.accept_hist[3]), r.rollbacks,
                    r.rollback_ms);
    std::printf("\n");
}

struct CaseSummary {
    std::string name;
    int n_prompt = 0;
    double prefill_ms = 0, save_ms = 0, load_ms = 0;
    uint64_t snap_bytes = 0;
    double b1_tps = 0, spec_tps = 0, b1_gbt = 0, spec_gbt = 0, acceptance = 0, tok_per_step = 0, acc_per_verify = 0;
    double ad_tps = 0, ad_gbt = 0, ad_tok_per_step = 0;  // cost-aware (adaptive) drafting
    bool parity = true;
};

CaseSummary run_case(const Case& c, Engines& en, const Tokenizer& tok, uint64_t hash, const Options& o) {
    CaseSummary sum;
    sum.name = c.name;
    sum.n_prompt = static_cast<int>(c.prompt.size());
    const int fails0 = g_failures;
    Qwen4Engine& A = *en.a;
    Qwen4Engine& B = *en.b;
    const fs::path snap = fs::path(TRITFABRIC_SNAPSHOT_DIR) / ("test_" + c.name + ".tfss");
    std::printf("\n=== case %s: %zu prompt tokens, %d generated ===\n", c.name.c_str(), c.prompt.size(), o.n_gen);

    // ---- a. prefill + snapshot save
    A.reset();
    double t0 = now_ms();
    const std::span<const float> plg = A.forward(c.prompt, 0);
    sum.prefill_ms = now_ms() - t0;
    std::vector<float> prefill_logits(plg.begin(), plg.end());
    const uint64_t prefill_digest = A.state().digest();
    SnapshotMeta meta;
    meta.model_hash = hash;
    meta.logits = prefill_logits;
    meta.next_token = spec::argmax(prefill_logits);
    const SnapshotIoStats ss = A.state().save_snapshot(snap, meta);
    sum.save_ms = ss.ms;
    sum.snap_bytes = ss.file_bytes;
    std::printf("  prefill %.1f ms (%.1f tok/s); snapshot %s: %.1f MB saved in %.1f ms\n", sum.prefill_ms,
                1000.0 * static_cast<double>(c.prompt.size()) / sum.prefill_ms, snap.filename().string().c_str(),
                static_cast<double>(ss.file_bytes) / 1e6, ss.ms);

    // ---- b. B = 1 reference with per-step trace
    Trace ref;
    spec::GenOptions go;
    go.n_gen = o.n_gen;
    go.on_step = [&](const spec::StepInfo& s) {
        ref.logits[s.pos_first].assign(s.logits, s.logits + NV);
        ref.digest[A.n_past()] = A.state().digest();
    };
    const spec::GenResult r1 = spec::generate(A, prefill_logits, nullptr, go);
    const std::vector<int32_t>& gold = r1.tokens;
    if (!c.oracle_gen.empty()) {
        size_t same = 0;
        for (size_t i = 0; i < std::min(gold.size(), c.oracle_gen.size()); ++i) same += gold[i] == c.oracle_gen[i];
        std::printf("  B=1 greedy vs oracle generated_tokens: %zu/%zu identical\n", same, c.oracle_gen.size());
        check(gold == std::vector<int32_t>(c.oracle_gen.begin(), c.oracle_gen.begin() + std::min<size_t>(c.oracle_gen.size(), gold.size())),
              "[%s] B=1 greedy differs from the oracle", c.name.c_str());
    }
    {
        std::string txt = tok.decode(gold);
        std::replace(txt.begin(), txt.end(), '\n', ' ');
        if (txt.size() > 160) txt.resize(160);
        std::printf("  B=1 text: \"%s\"\n", txt.c_str());
    }

    // ---- c. fresh engine: snapshot load + B = 1 decode
    SnapshotIoStats ls;
    SnapshotMeta lm = load_snap(B, snap, hash, &ls);
    sum.load_ms = ls.ms;
    std::printf("  snapshot load into a fresh engine: %.1f MB in %.1f ms (%.2f GB/s), n_past %d\n",
                static_cast<double>(ls.file_bytes) / 1e6, ls.ms, static_cast<double>(ls.file_bytes) / 1e6 / ls.ms, B.n_past());
    check(B.n_past() == static_cast<int>(c.prompt.size()), "[%s] loaded n_past", c.name.c_str());
    check(B.state().digest() == prefill_digest, "[%s] loaded state digest differs from the saved state", c.name.c_str());
    check(lm.logits == prefill_logits && lm.next_token == meta.next_token, "[%s] loaded logits / next token", c.name.c_str());
    {
        spec::GenOptions g1;
        g1.n_gen = o.n_gen;
        const spec::GenResult rb = spec::generate(B, lm.logits, nullptr, g1);
        check(rb.tokens == gold, "[%s] B=1 decode after snapshot load differs", c.name.c_str());
        std::printf("  B=1 decode from the loaded snapshot: %s\n", rb.tokens == gold ? "64/64 identical" : "DIFFERS");
    }

    // ---- d. n-gram speculative K = 3 with full parity checks
    {
        load_snap(B, snap, hash);
        spec::NgramDrafter dr = drafter_of(B);
        SpecCheck sc{&ref, &B};
        spec::GenOptions gs;
        gs.n_gen = o.n_gen;
        gs.spec_k = 3;
        gs.adaptive = false;  // verify every draft the n-gram index finds (maximum coverage)
        gs.on_step = [&](const spec::StepInfo& s) { sc.on_step(s); };
        const spec::GenResult rs = spec::generate(B, lm.logits, &dr, gs);
        size_t same = 0;
        for (size_t i = 0; i < std::min(rs.tokens.size(), gold.size()); ++i) same += rs.tokens[i] == gold[i];
        std::printf("  spec n-gram K=3: tokens %zu/%zu identical, logits rows %d/%d bit-identical, state digests %d/%d identical\n",
                    same, gold.size(), sc.rows_checked - sc.rows_bad, sc.rows_checked, sc.digests_checked - sc.digests_bad,
                    sc.digests_checked);
        print_gen("(parity run)", rs, nullptr);
        check(rs.tokens == gold, "[%s] speculative tokens differ from B=1", c.name.c_str());
        check(sc.rows_bad == 0 && sc.digests_bad == 0, "[%s] speculative logits / state not bit-identical", c.name.c_str());
    }

    // ---- e. forced partial rejections: m = 0, 1, 2, 3, 0, 1, ...
    {
        load_snap(B, snap, hash);
        const size_t n_prompt = c.prompt.size();
        int step = 0;
        std::vector<int> want;
        SpecCheck sc{&ref, &B};
        spec::GenOptions gf;
        gf.n_gen = o.n_gen;
        gf.spec_k = 3;
        gf.draft_fn = [&](std::span<const int32_t> hist, int32_t* out, int k_max) {
            const size_t e = hist.size() - n_prompt;  // tokens emitted so far; gold[e] is the next one
            const int m = step++ % 4;
            int k = 0;
            for (; k < k_max && e + static_cast<size_t>(k) < gold.size(); ++k) out[k] = gold[e + static_cast<size_t>(k)];
            if (m < k) out[m] = (out[m] + 1) % cfg::N_VOCAB;  // wrong draft at position m
            want.push_back(std::min(m, k));
            return k;
        };
        gf.on_step = [&](const spec::StepInfo& s) { sc.on_step(s); };
        spec::NgramDrafter dr = drafter_of(B);
        const spec::GenResult rf = spec::generate(B, lm.logits, &dr, gf);
        std::printf("  forced rejections: m-hist [m=0:%lld m=1:%lld m=2:%lld m=3:%lld], %s, logits rows %d/%d, digests %d/%d\n",
                    static_cast<long long>(rf.accept_hist[0]), static_cast<long long>(rf.accept_hist[1]),
                    static_cast<long long>(rf.accept_hist[2]), static_cast<long long>(rf.accept_hist[3]),
                    rf.tokens == gold ? "tokens identical" : "TOKENS DIFFER", sc.rows_checked - sc.rows_bad, sc.rows_checked,
                    sc.digests_checked - sc.digests_bad, sc.digests_checked);
        check(rf.tokens == gold, "[%s] forced-rejection tokens differ from B=1", c.name.c_str());
        check(sc.m_seen == want, "[%s] forced acceptance pattern not reproduced", c.name.c_str());
        for (int m = 0; m <= 3; ++m)
            check(rf.accept_hist[static_cast<size_t>(m)] > 0, "[%s] acceptance count m=%d never exercised", c.name.c_str(), m);
        check(sc.rows_bad == 0 && sc.digests_bad == 0, "[%s] forced-rejection logits / state not bit-identical", c.name.c_str());
    }

    // ---- f. timing: B = 1 vs spec fixed K = 3 vs cost-aware K <= 3 (interleaved reps, no hooks)
    constexpr int kModes = 3;
    const char* mode_name[kModes] = {"B=1", "spec K=3 fixed", "spec K<=3 adaptive"};
    std::vector<double> tps_v[kModes], gbt_v[kModes], acc_v[kModes], tstep_v[kModes], apv_v[kModes];
    for (int rep = 0; rep < o.reps; ++rep) {
        for (int mode = 0; mode < kModes; ++mode) {
            load_snap(B, snap, hash);
            spec::NgramDrafter dr = drafter_of(B);
            ProfileStats p;
            spec::GenOptions g;
            g.n_gen = o.n_gen;
            g.spec_k = mode == 0 ? 0 : 3;
            g.adaptive = mode == 2;
            g.prof = &p;
            const spec::GenResult r = spec::generate(B, lm.logits, &dr, g);
            check(r.tokens == gold, "[%s] timing run %d/%s tokens differ", c.name.c_str(), rep, mode_name[mode]);
            const double gbt = static_cast<double>(p.total_bytes()) / 1e9 / static_cast<double>(r.tokens.size());
            char what[64];
            std::snprintf(what, sizeof(what), "rep %d %s", rep, mode_name[mode]);
            print_gen(what, r, &p);
            tps_v[mode].push_back(r.tok_per_s());
            gbt_v[mode].push_back(gbt);
            acc_v[mode].push_back(r.acceptance());
            tstep_v[mode].push_back(r.tokens_per_step());
            apv_v[mode].push_back(r.steps_verify ? static_cast<double>(r.accepted) / r.steps_verify : 0.0);
        }
    }
    sum.b1_tps = median(tps_v[0]);
    sum.b1_gbt = median(gbt_v[0]);
    sum.spec_tps = median(tps_v[1]);
    sum.spec_gbt = median(gbt_v[1]);
    sum.acceptance = median(acc_v[1]);
    sum.tok_per_step = median(tstep_v[1]);
    sum.acc_per_verify = median(apv_v[1]);
    sum.ad_tps = median(tps_v[2]);
    sum.ad_gbt = median(gbt_v[2]);
    sum.ad_tok_per_step = median(tstep_v[2]);
    std::printf("  median over %d reps: B=1 %.2f tok/s (%.3f GB/token) | fixed K=3 %.2f tok/s (%.3f GB/token) = %.2fx, "
                "acceptance %.1f%%, %.2f tokens/step, %.2f accepted drafts/verify | adaptive %.2f tok/s (%.3f GB/token) = "
                "%.2fx, %.2f tokens/step\n",
                o.reps, sum.b1_tps, sum.b1_gbt, sum.spec_tps, sum.spec_gbt, sum.spec_tps / sum.b1_tps, 100.0 * sum.acceptance,
                sum.tok_per_step, sum.acc_per_verify, sum.ad_tps, sum.ad_gbt, sum.ad_tps / sum.b1_tps, sum.ad_tok_per_step);
    sum.parity = g_failures == fails0;
    return sum;
}

// ---------------------------------------------------------------------------------------------
// 3. synthetic 64k snapshot
// ---------------------------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float gauss() {
        const uint64_t r = next();
        const float u = static_cast<float>(r & 0xffff) + static_cast<float>((r >> 16) & 0xffff) +
                        static_cast<float>((r >> 32) & 0xffff) + static_cast<float>(r >> 48);
        return (u * (1.0f / 65536.0f) - 2.0f) * 1.7320508f;
    }
};

// kCtx 65,536 (CTest snapshot_and_spec) or 131,072 (M6, CTest snapshot_synthetic_128k, --only snap128k: the full
// 128k Q8 KV slice, ~1.7 GB file, plus the refusal of a cache whose max_ctx is smaller than the snapshot)
void test_snapshot_synthetic(const Qwen4Model& model, uint64_t hash, const Options& o, const int kCtx) {
    const std::string tag = "[" + std::to_string(kCtx / 1024) + "k]";
    std::printf("\n=== synthetic %d-token snapshot ===\n", kCtx);
    Qwen4Engine eng(model, engine_opts(kCtx, o.threads, 0));
    StateCache& st = eng.state();
    double t0 = now_ms();
    constexpr int kChunk = 1024;
    const int n_chunks = kCtx / kChunk;
    eng.pool().parallel_for(static_cast<int64_t>(cfg::N_QSA_LAYERS) * n_chunks, [&](int64_t ib, int64_t ie, int) {
        alignas(32) float buf[cfg::HEAD_DIM];
        for (int64_t it = ib; it < ie; ++it) {
            const int L = static_cast<int>(it / n_chunks);
            const int ch = static_cast<int>(it % n_chunks);
            Rng rng{0x1234567ull ^ (static_cast<uint64_t>(L) << 40) ^ (static_cast<uint64_t>(ch + 1) * 0x9e3779b97f4a7c15ull)};
            for (int c = ch * kChunk; c < (ch + 1) * kChunk; ++c) {
                for (int h = 0; h < cfg::N_KV_HEADS; ++h) {
                    for (float& x : buf) x = rng.gauss();
                    kern::quantize_row_q8_0(buf, st.k_cell(L, c) + h * StateCache::kKvBlocksPerHead, cfg::HEAD_DIM);
                    for (float& x : buf) x = rng.gauss();
                    kern::quantize_row_q8_0(buf, st.v_cell(L, c) + h * StateCache::kKvBlocksPerHead, cfg::HEAD_DIM);
                }
                for (int i = 0; i < cfg::QSA_IDX_DIM; ++i) buf[i] = rng.gauss();
                kern::quantize_row_q8_0(buf, st.idx_raw(L, c), cfg::QSA_IDX_DIM);
                if (c % cfg::QSA_COMPRESS == 0) {
                    for (int i = 0; i < cfg::QSA_IDX_DIM; ++i) buf[i] = rng.gauss();
                    kern::quantize_row_q8_0(buf, st.idx_pooled(L, c / cfg::QSA_COMPRESS), cfg::QSA_IDX_DIM);
                }
            }
        }
    });
    {
        std::vector<float> rec(StateCache::kRecurrentFloats);
        Rng rng{42};
        for (float& x : rec) x = rng.gauss() * 0.05f;
        st.load_recurrent(rec.data());
        for (int c = 0; c < kCtx; ++c) st.tokens()[c] = static_cast<int32_t>(rng.next() % 200000u) + 1000;
    }
    st.set_n_past(kCtx);
    const double fill_ms = now_ms() - t0;
    const uint64_t d0 = st.digest();
    const fs::path p = fs::path(TRITFABRIC_SNAPSHOT_DIR) / ("synthetic_" + std::to_string(kCtx / 1024) + "k.tfss");
    SnapshotMeta meta;
    meta.model_hash = hash;
    meta.logits.assign(NV, 0.5f);
    meta.next_token = 7;
    std::vector<double> save_ms, load_ms, load2_ms;
    uint64_t bytes = 0;
    for (int rep = 0; rep < std::max(o.reps, 1); ++rep) {
        const SnapshotIoStats s = st.save_snapshot(p, meta);
        save_ms.push_back(s.ms);
        bytes = s.file_bytes;
        // scramble the live state, then restore it from the file
        st.clear();
        std::memset(st.k_cell(0, 0), 0x5a, 1 << 20);
        std::memset(st.tokens(), 0, 1 << 16);
        SnapshotMeta lm;
        const SnapshotIoStats l = st.load_snapshot(p, hash, &lm);
        load_ms.push_back(l.ms);
        check(st.n_past() == kCtx && st.digest() == d0, "%s digest after load differs (rep %d)", tag.c_str(), rep);
        check(lm.next_token == 7 && lm.logits == meta.logits, "%s metadata round trip", tag.c_str());
        // an immediate second load (whatever the first left in the OS file cache)
        const SnapshotIoStats l2 = st.load_snapshot(p, hash, &lm);
        load2_ms.push_back(l2.ms);
        check(st.digest() == d0, "%s digest after second load differs (rep %d)", tag.c_str(), rep);
        std::printf("  rep %d: save %.1f ms (%.2f GB/s), load %.1f ms (%.2f GB/s), reload %.1f ms (%.2f GB/s)\n", rep, s.ms,
                    static_cast<double>(bytes) / 1e6 / s.ms, l.ms, static_cast<double>(bytes) / 1e6 / l.ms, l2.ms,
                    static_cast<double>(bytes) / 1e6 / l2.ms);
    }
    // a different model hash must be refused
    bool refused = false;
    try {
        SnapshotMeta lm;
        st.load_snapshot(p, hash ^ 1, &lm);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    check(refused, "%s snapshot of another model hash was accepted", tag.c_str());
    // a cache with a smaller max_ctx must refuse the snapshot before touching its state
    bool small_refused = false;
    {
        StateCache small(kCtx / 2);
        try {
            SnapshotMeta lm;
            small.load_snapshot(p, hash, &lm);
        } catch (const std::runtime_error&) {
            small_refused = small.n_past() == 0;
        }
    }
    check(small_refused, "%s snapshot loaded into a cache with max_ctx %d", tag.c_str(), kCtx / 2);
    std::printf("  %s snapshot: %.1f MB (%.3f GiB), fill %.0f ms, median save %.1f ms, median load %.1f ms, median reload "
                "%.1f ms, digest round trip %s, foreign-model refusal %s, max_ctx %d refusal %s\n",
                tag.c_str(), static_cast<double>(bytes) / 1e6, static_cast<double>(bytes) / 1073741824.0, fill_ms, median(save_ms),
                median(load_ms), median(load2_ms), g_failures == 0 ? "ok" : "check failures", refused ? "ok" : "MISSING", kCtx / 2,
                small_refused ? "ok" : "MISSING");
    std::error_code ec;
    fs::remove(p, ec);  // 0.9 GB (64k) / 1.7 GB (128k): not kept
}

// ---------------------------------------------------------------------------------------------
// --only bench: per-op cost of one B = 4 verify (+ full accept) vs one B = 1 step, interleaved
// ---------------------------------------------------------------------------------------------

void bench_verify(const Qwen4Model& model, const Tokenizer& tok, const Options& o) {
    const std::vector<int32_t> prompt = tok.encode(kCodePrompt);
    Qwen4Engine eng(model, engine_opts(2048, o.threads, 4));
    eng.forward(prompt, 0);
    const int steps = std::max(o.reps, 1) * 4;
    ProfileStats p1, p4, pg;
    std::vector<double> ms1, ms4, msg;
    // the same token ids every step: their PLE n-gram rows stay resident (no page-fault noise)
    const int32_t batch[4] = {1001, 1002, 1003, 1004};
    for (int s = 0; s < steps; ++s) {
        ProfileStats a, b, c;
        double t0 = now_ms();
        eng.forward(std::span<const int32_t>(batch, 1), eng.n_past(), false, nullptr, &a);
        ms1.push_back(now_ms() - t0);
        t0 = now_ms();
        eng.verify(batch, &b);
        eng.accept(4, &b);
        ms4.push_back(now_ms() - t0);
        t0 = now_ms();  // oracle B = 4 ubatch numerics (repack gemm / tinyBLAS): the speed reference
        eng.forward(batch, eng.n_past(), true, nullptr, &c);
        msg.push_back(now_ms() - t0);
        if (s == 0) continue;  // warm-up
        for (int i = 0; i < kProfOps; ++i) {
            p1.ticks[i] += a.ticks[i];
            p1.bytes[i] += a.bytes[i];
            p4.ticks[i] += b.ticks[i];
            p4.bytes[i] += b.bytes[i];
            pg.ticks[i] += c.ticks[i];
        }
    }
    ms1.erase(ms1.begin());
    ms4.erase(ms4.begin());
    msg.erase(msg.begin());
    const double n = static_cast<double>(steps - 1);
    std::printf("\n=== bench: B=1 step vs B=4 verify (decode numerics) vs B=4 forward (oracle ubatch numerics), %d steps, "
                "n_past ~%d ===\n",
                steps - 1, eng.n_past());
    std::printf("  %-15s %9s %9s %7s %9s | %9s %9s\n", "op", "B1_ms", "B4v_ms", "ratio", "B4g_ms", "B1_MB", "B4_MB");
    for (int i = 0; i < kProfOps; ++i) {
        const double a = qpc_to_ms(p1.ticks[i]) / n, b = qpc_to_ms(p4.ticks[i]) / n, g = qpc_to_ms(pg.ticks[i]) / n;
        std::printf("  %-15s %9.2f %9.2f %6.2fx %9.2f | %9.1f %9.1f\n", kProfOpNames[i], a, b, a > 0 ? b / a : 0.0, g,
                    static_cast<double>(p1.bytes[i]) / 1e6 / n, static_cast<double>(p4.bytes[i]) / 1e6 / n);
    }
    std::printf("  median wall: B=1 %.1f ms/step, B=4 verify %.1f ms (%.2fx), B=4 oracle-numerics forward %.1f ms (%.2fx)\n",
                median(ms1), median(ms4), median(ms4) / median(ms1), median(msg), median(msg) / median(ms1));
    // verify cost by batch size (interleaved with B = 1 steps)
    std::vector<double> mb[5];
    for (int s = 0; s < steps; ++s) {
        double t0 = now_ms();
        eng.forward(std::span<const int32_t>(batch, 1), eng.n_past());
        mb[1].push_back(now_ms() - t0);
        for (int B = 2; B <= 4; ++B) {
            t0 = now_ms();
            eng.verify(std::span<const int32_t>(batch, static_cast<size_t>(B)));
            eng.accept(B);
            mb[B].push_back(now_ms() - t0);
        }
    }
    std::printf("  verify cost by B (median ms, ratio to B=1):");
    for (int B = 1; B <= 4; ++B) std::printf("  B=%d %.1f (%.2fx)", B, median(mb[B]), median(mb[B]) / median(mb[1]));
    std::printf("\n");
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--model" && (v = next())) o.model = v;
        else if (a == "--only" && (v = next())) o.only = v;
        else if (a == "--cases" && (v = next())) {
            o.cases.clear();
            std::string s = v;
            size_t p = 0;
            while (p <= s.size()) {
                const size_t q = s.find(',', p);
                const std::string c = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!c.empty()) o.cases.push_back(c);
                if (q == std::string::npos) break;
                p = q + 1;
            }
        } else if (a == "--threads" && (v = next())) o.threads = std::atoi(v);
        else if (a == "--reps" && (v = next())) o.reps = std::atoi(v);
        else if (a == "--n-gen" && (v = next())) o.n_gen = std::atoi(v);
        else if (a == "--skip-64k") o.skip_64k = true;
        else if (a == "--priority" && (v = next())) o.high_priority = std::string(v) == "high";
        else return false;
    }
    return o.threads > 0 && o.reps >= 0 && o.n_gen > 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, o)) {
        std::fprintf(stderr,
                     "usage: test_snapshot_and_spec [--model <gguf>] [--only tokenizer|spec|snap64k|snap128k] [--cases short,ctx4k,code]\n"
                     "                              [--threads 6] [--reps 3] [--n-gen 64] [--skip-64k] [--priority high|normal]\n");
        return 2;
    }
    if (o.high_priority) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    try {
        const double t0 = now_ms();
        Qwen4Model model(o.model);
        const uint64_t hash = model_fingerprint(*model.gguf);
        Tokenizer tok(*model.gguf);
        std::printf("model + tokenizer loaded in %.0f ms (fingerprint %016llx)\n", now_ms() - t0,
                    static_cast<unsigned long long>(hash));

        if (o.only.empty() || o.only == "tokenizer") test_tokenizer(tok);
        if (o.only == "bench") bench_verify(model, tok, o);

        std::vector<CaseSummary> sums;
        if (o.only.empty() || o.only == "spec") {
            std::vector<Case> cases;
            for (const std::string& name : o.cases) {
                Case c;
                c.name = name;
                if (name == "code") {
                    c.prompt = tok.encode(kCodePrompt);
                } else {
                    const json::Value m = json::parse_file(fs::path(TRITFABRIC_ORACLE_ROOT) / name / "manifest.json");
                    c.prompt = m.get("prompt_tokens")->ints();
                    c.oracle_gen = m.get("generated_tokens")->ints();
                    if (static_cast<int>(c.oracle_gen.size()) > o.n_gen) c.oracle_gen.resize(static_cast<size_t>(o.n_gen));
                }
                cases.push_back(std::move(c));
            }
            size_t longest = 0;
            for (const Case& c : cases) longest = std::max(longest, c.prompt.size());
            const int max_ctx = static_cast<int>((longest + static_cast<size_t>(o.n_gen) + 16 + 255) / 256 * 256);
            Engines en;
            en.a = std::make_unique<Qwen4Engine>(model, engine_opts(max_ctx, o.threads, 4));
            en.b = std::make_unique<Qwen4Engine>(model, engine_opts(max_ctx, o.threads, 4));
            std::printf("\nengines: max_ctx %d, max_verify 4, %d threads, state %.0f MiB each (incl. GDN shadow bank)\n",
                        max_ctx, o.threads, static_cast<double>(en.a->state_bytes()) / 1048576.0);
            for (const Case& c : cases) sums.push_back(run_case(c, en, tok, hash, o));
        }

        if (!o.skip_64k && (o.only.empty() || o.only == "snap64k")) test_snapshot_synthetic(model, hash, o, 65536);
        if (o.only == "snap128k") test_snapshot_synthetic(model, hash, o, 131072);  // M6: CTest snapshot_synthetic_128k

        if (!sums.empty()) {
            std::printf("\n=== summary (n_gen %d, %d threads, median of %d reps) ===\n", o.n_gen, o.threads, o.reps);
            std::printf("  %-6s %6s %10s %8s %8s %8s | %8s %8s %8s %8s | %8s %8s %8s %8s %8s %8s\n", "case", "prompt",
                        "prefill_ms", "snap_MB", "save_ms", "load_ms", "B1_tok/s", "K3_tok/s", "K3_x", "accept", "K3_t/step",
                        "AD_tok/s", "AD_x", "B1_GB/t", "K3_GB/t", "AD_GB/t");
            for (const CaseSummary& s : sums)
                std::printf("  %-6s %6d %10.1f %8.1f %8.1f %8.1f | %8.2f %8.2f %7.2fx %7.1f%% | %8.2f %8.2f %7.2fx %8.3f %8.3f "
                            "%8.3f %s\n",
                            s.name.c_str(), s.n_prompt, s.prefill_ms, static_cast<double>(s.snap_bytes) / 1e6, s.save_ms,
                            s.load_ms, s.b1_tps, s.spec_tps, s.spec_tps / s.b1_tps, 100.0 * s.acceptance, s.tok_per_step,
                            s.ad_tps, s.ad_tps / s.b1_tps, s.b1_gbt, s.spec_gbt, s.ad_gbt, s.parity ? "PARITY OK" : "PARITY FAIL");
            for (const CaseSummary& s : sums)
                if (s.name == "ctx4k") check(s.load_ms < 1000.0, "ctx4k snapshot load %.1f ms >= 1 s", s.load_ms);
        }
        std::printf("\npeak RSS %.0f MiB\n", peak_rss_mib());
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
    std::printf("%s (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
