// TritFabric — built-in lightweight QueryPerformanceCounter per-op profiler.
//
// Usage: pass a ProfileStats* to Qwen4Engine::forward(). With nullptr (the default)
// every scope reduces to one predictable null test, so the disabled cost is zero
// for practical purposes. Scopes are flat (never nested), so
//
//     unaccounted_gap = total_step - sum(buckets)
//
// is exactly the time spent outside every instrumented region (hook emission,
// loop glue, per-chunk bookkeeping). Each bucket also accumulates the compulsory
// bytes it must touch per step (weights, KV rows, indexer keys, GDN state), so a
// ms number always comes with its bytes/token and effective GB/s.
//
// Buckets (decode-step taxonomy, WP-1.3):
//   ple            token embedding, PLE n-gram rows, PLE block (layer 1)
//   hc_gemv        Hyper-Connection down/inject + up GEMVs (40 layers x 2 mixers + head mixer)
//   hc_misc        HC RMSNorm / gating / combine, hc_init, head norms
//   gdn_gemv       GDN qkv_gate, beta_alpha, ssm_out GEMVs
//   gdn_recurrence GDN gates, conv4+SiLU, L2 norm, f32 delta-rule recurrence, gated norm
//   qsa_proj       QSA q/k/v/o + indexer q/k GEMVs, q/k norms, RoPE, FWHT, KV-cache writes, output gate
//   qsa_indexer    indexer raw-key cache, pooling, indexer q norm/RoPE, pooled-key scoring
//   qsa_topk       Top-512 pool selection + compact kv_rows construction
//   qsa_fa         compact kv_rows GQA-8 Q8_0 sparse flash attention
//   router         MoE router GEMV + softmax + top-8 + normalization
//   moe_ptq1       routed experts: FWHT/Q8_0 input, PTQ1_0 gate/up/down, SwiGLU, weighted sum
//   moe_shexp      shared expert + shared gate
//   lm_head        Q6_K output projection
//
// WP-1.3c fused dispatches (attribution follows the dispatch that runs the work):
//   * hc_gemv includes the HC pre-gating (scalar-expf sigmoid mix), fused as the up GEMV's epilogue;
//   * gdn_gemv / qsa_proj / moe_shexp include the residual hc_combine, fused into the block output
//     projection (ssm_out / attn_output / shared down); hc_misc keeps the 2*sigmoid(inject) coefficients;
//   * router + shared-expert gate/up (+ SwiGLU) run as ONE dispatch whose time is split between the
//     router and moe_shexp buckets in proportion to their weight bytes (ProfSplitScope);
//   * gdn_recurrence keeps its scope (gates, conv4, L2, recurrence, gated norm) in one dispatch.
#pragma once

#include <windows.h>

#include <cstdint>

namespace tritfabric {

enum class ProfOp : uint8_t {
    ple,
    hc_gemv,
    hc_misc,
    gdn_gemv,
    gdn_recurrence,
    qsa_proj,
    qsa_indexer,
    qsa_topk,
    qsa_fa,
    router,
    moe_ptq1,
    moe_shexp,
    lm_head,
    kCount
};

inline constexpr int kProfOps = static_cast<int>(ProfOp::kCount);

inline constexpr const char* kProfOpNames[kProfOps] = {
    "ple",      "hc_gemv",  "hc_misc",   "gdn_gemv", "gdn_recurrence", "qsa_proj", "qsa_indexer",
    "qsa_topk", "qsa_fa",   "router",    "moe_ptq1", "moe_shexp",      "lm_head"};

inline int64_t qpc_now() noexcept {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return c.QuadPart;
}

inline int64_t qpc_freq() noexcept {
    static const int64_t f = [] {
        LARGE_INTEGER q;
        QueryPerformanceFrequency(&q);
        return q.QuadPart;
    }();
    return f;
}

inline double qpc_to_ms(int64_t ticks) noexcept {
    return static_cast<double>(ticks) * 1e3 / static_cast<double>(qpc_freq());
}

struct ProfileStats {
    int64_t  ticks[kProfOps] = {};   // QPC ticks per bucket
    uint64_t bytes[kProfOps] = {};   // compulsory bytes touched per bucket
    uint64_t calls[kProfOps] = {};   // scope entries per bucket
    int64_t  total_ticks = 0;        // total_step: wall time of every profiled forward()
    int64_t  n_steps = 0;            // profiled forward() calls
    int64_t  n_tokens = 0;           // tokens processed by them
    ProfOp   cur = ProfOp::ple;      // bucket of the active scope (byte attribution)

    // QSA counters (summed over layers and tokens)
    uint64_t qsa_pools_scored = 0;   // pooled keys scored by the indexer
    uint64_t qsa_rows = 0;           // compact kv_rows attended (per KV head group)
    uint64_t qsa_selects = 0;        // Top-K selections performed
    uint64_t qsa_topk_fallbacks = 0; // selections that needed the exact partial_sort replay

    // Optional prefill QSA pool-overlap probe (zero cost when false; runs outside timed scopes)
    bool track_qsa_overlap = false;
    double   qsa_jaccard_sum = 0.0;  // sum of adjacent-token Top-K pool Jaccard ratios
    uint64_t qsa_jaccard_pairs = 0;  // number of sparse adjacent token pairs (nv > TOPK_POOLS)
    uint64_t qsa_w16_refs = 0, qsa_w16_uniq = 0;  // pool references vs unique pools per 16-tok window
    uint64_t qsa_w32_refs = 0, qsa_w32_uniq = 0;  // per 32-tok window
    uint64_t qsa_w64_refs = 0, qsa_w64_uniq = 0;  // per 64-tok window

    // WP-3.1b M5 accelerator attribution per bucket (filled by a device backend bound with
    // Fpga1768Backend::set_profile(); all zero on the host-only path). Bucket ticks above stay the
    // wall time of the scope (host compute + these link / wait shares).
    int64_t  acc_wait_ticks[kProfOps] = {};   // host blocked in the completion poll (FPGA critical path)
    int64_t  acc_link_ticks[kProfOps] = {};   // activation staging + doorbell + output copy-out
    uint64_t acc_cycles[kProfOps] = {};       // device core cycles (completion records)
    uint64_t acc_descs[kProfOps] = {};        // device descriptors
    uint64_t acc_doorbells[kProfOps] = {};
    uint64_t acc_ddr_bytes[kProfOps] = {};    // device DDR4 bytes streamed (core_stream_words x 72)
    uint64_t acc_pcie_bytes[kProfOps] = {};   // PCIe payload: activations up + outputs down

    void reset() noexcept { *this = ProfileStats{}; }
    void add_bytes(uint64_t n) noexcept { bytes[static_cast<int>(cur)] += n; }

    double ms(ProfOp op) const noexcept { return qpc_to_ms(ticks[static_cast<int>(op)]); }
    double total_ms() const noexcept { return qpc_to_ms(total_ticks); }
    double sum_ms() const noexcept {
        int64_t s = 0;
        for (int i = 0; i < kProfOps; ++i) s += ticks[i];
        return qpc_to_ms(s);
    }
    double gap_ms() const noexcept { return total_ms() - sum_ms(); }
    uint64_t total_bytes() const noexcept {
        uint64_t s = 0;
        for (int i = 0; i < kProfOps; ++i) s += bytes[i];
        return s;
    }
    static int64_t sum_of(const int64_t (&a)[kProfOps]) noexcept {
        int64_t s = 0;
        for (int i = 0; i < kProfOps; ++i) s += a[i];
        return s;
    }
    static uint64_t sum_of(const uint64_t (&a)[kProfOps]) noexcept {
        uint64_t s = 0;
        for (int i = 0; i < kProfOps; ++i) s += a[i];
        return s;
    }
    double acc_wait_ms() const noexcept { return qpc_to_ms(sum_of(acc_wait_ticks)); }
    double acc_link_ms() const noexcept { return qpc_to_ms(sum_of(acc_link_ticks)); }
};

// RAII bucket timer. Scopes must not nest (the gap accounting relies on it).
class ProfScope {
public:
    ProfScope(ProfileStats* p, ProfOp op) noexcept : p_(p), op_(op) {
        if (p_) {
            p_->cur = op_;
            t0_ = qpc_now();
        }
    }
    ~ProfScope() {
        if (p_) {
            const int i = static_cast<int>(op_);
            p_->ticks[i] += qpc_now() - t0_;
            p_->calls[i] += 1;
        }
    }
    ProfScope(const ProfScope&) = delete;
    ProfScope& operator=(const ProfScope&) = delete;

private:
    ProfileStats* p_;
    ProfOp op_;
    int64_t t0_ = 0;
};

// Times ONE fused dispatch whose work belongs to two buckets (WP-1.3c: router + shared-expert
// gate/up read the same input and run as one memory-bound dispatch). The ticks are attributed in
// proportion to the weight bytes each bucket streams, the bytes are added here (callers must not
// add them again). Like ProfScope it must not nest; the total stays exact for the gap accounting.
class ProfSplitScope {
public:
    ProfSplitScope(ProfileStats* p, ProfOp a, uint64_t bytes_a, ProfOp b, uint64_t bytes_b) noexcept
        : p_(p), a_(a), b_(b), ba_(bytes_a), bb_(bytes_b) {
        if (p_) {
            p_->cur = a_;
            t0_ = qpc_now();
        }
    }
    ~ProfSplitScope() {
        if (!p_) return;
        const int64_t dt = qpc_now() - t0_;
        const uint64_t tot = ba_ + bb_;
        const int64_t da =
            tot ? static_cast<int64_t>(static_cast<double>(dt) * static_cast<double>(ba_) / static_cast<double>(tot)) : dt;
        const int ia = static_cast<int>(a_), ib = static_cast<int>(b_);
        p_->ticks[ia] += da;
        p_->ticks[ib] += dt - da;
        p_->bytes[ia] += ba_;
        p_->bytes[ib] += bb_;
        p_->calls[ia] += 1;
        p_->calls[ib] += 1;
    }
    ProfSplitScope(const ProfSplitScope&) = delete;
    ProfSplitScope& operator=(const ProfSplitScope&) = delete;

private:
    ProfileStats* p_;
    ProfOp a_, b_;
    uint64_t ba_, bb_;
    int64_t t0_ = 0;
};

}  // namespace tritfabric

#define TF_PROF_CAT2(a, b) a##b
#define TF_PROF_CAT(a, b) TF_PROF_CAT2(a, b)
// TF_PROF(stats_ptr, bucket): times the rest of the enclosing block into `bucket`.
#define TF_PROF(stats, op) ::tritfabric::ProfScope TF_PROF_CAT(tf_prof_scope_, __LINE__)((stats), ::tritfabric::ProfOp::op)
