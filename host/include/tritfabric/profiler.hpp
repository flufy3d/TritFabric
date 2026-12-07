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

}  // namespace tritfabric

#define TF_PROF_CAT2(a, b) a##b
#define TF_PROF_CAT(a, b) TF_PROF_CAT2(a, b)
// TF_PROF(stats_ptr, bucket): times the rest of the enclosing block into `bucket`.
#define TF_PROF(stats, op) ::tritfabric::ProfScope TF_PROF_CAT(tf_prof_scope_, __LINE__)((stats), ::tritfabric::ProfOp::op)
