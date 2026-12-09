// TritFabric — WP-1.3b routed-expert MoE on the Xbyak PTQ1_0 kernels. See moe_ptq1.hpp.
#include "kernels/simd_avx2.hpp"  // must precede other code: fp contract(off) for the weighted sum

#include "tritfabric/moe_ptq1.hpp"

#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::moe {

namespace {

constexpr int kGuItemsPerExpert = kFF / kGuRows;        // 16
constexpr int kDnItemsDecode = kE / kDnRows;            // 64
constexpr int kDnItemsPerExpert = kE / kDnRowsBatch;    // 16
static_assert(kFF % kGuRows == 0 && kE % kDnRows == 0 && kE % kDnRowsBatch == 0);
static_assert(kGuRows % xjit::kTileRows == 0 && kDnRows % xjit::kTileRows == 0);

void* amalloc(size_t bytes) {
    void* p = _aligned_malloc(std::max<size_t>(bytes, 64), 64);
    if (!p) throw std::bad_alloc();
    return p;
}

template <class F>
void run_dynamic(ThreadPool& pool, int n_items, F&& fn) {
    if (n_items <= 0) return;
    std::atomic<int> next{0};
    pool.run([&](int tid, int) {
        for (;;) {
            const int it = next.fetch_add(1, std::memory_order_relaxed);
            if (it >= n_items) break;
            fn(it, tid);
        }
    });
}

// Expert input of one token: implicit Hadamard (FWHT-512 blocks), Q8_0, kernel side scales.
void prep_input(const float* x, float* xr, int8_t* xqs, float* xdy) {
    std::memcpy(xr, x, kE * sizeof(float));
    kern::fwht_rows(xr, kE, cfg::FWHT_BLOCK);
    xjit::quantize_act(xr, kE, xqs, xdy);
}

// Expert activation of one slot (SwiGLU already applied): FWHT-512, Q8_0, side scales.
void prep_act(float* a, int8_t* aqs, float* ady) {
    kern::fwht_inplace(a, kFF);
    xjit::quantize_act(a, kFF, aqs, ady);
}

// out[i] = sum_k dn_k[i] * w[k] in router order, two roundings per term (as the oracle's mul+add).
void weighted_sum(const float* const* dn, const float* w, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float m = dn[0][i] * w[0];
        for (int k = 1; k < kTopK; ++k) {
            const float p = dn[k][i] * w[k];
            m = m + p;
        }
        out[i] = m;
    }
}

}  // namespace

ExpertSet expert_set(const TensorView& gate, const TensorView& up, const TensorView& down) {
    auto check = [](const TensorView& t, int64_t n_in, int64_t n_out, const char* what) {
        if (t.type != GgmlType::PTQ1_0 || t.n_dims != 3 || t.ne[0] != n_in || t.ne[1] != n_out || t.ne[2] != kNExp)
            throw std::runtime_error(std::string("moe::expert_set: unexpected ") + what + " tensor " + std::string(t.name));
    };
    check(gate, kE, kFF, "gate");
    check(up, kE, kFF, "up");
    check(down, kFF, kE, "down");
    ExpertSet s;
    s.gate = static_cast<const uint8_t*>(gate.data);
    s.up = static_cast<const uint8_t*>(up.data);
    s.down = static_cast<const uint8_t*>(down.data);
    s.gu_expert_bytes = static_cast<size_t>(kFF) * kGuNb * sizeof(BlockPTQ1_0);
    s.dn_expert_bytes = static_cast<size_t>(kE) * kDnNb * sizeof(BlockPTQ1_0);
    return s;
}

struct RoutedMoe::Buffers {
    struct alignas(64) Sync {
        std::atomic<int32_t> done{0};   // finished gate+up items of a decode slot
        std::atomic<int32_t> ready{0};  // slot activation quantized and published
    };

    int Tmax = 0, nth = 0;
    size_t scratch_stride = 0;
    // per token
    float* xr = nullptr;      // Tmax x kE
    int8_t* xqs = nullptr;    // Tmax x kE packed quants
    float* xdy = nullptr;     // Tmax x kXq
    // per slot (t * kTopK + k)
    float* g = nullptr;       // slots x kFF
    float* u = nullptr;
    float* act = nullptr;
    int8_t* aqs = nullptr;    // slots x kFF packed quants
    float* ady = nullptr;
    float* edown = nullptr;   // slots x kE (batch)
    float* edown_split = nullptr;  // slots x kE (forward_split, allocated on first use)
    // grouping
    int32_t ecount[kNExp] = {};
    int32_t eoff[kNExp + 1] = {};
    int32_t* elist = nullptr;  // slots
    int32_t* items = nullptr;  // kNExp x 16
    // per thread
    uint8_t* scratch = nullptr;     // nth x scratch_stride
    xjit::ActQ8* tacts = nullptr;   // nth x Tmax
    float** tout0 = nullptr;        // nth x Tmax
    float** tout1 = nullptr;
    float* dn_tmp = nullptr;        // nth x kTopK x kDnRows
    Sync sync[kTopK];

    std::vector<void*> owned;
    std::vector<size_t> sizes;
    template <class T>
    T* take(size_t n) {
        void* p = amalloc(n * sizeof(T));
        owned.push_back(p);
        sizes.push_back(n * sizeof(T));
        return static_cast<T*>(p);
    }
    ~Buffers() {
        for (void* p : owned) _aligned_free(p);
    }
};

RoutedMoe::RoutedMoe(int max_tokens, int n_threads) : max_tokens_(max_tokens), n_threads_(n_threads), b_(new Buffers) {
    if (max_tokens < 1 || n_threads < 1) throw std::invalid_argument("RoutedMoe: bad sizes");
    Buffers& b = *b_;
    b.Tmax = max_tokens;
    b.nth = n_threads;
    const size_t T = static_cast<size_t>(max_tokens);
    const size_t S = T * kTopK;
    const size_t N = static_cast<size_t>(n_threads);
    b.xr = b.take<float>(T * kE);
    b.xqs = b.take<int8_t>(T * kE);
    b.xdy = b.take<float>(T * kXq);
    b.g = b.take<float>(S * kFF);
    b.u = b.take<float>(S * kFF);
    b.act = b.take<float>(S * kFF);
    b.aqs = b.take<int8_t>(S * kFF);
    b.ady = b.take<float>(S * kAq);
    if (max_tokens > 1) b.edown = b.take<float>(S * kE);
    b.elist = b.take<int32_t>(S);
    b.items = b.take<int32_t>(static_cast<size_t>(kNExp) * std::max(kGuItemsPerExpert, kDnItemsPerExpert));
    b.scratch_stride = (xjit::gemm_scratch_bytes(std::max(kGuNb, kDnNb)) + 63) & ~size_t{63};
    b.scratch = b.take<uint8_t>(N * b.scratch_stride);
    b.tacts = b.take<xjit::ActQ8>(N * T);
    b.tout0 = b.take<float*>(N * T);
    b.tout1 = b.take<float*>(N * T);
    b.dn_tmp = b.take<float>(N * kTopK * kDnRows);
    // first-touch every page now (no page faults inside the timed forward passes)
    for (size_t i = 0; i < b.owned.size(); ++i) std::memset(b.owned[i], 0, b.sizes[i]);
}

RoutedMoe::~RoutedMoe() = default;

void RoutedMoe::forward(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx, const int32_t* sel,
                        const float* wts, float* out, int64_t ldo) {
    if (T < 1 || T > max_tokens_) throw std::invalid_argument("RoutedMoe::forward: bad token count");
    if (pool.n_threads() > n_threads_) throw std::invalid_argument("RoutedMoe::forward: pool larger than the per-thread buffers");
    if (T == 1)
        decode1(pool, w, x, sel, wts, out);
    else
        batch(pool, w, T, x, ldx, sel, wts, out, ldo);
}

// ---- T == 1: one dispatch -----------------------------------------------------------------------
void RoutedMoe::decode1(ThreadPool& pool, const ExpertSet& w, const float* x, const int32_t* sel, const float* wts,
                        float* out) {
    Buffers& b = *b_;
    prep_input(x, b.xr, b.xqs, b.xdy);
    const xjit::ActQ8 xin{b.xqs, b.xdy};
    for (auto& s : b.sync) {
        s.done.store(0, std::memory_order_relaxed);
        s.ready.store(0, std::memory_order_relaxed);
    }
    last_used_ = kTopK;
    constexpr int kGuItems = kTopK * kGuItemsPerExpert;  // 128, expert-major: experts finish in order
    constexpr int kItems = kGuItems + kDnItemsDecode;
    constexpr size_t kGuItemBytes = static_cast<size_t>(kGuRows) * kGuNb * sizeof(BlockPTQ1_0);  // 14 KB
    constexpr size_t kDnItemBytes = static_cast<size_t>(kDnRows) * kDnNb * sizeof(BlockPTQ1_0);  // 3.5 KB per expert
    // first weight range an item streams (the target of the previous item's prefetch tail)
    auto first_range = [&](int it) -> const uint8_t* {
        if (it >= kItems) return nullptr;
        if (it < kGuItems)
            return w.gate_e(sel[it / kGuItemsPerExpert]) + static_cast<size_t>(it % kGuItemsPerExpert) * kGuItemBytes;
        return w.down_e(sel[0]) + static_cast<size_t>(it - kGuItems) * kDnItemBytes;
    };
    std::atomic<int> next{0};
    pool.run([&](int tid, int) {
        alignas(32) float g[kGuRows], u[kGuRows];
        float* dn = b.dn_tmp + static_cast<size_t>(tid) * kTopK * kDnRows;
        // Claim-ahead: the next item is taken before the current one runs, so the current item's
        // prefetch stream can flow into it. Claims are monotonic and every gate+up item precedes
        // every down item, so an item held here never waits behind a down item's readiness spin.
        int it = next.fetch_add(1, std::memory_order_relaxed);
        while (it < kItems) {
            const int nxt = next.fetch_add(1, std::memory_order_relaxed);
            const uint8_t* nxt_range = first_range(nxt);
            if (it < kGuItems) {
                const int k = it / kGuItemsPerExpert;
                const int rb = it % kGuItemsPerExpert;
                const size_t off = static_cast<size_t>(rb) * kGuItemBytes;
                xjit::gemv(w.gate_e(sel[k]) + off, kGuNb, kGuRows, xin, g, w.up_e(sel[k]) + off);
                xjit::gemv(w.up_e(sel[k]) + off, kGuNb, kGuRows, xin, u, nxt_range);
                float* a = b.act + static_cast<size_t>(k) * kFF;
                kern::swiglu_vec(g, u, a + rb * kGuRows, kGuRows);
                // the release/acquire chain of the counter makes every item's rows visible to the finisher
                if (b.sync[k].done.fetch_add(1, std::memory_order_acq_rel) == kGuItemsPerExpert - 1) {
                    prep_act(a, b.aqs + static_cast<size_t>(k) * kFF, b.ady + static_cast<size_t>(k) * kAq);
                    b.sync[k].ready.store(1, std::memory_order_release);
                }
            } else {
                const int rd = it - kGuItems;
                const size_t off = static_cast<size_t>(rd) * kDnItemBytes;
                unsigned pending = (1u << kTopK) - 1;
                while (pending) {  // experts in readiness order (usually 0..7: all are ready by now)
                    bool progress = false;
                    for (int k = 0; k < kTopK; ++k) {
                        if (!((pending >> k) & 1u) || !b.sync[k].ready.load(std::memory_order_acquire)) continue;
                        pending &= ~(1u << k);
                        // prefetch target: the next pending expert's rows, else the next item
                        const uint8_t* pf = nxt_range;
                        if (pending) pf = w.down_e(sel[std::countr_zero(pending)]) + off;
                        const xjit::ActQ8 ak{b.aqs + static_cast<size_t>(k) * kFF, b.ady + static_cast<size_t>(k) * kAq};
                        xjit::gemv(w.down_e(sel[k]) + off, kDnNb, kDnRows, ak, dn + k * kDnRows, pf);
                        progress = true;
                    }
                    if (!progress) _mm_pause();
                }
                const float* dk[kTopK];
                for (int k = 0; k < kTopK; ++k) dk[k] = dn + k * kDnRows;
                weighted_sum(dk, wts, out + rd * kDnRows, kDnRows);
            }
            it = nxt;
        }
    });
}

// ---- T > 1: expert-grouped batch ------------------------------------------------------------------
void RoutedMoe::batch(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx, const int32_t* sel,
                      const float* wts, float* out, int64_t ldo) {
    Buffers& b = *b_;
    const int S = T * kTopK;
    pool.parallel_for(T, [&](int64_t t0, int64_t t1, int) {
        for (int64_t t = t0; t < t1; ++t)
            prep_input(x + t * ldx, b.xr + t * kE, b.xqs + t * kE, b.xdy + t * kXq);
    });

    // (token, slot) pairs grouped by expert, token order within an expert
    std::memset(b.ecount, 0, sizeof(b.ecount));
    for (int i = 0; i < S; ++i) b.ecount[sel[i]]++;
    b.eoff[0] = 0;
    for (int e = 0; e < kNExp; ++e) b.eoff[e + 1] = b.eoff[e] + b.ecount[e];
    {
        int32_t fill[kNExp];
        std::memcpy(fill, b.eoff, sizeof(fill));
        for (int i = 0; i < S; ++i) b.elist[fill[sel[i]]++] = i;  // i = t * kTopK + k
    }
    int n_used = 0;
    for (int e = 0; e < kNExp; ++e) n_used += b.ecount[e] > 0;
    last_used_ = n_used;

    // ---- gate + up (+ SwiGLU), 32-row items, every expert decoded once for all its tokens
    int n_items = 0;
    for (int e = 0; e < kNExp; ++e)
        if (b.ecount[e] > 0)
            for (int rb = 0; rb < kGuItemsPerExpert; ++rb) b.items[n_items++] = e * kGuItemsPerExpert + rb;
    run_dynamic(pool, n_items, [&](int it, int tid) {
        const int e = b.items[it] / kGuItemsPerExpert;
        const int rb = b.items[it] % kGuItemsPerExpert;
        const int ne = b.ecount[e];
        const int32_t* slots = b.elist + b.eoff[e];
        xjit::ActQ8* acts = b.tacts + static_cast<size_t>(tid) * b.Tmax;
        float** og = b.tout0 + static_cast<size_t>(tid) * b.Tmax;
        float** ou = b.tout1 + static_cast<size_t>(tid) * b.Tmax;
        const size_t r0 = static_cast<size_t>(rb) * kGuRows;
        for (int j = 0; j < ne; ++j) {
            const size_t s = static_cast<size_t>(slots[j]);
            const size_t t = s / kTopK;
            acts[j] = {b.xqs + t * kE, b.xdy + t * kXq};
            og[j] = b.g + s * kFF + r0;
            ou[j] = b.u + s * kFF + r0;
        }
        uint8_t* scr = b.scratch + static_cast<size_t>(tid) * b.scratch_stride;
        const size_t off = r0 * kGuNb * sizeof(BlockPTQ1_0);
        if (ne == 1) {  // a lone token: the one-pass gemv (bit-identical to gemm, no L1 decode pass)
            xjit::gemv(w.gate_e(e) + off, kGuNb, kGuRows, acts[0], og[0], w.up_e(e) + off);
            xjit::gemv(w.up_e(e) + off, kGuNb, kGuRows, acts[0], ou[0]);
        } else {
            xjit::gemm(w.gate_e(e) + off, kGuNb, kGuRows, ne, acts, og, scr);
            xjit::gemm(w.up_e(e) + off, kGuNb, kGuRows, ne, acts, ou, scr);
        }
        for (int j = 0; j < ne; ++j) {
            const size_t s = static_cast<size_t>(slots[j]);
            kern::swiglu_vec(b.g + s * kFF + r0, b.u + s * kFF + r0, b.act + s * kFF + r0, kGuRows);
        }
    });

    // ---- activations: FWHT-512 + Q8_0 per slot
    pool.parallel_for(S, [&](int64_t s0, int64_t s1, int) {
        for (int64_t s = s0; s < s1; ++s) prep_act(b.act + s * kFF, b.aqs + s * kFF, b.ady + s * kAq);
    });

    // ---- down, 128-row items
    n_items = 0;
    for (int e = 0; e < kNExp; ++e)
        if (b.ecount[e] > 0)
            for (int rd = 0; rd < kDnItemsPerExpert; ++rd) b.items[n_items++] = e * kDnItemsPerExpert + rd;
    run_dynamic(pool, n_items, [&](int it, int tid) {
        const int e = b.items[it] / kDnItemsPerExpert;
        const int rd = b.items[it] % kDnItemsPerExpert;
        const int ne = b.ecount[e];
        const int32_t* slots = b.elist + b.eoff[e];
        xjit::ActQ8* acts = b.tacts + static_cast<size_t>(tid) * b.Tmax;
        float** od = b.tout0 + static_cast<size_t>(tid) * b.Tmax;
        const size_t r0 = static_cast<size_t>(rd) * kDnRowsBatch;
        for (int j = 0; j < ne; ++j) {
            const size_t s = static_cast<size_t>(slots[j]);
            acts[j] = {b.aqs + s * kFF, b.ady + s * kAq};
            od[j] = b.edown + s * kE + r0;
        }
        uint8_t* scr = b.scratch + static_cast<size_t>(tid) * b.scratch_stride;
        const uint8_t* wd = w.down_e(e) + r0 * kDnNb * sizeof(BlockPTQ1_0);
        if (ne == 1)
            xjit::gemv(wd, kDnNb, kDnRowsBatch, acts[0], od[0]);
        else
            xjit::gemm(wd, kDnNb, kDnRowsBatch, ne, acts, od, scr);
    });

    // ---- router-weighted sum per token
    pool.parallel_for(T, [&](int64_t t0, int64_t t1, int) {
        for (int64_t t = t0; t < t1; ++t) {
            const float* dk[kTopK];
            for (int k = 0; k < kTopK; ++k) dk[k] = b.edown + (static_cast<size_t>(t) * kTopK + k) * kE;
            weighted_sum(dk, wts + t * kTopK, out + t * ldo, kE);
        }
    });
}

// ---- WP-3.1 Hit/Miss split: host misses (expert-grouped), device hits joined before the sum ------
void RoutedMoe::forward_split(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx,
                              const int32_t* sel, const float* wts, const uint8_t* on_dev, void (*join)(void*),
                              void* join_user, const float* dev_out, float* out, int64_t ldo) {
    forward_split_host(pool, w, T, x, ldx, sel, on_dev, 0);
    if (join) join(join_user);  // device hot experts are in dev_out from here on
    forward_split_sum(pool, T, wts, on_dev, dev_out, out, ldo, 0);
}

void RoutedMoe::forward_split_host(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx,
                                   const int32_t* sel, const uint8_t* on_dev, int slot_base) {
    if (T < 1 || T > max_tokens_ || slot_base < 0 || slot_base + T * kTopK > max_tokens_ * kTopK)
        throw std::invalid_argument("RoutedMoe::forward_split: bad token count / slot base");
    if (pool.n_threads() > n_threads_) throw std::invalid_argument("RoutedMoe::forward_split: pool larger than the per-thread buffers");
    Buffers& b = *b_;
    if (!b.edown_split) {
        b.edown_split = b.take<float>(static_cast<size_t>(b.Tmax) * kTopK * kE);
        std::memset(b.edown_split, 0, static_cast<size_t>(b.Tmax) * kTopK * kE * sizeof(float));
    }
    float* edown = b.edown_split + static_cast<size_t>(slot_base) * kE;
    const int S = T * kTopK;

    // host slots grouped by expert, token order within an expert (same order as batch())
    std::memset(b.ecount, 0, sizeof(b.ecount));
    int n_host = 0;
    for (int i = 0; i < S; ++i)
        if (!on_dev[i]) {
            b.ecount[sel[i]]++;
            ++n_host;
        }
    b.eoff[0] = 0;
    for (int e = 0; e < kNExp; ++e) b.eoff[e + 1] = b.eoff[e] + b.ecount[e];
    {
        int32_t fill[kNExp];
        std::memcpy(fill, b.eoff, sizeof(fill));
        for (int i = 0; i < S; ++i)
            if (!on_dev[i]) b.elist[fill[sel[i]]++] = i;
    }
    int n_used = 0;
    for (int e = 0; e < kNExp; ++e) n_used += b.ecount[e] > 0;
    last_used_ = n_used;

    if (n_host > 0) {
        // expert inputs only of tokens with at least one host slot
        pool.parallel_for(T, [&](int64_t t0, int64_t t1, int) {
            for (int64_t t = t0; t < t1; ++t) {
                bool need = false;
                for (int k = 0; k < kTopK; ++k) need = need || !on_dev[t * kTopK + k];
                if (need) prep_input(x + t * ldx, b.xr + t * kE, b.xqs + t * kE, b.xdy + t * kXq);
            }
        });

        int n_items = 0;
        for (int e = 0; e < kNExp; ++e)
            if (b.ecount[e] > 0)
                for (int rb = 0; rb < kGuItemsPerExpert; ++rb) b.items[n_items++] = e * kGuItemsPerExpert + rb;
        run_dynamic(pool, n_items, [&](int it, int tid) {
            const int e = b.items[it] / kGuItemsPerExpert;
            const int rb = b.items[it] % kGuItemsPerExpert;
            const int ne = b.ecount[e];
            const int32_t* slots = b.elist + b.eoff[e];
            xjit::ActQ8* acts = b.tacts + static_cast<size_t>(tid) * b.Tmax;
            float** og = b.tout0 + static_cast<size_t>(tid) * b.Tmax;
            float** ou = b.tout1 + static_cast<size_t>(tid) * b.Tmax;
            const size_t r0 = static_cast<size_t>(rb) * kGuRows;
            for (int j = 0; j < ne; ++j) {
                const size_t s = static_cast<size_t>(slots[j]);
                const size_t t = s / kTopK;
                acts[j] = {b.xqs + t * kE, b.xdy + t * kXq};
                og[j] = b.g + s * kFF + r0;
                ou[j] = b.u + s * kFF + r0;
            }
            uint8_t* scr = b.scratch + static_cast<size_t>(tid) * b.scratch_stride;
            const size_t off = r0 * kGuNb * sizeof(BlockPTQ1_0);
            if (ne == 1) {
                xjit::gemv(w.gate_e(e) + off, kGuNb, kGuRows, acts[0], og[0], w.up_e(e) + off);
                xjit::gemv(w.up_e(e) + off, kGuNb, kGuRows, acts[0], ou[0]);
            } else {
                xjit::gemm(w.gate_e(e) + off, kGuNb, kGuRows, ne, acts, og, scr);
                xjit::gemm(w.up_e(e) + off, kGuNb, kGuRows, ne, acts, ou, scr);
            }
            for (int j = 0; j < ne; ++j) {
                const size_t s = static_cast<size_t>(slots[j]);
                kern::swiglu_vec(b.g + s * kFF + r0, b.u + s * kFF + r0, b.act + s * kFF + r0, kGuRows);
            }
        });

        pool.parallel_for(n_host, [&](int64_t j0, int64_t j1, int) {
            for (int64_t j = j0; j < j1; ++j) {
                const size_t s = static_cast<size_t>(b.elist[j]);
                prep_act(b.act + s * kFF, b.aqs + s * kFF, b.ady + s * kAq);
            }
        });

        n_items = 0;
        for (int e = 0; e < kNExp; ++e)
            if (b.ecount[e] > 0)
                for (int rd = 0; rd < kDnItemsPerExpert; ++rd) b.items[n_items++] = e * kDnItemsPerExpert + rd;
        run_dynamic(pool, n_items, [&](int it, int tid) {
            const int e = b.items[it] / kDnItemsPerExpert;
            const int rd = b.items[it] % kDnItemsPerExpert;
            const int ne = b.ecount[e];
            const int32_t* slots = b.elist + b.eoff[e];
            xjit::ActQ8* acts = b.tacts + static_cast<size_t>(tid) * b.Tmax;
            float** od = b.tout0 + static_cast<size_t>(tid) * b.Tmax;
            const size_t r0 = static_cast<size_t>(rd) * kDnRowsBatch;
            for (int j = 0; j < ne; ++j) {
                const size_t s = static_cast<size_t>(slots[j]);
                acts[j] = {b.aqs + s * kFF, b.ady + s * kAq};
                od[j] = edown + s * kE + r0;
            }
            uint8_t* scr = b.scratch + static_cast<size_t>(tid) * b.scratch_stride;
            const uint8_t* wd = w.down_e(e) + r0 * kDnNb * sizeof(BlockPTQ1_0);
            if (ne == 1)
                xjit::gemv(wd, kDnNb, kDnRowsBatch, acts[0], od[0]);
            else
                xjit::gemm(wd, kDnNb, kDnRowsBatch, ne, acts, od, scr);
        });
    }

}

void RoutedMoe::forward_split_sum(ThreadPool& pool, int T, const float* wts, const uint8_t* on_dev, const float* dev_out,
                                  float* out, int64_t ldo, int slot_base) {
    const float* edown = b_->edown_split + static_cast<size_t>(slot_base) * kE;
    pool.parallel_for(T, [&](int64_t t0, int64_t t1, int) {
        for (int64_t t = t0; t < t1; ++t) {
            const float* dk[kTopK];
            for (int k = 0; k < kTopK; ++k) {
                const size_t s = static_cast<size_t>(t) * kTopK + static_cast<size_t>(k);
                dk[k] = (on_dev[s] ? dev_out : edown) + s * kE;
            }
            weighted_sum(dk, wts + t * kTopK, out + t * ldo, kE);
        }
    });
}

}  // namespace tritfabric::moe
