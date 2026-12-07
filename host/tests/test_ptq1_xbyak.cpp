// WP-1.3b: Xbyak PTQ1_0 x Q8_0 kernels — bit-exact parity vs the WP-1.2 reference and
// micro-benchmarks.
//
// Parity (always):
//   1. synthetic: every byte value in qs/qh, fp16 scales incl. negative / subnormal / zero,
//      activation blocks with d == 0 (all-zero and fp16-underflow with non-zero quants),
//      nb = 16 and 4, B = 1..9, 16, 31, 32, 33, 64 tokens;
//   2. real weights: blk.0.ffn_gate_exps / ffn_up_exps / ffn_down_exps (several experts) with
//      FWHT-512 + Q8_0 activations, B = 1, 2, 4, 8, 16, 32, 64.
//   Every output must equal kern::dot_ptq1_0_q8_0 bit for bit (rel L2 == 0).
// Benchmarks (--bench): see bench_* below.
//
// Usage: test_ptq1_xbyak [--model PATH] [--bench] [--reps 3] [--threads 6] [--dump-code DIR]
#if defined(__clang__)
#pragma clang fp contract(off)  // the RefMoe weighted sum must round like the engine / oracle (mul, then add)
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <atomic>
#include <stdexcept>

#include "tritfabric/config.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/moe_ptq1.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/xbyak_ptq1.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif

using namespace tritfabric;

namespace {

struct Options {
    std::filesystem::path model = TRITFABRIC_MODEL_GGUF;
    bool bench = false;
    bool sweep = false;
    int reps = 3;
    int threads = 6;
    std::string dump_dir;
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dull;
    }
    float uni() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
    float gauss() {
        float a = 0;
        for (int i = 0; i < 4; ++i) a += uni();
        return (a - 2.0f) * 1.7320508f;
    }
};

template <class T>
T* aligned_alloc64(size_t n) {
    return static_cast<T*>(_aligned_malloc(std::max<size_t>(n * sizeof(T), 64), 64));
}

// Reference: WP-1.2 dot product on the original (unprepared) Q8_0 activations.
void reference(const uint8_t* w, int nb, int64_t n_rows, const std::vector<std::vector<BlockQ8_0>>& xq,
               std::vector<std::vector<float>>& y) {
    const size_t rb = static_cast<size_t>(nb) * sizeof(BlockPTQ1_0);
    y.assign(xq.size(), std::vector<float>(static_cast<size_t>(n_rows)));
    for (size_t t = 0; t < xq.size(); ++t)
        for (int64_t r = 0; r < n_rows; ++r)
            y[t][static_cast<size_t>(r)] = kern::dot_ptq1_0_q8_0(
                nb * QK_PTQ1_0, reinterpret_cast<const BlockPTQ1_0*>(w + static_cast<size_t>(r) * rb), xq[t].data());
}

struct Cmp {
    uint64_t n = 0, mismatches = 0;
    double num = 0, den = 0;
    void add(float ref, float got) {
        ++n;
        uint32_t a, b;
        std::memcpy(&a, &ref, 4);
        std::memcpy(&b, &got, 4);
        if (a != b) ++mismatches;
        const double d = static_cast<double>(ref) - static_cast<double>(got);
        num += d * d;
        den += static_cast<double>(ref) * static_cast<double>(ref);
    }
    double rel_l2() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

// Q8_0 rows packed for the kernels (inner buffers never move, so the ActQ8 views stay valid).
struct PackedActs {
    std::vector<std::vector<int8_t>> qs;
    std::vector<std::vector<float>> dy;
    std::vector<xjit::ActQ8> acts;
    void add(const std::vector<BlockQ8_0>& q) {
        qs.emplace_back(q.size() * QK8_0);
        dy.emplace_back(q.size());
        xjit::act_pack(q.data(), static_cast<int64_t>(q.size()), qs.back().data(), dy.back().data());
        acts.push_back({qs.back().data(), dy.back().data()});
    }
};

// Runs gemv (B == 1) / gemm (B > 1) on packed copies of xq and compares with the reference.
Cmp run_case(const uint8_t* w, int nb, int64_t n_rows, const std::vector<std::vector<BlockQ8_0>>& xq) {
    std::vector<std::vector<float>> ref;
    reference(w, nb, n_rows, xq, ref);
    const int n_tok = static_cast<int>(xq.size());
    PackedActs pa;
    for (const auto& q : xq) pa.add(q);
    const std::vector<xjit::ActQ8>& acts = pa.acts;
    std::vector<std::vector<float>> out(xq.size(), std::vector<float>(static_cast<size_t>(n_rows), -1.0f));
    std::vector<float*> outp(xq.size());
    for (size_t t = 0; t < xq.size(); ++t) outp[t] = out[t].data();
    void* scratch = _aligned_malloc(xjit::gemm_scratch_bytes(nb), 64);
    if (n_tok == 1)
        xjit::gemv(w, nb, n_rows, acts[0], outp[0]);
    else
        xjit::gemm(w, nb, n_rows, n_tok, acts.data(), outp.data(), scratch);
    _aligned_free(scratch);
    Cmp c;
    for (size_t t = 0; t < xq.size(); ++t)
        for (int64_t r = 0; r < n_rows; ++r) c.add(ref[t][static_cast<size_t>(r)], out[t][static_cast<size_t>(r)]);
    return c;
}

uint16_t random_fp16(Rng& rng) {
    const uint64_t r = rng.next();
    switch (r % 16) {
        case 0: return 0;                                                       // +0
        case 1: return 0x8000;                                                  // -0
        case 2: return static_cast<uint16_t>((r >> 8) & 0x3FF);                 // +subnormal
        case 3: return static_cast<uint16_t>(0x8000 | ((r >> 8) & 0x3FF));      // -subnormal
        default: {  // normal, exponent 1..30, random sign
            const uint16_t e = static_cast<uint16_t>(1 + (r >> 20) % 30);
            return static_cast<uint16_t>(((r >> 8) & 0x8000) | (e << 10) | ((r >> 32) & 0x3FF));
        }
    }
}

std::vector<BlockQ8_0> random_act(Rng& rng, int nq8, int variant) {
    std::vector<float> x(static_cast<size_t>(nq8) * QK8_0);
    for (auto& v : x) v = rng.gauss();
    for (int b = 0; b < nq8; ++b) {
        const uint64_t r = rng.next() % 10;
        float* xb = x.data() + static_cast<size_t>(b) * QK8_0;
        if (variant > 0 && r == 0) std::fill(xb, xb + QK8_0, 0.0f);                    // d = 0, quants 0
        if (variant > 0 && r == 1) for (int i = 0; i < QK8_0; ++i) xb[i] *= 1e-9f;    // d underflows, quants != 0
        if (variant > 0 && r == 2) for (int i = 0; i < QK8_0; ++i) xb[i] *= 3e4f;     // large d
    }
    std::vector<BlockQ8_0> q(static_cast<size_t>(nq8));
    kern::quantize_row_q8_0(x.data(), q.data(), static_cast<int64_t>(x.size()));
    return q;
}

bool parity_synthetic() {
    std::printf("[parity] synthetic weights (all byte values, fp16 scale edge cases)\n");
    bool ok = true;
    Rng rng(20261207);
    for (int nb : {16, 4}) {
        const int64_t n_rows = 64;
        std::vector<BlockPTQ1_0> w(static_cast<size_t>(n_rows) * nb);
        for (auto& b : w) {
            for (auto& q : b.qs) q = static_cast<uint8_t>(rng.next());
            for (auto& q : b.qh) q = static_cast<uint8_t>(rng.next());
            b.d = random_fp16(rng);
        }
        // row 0: every byte value appears in qs positions (walk 0..255 over the blocks)
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < 24; ++j) w[static_cast<size_t>(i)].qs[j] = static_cast<uint8_t>(i * 24 + j);
        for (int n_tok : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 31, 32, 33, 64}) {
            std::vector<std::vector<BlockQ8_0>> xq;
            for (int t = 0; t < n_tok; ++t) xq.push_back(random_act(rng, nb * 4, 1));
            const Cmp c = run_case(reinterpret_cast<const uint8_t*>(w.data()), nb, n_rows, xq);
            const bool pass = c.mismatches == 0;
            ok = ok && pass;
            if (!pass || n_tok == 1 || n_tok == 64)
                std::printf("  nb %2d B %2d: %llu outputs, %llu bit mismatches, rel L2 %.3e  %s\n", nb, n_tok,
                            static_cast<unsigned long long>(c.n), static_cast<unsigned long long>(c.mismatches), c.rel_l2(),
                            pass ? "OK" : "FAIL");
        }
    }
    std::printf("  synthetic parity: %s\n", ok ? "PASS (bit-exact)" : "FAIL");
    return ok;
}

bool parity_real(const GgufFile& gg) {
    std::printf("[parity] real weights, blk.0 experts, FWHT-512 + Q8_0 activations\n");
    bool ok = true;
    Rng rng(4242);
    struct Mat {
        const char* name;
        int nb;
    };
    for (const Mat m : {Mat{"blk.0.ffn_gate_exps.weight", 16}, Mat{"blk.0.ffn_up_exps.weight", 16},
                        Mat{"blk.0.ffn_down_exps.weight", 4}}) {
        const TensorView* tv = gg.find_tensor(m.name);
        if (!tv || tv->type != GgmlType::PTQ1_0) {
            std::printf("  %s missing or not PTQ1_0\n", m.name);
            return false;
        }
        const int64_t n_rows = tv->ne[1];
        const size_t expert_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(m.nb) * sizeof(BlockPTQ1_0);
        const int K = m.nb * QK_PTQ1_0;
        for (int e : {0, 77, 255}) {
            const uint8_t* w = static_cast<const uint8_t*>(tv->data) + static_cast<size_t>(e) * expert_bytes;
            for (int n_tok : {1, 2, 4, 8, 16, 32, 64}) {
                std::vector<std::vector<BlockQ8_0>> xq;
                for (int t = 0; t < n_tok; ++t) {
                    std::vector<float> x(static_cast<size_t>(K));
                    for (auto& v : x) v = rng.gauss() * 0.05f;
                    kern::fwht_rows(x.data(), K, 512 < K ? 512 : K);
                    std::vector<BlockQ8_0> q(static_cast<size_t>(K / QK8_0));
                    kern::quantize_row_q8_0(x.data(), q.data(), K);
                    xq.push_back(std::move(q));
                }
                const Cmp c = run_case(w, m.nb, n_rows, xq);
                const bool pass = c.mismatches == 0;
                ok = ok && pass;
                std::printf("  %-28s e %3d B %2d: %6llu outputs, %llu mismatches, rel L2 %.3e  %s\n", m.name, e, n_tok,
                            static_cast<unsigned long long>(c.n), static_cast<unsigned long long>(c.mismatches), c.rel_l2(),
                            pass ? "OK" : "FAIL");
            }
        }
    }
    std::printf("  real-weight parity: %s\n", ok ? "PASS (bit-exact, rel L2 = 0)" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------
// Full routed MoE: WP-1.2 reference (the pre-WP-1.3b engine code, verbatim) vs moe::RoutedMoe
// ---------------------------------------------------------------------------------------------
constexpr int E = cfg::N_EMBD, FF = cfg::FFN_EXP, NE = cfg::N_EXPERTS, NEU = cfg::N_EXPERTS_USED;

struct Layer {
    const TensorView* gate = nullptr;
    const TensorView* up = nullptr;
    const TensorView* down = nullptr;
    moe::ExpertSet set;
};

std::vector<Layer> load_layers(const GgufFile& gg) {
    std::vector<Layer> L(cfg::N_LAYERS);
    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        char n[96];
        std::snprintf(n, sizeof(n), "blk.%d.ffn_gate_exps.weight", il);
        L[il].gate = gg.find_tensor(n);
        std::snprintf(n, sizeof(n), "blk.%d.ffn_up_exps.weight", il);
        L[il].up = gg.find_tensor(n);
        std::snprintf(n, sizeof(n), "blk.%d.ffn_down_exps.weight", il);
        L[il].down = gg.find_tensor(n);
        if (!L[il].gate || !L[il].up || !L[il].down) throw std::runtime_error("missing expert tensors");
        L[il].set = moe::expert_set(*L[il].gate, *L[il].up, *L[il].down);
    }
    return L;
}

// WP-1.2 engine MoE (engine.cpp before WP-1.3b): kern::matmul_rows_gather, 32-row gate/up items,
// parallel SwiGLU/FWHT/Q8_0, 128-row down items, serial-per-token weighted sum.
struct RefMoe {
    static constexpr int RB_GU = 32, RB_D = 128, XQB = E / QK8_0, AQB = FF / QK8_0;
    int Tmax, nth;
    std::vector<float> xrot, eg, eu, act, edown;
    std::vector<BlockQ8_0> xq, actq;
    std::vector<int32_t> ecount, eoff, elist, items;
    std::vector<const void*> g_x;
    std::vector<float*> g_y0, g_y1;
    RefMoe(int T, int n_threads)
        : Tmax(T), nth(n_threads), xrot(static_cast<size_t>(T) * E), eg(static_cast<size_t>(T) * NEU * FF),
          eu(eg.size()), act(eg.size()), edown(static_cast<size_t>(T) * NEU * E), xq(static_cast<size_t>(T) * XQB),
          actq(static_cast<size_t>(T) * NEU * AQB), ecount(NE), eoff(NE + 1), elist(static_cast<size_t>(T) * NEU),
          items(static_cast<size_t>(NE) * (E / RB_D + 1)), g_x(static_cast<size_t>(n_threads) * T),
          g_y0(g_x.size()), g_y1(g_x.size()) {}

    void forward(ThreadPool& pool, const Layer& lw, int T, const float* mixed, const int32_t* sel, const float* wts,
                 float* moe_out) {
        auto par_tokens = [&](int n, auto&& fn) {
            if (n == 1) {
                fn(0);
                return;
            }
            pool.parallel_for(n, [&](int64_t b, int64_t e, int) {
                for (int64_t t = b; t < e; ++t) fn(static_cast<int>(t));
            });
        };
        par_tokens(T, [&](int t) {
            float* xr = xrot.data() + static_cast<size_t>(t) * E;
            std::memcpy(xr, mixed + static_cast<size_t>(t) * E, E * sizeof(float));
            kern::fwht_rows(xr, E, cfg::FWHT_BLOCK);
            kern::quantize_row_q8_0(xr, xq.data() + static_cast<size_t>(t) * XQB, E);
        });
        std::fill(ecount.begin(), ecount.end(), 0);
        for (int i = 0; i < T * NEU; ++i) ecount[static_cast<size_t>(sel[i])]++;
        eoff[0] = 0;
        for (int e = 0; e < NE; ++e) eoff[static_cast<size_t>(e) + 1] = eoff[static_cast<size_t>(e)] + ecount[static_cast<size_t>(e)];
        {
            std::vector<int32_t> fill(eoff.begin(), eoff.end() - 1);
            for (int i = 0; i < T * NEU; ++i) elist[static_cast<size_t>(fill[static_cast<size_t>(sel[i])]++)] = i;
        }
        auto run_items = [&](int n_items, auto&& work) {
            std::atomic<int> next{0};
            pool.run([&](int tid, int) {
                for (;;) {
                    const int it = next.fetch_add(1, std::memory_order_relaxed);
                    if (it >= n_items) break;
                    work(it, tid);
                }
            });
        };
        int n_items = 0;
        for (int e = 0; e < NE; ++e)
            if (ecount[static_cast<size_t>(e)] > 0)
                for (int rb = 0; rb < FF / RB_GU; ++rb) items[static_cast<size_t>(n_items++)] = e * 1024 + rb;
        run_items(n_items, [&](int it, int tid) {
            const int e = items[static_cast<size_t>(it)] / 1024;
            const int rb = items[static_cast<size_t>(it)] % 1024;
            const int ne = ecount[static_cast<size_t>(e)];
            const int32_t* slots = elist.data() + eoff[static_cast<size_t>(e)];
            const void** xs = g_x.data() + static_cast<size_t>(tid) * Tmax;
            float** yg = g_y0.data() + static_cast<size_t>(tid) * Tmax;
            float** yu = g_y1.data() + static_cast<size_t>(tid) * Tmax;
            for (int j = 0; j < ne; ++j) {
                const int slot = slots[j];
                xs[j] = xq.data() + static_cast<size_t>(slot / NEU) * XQB;
                yg[j] = eg.data() + static_cast<size_t>(slot) * FF;
                yu[j] = eu.data() + static_cast<size_t>(slot) * FF;
            }
            kern::matmul_rows_gather(kern::expert_ref(*lw.gate, e), xs, yg, ne, rb * RB_GU, (rb + 1) * RB_GU);
            kern::matmul_rows_gather(kern::expert_ref(*lw.up, e), xs, yu, ne, rb * RB_GU, (rb + 1) * RB_GU);
        });
        pool.parallel_for(static_cast<int64_t>(T) * NEU, [&](int64_t sb, int64_t se, int) {
            for (int64_t s = sb; s < se; ++s) {
                float* a = act.data() + s * FF;
                kern::swiglu_vec(eg.data() + s * FF, eu.data() + s * FF, a, FF);
                kern::fwht_inplace(a, FF);
                kern::quantize_row_q8_0(a, actq.data() + s * AQB, FF);
            }
        });
        n_items = 0;
        for (int e = 0; e < NE; ++e)
            if (ecount[static_cast<size_t>(e)] > 0)
                for (int rb = 0; rb < E / RB_D; ++rb) items[static_cast<size_t>(n_items++)] = e * 1024 + rb;
        run_items(n_items, [&](int it, int tid) {
            const int e = items[static_cast<size_t>(it)] / 1024;
            const int rb = items[static_cast<size_t>(it)] % 1024;
            const int ne = ecount[static_cast<size_t>(e)];
            const int32_t* slots = elist.data() + eoff[static_cast<size_t>(e)];
            const void** xs = g_x.data() + static_cast<size_t>(tid) * Tmax;
            float** yd = g_y0.data() + static_cast<size_t>(tid) * Tmax;
            for (int j = 0; j < ne; ++j) {
                const int slot = slots[j];
                xs[j] = actq.data() + static_cast<size_t>(slot) * AQB;
                yd[j] = edown.data() + static_cast<size_t>(slot) * E;
            }
            kern::matmul_rows_gather(kern::expert_ref(*lw.down, e), xs, yd, ne, rb * RB_D, (rb + 1) * RB_D);
        });
        par_tokens(T, [&](int t) {
            float* m = moe_out + static_cast<size_t>(t) * E;
            const float* w = wts + static_cast<size_t>(t) * NEU;
            const float* e0 = edown.data() + static_cast<size_t>(t) * NEU * E;
            for (int i = 0; i < E; ++i) m[i] = e0[i] * w[0];
            for (int k = 1; k < NEU; ++k) {
                const float* ek = e0 + static_cast<size_t>(k) * E;
                const float wk = w[k];
                for (int i = 0; i < E; ++i) {
                    const float p = ek[i] * wk;
                    m[i] = m[i] + p;
                }
            }
        });
    }
};

// Router-like inputs: T tokens, 8 distinct experts each (from a pool of n_pool experts when
// n_pool < 256, so tokens share experts), positive weights normalized to 1.
struct Route {
    std::vector<float> x;
    std::vector<int32_t> sel;
    std::vector<float> wts;
};
Route make_route(Rng& rng, int T, int n_pool) {
    Route r;
    r.x.resize(static_cast<size_t>(T) * E);
    for (auto& v : r.x) v = rng.gauss() * 0.3f;
    r.sel.resize(static_cast<size_t>(T) * NEU);
    r.wts.resize(r.sel.size());
    std::vector<int32_t> perm(NE);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < NE; ++e) perm[static_cast<size_t>(e)] = e;
        for (int k = 0; k < NEU; ++k) {  // partial Fisher-Yates over the first n_pool experts
            const int j = k + static_cast<int>(rng.next() % static_cast<uint64_t>(n_pool - k));
            std::swap(perm[static_cast<size_t>(k)], perm[static_cast<size_t>(j)]);
        }
        float s = 0;
        for (int k = 0; k < NEU; ++k) {
            r.sel[static_cast<size_t>(t) * NEU + k] = perm[static_cast<size_t>(k)];
            const float w = 0.05f + rng.uni();
            r.wts[static_cast<size_t>(t) * NEU + k] = w;
            s += w;
        }
        for (int k = 0; k < NEU; ++k) r.wts[static_cast<size_t>(t) * NEU + k] /= s;
    }
    return r;
}

bool parity_moe(const std::vector<Layer>& L, ThreadPool& pool) {
    std::printf("[parity] full routed MoE layer (FWHT, Q8_0, gate/up, SwiGLU, down, weighted sum) vs WP-1.2 path\n");
    bool ok = true;
    Rng rng(777);
    constexpr int kTmax = 64;
    RefMoe ref(kTmax, pool.n_threads());
    moe::RoutedMoe nm(kTmax, pool.n_threads());
    struct Case {
        int T, pool_experts, layer;
    };
    for (const Case c : {Case{1, 256, 0}, Case{1, 256, 39}, Case{2, 256, 5}, Case{3, 12, 17}, Case{4, 256, 20},
                         Case{8, 16, 21}, Case{17, 64, 30}, Case{32, 256, 39}, Case{64, 8, 1}, Case{64, 256, 2}}) {
        const Route r = make_route(rng, c.T, c.pool_experts);
        std::vector<float> yr(static_cast<size_t>(c.T) * E), yn(yr.size(), -1.0f);
        ref.forward(pool, L[static_cast<size_t>(c.layer)], c.T, r.x.data(), r.sel.data(), r.wts.data(), yr.data());
        nm.forward(pool, L[static_cast<size_t>(c.layer)].set, c.T, r.x.data(), E, r.sel.data(), r.wts.data(), yn.data(), E);
        Cmp cm;
        for (size_t i = 0; i < yr.size(); ++i) cm.add(yr[i], yn[i]);
        const bool pass = cm.mismatches == 0;
        ok = ok && pass;
        std::printf("  layer %2d T %2d (experts from %3d): %6llu outputs, %llu mismatches, rel L2 %.3e  %s\n", c.layer, c.T,
                    c.pool_experts, static_cast<unsigned long long>(cm.n), static_cast<unsigned long long>(cm.mismatches),
                    cm.rel_l2(), pass ? "OK" : "FAIL");
    }
    std::printf("  MoE layer parity: %s\n", ok ? "PASS (bit-exact)" : "FAIL");
    return ok;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
double now_ms() { return qpc_to_ms(qpc_now()); }

// ---------------------------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------------------------

// Single-thread hot kernels: one expert matrix kept in L2, cycles (TSC) per 4-row tile-block.
void bench_kernels_hot(const std::vector<Layer>& L) {
    std::printf("\n[bench] single-thread hot kernels (weights L2-resident), TSC %.0f MHz\n", tsc_ticks_per_us());
    Rng rng(99);
    for (int nb : {16, 4}) {
        const moe::ExpertSet& s = L[0].set;
        const uint8_t* w = nb == 16 ? s.gate_e(3) : s.down_e(3);
        const int64_t rows = nb == 16 ? 128 : 512;  // 57 KB of weights
        const int K = nb * QK_PTQ1_0;
        constexpr int kTok = 64;
        std::vector<std::vector<BlockQ8_0>> xq(kTok, std::vector<BlockQ8_0>(static_cast<size_t>(K / QK8_0)));
        PackedActs pa;
        std::vector<std::vector<float>> out(kTok, std::vector<float>(static_cast<size_t>(rows)));
        std::vector<float*> outp(kTok);
        for (int t = 0; t < kTok; ++t) {
            std::vector<float> x(static_cast<size_t>(K));
            for (auto& v : x) v = rng.gauss();
            kern::quantize_row_q8_0(x.data(), xq[t].data(), K);
            pa.add(xq[t]);
            outp[t] = out[t].data();
        }
        const std::vector<xjit::ActQ8>& acts = pa.acts;
        void* scratch = _aligned_malloc(xjit::gemm_scratch_bytes(nb), 64);
        const double tile_blocks = static_cast<double>(rows / 4) * nb;
        auto time_it = [&](auto&& fn, int iters) {
            fn();
            std::vector<double> v;
            for (int r = 0; r < 5; ++r) {
                const uint64_t t0 = __rdtsc();
                for (int i = 0; i < iters; ++i) fn();
                v.push_back(static_cast<double>(__rdtsc() - t0) / iters);
            }
            return median(v);
        };
        // WP-1.2 reference row loop (ptq1_dot_n<1>)
        const double ref = time_it(
            [&] {
                const size_t rb = static_cast<size_t>(nb) * sizeof(BlockPTQ1_0);
                for (int64_t r = 0; r < rows; ++r)
                    out[0][static_cast<size_t>(r)] = kern::dot_ptq1_0_q8_0(
                        K, reinterpret_cast<const BlockPTQ1_0*>(w + static_cast<size_t>(r) * rb), xq[0].data());
            },
            200);
        const double gv = time_it([&] { xjit::gemv(w, nb, rows, acts[0], outp[0]); }, 400);
        std::printf("  nb %2d (K %4d): WP-1.2 B=1 %6.1f TSC-cyc/row-block | xbyak gemv %6.1f TSC-cyc/tile-block = %5.1f/row-block"
                    " (%.2fx)\n",
                    nb, K, ref / (rows * nb), gv / tile_blocks, gv / tile_blocks / 4, ref / gv);
        for (int nt : {2, 4, 8, 16, 32, 64}) {
            const double gm = time_it([&] { xjit::gemm(w, nb, rows, nt, acts.data(), outp.data(), scratch); }, 40);
            const double macs = static_cast<double>(rows) * K * nt;
            std::printf("      gemm B=%2d: %6.1f TSC-cyc per row-block-token, %5.2f MAC/TSC-cycle, %6.1f GMAC/s/core\n", nt,
                        gm / (rows * nb * nt), macs / gm, macs / gm * tsc_ticks_per_us() / 1e3);
        }
        _aligned_free(scratch);
    }
}

// 40-layer B=1 decode of the routed experts (cold weights, a fresh random top-8 per layer and
// token): WP-1.2 path vs fused Xbyak path, ms/token and effective GB/s.
void bench_moe_b1(const std::vector<Layer>& L, ThreadPool& pool, int reps) {
    constexpr int kTokens = 24;
    std::printf("\n[bench] B=1 routed MoE, 40 layers x 8 experts (220.2 MB/token cold), %d threads, %d reps x %d tokens\n",
                pool.n_threads(), reps, kTokens);
    Rng rng(31337);
    std::vector<Route> routes;
    for (int i = 0; i < kTokens * cfg::N_LAYERS; ++i) routes.push_back(make_route(rng, 1, NE));
    RefMoe ref(1, pool.n_threads());
    moe::RoutedMoe nm(1, pool.n_threads());
    std::vector<float> y(E);
    const double mb = static_cast<double>(moe::kExpertBytes) * NEU * cfg::N_LAYERS / 1e6;
    // the two paths alternate token by token, so bursts of foreign load hit both alike
    std::vector<double> per_tok[2], rep_med[2];
    for (int r = 0; r < reps + 1; ++r) {  // rep 0 = warm-up
        std::vector<double> rt[2];
        for (int t = 0; t < kTokens; ++t)
            for (int variant = 0; variant < 2; ++variant) {
                const double t0 = now_ms();
                for (int il = 0; il < cfg::N_LAYERS; ++il) {
                    const Route& ro = routes[static_cast<size_t>(t) * cfg::N_LAYERS + il];
                    if (variant == 0)
                        ref.forward(pool, L[static_cast<size_t>(il)], 1, ro.x.data(), ro.sel.data(), ro.wts.data(), y.data());
                    else
                        nm.forward(pool, L[static_cast<size_t>(il)].set, 1, ro.x.data(), E, ro.sel.data(), ro.wts.data(),
                                   y.data(), E);
                }
                rt[variant].push_back(now_ms() - t0);
            }
        if (r > 0)
            for (int v = 0; v < 2; ++v) {
                rep_med[v].push_back(median(rt[v]));
                per_tok[v].insert(per_tok[v].end(), rt[v].begin(), rt[v].end());
            }
    }
    for (int variant = 0; variant < 2; ++variant) {
        const double ms = median(per_tok[variant]);
        std::printf("  %-28s median %6.2f ms/token  (%5.2f GB/s effective)  [rep medians:",
                    variant ? "xbyak fused (1 dispatch)" : "WP-1.2 reference (3 phases)", ms, mb / ms);
        for (double v : rep_med[variant]) std::printf(" %.2f", v);
        std::printf("]\n");
    }
}

// Grouped expert throughput: B tokens routed to the same 8 experts in every layer, kernels only
// (gate + up + down of 8 experts x 40 layers, 32-row items over the pool): GMAC/s.
void bench_gemm_grouped(const std::vector<Layer>& L, ThreadPool& pool, int reps,
                        std::initializer_list<int> Bs = {1, 2, 4, 8, 16, 32, 64}, bool header = true) {
    if (header)
        std::printf("\n[bench] grouped expert GEMM (n_e = B tokens per expert), 40 layers x 8 experts x 3 matrices,"
                    " cold weights, %d threads\n", pool.n_threads());
    Rng rng(555);
    constexpr int kMaxB = 64;
    PackedActs px, pa;
    for (int t = 0; t < kMaxB; ++t) {
        std::vector<float> x(E);
        for (auto& v : x) v = rng.gauss();
        std::vector<BlockQ8_0> q(E / QK8_0);
        kern::quantize_row_q8_0(x.data(), q.data(), E);
        px.add(q);
        q.resize(FF / QK8_0);
        kern::quantize_row_q8_0(x.data(), q.data(), FF);
        pa.add(q);
    }
    const std::vector<xjit::ActQ8>& ax = px.acts;
    const std::vector<xjit::ActQ8>& aa = pa.acts;
    const int nth = pool.n_threads();
    std::vector<float> ybuf(static_cast<size_t>(nth) * kMaxB * 128);
    std::vector<float*> yptr(static_cast<size_t>(nth) * kMaxB);
    for (size_t i = 0; i < yptr.size(); ++i) yptr[i] = ybuf.data() + i * 128;  // [tid][token] x 128 rows
    std::vector<uint8_t*> scr(static_cast<size_t>(nth));
    for (auto& p : scr) p = static_cast<uint8_t*>(_aligned_malloc(xjit::gemm_scratch_bytes(16), 64));
    std::vector<int> experts(static_cast<size_t>(cfg::N_LAYERS) * NEU);
    for (auto& e : experts) e = static_cast<int>(rng.next() % NE);
    // items: (layer, expert slot, matrix, 32-row block): gate/up 16 blocks each, down 64 blocks
    struct Item {
        const uint8_t* w;
        int nb;
    };
    std::vector<Item> items;
    for (int il = 0; il < cfg::N_LAYERS; ++il)
        for (int k = 0; k < NEU; ++k) {
            const moe::ExpertSet& s = L[static_cast<size_t>(il)].set;
            const int e = experts[static_cast<size_t>(il) * NEU + k];
            for (int rb = 0; rb < 16; ++rb) items.push_back({s.gate_e(e) + static_cast<size_t>(rb) * 32 * 16 * 28, 16});
            for (int rb = 0; rb < 16; ++rb) items.push_back({s.up_e(e) + static_cast<size_t>(rb) * 32 * 16 * 28, 16});
            for (int rb = 0; rb < 64; ++rb) items.push_back({s.down_e(e) + static_cast<size_t>(rb) * 32 * 4 * 28, 4});
        }
    const double macs1 = static_cast<double>(cfg::N_LAYERS) * NEU * 3.0 * FF * E;
    const std::vector<int> bs(Bs);
    std::vector<std::vector<double>> v(bs.size());
    for (int r = 0; r < reps + 1; ++r)  // round-robin over B (rep 0 = warm-up)
        for (size_t bi = 0; bi < bs.size(); ++bi) {
            const int B = bs[bi];
            std::atomic<int> next{0};
            const double t0 = now_ms();
            pool.run([&](int tid, int) {
                float* const* yo = yptr.data() + static_cast<size_t>(tid) * kMaxB;
                for (;;) {
                    const int it = next.fetch_add(1, std::memory_order_relaxed);
                    if (it >= static_cast<int>(items.size())) break;
                    const Item& I = items[static_cast<size_t>(it)];
                    xjit::gemm(I.w, I.nb, 32, B, I.nb == 16 ? ax.data() : aa.data(), yo, scr[static_cast<size_t>(tid)]);
                }
            });
            if (r > 0) v[bi].push_back(now_ms() - t0);
        }
    for (size_t bi = 0; bi < bs.size(); ++bi) {
        const int B = bs[bi];
        const double ms = median(v[bi]);
        std::printf("  B=%2d: %8.2f ms per 40x8 experts  %7.1f GMAC/s  (%.2f ms/token, weights %.1f GB/s)\n", B, ms,
                    macs1 * B / (ms * 1e6), ms / B, 220.2 / ms);
    }
    for (auto p : scr) _aligned_free(p);
}

// All threads at once on L2-resident weights (each its own expert slice): all-core compute ceiling.
void bench_hot_mt(const std::vector<Layer>& L, ThreadPool& pool) {
    const int nth = pool.n_threads();
    Rng rng(7);
    constexpr int kTok = 32;
    const int K = 2048;
    PackedActs pa;
    for (int t = 0; t < kTok; ++t) {
        std::vector<float> x(static_cast<size_t>(K));
        for (auto& v : x) v = rng.gauss();
        std::vector<BlockQ8_0> q(static_cast<size_t>(K / QK8_0));
        kern::quantize_row_q8_0(x.data(), q.data(), K);
        pa.add(q);
    }
    const std::vector<xjit::ActQ8>& acts = pa.acts;
    std::vector<float> ybuf(static_cast<size_t>(nth) * kTok * 128);
    std::vector<float*> yptr(static_cast<size_t>(nth) * kTok);
    for (size_t i = 0; i < yptr.size(); ++i) yptr[i] = ybuf.data() + i * 128;
    std::vector<uint8_t*> scr(static_cast<size_t>(nth));
    for (auto& p : scr) p = static_cast<uint8_t*>(_aligned_malloc(xjit::gemm_scratch_bytes(16), 64));
    constexpr int64_t kRows = 128;  // 57 KB per thread
    for (int B : {1, 32}) {
        const int iters = B == 1 ? 400 : 20;
        std::vector<double> v;
        for (int r = 0; r < 4; ++r) {
            const double t0 = now_ms();
            pool.run([&](int tid, int) {
                const uint8_t* w = L[0].set.gate_e(10 + tid);
                float* const* yo = yptr.data() + static_cast<size_t>(tid) * kTok;
                for (int i = 0; i < iters; ++i) xjit::gemm(w, 16, kRows, B, acts.data(), yo, scr[static_cast<size_t>(tid)]);
            });
            if (r > 0) v.push_back(now_ms() - t0);
        }
        const double ms = median(v);
        const double rbt = static_cast<double>(kRows) * 16 * B * iters;  // row-block-tokens per thread
        const double cyc = ms * 1e3 * tsc_ticks_per_us() / rbt;
        std::printf("  hot %d threads, B=%2d: %5.1f TSC-cyc per row-block-token per thread, %6.1f GMAC/s aggregate\n", nth,
                    B, cyc, rbt * 128 * nth / (ms * 1e6));
    }
    for (auto p : scr) _aligned_free(p);
}

// Prefetch option sweep on the cold 40-layer grouped kernels (B = 1 gemv and B = 16 gemm) and the
// fused B = 1 MoE. Configurations run round-robin and each reports its median over all rounds, so
// slow drifts and bursts of foreign load hit every configuration alike.
void sweep(const std::vector<Layer>& L, ThreadPool& pool, int rounds) {
    std::printf("\n[sweep] prefetch options, %d round-robin rounds, medians (cold 40-layer kernels / fused MoE)\n", rounds);
    const xjit::Options base = xjit::options();
    struct V {
        int dist, hint, entry;
        bool up, pipe;
    };
    const std::vector<V> vs = {V{0, 0, 0, false, false}, V{2, 1, 1, true, false}, V{1, 0, 1, true, false},
                               V{2, 1, 1, true, true},   V{1, 0, 1, true, true},  V{1, 1, 1, true, true},
                               V{2, 0, 1, true, true},   V{4, 1, 1, true, true}};
    std::vector<std::vector<double>> b1(vs.size()), b16(vs.size()), moe1(vs.size());
    // shared inputs
    Rng rng(4711);
    constexpr int kB = 16;
    PackedActs px, pa;
    for (int t = 0; t < kB; ++t) {
        std::vector<float> x(E);
        for (auto& v : x) v = rng.gauss();
        std::vector<BlockQ8_0> q(E / QK8_0);
        kern::quantize_row_q8_0(x.data(), q.data(), E);
        px.add(q);
        q.resize(FF / QK8_0);
        kern::quantize_row_q8_0(x.data(), q.data(), FF);
        pa.add(q);
    }
    const std::vector<xjit::ActQ8>& ax = px.acts;
    const std::vector<xjit::ActQ8>& aa = pa.acts;
    const int nth = pool.n_threads();
    std::vector<float> ybuf(static_cast<size_t>(nth) * kB * 128);
    std::vector<float*> yptr(static_cast<size_t>(nth) * kB);
    for (size_t i = 0; i < yptr.size(); ++i) yptr[i] = ybuf.data() + i * 128;
    std::vector<uint8_t*> scr(static_cast<size_t>(nth));
    for (auto& p : scr) p = static_cast<uint8_t*>(_aligned_malloc(xjit::gemm_scratch_bytes(16), 64));
    struct Item {
        const uint8_t* w;
        int nb;
    };
    std::vector<Item> items;
    for (int il = 0; il < cfg::N_LAYERS; ++il)
        for (int k = 0; k < NEU; ++k) {
            const moe::ExpertSet& s = L[static_cast<size_t>(il)].set;
            const int e = static_cast<int>(rng.next() % NE);
            for (int rb = 0; rb < 16; ++rb) items.push_back({s.gate_e(e) + static_cast<size_t>(rb) * 32 * 16 * 28, 16});
            for (int rb = 0; rb < 16; ++rb) items.push_back({s.up_e(e) + static_cast<size_t>(rb) * 32 * 16 * 28, 16});
            for (int rb = 0; rb < 64; ++rb) items.push_back({s.down_e(e) + static_cast<size_t>(rb) * 32 * 4 * 28, 4});
        }
    auto grouped = [&](int B) {
        std::atomic<int> next{0};
        const double t0 = now_ms();
        pool.run([&](int tid, int) {
            float* const* yo = yptr.data() + static_cast<size_t>(tid) * kB;
            for (;;) {
                const int it = next.fetch_add(1, std::memory_order_relaxed);
                if (it >= static_cast<int>(items.size())) break;
                const Item& I = items[static_cast<size_t>(it)];
                xjit::gemm(I.w, I.nb, 32, B, I.nb == 16 ? ax.data() : aa.data(), yo, scr[static_cast<size_t>(tid)]);
            }
        });
        return now_ms() - t0;
    };
    std::vector<Route> routes;
    for (int i = 0; i < cfg::N_LAYERS; ++i) routes.push_back(make_route(rng, 1, NE));
    moe::RoutedMoe nm(1, nth);
    std::vector<float> y(E);
    auto moe40 = [&] {
        const double t0 = now_ms();
        for (int il = 0; il < cfg::N_LAYERS; ++il)
            nm.forward(pool, L[static_cast<size_t>(il)].set, 1, routes[static_cast<size_t>(il)].x.data(), E,
                       routes[static_cast<size_t>(il)].sel.data(), routes[static_cast<size_t>(il)].wts.data(), y.data(), E);
        return now_ms() - t0;
    };
    for (int r = 0; r <= rounds; ++r)
        for (size_t i = 0; i < vs.size(); ++i) {
            xjit::Options o = base;
            o.prefetch_tiles = vs[i].dist;
            o.prefetch_hint = vs[i].hint;
            o.entry_prefetch = vs[i].entry;
            o.unpack_prefetch = vs[i].up;
            o.gemv_pipeline = vs[i].pipe;
            xjit::set_options(o);
            const double a = grouped(1), b = grouped(kB), c = moe40();
            if (r > 0) {  // round 0 = warm-up (page-in of the expert set)
                b1[i].push_back(a);
                b16[i].push_back(b);
                moe1[i].push_back(c);
            }
        }
    const double macs1 = static_cast<double>(cfg::N_LAYERS) * NEU * 3.0 * FF * E;
    for (size_t i = 0; i < vs.size(); ++i) {
        const double m1 = median(b1[i]), m16 = median(b16[i]), mm = median(moe1[i]);
        std::printf("  dist %d hint t%d entry %d unpack_pf %d pipe %d:  gemv B=1 %6.2f ms (%5.1f GB/s) | gemm B=16 %6.1f GMAC/s |"
                    " fused MoE B=1 %6.2f ms (%5.1f GB/s)\n",
                    vs[i].dist, vs[i].hint, vs[i].entry, vs[i].up ? 1 : 0, vs[i].pipe ? 1 : 0, m1, 220.2 / m1, macs1 * kB / (m16 * 1e6), mm,
                    220.2 / mm);
    }
    for (auto p : scr) _aligned_free(p);
    xjit::set_options(base);
}

// In-register FWHT fast path vs the pass-by-pass reference, bit for bit.
bool parity_fwht() {
    std::printf("[parity] FWHT fast path vs pass-by-pass reference\n");
    Rng rng(1234);
    bool ok = true;
    for (int n : {64, 128, 256, 512}) {
        uint64_t mism = 0, total = 0;
        for (int rep = 0; rep < 200; ++rep) {
            std::vector<float> a(static_cast<size_t>(n));
            for (auto& v : a) {
                const uint64_t r = rng.next() % 32;
                v = r == 0 ? 0.0f : r == 1 ? -0.0f : r == 2 ? 1e-41f : r == 3 ? 3e37f : rng.gauss() * std::exp2(static_cast<float>(rng.next() % 40) - 20.0f);
            }
            std::vector<float> b = a;
            kern::fwht_inplace_ref(a.data(), n);
            kern::fwht_inplace(b.data(), n);
            total += static_cast<uint64_t>(n);
            for (int i = 0; i < n; ++i) {
                uint32_t x, y;
                std::memcpy(&x, &a[static_cast<size_t>(i)], 4);
                std::memcpy(&y, &b[static_cast<size_t>(i)], 4);
                if (x != y && !(std::isnan(a[static_cast<size_t>(i)]) && std::isnan(b[static_cast<size_t>(i)]))) ++mism;
            }
        }
        ok = ok && mism == 0;
        std::printf("  n %3d: %llu values, %llu bit mismatches  %s\n", n, static_cast<unsigned long long>(total),
                    static_cast<unsigned long long>(mism), mism == 0 ? "OK" : "FAIL");
    }
    // speed (single thread, L1-resident)
    std::vector<float> x(512);
    for (auto& v : x) v = rng.gauss();
    for (int variant = 0; variant < 2; ++variant) {
        const uint64_t t0 = __rdtsc();
        for (int i = 0; i < 20000; ++i) (variant ? kern::fwht_inplace : kern::fwht_inplace_ref)(x.data(), 512);
        std::printf("  FWHT-512 %s: %.0f TSC cycles\n", variant ? "fast path " : "reference", static_cast<double>(__rdtsc() - t0) / 20000);
    }
    return ok;
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--model" && (v = next()))
            o.model = v;
        else if (a == "--sweep")
            o.sweep = true;
        else if (a == "--bench")
            o.bench = true;
        else if (a == "--reps" && (v = next()))
            o.reps = std::atoi(v);
        else if (a == "--threads" && (v = next()))
            o.threads = std::atoi(v);
        else if (a == "--dump-code" && (v = next()))
            o.dump_dir = v;
        else {
            std::fprintf(stderr, "bad argument %s\n", a.c_str());
            return false;
        }
    }
    return o.reps > 0 && o.threads > 0;
}

// Writes every generated kernel (<name>.bin) and its hot inner loop (<name>.loop.bin), for the
// default options and, as <name>_alt, for the alternate gemv schedule (pipelined <-> plain).
void dump_code(const std::string& dir) {
    std::filesystem::create_directories(dir);
    const xjit::Options base = xjit::options();
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            xjit::Options alt = base;
            alt.gemv_pipeline = !base.gemv_pipeline;
            xjit::set_options(alt);
        }
        for (int i = 0; i < xjit::code_count(); ++i) {
            const xjit::CodeInfo ci = xjit::code_info(i);
            if (pass == 1 && std::strncmp(ci.name, "gemv", 4) != 0) continue;
            const std::string base_name = dir + "/" + ci.name + (pass ? "_alt" : "");
            if (FILE* f = std::fopen((base_name + ".bin").c_str(), "wb")) {
                std::fwrite(ci.code, 1, ci.size, f);
                std::fclose(f);
            }
            if (FILE* f = std::fopen((base_name + ".loop.bin").c_str(), "wb")) {
                std::fwrite(ci.code + ci.loop_begin, 1, ci.loop_end - ci.loop_begin, f);
                std::fclose(f);
            }
            std::printf("  dumped %-12s%s %5zu bytes, inner loop [%zu, %zu)\n", ci.name, pass ? "_alt" : "    ", ci.size,
                        ci.loop_begin, ci.loop_end);
        }
    }
    xjit::set_options(base);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        std::fprintf(stderr, "usage: test_ptq1_xbyak [--model PATH] [--bench] [--reps 3] [--threads 6] [--dump-code DIR]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    try {
        if (!opt.dump_dir.empty()) dump_code(opt.dump_dir);
        bool ok = parity_fwht();
        GgufFile gg(opt.model);
        {  // every kernel variant must be bit-exact (pipelined gemv, vmulps-scale gemm, no prefetch)
            const xjit::Options base = xjit::options();
            xjit::Options alt = base;
            alt.gemv_pipeline = !base.gemv_pipeline;
            alt.mant_madd = !base.mant_madd;
            alt.prefetch_tiles = 0;
            alt.entry_prefetch = 0;
            alt.unpack_prefetch = false;
            std::printf("[parity] alternate kernel variants (gemv_pipeline %d, mant_madd %d, no prefetch)\n",
                        alt.gemv_pipeline ? 1 : 0, alt.mant_madd ? 1 : 0);
            xjit::set_options(alt);
            ok = parity_synthetic() && ok;
            ok = parity_real(gg) && ok;
            xjit::set_options(base);
        }
        std::printf("[parity] default kernel variants\n");
        ok = parity_synthetic() && ok;
        ok = parity_real(gg) && ok;
        const std::vector<Layer> layers = load_layers(gg);
        ThreadPool pool(ThreadPoolOptions{opt.threads, 2000, true});
        ok = parity_moe(layers, pool) && ok;
        std::printf("%s\n", ok ? "PTQ1 XBYAK PARITY OK" : "PTQ1 XBYAK PARITY FAILED");
        if (opt.bench || opt.sweep) {
            if (!SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS))
                std::fprintf(stderr, "warning: SetPriorityClass failed\n");
        }
        if (opt.sweep) {
            bench_hot_mt(layers, pool);
            sweep(layers, pool, 5);
        }
        if (opt.bench) {
            bench_kernels_hot(layers);
            bench_moe_b1(layers, pool, opt.reps);
            bench_gemm_grouped(layers, pool, opt.reps);
            bench_hot_mt(layers, pool);
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
