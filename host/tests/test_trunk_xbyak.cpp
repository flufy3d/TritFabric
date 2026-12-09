// WP-1.3c: Xbyak trunk kernels (BF16 / F32 / Q4_K / Q6_K), the fused projection dispatcher with
// its M5 row-range seam, the vectorized hc_misc helpers and the fused decode GDN recurrence —
// bit-exact parity against the WP-1.2 reference + micro-benchmarks.
//
// Parity (always; every output must equal the reference bit for bit):
//   1. activations: xjit::trunk::quantize_q8_K == kern::quantize_row_q8_K (gaussian at 6 scales,
//      zero blocks, signed amax ties, NaN, +-Inf, denormals); bf16_act == convert_row_bf16 (both
//      operand layouts).
//   2. kernels vs kern::matmul_rows on synthetic (every Q4_K / Q6_K block count 1..16 the trunk
//      uses, random scales) and real Qwen4 trunk matrices (every type variant: BF16 hc / beta_alpha
//      / indexer, F32 router + shared gate, Q4_K and Q6_K qkv_gate, attn_v, shared-expert down,
//      ssm_out, wq, lm_head), B = 1..9, 16, 31, 32, 33, 64, with the ubatch semantics varied
//      (n_total > B, t_off: Q4_K gemm/gemv split, Q6_K tiled threshold, tinyBLAS rule) and odd
//      row tails.
//   3. trunk::run: fused multi-job groups, multi-sub jobs and per-chunk epilogues (every row seen
//      exactly once, after it is final) == per-matrix reference; the M5 seam: rows [0, k) and
//      [k, n) computed separately == [0, n) for every type and B (k = n/2, odd k, tile-aligned k).
//   4. hc helpers (rms_scale_rows, hc_norm_apply, hc_pre_gated_range, hc_post_range) == reference
//      ops; kern::gdn_decode == gates + conv4/SiLU + L2 + gdn_recurrence_head + gated norm over 4
//      chained steps (state, conv state, outputs and the Q8_K of gnorm).
//   5. engine seam (with the model): a Qwen4Engine whose AcceleratorBackend mock owns 50% of every
//      trunk / lm_head matrix (computed by the reference kernels) produces the same logits as the
//      default engine, prefill and decode.
// Benchmarks (--bench): cold 6-thread GB/s of the B = 1 trunk families over the real 40-layer
// weights (new groups vs the WP-1.2 per-matrix path, interleaved reps), hot single-thread TSC cycles
// per tile-block of every gemv kernel (for llvm-mca), B = 4 / 16 / 32 GMAC/s (JIT vs reference), and
// gdn_decode vs the reference recurrence over 30 cold layers. --sweep: prefetch distance / hint.
// --dump-code DIR: every generated kernel as .bin, its inner loop as .loop.bin, and the loop wrapped
// in a COFF object (.loop.obj) for `llvm-objdump -d` -> `llvm-mca -mcpu=haswell`.
//
// Usage: test_trunk_xbyak [--model PATH] [--no-model] [--bench] [--sweep] [--reps 5] [--threads 6]
//                         [--dump-code DIR] [--bench-hc [--hc-T 512]]
#if defined(__clang__)
#pragma clang fp contract(off)  // reference sequences below must round like the engine (mul, then add)
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "tritfabric/bf16_for32.hpp"
#include "tritfabric/config.hpp"
#include "tritfabric/engine.hpp"
#include "tritfabric/fpga_device_iface.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/trunk_gemm.hpp"
#include "tritfabric/xbyak_trunk.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif

using namespace tritfabric;
namespace tj = tritfabric::xjit::trunk;

namespace {

struct Options {
    std::filesystem::path model = TRITFABRIC_MODEL_GGUF;
    bool use_model = true;
    bool bench = false;
    bool sweep = false;
    int reps = 5;
    int threads = 6;
    std::string dump_dir;
    bool bench_hc = false;  // WP-3.3: only the prefill hc_gemv benchmark (no parity run)
    int hc_T = 512;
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

// 64-byte aligned buffer
template <class T>
struct ABuf {
    T* p = nullptr;
    size_t n = 0;
    ABuf() = default;
    explicit ABuf(size_t count) : n(count) {
        p = static_cast<T*>(_aligned_malloc(std::max<size_t>(count * sizeof(T), 64), 64));
        std::memset(p, 0, std::max<size_t>(count * sizeof(T), 64));
    }
    ~ABuf() {
        if (p) _aligned_free(p);
    }
    ABuf(const ABuf&) = delete;
    ABuf& operator=(const ABuf&) = delete;
    ABuf(ABuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};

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
        if (std::isfinite(d)) {
            num += d * d;
            den += static_cast<double>(ref) * static_cast<double>(ref);
        }
    }
    void add(const float* ref, const float* got, size_t k) {
        for (size_t i = 0; i < k; ++i) add(ref[i], got[i]);
    }
    double rel_l2() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

bool g_all_ok = true;
bool check(const char* what, const Cmp& c, bool verbose = false) {
    const bool ok = c.mismatches == 0;
    if (!ok || verbose)
        std::printf("    %-58s n %9llu  mismatches %llu  rel L2 %.3e  %s\n", what, static_cast<unsigned long long>(c.n),
                    static_cast<unsigned long long>(c.mismatches), c.rel_l2(), ok ? "ok" : "FAIL");
    if (!ok) g_all_ok = false;
    return ok;
}

double tsc_per_ns() { return tsc_ticks_per_us() / 1000.0; }

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// ---------------------------------------------------------------------------------------------
// reference helpers
// ---------------------------------------------------------------------------------------------

// activation rows in the reference driver's format for `t` (kern::act_row_bytes apart)
std::vector<uint8_t> ref_acts(GgmlType t, const float* x, int B, int64_t n_in) {
    const size_t ld = kern::act_row_bytes(t, n_in);
    std::vector<uint8_t> buf(ld * static_cast<size_t>(B) + 64);
    for (int b = 0; b < B; ++b) {
        const float* xr = x + static_cast<size_t>(b) * static_cast<size_t>(n_in);
        uint8_t* d = buf.data() + static_cast<size_t>(b) * ld;
        switch (t) {
            case GgmlType::Q4_K:
            case GgmlType::Q6_K:
                kern::quantize_row_q8_K(xr, reinterpret_cast<kern::BlockQ8_K*>(d), n_in);
                break;
            case GgmlType::BF16:
                kern::convert_row_bf16(xr, reinterpret_cast<uint16_t*>(d), n_in);
                break;
            default:
                std::memcpy(d, xr, static_cast<size_t>(n_in) * 4);
        }
    }
    return buf;
}

struct Store {
    ABuf<uint8_t> q8k;
    ABuf<float> bf16;
    trunk::ActStore st;
    Store(int max_tok, int64_t max_in)
        : q8k(trunk::act_store_q8k_bytes(max_tok, max_in)), bf16(trunk::act_store_bf16_floats(max_tok, max_in)) {
        st.q8k = q8k.p;
        st.q8k_bytes = q8k.n;
        st.bf16 = bf16.p;
        st.bf16_floats = bf16.n;
    }
};

// rows [r0, r1) of w for B tokens through the public kernel API
void new_rows(const kern::WeightRef& w, int64_t r0, int64_t r1, const float* x, int B, int n_total, int t_off, float* y,
              int64_t ldy, Store& s) {
    const trunk::Acts a = trunk::prepare(nullptr, x, w.n_in, w.n_in, B, n_total, t_off, trunk::act_need(w.type), s.st);
    const trunk::ActView& av = a.of(w.type);
    const uint8_t* wb = static_cast<const uint8_t*>(w.data) + static_cast<size_t>(r0) * w.row_bytes;
    if (n_total == 1)
        tj::gemv(w.type, wb, w.n_in, r1 - r0, av.data, y + r0);
    else
        tj::gemm(w.type, wb, w.n_in, r1 - r0, w.n_out, av.data, av.ld, B, n_total, t_off, y + r0, ldy, nullptr);
}

void fill_x(Rng& rng, float* x, int B, int64_t n_in) {
    static const float scales[] = {1e-3f, 0.05f, 1.0f, 3.0f, 40.0f, 900.0f};
    for (int b = 0; b < B; ++b) {
        const float s = scales[rng.next() % 6];
        for (int64_t i = 0; i < n_in; ++i) x[static_cast<size_t>(b) * n_in + i] = rng.gauss() * s;
    }
}

// One matrix: every B with the plain ubatch and (B > 1) two embedded-ubatch variants; rows
// [0, rows) plus an odd tail range.
bool parity_matrix(const char* name, const kern::WeightRef& w, int64_t max_rows, const std::vector<int>& Bs, Rng& rng,
                   Store& s) {
    const int64_t rows = std::min<int64_t>(w.n_out, max_rows);
    bool ok = true;
    Cmp all;
    for (int B : Bs) {
        std::vector<float> x(static_cast<size_t>(B) * w.n_in);
        fill_x(rng, x.data(), B, w.n_in);
        struct V {
            int n_total, t_off;
        } vars[3] = {{B, 0}, {B + 3, 3}, {2 * B + 1, B}};
        const int nv = B == 1 ? 1 : 3;
        for (int v = 0; v < nv; ++v) {
            const auto acts = ref_acts(w.type, x.data(), B, w.n_in);
            std::vector<float> yr(static_cast<size_t>(B) * rows, -1.0f), yn(static_cast<size_t>(B) * rows, -2.0f);
            kern::matmul_rows(w, acts.data(), B, 0, rows, yr.data(), rows, vars[v].n_total, vars[v].t_off);
            new_rows(w, 0, rows, x.data(), B, vars[v].n_total, vars[v].t_off, yn.data(), rows, s);
            Cmp c;
            c.add(yr.data(), yn.data(), yr.size());
            // odd tail: rows [1, min(rows, 7)) (starts off-tile, ends off-tile)
            if (rows > 2) {
                const int64_t t1 = std::min<int64_t>(rows, 7);
                std::vector<float> yt(static_cast<size_t>(B) * rows, -3.0f);
                new_rows(w, 1, t1, x.data(), B, vars[v].n_total, vars[v].t_off, yt.data(), rows, s);
                for (int b = 0; b < B; ++b)
                    for (int64_t r = 1; r < t1; ++r) c.add(yr[static_cast<size_t>(b) * rows + r], yt[static_cast<size_t>(b) * rows + r]);
            }
            all.n += c.n;
            all.mismatches += c.mismatches;
            all.num += c.num;
            all.den += c.den;
            if (c.mismatches) {
                char what[160];
                std::snprintf(what, sizeof(what), "%s B=%d n_total=%d t_off=%d", name, B, vars[v].n_total, vars[v].t_off);
                ok = check(what, c) && ok;
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof(what), "%s [%s, %lld x %lld rows]", name, ggml_type_name(w.type), static_cast<long long>(w.n_in),
                  static_cast<long long>(rows));
    check(what, all, true);
    return ok;
}

// ---------------------------------------------------------------------------------------------
// 1. activation formats
// ---------------------------------------------------------------------------------------------

bool parity_acts() {
    std::printf("[parity] activation formats\n");
    Rng rng(7);
    constexpr int64_t n = 64 * QK_K;
    std::vector<float> x(n);
    bool ok = true;
    for (int pass = 0; pass < 8; ++pass) {
        for (int64_t i = 0; i < n; ++i) x[i] = rng.gauss() * std::pow(10.0f, static_cast<float>(pass) - 3.0f);
        // edge blocks
        for (int i = 0; i < QK_K; ++i) x[i] = 0.0f;                                   // all zero
        for (int i = 0; i < QK_K; ++i) x[QK_K + i] = (i % 7 == 0) ? -0.0f : 0.0f;     // signed zeros
        x[2 * QK_K + 10] = 5.0f;                                                       // ties: +5 first
        x[2 * QK_K + 99] = -5.0f;
        x[3 * QK_K + 3] = -7.0f;                                                       // ties: -7 first
        x[3 * QK_K + 200] = 7.0f;
        x[4 * QK_K + 17] = std::numeric_limits<float>::quiet_NaN();
        x[5 * QK_K + 1] = std::numeric_limits<float>::infinity();
        x[6 * QK_K + 0] = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < QK_K; ++i) x[7 * QK_K + i] = 1e-40f * static_cast<float>(i % 5 - 2);  // denormals
        for (int i = 0; i < QK_K; ++i) x[8 * QK_K + i] = std::numeric_limits<float>::quiet_NaN();  // all NaN
        x[9 * QK_K + 5] = 3.0e38f;                                                     // huge
        x[9 * QK_K + 6] = -3.0e38f;
        std::vector<kern::BlockQ8_K> r(n / QK_K), g(n / QK_K);
        kern::quantize_row_q8_K(x.data(), r.data(), n);
        tj::quantize_q8_K(x.data(), n, g.data());
        Cmp c;
        for (size_t b = 0; b < r.size(); ++b) {
            const bool same = std::memcmp(&r[b], &g[b], sizeof(kern::BlockQ8_K)) == 0;
            c.n += 1;
            c.mismatches += same ? 0 : 1;
        }
        char what[96];
        std::snprintf(what, sizeof(what), "quantize_q8_K blocks (scale 1e%d, edge cases)", pass - 3);
        ok = check(what, c, pass == 0) && ok;

        std::vector<uint16_t> ref(n);
        kern::convert_row_bf16(x.data(), ref.data(), n);
        std::vector<float> nat(n), par(n);
        tj::bf16_act(x.data(), n, nat.data(), false);
        tj::bf16_act(x.data(), n, par.data(), true);
        Cmp cb;
        for (int64_t i = 0; i < n; ++i) {
            const float want = bf16_to_f32(ref[i]);
            cb.add(want, nat[i]);
            const int64_t q = i / 16 * 16, p = i % 16;  // paired: [0-3, 8-11, 4-7, 12-15]
            const int64_t src = q + (p < 4 ? p : p < 8 ? p + 4 : p < 12 ? p - 4 : p);
            cb.add(bf16_to_f32(ref[src]), par[i]);
        }
        ok = check("bf16_act natural + lane-paired", cb, pass == 0) && ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// 2. kernels: synthetic weights
// ---------------------------------------------------------------------------------------------

uint16_t rand_half(Rng& rng, float lo, float hi) {
    return kern::fp32_to_fp16(lo * std::pow(hi / lo, rng.uni()));
}

std::vector<uint8_t> synth_weights(GgmlType t, int64_t n_in, int64_t rows, Rng& rng) {
    const size_t rb = static_cast<size_t>(n_in / ggml_type_block_size(t) * ggml_type_byte_size(t));
    std::vector<uint8_t> w(rb * static_cast<size_t>(rows) + 64);
    for (auto& v : w) v = static_cast<uint8_t>(rng.next());
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + static_cast<size_t>(r) * rb;
        switch (t) {
            case GgmlType::Q4_K:
                for (int64_t b = 0; b < n_in / QK_K; ++b) {
                    auto* blk = reinterpret_cast<BlockQ4_K*>(row) + b;
                    blk->d = rand_half(rng, 1e-4f, 0.2f);
                    blk->dmin = rand_half(rng, 1e-4f, 0.2f);
                }
                break;
            case GgmlType::Q6_K:
                for (int64_t b = 0; b < n_in / QK_K; ++b) {
                    auto* blk = reinterpret_cast<BlockQ6_K*>(row) + b;
                    blk->d = rand_half(rng, 1e-4f, 0.2f);
                    if (rng.next() % 7 == 0) blk->d = static_cast<uint16_t>(blk->d | 0x8000);  // negative scale
                }
                break;
            case GgmlType::BF16:
                for (int64_t i = 0; i < n_in; ++i)
                    reinterpret_cast<uint16_t*>(row)[i] = kern::fp32_to_bf16(rng.gauss() * 0.05f);
                break;
            default:
                for (int64_t i = 0; i < n_in; ++i) reinterpret_cast<float*>(row)[i] = rng.gauss() * 0.05f;
        }
    }
    return w;
}

bool parity_synthetic(Store& s) {
    std::printf("[parity] synthetic weights\n");
    Rng rng(11);
    bool ok = true;
    const std::vector<int> Bs = {1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 32, 33};
    struct Shape {
        GgmlType t;
        int64_t n_in, rows;
    } shapes[] = {{GgmlType::Q4_K, 256, 13},  {GgmlType::Q4_K, 512, 21},  {GgmlType::Q4_K, 2048, 36},
                  {GgmlType::Q4_K, 4096, 12}, {GgmlType::Q6_K, 256, 13},  {GgmlType::Q6_K, 512, 21},
                  {GgmlType::Q6_K, 2048, 36}, {GgmlType::BF16, 64, 13},   {GgmlType::BF16, 256, 20},
                  {GgmlType::BF16, 2048, 12}, {GgmlType::BF16, 8192, 9},  {GgmlType::F32, 64, 13},
                  {GgmlType::F32, 2048, 20},  {GgmlType::F32, 2048, 1},   {GgmlType::BF16, 2048, 7}};
    for (const Shape& sh : shapes) {
        const auto w = synth_weights(sh.t, sh.n_in, sh.rows, rng);
        kern::WeightRef wr;
        wr.type = sh.t;
        wr.data = w.data();
        wr.n_in = sh.n_in;
        wr.n_out = sh.rows;
        wr.row_bytes = static_cast<size_t>(sh.n_in / ggml_type_block_size(sh.t) * ggml_type_byte_size(sh.t));
        char name[64];
        std::snprintf(name, sizeof(name), "synthetic");
        ok = parity_matrix(name, wr, sh.rows, Bs, rng, s) && ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// 2b. kernels: real weights
// ---------------------------------------------------------------------------------------------

struct Mat {
    std::string name;
    const TensorView* tv = nullptr;
};

// one representative of every (tensor role, type) the trunk runs
std::vector<Mat> real_matrices(const Qwen4Weights& W) {
    std::vector<Mat> m;
    auto add = [&](const TensorView* t) {
        if (!t) return;
        for (const Mat& e : m)
            if (e.tv == t) return;
        m.push_back({std::string(t->name), t});
    };
    auto first_of = [&](auto pick, GgmlType type) {
        for (const LayerWeights& lw : W.layers) {
            const TensorView* t = pick(lw);
            if (t && t->type == type) {
                add(t);
                return;
            }
        }
    };
    for (GgmlType ty : {GgmlType::Q4_K, GgmlType::Q6_K}) {
        first_of([](const LayerWeights& l) { return l.attn_qkv_gate; }, ty);
        first_of([](const LayerWeights& l) { return l.attn_v; }, ty);
        first_of([](const LayerWeights& l) { return l.ffn_down_shexp; }, ty);
    }
    const LayerWeights& l0 = W.layers[0];
    const LayerWeights& l3 = W.layers[3];
    for (const TensorView* t : {l0.hc_attn_down_inject, l0.hc_attn_up, l0.ssm_beta_alpha, l0.ssm_out, l0.ffn_gate_inp,
                                l0.ffn_gate_inp_shexp, l0.ffn_gate_shexp, l0.ffn_up_shexp, l3.attn_q, l3.attn_k,
                                l3.attn_output, l3.idx_q_proj, l3.idx_k_proj, W.output_hc_down, W.output_hc_up, W.output})
        add(t);
    return m;
}

bool parity_real(const Qwen4Weights& W, Store& s) {
    std::printf("[parity] real Qwen4 trunk matrices\n");
    Rng rng(23);
    bool ok = true;
    const std::vector<int> Bs = {1, 2, 3, 4, 5, 8, 9, 16, 32, 33, 64};
    for (const Mat& m : real_matrices(W)) {
        const kern::WeightRef w = kern::weight_ref(*m.tv);
        const int64_t max_rows = w.n_out > 4096 ? 520 : w.n_out;  // big matrices: a 520-row slab
        ok = parity_matrix(m.name.c_str(), w, max_rows, Bs, rng, s) && ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// 3. dispatcher, epilogues, TP seam
// ---------------------------------------------------------------------------------------------

bool parity_dispatch(const Qwen4Weights& W, ThreadPool& pool, Store& s) {
    std::printf("[parity] fused dispatcher (groups, multi-sub jobs, epilogues, [row_begin, row_end) seam)\n");
    Rng rng(31);
    bool ok = true;
    // the first Q6_K qkv_gate layer if any (more variety), else layer 0
    const LayerWeights* lg = &W.layers[0];
    for (const LayerWeights& lw : W.layers)
        if (lw.kind == LayerKind::GDN && lw.attn_qkv_gate->type == GgmlType::Q6_K) {
            lg = &lw;
            break;
        }
    for (int T : {1, 5, 16}) {
        std::vector<float> x(static_cast<size_t>(T) * cfg::N_EMBD);
        fill_x(rng, x.data(), T, cfg::N_EMBD);
        // ---- group: qkv_gate + beta_alpha + router + shared gate (mixed types, one dispatch)
        const TensorView* mats[] = {lg->attn_qkv_gate, lg->ssm_beta_alpha, lg->ffn_gate_inp, lg->ffn_gate_inp_shexp};
        unsigned need = 0;
        for (const TensorView* t : mats) need |= trunk::act_need(t->type);
        const trunk::Acts a = trunk::prepare(&pool, x.data(), cfg::N_EMBD, cfg::N_EMBD, T, T, 0, need, s.st);
        std::vector<std::vector<float>> yn(4), yr(4);
        trunk::Job jobs[4];
        for (int i = 0; i < 4; ++i) {
            const kern::WeightRef w = kern::weight_ref(*mats[i]);
            yn[i].assign(static_cast<size_t>(T) * w.n_out, -9.0f);
            yr[i].assign(static_cast<size_t>(T) * w.n_out, -8.0f);
            jobs[i] = trunk::make_job(w, &a, yn[i].data(), w.n_out);
            const auto ra = ref_acts(w.type, x.data(), T, w.n_in);
            kern::matmul_rows(w, ra.data(), T, 0, w.n_out, yr[i].data(), w.n_out, T, 0);
        }
        trunk::run(pool, jobs, 4);
        Cmp c;
        for (int i = 0; i < 4; ++i) c.add(yr[i].data(), yn[i].data(), yr[i].size());
        char what[128];
        std::snprintf(what, sizeof(what), "group qkv_gate(%s)+beta_alpha+router+shexp_gate T=%d",
                      ggml_type_name(lg->attn_qkv_gate->type), T);
        ok = check(what, c, true) && ok;

        // ---- multi-sub job (HC up, 4 streams) + epilogue: every row once, final at call time
        {
            const kern::WeightRef w = kern::weight_ref(*lg->hc_attn_up);
            std::vector<float> lo(static_cast<size_t>(T) * w.n_in);
            fill_x(rng, lo.data(), T, w.n_in);
            const trunk::Acts al = trunk::prepare(&pool, lo.data(), w.n_in, w.n_in, T, T, 0, trunk::kNeedBF16, s.st);
            std::vector<float> gate(static_cast<size_t>(T) * w.n_out, -7.0f), gref(static_cast<size_t>(T) * w.n_out);
            const auto ra = ref_acts(w.type, lo.data(), T, w.n_in);
            kern::matmul_rows(w, ra.data(), T, 0, w.n_out, gref.data(), w.n_out, T, 0);
            const int64_t per = w.n_out / 4;
            trunk::Job j = trunk::make_job(w, &al, gate.data(), w.n_out, 0, per);
            j.n_sub = 4;
            for (int sidx = 0; sidx < 4; ++sidx)
                j.sub[sidx] = {static_cast<const uint8_t*>(w.data) + static_cast<size_t>(sidx * per) * w.row_bytes,
                               gate.data() + sidx * per};
            j.epi_tag = 7;
            std::vector<std::atomic<int>> seen(static_cast<size_t>(per));
            std::atomic<int> bad{0};
            trunk::run(pool, &j, 1, [&](int tag, int64_t r0, int64_t r1, int) {
                if (tag != 7 || r0 % 8 != 0) bad.fetch_add(1);
                for (int64_t r = r0; r < r1; ++r) {
                    seen[static_cast<size_t>(r)].fetch_add(1);
                    for (int t = 0; t < T; ++t)
                        for (int sidx = 0; sidx < 4; ++sidx) {
                            const size_t k = static_cast<size_t>(t) * w.n_out + sidx * per + r;
                            if (std::memcmp(&gate[k], &gref[k], 4) != 0) bad.fetch_add(1);
                        }
                }
            });
            Cmp ce;
            ce.add(gref.data(), gate.data(), gref.size());
            for (auto& v : seen) {
                ce.n += 1;
                ce.mismatches += v.load() == 1 ? 0 : 1;
            }
            ce.mismatches += static_cast<uint64_t>(bad.load());
            std::snprintf(what, sizeof(what), "multi-sub HC up (4 streams) + epilogue (once, final) T=%d", T);
            ok = check(what, ce, true) && ok;
        }

        // ---- M5 seam: [0, k) + [k, n) == [0, n) for every type
        for (const TensorView* tv : {lg->attn_qkv_gate, lg->ssm_out, lg->hc_attn_down_inject, lg->ssm_beta_alpha,
                                     lg->ffn_gate_inp, W.output}) {
            const kern::WeightRef w = kern::weight_ref(*tv);
            const int64_t n = std::min<int64_t>(w.n_out, 8192);
            std::vector<float> xs(static_cast<size_t>(T) * w.n_in);
            fill_x(rng, xs.data(), T, w.n_in);
            const trunk::Acts ax = trunk::prepare(&pool, xs.data(), w.n_in, w.n_in, T, T, 0, trunk::act_need(w.type), s.st);
            std::vector<float> full(static_cast<size_t>(T) * n, -1.0f);
            trunk::Job jf = trunk::make_job(w, &ax, full.data(), n, 0, n);
            trunk::run(pool, &jf, 1);
            Cmp cs;
            for (const int64_t k : {n / 2, n / 2 + 3, (n / 2 / 64) * 64, int64_t{1}}) {
                std::vector<float> split(static_cast<size_t>(T) * n, -2.0f);
                trunk::Job js[2] = {trunk::make_job(w, &ax, split.data(), n, 0, k), trunk::make_job(w, &ax, split.data(), n, k, n)};
                trunk::run(pool, &js[0], 1);  // "host" half
                trunk::run(pool, &js[1], 1);  // "device" half
                cs.add(full.data(), split.data(), full.size());
            }
            std::snprintf(what, sizeof(what), "TP seam first_half + second_half == full: %s T=%d", std::string(tv->name).c_str(), T);
            ok = check(what, cs, true) && ok;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// 4. hc helpers and the decode GDN recurrence
// ---------------------------------------------------------------------------------------------

bool parity_hc() {
    std::printf("[parity] hc_misc helpers\n");
    constexpr int E = cfg::N_EMBD, HC = cfg::HC_MULT;
    Rng rng(41);
    bool ok = true;
    Cmp c_scale, c_norm, c_pre, c_post;
    for (int it = 0; it < 24; ++it) {
        std::vector<float> res(HC * E), w(HC * E), gate(HC * E), blk(E);
        for (int s = 0; s < HC; ++s) {
            const float sc = std::pow(10.0f, static_cast<float>(static_cast<int>(rng.next() % 9)) - 4.0f);
            for (int i = 0; i < E; ++i) res[s * E + i] = rng.gauss() * sc * (rng.next() % 50 == 0 ? 1e-6f : 1.0f);
        }
        for (auto& v : w) v = 1.0f + 0.3f * rng.gauss();
        for (auto& v : gate) v = 4.0f * rng.gauss();
        for (auto& v : blk) v = rng.gauss();
        float sc4[HC];
        kern::rms_scale_rows(res.data(), E, HC, E, cfg::RMS_EPS, sc4);
        for (int s = 0; s < HC; ++s) c_scale.add(kern::rms_scale(res.data() + s * E, E, cfg::RMS_EPS), sc4[s]);
        for (int nr = 1; nr <= 3; ++nr) {  // partial row counts
            float scn[4];
            kern::rms_scale_rows(res.data(), E, nr, E, cfg::RMS_EPS, scn);
            for (int s = 0; s < nr; ++s) c_scale.add(kern::rms_scale(res.data() + s * E, E, cfg::RMS_EPS), scn[s]);
        }
        {
            float sc_odd;
            kern::rms_scale_rows(res.data(), E, 1, 130, cfg::RMS_EPS, &sc_odd);  // n % 4 != 0 tail
            c_scale.add(kern::rms_scale(res.data(), 130, cfg::RMS_EPS), sc_odd);
        }
        std::vector<float> xr(HC * E), xn(HC * E);
        for (int s = 0; s < HC; ++s) kern::rms_norm_mul(res.data() + s * E, w.data() + s * E, xr.data() + s * E, E, cfg::RMS_EPS);
        kern::hc_norm_apply(res.data(), sc4, w.data(), xn.data(), E, HC);
        c_norm.add(xr.data(), xn.data(), xr.size());
        std::vector<float> mr(E), mn(E, -1.0f);
        kern::hc_pre_gated(xr.data(), gate.data(), mr.data(), E, HC, 0.25f);
        int i0 = 0;
        while (i0 < E) {  // random ranges, including unaligned ones
            const int len = 1 + static_cast<int>(rng.next() % 300);
            const int i1 = std::min(E, i0 + len);
            kern::hc_pre_gated_range(xr.data(), gate.data(), mn.data(), E, HC, 0.25f, i0, i1);
            i0 = i1;
        }
        c_pre.add(mr.data(), mn.data(), E);
        const float post[HC] = {0.3f + rng.uni(), 1.7f * rng.uni(), 2.0f * rng.uni(), 0.01f};
        std::vector<float> pr(HC * E), pn(HC * E);
        kern::hc_post(blk.data(), res.data(), post, pr.data(), E, HC);
        pn = res;
        for (int a = 0; a < E;) {
            const int b2 = std::min(E, a + 8 * (1 + static_cast<int>(rng.next() % 40)) + static_cast<int>(rng.next() % 3));
            kern::hc_post_range(blk.data(), pn.data(), post, pn.data(), E, HC, a, b2);
            a = b2;
        }
        c_post.add(pr.data(), pn.data(), pr.size());
    }
    ok = check("rms_scale_rows == rms_scale (4 lanes, partial rows, tails)", c_scale, true) && ok;
    ok = check("hc_norm_apply == rms_norm_mul per stream", c_norm, true) && ok;
    ok = check("hc_pre_gated_range (random ranges) == hc_pre_gated", c_pre, true) && ok;
    ok = check("hc_post_range (in place, random ranges) == hc_post", c_post, true) && ok;
    return ok;
}

bool parity_topk() {
    std::printf("[parity] router top-8 (kern::topk_desc == first 8 of std::sort DESC)\n");
    Rng rng(61);
    constexpr int n = cfg::N_EXPERTS, k = cfg::N_EXPERTS_USED;
    Cmp c;
    for (int it = 0; it < 20000; ++it) {
        std::vector<float> lg(n), pr(n);
        for (auto& v : lg) v = 3.0f * rng.gauss();
        const int mode = it % 10;
        if (mode == 1) lg[rng.next() % n] = lg[rng.next() % n];                 // random duplicate
        if (mode == 2)
            for (int i = 0; i < 12; ++i) lg[rng.next() % n] = 9.0f;            // tie inside the top 8
        if (mode == 3)
            for (int i = 0; i < 9; ++i) lg[i * 7] = 10.0f + static_cast<float>(i == 8 ? 0 : 8 - i);  // tie 8th / 9th
        if (mode == 4)
            for (auto& v : lg) v = 0.5f;                                           // all equal
        kern::softmax_vec(lg.data(), pr.data(), n);
        if (mode == 5) pr[rng.next() % n] = std::numeric_limits<float>::quiet_NaN();
        if (mode == 6) {
            pr[3] = 0.0f;
            pr[4] = -0.0f;
        }
        std::vector<int32_t> idx(n);
        for (int i = 0; i < n; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return pr[a] > pr[b]; });
        int32_t sel[k];
        kern::topk_desc(pr.data(), n, k, sel);
        for (int i = 0; i < k; ++i) {
            c.n += 1;
            c.mismatches += sel[i] == idx[i] ? 0 : 1;
        }
    }
    return check("topk_desc indices (20000 rows: random, duplicates, ties, all-equal, NaN, +-0)", c, true);
}

struct GdnCase {
    std::vector<float> qkvz, ba, dt, A, conv_w, conv_state, norm_w, state;
};

GdnCase make_gdn_case(Rng& rng) {
    GdnCase g;
    g.qkvz.resize(cfg::GDN_QKV_GATE);
    g.ba.resize(2 * cfg::GDN_V_HEADS);
    g.dt.resize(cfg::GDN_V_HEADS);
    g.A.resize(cfg::GDN_V_HEADS);
    g.conv_w.resize(static_cast<size_t>(cfg::GDN_CONV_CH) * 4);
    g.conv_state.resize(StateCache::kGdnConvFloats);
    g.norm_w.resize(cfg::GDN_STATE);
    g.state.resize(StateCache::kGdnStateFloats);
    for (auto& v : g.qkvz) v = 2.0f * rng.gauss();
    for (auto& v : g.ba) v = 3.0f * rng.gauss();
    for (auto& v : g.dt) v = rng.gauss();
    for (auto& v : g.A) v = -std::exp(rng.gauss());
    for (auto& v : g.conv_w) v = 0.5f * rng.gauss();
    for (auto& v : g.conv_state) v = rng.gauss();
    for (auto& v : g.norm_w) v = 1.0f + 0.2f * rng.gauss();
    for (auto& v : g.state) v = 0.1f * rng.gauss();
    return g;
}

// the WP-1.2 engine sequence for T == 1 (reference)
void gdn_reference(GdnCase& g, std::vector<float>& core, std::vector<float>& gnorm, ThreadPool& pool) {
    constexpr int HV = cfg::GDN_V_HEADS, HK = cfg::GDN_K_HEADS, D = cfg::GDN_STATE, QK = cfg::GDN_QK_DIM;
    float beta[HV], gg[HV];
    for (int h = 0; h < HV; ++h) {
        beta[h] = kern::sigmoid_scalar(g.ba[h]);
        const float ab = g.ba[HV + h] + g.dt[h];
        gg[h] = kern::softplus_scalar(ab) * g.A[h];
    }
    std::vector<float> conv(cfg::GDN_CONV_CH);
    kern::gdn_conv4_silu(g.qkvz.data(), cfg::GDN_QKV_GATE, 1, g.conv_state.data(), g.conv_w.data(), conv.data(),
                         cfg::GDN_CONV_CH, &pool);
    for (int h = 0; h < HK; ++h) {
        kern::gdn_l2norm(conv.data() + h * D, D, cfg::RMS_EPS);
        kern::gdn_l2norm(conv.data() + QK + h * D, D, cfg::RMS_EPS);
    }
    core.assign(cfg::GDN_INNER, 0.0f);
    pool.parallel_for(HV, [&](int64_t hb, int64_t he, int) {  // the WP-1.2 engine's static head split
        for (int64_t h = hb; h < he; ++h) {
            const int64_t hk = h % HK;
            kern::gdn_recurrence_head(g.state.data() + static_cast<size_t>(h) * D * D, conv.data() + hk * D,
                                      conv.data() + QK + hk * D, cfg::GDN_CONV_CH, conv.data() + 2 * QK + h * D,
                                      cfg::GDN_CONV_CH, gg + h, beta + h, HV, core.data() + h * D, cfg::GDN_INNER, 1);
        }
    });
    gnorm.assign(cfg::GDN_INNER, 0.0f);
    kern::gdn_gated_norm(core.data(), g.qkvz.data() + cfg::GDN_CONV_CH, g.norm_w.data(), gnorm.data(), HV, D, cfg::RMS_EPS);
}

bool parity_gdn(ThreadPool& pool) {
    std::printf("[parity] fused decode GDN recurrence (kern::gdn_decode)\n");
    Rng rng(53);
    bool ok = true;
    GdnCase ref = make_gdn_case(rng);
    GdnCase gd = ref;
    Cmp cs, cc, co, cn, cq;
    std::vector<float> core_r, gnorm_r, conv_out(cfg::GDN_CONV_CH), core(cfg::GDN_INNER), gnorm(cfg::GDN_INNER);
    std::vector<kern::BlockQ8_K> q8(cfg::GDN_INNER / QK_K), q8r(cfg::GDN_INNER / QK_K);
    for (int step = 0; step < 4; ++step) {  // chained: each step consumes the updated states
        for (auto& v : ref.qkvz) v = 2.0f * rng.gauss();
        for (auto& v : ref.ba) v = 3.0f * rng.gauss();
        gd.qkvz = ref.qkvz;
        gd.ba = ref.ba;
        gdn_reference(ref, core_r, gnorm_r, pool);
        kern::GdnDecode d;
        d.qkvz = gd.qkvz.data();
        d.ba = gd.ba.data();
        d.dt_bias = gd.dt.data();
        d.a = gd.A.data();
        d.conv_w = gd.conv_w.data();
        d.conv_state = gd.conv_state.data();
        d.norm_w = gd.norm_w.data();
        d.state = gd.state.data();
        d.conv_out = conv_out.data();
        d.core = core.data();
        d.gnorm = gnorm.data();
        d.gnorm_q8 = q8.data();
        d.eps = cfg::RMS_EPS;
        d.pf_rows = step % 2 ? 0 : 4;
        kern::gdn_decode(pool, d);
        cs.add(ref.state.data(), gd.state.data(), ref.state.size());
        cc.add(ref.conv_state.data(), gd.conv_state.data(), ref.conv_state.size());
        co.add(core_r.data(), core.data(), core.size());
        cn.add(gnorm_r.data(), gnorm.data(), gnorm.size());
        kern::quantize_row_q8_K(gnorm_r.data(), q8r.data(), cfg::GDN_INNER);
        for (size_t b = 0; b < q8.size(); ++b) {
            cq.n += 1;
            cq.mismatches += std::memcmp(&q8[b], &q8r[b], sizeof(kern::BlockQ8_K)) == 0 ? 0 : 1;
        }
    }
    // T > 1: gdn_recurrence_rows (row blocks x token tiles) == gdn_recurrence_head over T tokens
    {
        constexpr int D = cfg::GDN_STATE;
        constexpr int64_t qk_ld = 3 * D, v_ld = 2 * D, gb_ld = 3, out_ld = D + 32;
        Cmp crs, cro;
        for (const int T : {2, 4, 5, 31, 32, 33, 70}) {
            std::vector<float> s0(static_cast<size_t>(D) * D), q(T * qk_ld), k(T * qk_ld), v(T * v_ld), g(T * gb_ld),
                beta(T * gb_ld), eg(T * gb_ld), o_ref(T * out_ld, 0.0f), o_new(T * out_ld, 0.0f);
            for (auto& x : s0) x = 0.1f * rng.gauss();
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < D; ++i) {
                    q[t * qk_ld + i] = rng.gauss() / 11.3f;
                    k[t * qk_ld + i] = rng.gauss() / 11.3f;
                }
                for (int j = 0; j < D; ++j) v[t * v_ld + j] = rng.gauss();
                g[t * gb_ld] = -std::fabs(rng.gauss());
                beta[t * gb_ld] = kern::sigmoid_scalar(rng.gauss());
                eg[t * gb_ld] = std::exp(g[t * gb_ld]);
            }
            std::vector<float> s_ref = s0, s_new = s0;
            kern::gdn_recurrence_head(s_ref.data(), q.data(), k.data(), qk_ld, v.data(), v_ld, g.data(), beta.data(), gb_ld,
                                      o_ref.data(), out_ld, T);
            for (const auto& [j0, j1] : {std::pair{0, 16}, std::pair{16, 48}, std::pair{48, 127}, std::pair{127, 128}})
                kern::gdn_recurrence_rows(s_new.data(), q.data(), k.data(), qk_ld, v.data(), v_ld, eg.data(), beta.data(),
                                          gb_ld, o_new.data(), out_ld, T, j0, j1);
            crs.add(s_ref.data(), s_new.data(), s_ref.size());
            for (int t = 0; t < T; ++t) cro.add(o_ref.data() + t * out_ld, o_new.data() + t * out_ld, D);
        }
        ok = check("gdn_recurrence_rows state == gdn_recurrence_head (T = 2..70)", crs, true) && ok;
        ok = check("gdn_recurrence_rows outputs == gdn_recurrence_head (T = 2..70)", cro, true) && ok;
    }
    // batched conv4 + SiLU (16-channel blocks, tokens inner, fused SiLU) == WP-1.2 scalar form
    {
        Cmp cy, cst;
        for (const int C : {cfg::GDN_CONV_CH, 8200, 24}) {
            const int64_t ldx = C + 4096;
            std::vector<float> w(static_cast<size_t>(C) * 4), st0(3 * static_cast<size_t>(C));
            for (auto& x : w) x = 0.5f * rng.gauss();
            for (auto& x : st0) x = rng.gauss();
            std::vector<float> st_ref = st0, st_new = st0;
            for (const int T : {1, 2, 5, 33, 300}) {  // chained: the history carries over
                std::vector<float> x(static_cast<size_t>(T) * ldx), y_ref(static_cast<size_t>(T) * C), y_new(y_ref.size());
                for (auto& v : x) v = 2.0f * rng.gauss();
                kern::gdn_conv4_silu_ref(x.data(), ldx, T, st_ref.data(), w.data(), y_ref.data(), C, &pool);
                kern::gdn_conv4_silu(x.data(), ldx, T, st_new.data(), w.data(), y_new.data(), C, &pool);
                cy.add(y_ref.data(), y_new.data(), y_ref.size());
            }
            cst.add(st_ref.data(), st_new.data(), st_ref.size());
        }
        ok = check("gdn_conv4_silu (batched) outputs == scalar reference", cy, true) && ok;
        ok = check("gdn_conv4_silu (batched) conv state == scalar reference", cst, true) && ok;
    }
    ok = check("gdn_decode state (32 x 128 x 128, 4 chained steps)", cs, true) && ok;
    ok = check("gdn_decode conv state", cc, true) && ok;
    ok = check("gdn_decode recurrence output (core)", co, true) && ok;
    ok = check("gdn_decode gated norm (gnorm)", cn, true) && ok;
    ok = check("gdn_decode gnorm Q8_K blocks == quantize_row_q8_K", cq, true) && ok;

    // Batched gdn_recurrence_rows (interleaved stripe-2 fused kernel) vs reference gdn_recurrence_head
    {
        constexpr int D = cfg::GDN_STATE;
        Cmp crs, cro;
        const int Ts[] = {1, 2, 3, 15, 16, 17, 32, 33, 64};
        const int nrs[] = {1, 2, 3, 7, 8, 9, 15, 16, 25, 128};
        for (int T : Ts) {
            const int64_t qk_ld = 2048 + 37, v_ld = 1024 + 13, gb_ld = 32, out_ld = 512 + 5;
            std::vector<float> s0(static_cast<size_t>(D) * D);
            std::vector<float> q(static_cast<size_t>(T) * static_cast<size_t>(qk_ld));
            std::vector<float> k(static_cast<size_t>(T) * static_cast<size_t>(qk_ld));
            std::vector<float> v(static_cast<size_t>(T) * static_cast<size_t>(v_ld));
            std::vector<float> g(static_cast<size_t>(T) * static_cast<size_t>(gb_ld));
            std::vector<float> eg(g.size()), beta(g.size());
            for (auto& x : s0) x = 0.25f * rng.gauss();
            for (auto& x : q) x = 0.25f * rng.gauss();
            for (auto& x : k) x = 0.25f * rng.gauss();
            for (auto& x : v) x = 0.25f * rng.gauss();
            for (int t = 0; t < T; ++t) {
                g[static_cast<size_t>(t) * static_cast<size_t>(gb_ld)] = -0.01f - 0.4f * rng.uni();
                eg[static_cast<size_t>(t) * static_cast<size_t>(gb_ld)] =
                    std::exp(g[static_cast<size_t>(t) * static_cast<size_t>(gb_ld)]);
                beta[static_cast<size_t>(t) * static_cast<size_t>(gb_ld)] = 0.01f + 0.2f * rng.uni();
            }
            std::vector<float> s_ref = s0, o_ref(static_cast<size_t>(T) * static_cast<size_t>(out_ld), -99.0f);
            kern::gdn_recurrence_head(s_ref.data(), q.data(), k.data(), qk_ld, v.data(), v_ld, g.data(), beta.data(), gb_ld,
                                      o_ref.data(), out_ld, T);
            for (int nr : nrs) {
                std::vector<float> s_got = s0, o_got(o_ref.size(), -99.0f);
                for (int j0 = 0; j0 < D; j0 += nr) {
                    const int j1 = std::min(D, j0 + nr);
                    kern::gdn_recurrence_rows(s_got.data(), q.data(), k.data(), qk_ld, v.data(), v_ld, eg.data(), beta.data(),
                                              gb_ld, o_got.data(), out_ld, T, j0, j1);
                }
                crs.add(s_ref.data(), s_got.data(), s_ref.size());
                cro.add(o_ref.data(), o_got.data(), o_ref.size());
            }
        }
        ok = check("gdn_recurrence_rows state (9 T x 10 row-splits)", crs, true) && ok;
        ok = check("gdn_recurrence_rows output (9 T x 10 row-splits)", cro, true) && ok;
    }

    // Host-side lossless FOR-32 BF16 decode: exhaustive 65,536-value round-trip + gemv/gemv_multi parity (k=0..8)
    {
        // 1. Exhaustive round-trip of all 65,536 16-bit BF16 bit patterns (incl. subnormals, +-0, +-Inf, NaNs)
        std::vector<uint16_t> all16(65536);
        for (int i = 0; i < 65536; ++i) all16[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
        const for32::Matrix m_all = for32::pack(all16.data(), 0, 256, 256);
        std::vector<uint16_t> dec16(65536, 0xBEEF);
        for32::unpack_rows(m_all, 0, 256, dec16.data());
        uint64_t rt_bad = 0;
        for (size_t i = 0; i < 65536; ++i)
            if (dec16[i] != all16[i]) ++rt_bad;
        std::printf("  %-58s  %s  (65536 bf16, mismatches %llu)\n", "for32::pack/unpack exhaustive all 65,536 BF16 values",
                    rt_bad == 0 ? "PASS" : "FAIL", static_cast<unsigned long long>(rt_bad));
        ok = ok && (rt_bad == 0);

        // 2. Bit-exact gemv and gemv_multi across all widths k = 0..8 and non-zero row_base slices
        constexpr int64_t M = 64, K = 512;
        std::vector<uint16_t> w(static_cast<size_t>(M * K));
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t b = 0; b < K; b += 32) {
                const int tk = static_cast<int>((r + b / 32) % 9);  // 0..8
                const uint32_t base = tk == 8 ? 0u : (95u + static_cast<uint32_t>(rng.next() % 30u));
                const uint32_t span = tk == 0 ? 0u : ((1u << tk) - 1u);
                for (int i = 0; i < 32; ++i) {
                    uint32_t e = base + (span ? static_cast<uint32_t>(rng.next() % (span + 1u)) : 0u);
                    if (e > 254u) e = 254u;
                    if (tk == 8 && i == 0) e = 0u;
                    if (tk == 8 && i == 1) e = 254u;
                    w[static_cast<size_t>(r * K + b + i)] = static_cast<uint16_t>(
                        ((rng.next() & 1u) << 15) | (e << 7) | (rng.next() & 0x7Fu));
                }
            }
        }
        const for32::Matrix m_full = for32::pack(w.data(), 0, M, K);
        const for32::Matrix m_half = for32::pack(w.data(), 24, M, K);  // non-zero row_base M5 slice
        Cmp c_gemv, c_multi, c_half;
        for (int B : {1, 2, 3, 4, 5}) {
            std::vector<float> x(static_cast<size_t>(B * K)), act(static_cast<size_t>(B * K));
            for (float& v : x) v = rng.gauss();
            for (int t = 0; t < B; ++t) xjit::trunk::bf16_act(x.data() + t * K, K, act.data() + t * K, true);
            std::vector<float> y_ref(static_cast<size_t>(B * M)), y_got(static_cast<size_t>(B * M), -99.0f);
            xjit::trunk::gemv_multi(GgmlType::BF16, w.data(), K, M, act.data(), static_cast<size_t>(K) * sizeof(float), B,
                                    y_ref.data(), M);
            if (B == 1) {
                for32::gemv(m_full, 0, M, act.data(), y_got.data());
                c_gemv.add(y_ref.data(), y_got.data(), static_cast<size_t>(M));
            }
            std::fill(y_got.begin(), y_got.end(), -99.0f);
            for32::gemv_multi(m_full, 0, M, act.data(), static_cast<size_t>(K) * sizeof(float), B, y_got.data(), M);
            c_multi.add(y_ref.data(), y_got.data(), y_ref.size());

            // Non-zero row_base slice [24, 53)
            constexpr int64_t r0 = 24, r1 = 53;
            std::vector<float> y_h(static_cast<size_t>(B * M), -99.0f);
            for32::gemv_multi(m_half, r0, r1, act.data(), static_cast<size_t>(K) * sizeof(float), B, y_h.data() + r0, M);
            for (int t = 0; t < B; ++t) c_half.add(y_ref.data() + t * M + r0, y_h.data() + t * M + r0, static_cast<size_t>(r1 - r0));
        }
        ok = check("for32::gemv (k=0..8) == xjit::trunk::gemv(BF16)", c_gemv, true) && ok;
        ok = check("for32::gemv_multi (B=1..5, k=0..8) == gemv_multi(BF16)", c_multi, true) && ok;
        ok = check("for32::gemv_multi non-zero row_base slice [24, 53)", c_half, true) && ok;
    }

    // Opt-in --fast-math vectorized expf accuracy vs bit-exact scalar UCRT path (rel L2 < 1e-6, 0 NaNs)
    {
        constexpr int E = 2048, HC = 4;
        std::vector<float> xn(E * HC), gate(E * HC), m_ref(E), m_fm(E);
        for (float& v : xn) v = rng.gauss();
        for (float& v : gate) v = 4.0f * rng.gauss();
        kern::hc_pre_gated_range(xn.data(), gate.data(), m_ref.data(), E, HC, 0.25f, 0, E, false);
        kern::hc_pre_gated_range(xn.data(), gate.data(), m_fm.data(), E, HC, 0.25f, 0, E, true);
        Cmp c_hc;
        c_hc.add(m_ref.data(), m_fm.data(), E);
        const bool hc_ok = c_hc.rel_l2() < 1e-6;
        std::printf("  %-58s  %s  (rel L2 %.3e)\n", "hc_pre_gated_range fast_math vs exact",
                    hc_ok ? "PASS" : "FAIL", c_hc.rel_l2());
        ok = ok && hc_ok;

        std::vector<float> a_ref(4096), a_fm(4096), ag(4096);
        for (size_t i = 0; i < 4096; ++i) {
            a_ref[i] = a_fm[i] = rng.gauss();
            ag[i] = 4.0f * rng.gauss();
        }
        kern::mul_sigmoid_vec(a_ref.data(), ag.data(), 4096, false);
        kern::mul_sigmoid_vec(a_fm.data(), ag.data(), 4096, true);
        Cmp c_ms;
        c_ms.add(a_ref.data(), a_fm.data(), 4096);
        const bool ms_ok = c_ms.rel_l2() < 1e-6;
        std::printf("  %-58s  %s  (rel L2 %.3e)\n", "mul_sigmoid_vec fast_math vs exact",
                    ms_ok ? "PASS" : "FAIL", c_ms.rel_l2());
        ok = ok && ms_ok;

        constexpr int NH = 32, HD = 128;
        std::vector<float> gx(NH * HD), gz(NH * HD), gw(HD), gy_ref(NH * HD), gy_fm(NH * HD);
        for (float& v : gx) v = rng.gauss();
        for (float& v : gz) v = 4.0f * rng.gauss();
        for (float& v : gw) v = 1.0f + 0.2f * rng.gauss();
        kern::gdn_gated_norm(gx.data(), gz.data(), gw.data(), gy_ref.data(), NH, HD, 1e-6f, false);
        kern::gdn_gated_norm(gx.data(), gz.data(), gw.data(), gy_fm.data(), NH, HD, 1e-6f, true);
        Cmp c_gn;
        c_gn.add(gy_ref.data(), gy_fm.data(), NH * HD);
        const bool gn_ok = c_gn.rel_l2() < 1e-6;
        std::printf("  %-58s  %s  (rel L2 %.3e)\n", "gdn_gated_norm fast_math vs exact",
                    gn_ok ? "PASS" : "FAIL", c_gn.rel_l2());
        ok = ok && gn_ok;
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// 5. engine-level seam: 50% of every trunk / lm_head matrix on a mock "device"
// ---------------------------------------------------------------------------------------------

class MockHalfBackend final : public accel::AcceleratorBackend {
public:
    const char* name() const noexcept override { return "mock-50/50-reference"; }
    accel::RowSplit plan_rows(const char*, int32_t, GgmlType, int64_t n_rows, int64_t) override {
        ++planned;
        return accel::split_rows(n_rows, 0.5, n_rows >= 128 ? 64 : 1);
    }
    void submit(const accel::MatmulDescriptor* d, int n) override {
        // device rows computed with the WP-1.2 reference kernels on the shipped f32 activations
        for (int i = 0; i < n; ++i) {
            const accel::MatmulDescriptor& m = d[i];
            kern::WeightRef w;
            w.type = m.type;
            w.data = m.weight_host;
            w.n_in = m.k;
            w.n_out = m.n_out_full;
            w.row_bytes = static_cast<size_t>(m.k / ggml_type_block_size(m.type) * ggml_type_byte_size(m.type));
            std::vector<float> x(static_cast<size_t>(m.n) * static_cast<size_t>(m.k));
            for (int64_t t = 0; t < m.n; ++t)
                std::memcpy(x.data() + t * m.k, m.act + t * m.ld_act, static_cast<size_t>(m.k) * sizeof(float));
            const auto acts = ref_acts(m.type, x.data(), static_cast<int>(m.n), m.k);
            kern::matmul_rows(w, acts.data(), static_cast<int>(m.n), m.row_begin, m.row_end, m.out, m.ld_out, m.n_total,
                              m.t_off);
            ++descs;
        }
        ++submits;
    }
    void wait() override { ++waits; }
    int planned = 0;
    uint64_t descs = 0, submits = 0, waits = 0;
};

bool parity_engine_seam(const Qwen4Model& model) {
    std::printf("[parity] engine M5 seam: mock backend owning 50%% of every trunk / lm_head matrix\n");
    MockHalfBackend mock;
    EngineOptions eo;
    eo.max_ctx = 256;
    eo.max_chunk = 8;
    eo.n_threads = 6;
    Qwen4Engine plain(model, eo);
    eo.accel = &mock;
    Qwen4Engine split(model, eo);
    std::printf("    mock planned %d matrices\n", mock.planned);
    const std::vector<int32_t> prompt = {1000, 2000, 30000, 777, 42, 9001, 123456, 65000, 4242, 1717, 99};
    bool ok = true;
    Cmp c;
    std::span<const float> a = plain.forward(prompt, 0);
    std::vector<float> la(a.begin(), a.end());
    std::span<const float> b = split.forward(prompt, 0);
    c.add(la.data(), b.data(), la.size());
    int32_t tok = static_cast<int32_t>(std::max_element(la.begin(), la.end()) - la.begin());
    for (int s = 0; s < 3; ++s) {  // decode (T == 1) steps
        a = plain.forward(std::span<const int32_t>(&tok, 1), plain.n_past());
        la.assign(a.begin(), a.end());
        b = split.forward(std::span<const int32_t>(&tok, 1), split.n_past());
        c.add(la.data(), b.data(), la.size());
        tok = static_cast<int32_t>(std::max_element(la.begin(), la.end()) - la.begin());
    }
    std::printf("    mock: %llu device descriptors in %llu submits, %llu waits\n", static_cast<unsigned long long>(mock.descs),
                static_cast<unsigned long long>(mock.submits), static_cast<unsigned long long>(mock.waits));
    ok = check("logits: 50/50 host+mock engine == host-only engine (prefill 11 + 3 decode)", c, true) && ok;
    return ok;
}

// ---------------------------------------------------------------------------------------------
// benchmarks
// ---------------------------------------------------------------------------------------------

// The B = 1 trunk of one decode step, by family, over all 40 layers (real weights, cold: ~2.1 GB).
struct Family {
    const char* name;
    std::vector<std::vector<const TensorView*>> groups;  // matrices sharing an input
    uint64_t bytes = 0;
};

std::vector<Family> trunk_families(const Qwen4Weights& W) {
    std::vector<Family> f(5);
    f[0].name = "hc_gemv (BF16)";
    f[1].name = "gdn_gemv (Q4_K/Q6_K/BF16)";
    f[2].name = "qsa_proj (Q4_K/Q6_K/BF16)";
    f[3].name = "router + shexp";
    f[4].name = "lm_head (Q6_K)";
    for (const LayerWeights& lw : W.layers) {
        f[0].groups.push_back({lw.hc_attn_down_inject});
        f[0].groups.push_back({lw.hc_attn_up});
        f[0].groups.push_back({lw.hc_ffn_down_inject});
        f[0].groups.push_back({lw.hc_ffn_up});
        if (lw.kind == LayerKind::GDN) {
            f[1].groups.push_back({lw.attn_qkv_gate, lw.ssm_beta_alpha});
            f[1].groups.push_back({lw.ssm_out});
        } else {
            f[2].groups.push_back({lw.idx_k_proj, lw.idx_q_proj, lw.attn_q, lw.attn_k, lw.attn_v});
            f[2].groups.push_back({lw.attn_output});
        }
        f[3].groups.push_back({lw.ffn_gate_inp, lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp});
        f[3].groups.push_back({lw.ffn_down_shexp});
    }
    f[0].groups.push_back({W.output_hc_down});
    f[0].groups.push_back({W.output_hc_up});
    f[4].groups.push_back({W.output});
    for (auto& fam : f)
        for (auto& g : fam.groups)
            for (const TensorView* t : g) {
                const kern::WeightRef w = kern::weight_ref(*t);
                fam.bytes += static_cast<uint64_t>(w.n_out) * w.row_bytes;
            }
    return f;
}

struct BenchBufs {
    std::vector<float> x, y;
    ABuf<uint8_t> scratch;
    BenchBufs() : x(16384, 0.0f), y(262144, 0.0f), scratch(8u << 20) {
        Rng r(3);
        for (auto& v : x) v = r.gauss();
    }
};

// new: one fused group per input (prepare once per format, one dispatch)
double run_family_new(const Family& f, ThreadPool& pool, Store& s, BenchBufs& bb) {
    const int64_t q0 = qpc_now();
    for (const auto& g : f.groups) {
        unsigned need = 0;
        int64_t n_in = 0;
        for (const TensorView* t : g) {
            need |= trunk::act_need(t->type);
            n_in = t->ne[0];
        }
        const trunk::Acts a = trunk::prepare(&pool, bb.x.data(), n_in, n_in, 1, 1, 0, need, s.st);
        trunk::Job jobs[8];
        int nj = 0;
        int64_t yo = 0;
        for (const TensorView* t : g) {
            const kern::WeightRef w = kern::weight_ref(*t);
            jobs[nj++] = trunk::make_job(w, &a, bb.y.data() + yo, w.n_out);
            yo += w.n_out;
        }
        trunk::run(pool, jobs, nj);
    }
    return qpc_to_ms(qpc_now() - q0);
}

// WP-1.2 path: per matrix kern::matmul (serial quantization + static row split)
double run_family_ref(const Family& f, ThreadPool& pool, BenchBufs& bb) {
    const int64_t q0 = qpc_now();
    for (const auto& g : f.groups)
        for (const TensorView* t : g) {
            const kern::WeightRef w = kern::weight_ref(*t);
            kern::KernelCtx ctx{&pool, bb.scratch.p, bb.scratch.n};
            kern::matmul(w, bb.x.data(), w.n_in, 1, bb.y.data(), w.n_out, ctx);
        }
    return qpc_to_ms(qpc_now() - q0);
}

void bench_families(const Qwen4Weights& W, ThreadPool& pool, Store& s, int reps) {
    std::printf("\n[bench] B = 1 trunk families, cold weights, %d threads, %d interleaved reps (median ms, GB/s)\n",
                pool.n_threads(), reps);
    std::vector<Family> fam = trunk_families(W);
    BenchBufs bb;
    std::vector<std::vector<double>> tn(fam.size()), tr(fam.size());
    for (size_t i = 0; i < fam.size(); ++i) {  // warm-up (page-in, JIT)
        run_family_new(fam[i], pool, s, bb);
        run_family_ref(fam[i], pool, bb);
    }
    for (int r = 0; r < reps; ++r)
        for (size_t i = 0; i < fam.size(); ++i) {
            tn[i].push_back(run_family_new(fam[i], pool, s, bb));
            tr[i].push_back(run_family_ref(fam[i], pool, bb));
        }
    double sn = 0, sr = 0;
    uint64_t sb = 0;
    std::printf("  %-28s %10s %9s | %9s %9s | %7s\n", "family", "MB", "new ms", "new GB/s", "ref GB/s", "speedup");
    for (size_t i = 0; i < fam.size(); ++i) {
        const double mn = median(tn[i]), mr = median(tr[i]);
        sn += mn;
        sr += mr;
        sb += fam[i].bytes;
        std::printf("  %-28s %10.1f %9.3f | %9.2f %9.2f | %6.2fx\n", fam[i].name, fam[i].bytes / 1e6, mn,
                    fam[i].bytes / (mn * 1e6), fam[i].bytes / (mr * 1e6), mr / mn);
    }
    std::printf("  %-28s %10.1f %9.3f | %9.2f %9.2f | %6.2fx  (ref %.3f ms)\n", "TOTAL trunk+lm_head+router+shexp",
                sb / 1e6, sn, sb / (sn * 1e6), sb / (sr * 1e6), sr / sn, sr);
}

// hot single-thread loops: TSC cycles per tile-block (rows x 256 weights) for llvm-mca comparison
void bench_hot() {
    std::printf("\n[bench] hot single-thread gemv loops (L1/L2-resident, TSC cycles; core clock ~3.6-3.95 GHz vs TSC 3.366)\n");
    Rng rng(5);
    Store s(1, 8192);
    struct H {
        GgmlType t;
        int64_t n_in, rows;
        int tile_rows;
    } hs[] = {{GgmlType::Q4_K, 2048, 32, 4}, {GgmlType::Q4_K, 4096, 16, 4}, {GgmlType::Q6_K, 2048, 32, 4},
              {GgmlType::BF16, 2048, 32, 2},  {GgmlType::BF16, 256, 256, 2},  {GgmlType::BF16, 8192, 8, 2},
              {GgmlType::F32, 2048, 16, 2}};
    for (const H& h : hs) {
        const auto w = synth_weights(h.t, h.n_in, h.rows, rng);
        std::vector<float> x(h.n_in), y(h.rows);
        fill_x(rng, x.data(), 1, h.n_in);
        const trunk::Acts a = trunk::prepare(nullptr, x.data(), h.n_in, h.n_in, 1, 1, 0, trunk::act_need(h.t), s.st);
        const void* act = a.of(h.t).data;
        constexpr int kIt = 2000;
        std::vector<double> cyc;
        for (int rep = 0; rep < 7; ++rep) {
            const uint64_t t0 = __rdtsc();
            for (int i = 0; i < kIt; ++i) tj::gemv(h.t, w.data(), h.n_in, h.rows, act, y.data(), w.data());
            cyc.push_back(static_cast<double>(__rdtsc() - t0) / kIt);
        }
        const double c = median(cyc);
        const double blocks = static_cast<double>(h.rows) / h.tile_rows * (static_cast<double>(h.n_in) / 256.0);
        const size_t rb = static_cast<size_t>(h.n_in / ggml_type_block_size(h.t) * ggml_type_byte_size(h.t));
        std::printf("  gemv %-5s n_in %5lld rows %3lld: %9.0f TSC/call  %7.1f TSC per %d-row x 256 tile-block  %6.2f B/TSC\n",
                    ggml_type_name(h.t), static_cast<long long>(h.n_in), static_cast<long long>(h.rows), c, c / blocks,
                    h.tile_rows, static_cast<double>(rb) * h.rows / c);
    }
}

// B = 4 / 16 / 32: JIT vs reference, single thread, L2-resident weights
void bench_gemm() {
    std::printf("\n[bench] batched GEMM, single thread, JIT vs reference matmul_rows (GMAC/s at TSC rate)\n");
    Rng rng(9);
    Store s(64, 8192);
    struct G {
        GgmlType t;
        int64_t n_in, rows;
    } gs[] = {{GgmlType::Q4_K, 2048, 64}, {GgmlType::Q6_K, 2048, 64}, {GgmlType::BF16, 2048, 64}, {GgmlType::BF16, 256, 512},
              {GgmlType::F32, 2048, 64}};
    for (const G& g : gs) {
        const auto w = synth_weights(g.t, g.n_in, g.rows, rng);
        kern::WeightRef wr;
        wr.type = g.t;
        wr.data = w.data();
        wr.n_in = g.n_in;
        wr.n_out = g.rows;
        wr.row_bytes = static_cast<size_t>(g.n_in / ggml_type_block_size(g.t) * ggml_type_byte_size(g.t));
        for (int B : {4, 16, 32}) {
            std::vector<float> x(static_cast<size_t>(B) * g.n_in), y(static_cast<size_t>(B) * g.rows);
            fill_x(rng, x.data(), B, g.n_in);
            const auto ra = ref_acts(g.t, x.data(), B, g.n_in);
            const trunk::Acts a = trunk::prepare(nullptr, x.data(), g.n_in, g.n_in, B, B, 0, trunk::act_need(g.t), s.st);
            const trunk::ActView& av = a.of(g.t);
            const double macs = static_cast<double>(B) * g.rows * g.n_in;
            auto time = [&](auto&& f) {
                std::vector<double> v;
                for (int rep = 0; rep < 5; ++rep) {
                    const uint64_t t0 = __rdtsc();
                    for (int i = 0; i < 20; ++i) f();
                    v.push_back(static_cast<double>(__rdtsc() - t0) / 20);
                }
                return median(v);
            };
            const double cj = time([&] {
                tj::gemm(g.t, w.data(), g.n_in, g.rows, g.rows, av.data, av.ld, B, B, 0, y.data(), g.rows, nullptr);
            });
            const double cr = time([&] { kern::matmul_rows(wr, ra.data(), B, 0, g.rows, y.data(), g.rows, B, 0); });
            const double ghz = tsc_per_ns();
            std::printf("  %-5s n_in %5lld rows %4lld B=%2d: JIT %6.2f GMAC/s  ref %6.2f GMAC/s  (%.2fx)\n", ggml_type_name(g.t),
                        static_cast<long long>(g.n_in), static_cast<long long>(g.rows), B, macs / cj * ghz,
                        macs / cr * ghz, cr / cj);
        }
    }
}

// 30 cold GDN layers: kern::gdn_decode vs the WP-1.2 sequence (both on the same pool)
void bench_gdn(ThreadPool& pool, int reps) {
    std::printf("\n[bench] decode GDN token mixer, 30 cold layers (2 MiB f32 state each), %d threads\n", pool.n_threads());
    constexpr int L = cfg::N_GDN_LAYERS;
    Rng rng(77);
    std::vector<GdnCase> cs;
    for (int l = 0; l < L; ++l) cs.push_back(make_gdn_case(rng));
    std::vector<float> conv_out(cfg::GDN_CONV_CH), core(cfg::GDN_INNER), gnorm(cfg::GDN_INNER), cr, gr;
    std::vector<kern::BlockQ8_K> q8(cfg::GDN_INNER / QK_K);
    ABuf<uint8_t> evict(64u << 20);  // 64 MiB sweep between reps: the states start cold
    auto flush = [&] {
        for (size_t i = 0; i < evict.n; i += 64) evict[i] = static_cast<uint8_t>(evict[i] + 1);
    };
    std::vector<double> tn, tr;
    for (int r = 0; r < reps + 1; ++r) {
        flush();
        int64_t q0 = qpc_now();
        for (int l = 0; l < L; ++l) {
            kern::GdnDecode d;
            GdnCase& g = cs[static_cast<size_t>(l)];
            d.qkvz = g.qkvz.data();
            d.ba = g.ba.data();
            d.dt_bias = g.dt.data();
            d.a = g.A.data();
            d.conv_w = g.conv_w.data();
            d.conv_state = g.conv_state.data();
            d.norm_w = g.norm_w.data();
            d.state = g.state.data();
            d.conv_out = conv_out.data();
            d.core = core.data();
            d.gnorm = gnorm.data();
            d.gnorm_q8 = q8.data();
            d.eps = cfg::RMS_EPS;
            kern::gdn_decode(pool, d);
        }
        const double t_new = qpc_to_ms(qpc_now() - q0);
        flush();
        q0 = qpc_now();
        for (int l = 0; l < L; ++l) gdn_reference(cs[static_cast<size_t>(l)], cr, gr, pool);
        const double t_ref = qpc_to_ms(qpc_now() - q0);
        if (r > 0) {
            tn.push_back(t_new);
            tr.push_back(t_ref);
        }
    }
    const double bytes = 2.0 * L * (StateCache::kGdnStateFloats + StateCache::kGdnConvFloats) * 4.0;
    std::printf("  gdn_decode  %.3f ms / 30 layers (%.2f GB/s state traffic)   reference %.3f ms (%.2f GB/s)   %.2fx\n",
                median(tn), bytes / (median(tn) * 1e6), median(tr), bytes / (median(tr) * 1e6), median(tr) / median(tn));
}

// Practical DRAM read ceiling of this box: every thread streams a contiguous 1/n of a 1 GiB buffer
// with 8 independent 32-byte load chains (optionally software prefetch ahead).
void bench_stream(ThreadPool& pool, int reps) {
    std::printf("\n[bench] DRAM read ceiling: %d threads streaming 1 GiB (static split), median of %d\n", pool.n_threads(), reps);
    const size_t bytes = size_t{1} << 30;
    ABuf<uint8_t> buf(bytes);
    for (size_t i = 0; i < bytes; i += 4096) buf[i] = static_cast<uint8_t>(i >> 12);
    std::atomic<uint64_t> sink{0};
    for (const int pf : {0, 1024, 4096}) {
        std::vector<double> v;
        for (int r = 0; r < reps + 1; ++r) {
            const int64_t q0 = qpc_now();
            pool.parallel_for(static_cast<int64_t>(bytes / 4096), [&](int64_t b, int64_t e, int) {
                const uint8_t* p = buf.p + b * 4096;
                const uint8_t* end = buf.p + e * 4096;
                __m256i a[8];
                for (auto& x : a) x = _mm256_setzero_si256();
                for (; p < end; p += 256) {
                    if (pf) {
                        _mm_prefetch(reinterpret_cast<const char*>(p + pf), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(p + pf + 64), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(p + pf + 128), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(p + pf + 192), _MM_HINT_T0);
                    }
                    for (int k = 0; k < 8; ++k)
                        a[k] = _mm256_add_epi32(a[k], _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 32 * k)));
                }
                __m256i s = a[0];
                for (int k = 1; k < 8; ++k) s = _mm256_add_epi32(s, a[k]);
                sink.fetch_add(static_cast<uint64_t>(_mm256_extract_epi32(s, 0)), std::memory_order_relaxed);
            });
            if (r > 0) v.push_back(qpc_to_ms(qpc_now() - q0));
        }
        std::printf("  prefetch %5d B ahead: %7.2f GB/s\n", pf, static_cast<double>(bytes) / (median(v) * 1e6));
    }
    if (sink.load() == 42) std::printf(" ");
}

// Prefill-shape (T = 512) trunk groups on real weights through the dispatcher: activation prep and
// the GEMMs, JIT vs the WP-1.2 path (kern::matmul), 6 threads.
void bench_prefill_trunk(const Qwen4Weights& W, ThreadPool& pool, int reps) {
    constexpr int T = 512;
    std::printf("\n[bench] prefill-shape trunk groups (T = %d, real layer-0 weights, %d threads), median ms of %d\n", T,
                pool.n_threads(), reps);
    Store s(T, 8192);
    std::vector<float> x(static_cast<size_t>(T) * 8192), y(static_cast<size_t>(T) * 12288 + 64 * T);
    Rng rng(5);
    for (auto& v : x) v = rng.gauss();
    ABuf<uint8_t> scratch(static_cast<size_t>(T) * 8192 * 2 + 4096);
    const LayerWeights& l = W.layers[0];
    struct G {
        const char* name;
        std::vector<const TensorView*> mats;
    } gs[] = {{"hc down_inject (BF16 8192 -> 260)", {l.hc_attn_down_inject}},
              {"hc up (BF16 256 -> 8192)", {l.hc_attn_up}},
              {"gdn qkv_gate + beta_alpha", {l.attn_qkv_gate, l.ssm_beta_alpha}},
              {"gdn ssm_out (Q4_K 4096 -> 2048)", {l.ssm_out}},
              {"router + shexp gate/up (F32, Q4_K)", {l.ffn_gate_inp, l.ffn_gate_shexp, l.ffn_up_shexp}}};
    for (const G& g : gs) {
        const int64_t n_in = g.mats[0]->ne[0];
        double macs = 0;
        unsigned need = 0;
        for (const TensorView* t : g.mats) {
            macs += static_cast<double>(T) * static_cast<double>(t->ne[0]) * static_cast<double>(kern::weight_ref(*t).n_out);
            need |= trunk::act_need(t->type);
        }
        std::vector<double> tp, tg, tr;
        for (int r = 0; r < reps; ++r) {
            int64_t q0 = qpc_now();
            const trunk::Acts a = trunk::prepare(&pool, x.data(), n_in, n_in, T, T, 0, need, s.st);
            tp.push_back(qpc_to_ms(qpc_now() - q0));
            trunk::Job jobs[4];
            int nj = 0;
            int64_t yo = 0;
            for (const TensorView* t : g.mats) {
                const kern::WeightRef w = kern::weight_ref(*t);
                jobs[nj++] = trunk::make_job(w, &a, y.data() + yo, w.n_out);
                yo += w.n_out * T;
            }
            q0 = qpc_now();
            trunk::run(pool, jobs, nj);
            tg.push_back(qpc_to_ms(qpc_now() - q0));
            q0 = qpc_now();
            yo = 0;
            for (const TensorView* t : g.mats) {
                const kern::WeightRef w = kern::weight_ref(*t);
                kern::KernelCtx ctx{&pool, scratch.p, scratch.n};
                kern::matmul(w, x.data(), n_in, T, y.data() + yo, w.n_out, ctx);
                yo += w.n_out * T;
            }
            tr.push_back(qpc_to_ms(qpc_now() - q0));
        }
        std::printf("  %-36s prep %6.2f  gemm %7.2f ms (%6.1f GMAC/s)   WP-1.2 quant+gemm %7.2f ms (%6.1f GMAC/s)\n", g.name,
                    median(tp), median(tg), macs / (median(tg) * 1e6), median(tr), macs / (median(tr) * 1e6));
    }
    // k-blocked vs plain wide BF16 GEMM, interleaved (HC down_inject: 8192-wide rows)
    {
        const kern::WeightRef w = kern::weight_ref(*l.hc_attn_down_inject);
        const trunk::Acts a = trunk::prepare(&pool, x.data(), w.n_in, w.n_in, T, T, 0, trunk::kNeedBF16, s.st);
        const tj::Options base = tj::options();
        std::vector<double> on, off;
        for (int r = 0; r < 2 * reps + 2; ++r) {
            tj::Options o = base;
            o.kblock_wide = r % 2 == 0;
            tj::set_options(o);
            trunk::Job j = trunk::make_job(w, &a, y.data(), w.n_out);
            const int64_t q0 = qpc_now();
            trunk::run(pool, &j, 1);
            if (r >= 2) (o.kblock_wide ? on : off).push_back(qpc_to_ms(qpc_now() - q0));
        }
        tj::set_options(base);
        const double macs = static_cast<double>(T) * w.n_in * w.n_out;
        std::printf("  hc down_inject k-blocked %.2f ms (%.1f GMAC/s)  vs plain %.2f ms (%.1f GMAC/s)  [interleaved]\n",
                    median(on), macs / (median(on) * 1e6), median(off), macs / (median(off) * 1e6));
    }
}

// WP-3.3: the prefill hc_gemv bucket of ONE hc_mix (T tokens, real layer-0 weights, the engine's exact call
// sequence): BF16 activation prep of xn (8192 wide, lazy on the WP-3.3 kernels), the down_inject GEMM (260 x 8192),
// prep of lo, the up GEMM (4 streams x 2048 x 256) alone and with the hc_pre_gated epilogue (Exact UCRT expf /
// fast-math v_expf; fused per chunk on the legacy kernels, per 6-token tile on the WP-3.3 kernels, as in the engine),
// plus the epilogue as a separate pass. Variants run round-robin per rep; medians. Every variant's lo_inj and mixed
// (Exact and fast-math) are compared bit for bit with the legacy kernels. "ms/tok" = 80 hc_mix calls per token.
void bench_hc_prefill(const Qwen4Weights& W, ThreadPool& pool, int reps, int T) {
    constexpr int E = cfg::N_EMBD, HC = cfg::HC_MULT, HCD = cfg::HC_DIM, LR = cfg::HC_LOW_RANK, INJ = cfg::HC_INJECT;
    std::printf("\n[bench] prefill hc_gemv pieces of one hc_mix (T = %d, real layer-0 weights, %d threads), median of %d\n", T,
                pool.n_threads(), reps);
    const LayerWeights& l = W.layers[0];
    Store s(T, HCD);
    const size_t nx = static_cast<size_t>(T) * HCD, ni = static_cast<size_t>(T) * INJ, nm = static_cast<size_t>(T) * E;
    ABuf<float> xn(nx), lo_inj(ni), lo(static_cast<size_t>(T) * LR), gate(nx), mixed(nm), ref_inj(ni), ref_mx[2] = {ABuf<float>(nm), ABuf<float>(nm)};
    Rng rng(17);
    for (size_t i = 0; i < xn.n; ++i) xn[i] = rng.gauss();
    for (size_t i = 0; i < lo.n; ++i) lo[i] = 0.5f * rng.gauss();
    const kern::WeightRef wd = kern::weight_ref(*l.hc_attn_down_inject);
    const kern::WeightRef wu = kern::weight_ref(*l.hc_attn_up);
    const double macs_d = static_cast<double>(T) * wd.n_in * wd.n_out, macs_u = static_cast<double>(T) * wu.n_in * wu.n_out;
    const tj::Options base = tj::options();
    struct Var {
        const char* name;
        int prefill_gemm, kc, group, unroll;
    };
    const Var vars[] = {{"legacy tinyBLAS 4x3", 0, 512, 1, 0},
                        {"WP-3.3 2x6 g2 unroll 4", 1, 512, 2, 4},
                        {"WP-3.3 2x6 g2 unroll 8", 1, 512, 2, 8},
                        {"WP-3.3 2x6 g2 unroll 32 (straight)", 1, 512, 2, 32}};
    constexpr int NV = static_cast<int>(sizeof(vars) / sizeof(vars[0]));
    enum Piece { kPrepX, kDown, kPrepLo, kUpNoEpi, kUpExact, kUpFast, kEpiExact, kEpiFast, kPieces };
    std::vector<double> t[NV][kPieces];
    bool same[NV] = {};
    const float scale = 1.0f / static_cast<float>(HC);
    struct Tile {  // == the engine's PreGatedTile
        const float* xn;
        float* mixed;
        float scale;
        bool fast;
        static void run(void* ctx, int64_t r0, int64_t r1, int t0, int t1, const float* tile, int64_t ld) {
            const Tile& p = *static_cast<const Tile*>(ctx);
            for (int tt = t0; tt < t1; ++tt)
                kern::hc_pre_gated_strided(p.xn + static_cast<size_t>(tt) * HCD + r0, E, tile + static_cast<int64_t>(tt - t0) * ld,
                                           r1 - r0, p.mixed + static_cast<size_t>(tt) * E + r0, static_cast<int>(r1 - r0), HC,
                                           p.scale, p.fast);
        }
    };
    for (int r = 0; r < reps + 1; ++r) {
        for (int v = 0; v < NV; ++v) {
            tj::Options o = base;
            o.prefill_gemm = vars[v].prefill_gemm;
            o.tb_kc = vars[v].kc;
            o.tb_group = vars[v].group;
            o.tb_unroll = vars[v].unroll;
            tj::set_options(o);
            double ms[kPieces];
            int64_t q0 = qpc_now();
            const trunk::Acts ax = trunk::prepare(&pool, xn.p, HCD, HCD, T, T, 0, trunk::kNeedBF16Lazy, s.st);
            ms[kPrepX] = qpc_to_ms(qpc_now() - q0);
            trunk::Job jd = trunk::make_job(wd, &ax, lo_inj.p, INJ);
            q0 = qpc_now();
            trunk::run(pool, &jd, 1);
            ms[kDown] = qpc_to_ms(qpc_now() - q0);
            q0 = qpc_now();
            const trunk::Acts al = trunk::prepare(&pool, lo.p, LR, LR, T, T, 0, trunk::kNeedBF16Lazy, s.st);
            ms[kPrepLo] = qpc_to_ms(qpc_now() - q0);
            auto up_job = [&] {
                const int64_t per = wu.n_out / HC;
                trunk::Job j = trunk::make_job(wu, &al, gate.p, HCD, 0, per);
                j.n_sub = HC;
                for (int sidx = 0; sidx < HC; ++sidx)
                    j.sub[sidx] = {static_cast<const uint8_t*>(wu.data) + static_cast<size_t>(sidx * per) * wu.row_bytes,
                                   gate.p + sidx * per};
                j.epi_tag = 0;
                return j;
            };
            for (int fm = -1; fm <= 1; ++fm) {  // -1: no epilogue, 0: Exact, 1: fast-math
                trunk::Job ju = up_job();
                Tile tile{xn.p, mixed.p, scale, fm == 1};
                if (fm < 0) {
                    ju.epi_tag = -1;
                } else {
                    ju.tile_epi = &Tile::run;  // ignored by the legacy kernels (per-chunk epilogue below)
                    ju.tile_ctx = &tile;
                }
                q0 = qpc_now();
                trunk::run(pool, &ju, 1, [&](int, int64_t r0, int64_t r1, int) {
                    for (int tt = 0; tt < T; ++tt)
                        kern::hc_pre_gated_range(xn.p + static_cast<size_t>(tt) * HCD, gate.p + static_cast<size_t>(tt) * HCD,
                                                 mixed.p + static_cast<size_t>(tt) * E, E, HC, scale, static_cast<int>(r0),
                                                 static_cast<int>(r1), fm == 1);
                });
                ms[fm < 0 ? kUpNoEpi : fm == 0 ? kUpExact : kUpFast] = qpc_to_ms(qpc_now() - q0);
                if (r == 0 && fm >= 0) {  // mixed of every variant == the legacy kernels' (Exact, fast-math)
                    if (v == 0) std::memcpy(ref_mx[fm].p, mixed.p, nm * sizeof(float));
                    same[v] = (fm == 0 || same[v]) && std::memcmp(ref_mx[fm].p, mixed.p, nm * sizeof(float)) == 0;
                }
            }
            for (int fm = 0; fm <= 1; ++fm) {
                // (separate pass over the gate matrix written by the no-epilogue run above)
                q0 = qpc_now();
                pool.parallel_for(T, [&](int64_t bb, int64_t e, int) {
                    for (int64_t tt = bb; tt < e; ++tt)
                        kern::hc_pre_gated_range(xn.p + static_cast<size_t>(tt) * HCD, gate.p + static_cast<size_t>(tt) * HCD,
                                                 mixed.p + static_cast<size_t>(tt) * E, E, HC, scale, 0, E, fm == 1);
                });
                ms[fm == 0 ? kEpiExact : kEpiFast] = qpc_to_ms(qpc_now() - q0);
            }
            if (r == 0) {
                if (v == 0) std::memcpy(ref_inj.p, lo_inj.p, ni * sizeof(float));
                same[v] = same[v] && std::memcmp(ref_inj.p, lo_inj.p, ni * sizeof(float)) == 0;
            } else {
                for (int p = 0; p < kPieces; ++p) t[v][p].push_back(ms[p]);
            }
        }
    }
    tj::set_options(base);
    const double tok = 80.0 / T;  // ms per call -> ms per token of the 80 hc_mix calls
    for (int v = 0; v < NV; ++v) {
        const double d = median(t[v][kDown]), u = median(t[v][kUpNoEpi]);
        const double px = median(t[v][kPrepX]), pl = median(t[v][kPrepLo]);
        const double ue = median(t[v][kUpExact]), uf = median(t[v][kUpFast]);
        std::printf("  %-24s %s\n", vars[v].name, same[v] ? "(lo_inj, mixed Exact / fast == legacy, bit-exact)" : "OUTPUT MISMATCH vs legacy");
        std::printf("    prep xn %6.3f  down_inject %7.3f ms (%6.1f GMAC/s)  prep lo %6.3f  up %7.3f ms (%6.1f GMAC/s)\n", px, d,
                    macs_d / (d * 1e6), pl, u, macs_u / (u * 1e6));
        std::printf("    up + epilogue: Exact %7.3f  fast-math %7.3f ms   epilogue as a separate pass: Exact %6.3f  fast-math %6.3f ms\n",
                    ue, uf, median(t[v][kEpiExact]), median(t[v][kEpiFast]));
        std::printf("    => hc_gemv per token (80 hc_mix): Exact %.3f ms/tok, fast-math %.3f ms/tok  (GEMMs alone %.3f)\n",
                    (px + d + pl + ue) * tok, (px + d + pl + uf) * tok, (d + u) * tok);
        if (!same[v]) g_all_ok = false;
    }
}

// Batched (prefill, T = 512) GDN token mixer of one layer, phase by phase (engine T > 1 path).
void bench_gdn_prefill(ThreadPool& pool, int reps) {
    constexpr int T = 512, HV = cfg::GDN_V_HEADS, HK = cfg::GDN_K_HEADS, D = cfg::GDN_STATE, QK = cfg::GDN_QK_DIM;
    constexpr int CH = cfg::GDN_CONV_CH, QKVZ = cfg::GDN_QKV_GATE, INNER = cfg::GDN_INNER;
    std::printf("\n[bench] batched GDN token mixer (one layer, T = %d, %d threads), median ms of %d\n", T, pool.n_threads(), reps);
    Rng rng(91);
    GdnCase g = make_gdn_case(rng);
    std::vector<float> qkvz(static_cast<size_t>(T) * QKVZ), ba(static_cast<size_t>(T) * 2 * HV), conv(static_cast<size_t>(T) * CH),
        beta(static_cast<size_t>(T) * HV), gg(static_cast<size_t>(T) * HV), eg(static_cast<size_t>(T) * HV),
        core(static_cast<size_t>(T) * INNER), gnorm(static_cast<size_t>(T) * INNER);
    for (auto& x : qkvz) x = rng.gauss();
    for (auto& x : ba) x = rng.gauss();
    std::vector<double> t_gate, t_conv, t_conv_ref, t_l2, t_rec_old, t_rec_new, t_gn;
    for (int r = 0; r < reps; ++r) {
        int64_t q0 = qpc_now();
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < HV; ++h) {
                beta[t * HV + h] = kern::sigmoid_scalar(ba[t * 2 * HV + h]);
                gg[t * HV + h] = kern::softplus_scalar(ba[t * 2 * HV + HV + h] + g.dt[h]) * g.A[h];
                eg[t * HV + h] = std::exp(gg[t * HV + h]);
            }
        t_gate.push_back(qpc_to_ms(qpc_now() - q0));
        q0 = qpc_now();
        kern::gdn_conv4_silu_ref(qkvz.data(), QKVZ, T, g.conv_state.data(), g.conv_w.data(), conv.data(), CH, &pool);
        t_conv_ref.push_back(qpc_to_ms(qpc_now() - q0));
        q0 = qpc_now();
        kern::gdn_conv4_silu(qkvz.data(), QKVZ, T, g.conv_state.data(), g.conv_w.data(), conv.data(), CH, &pool);
        t_conv.push_back(qpc_to_ms(qpc_now() - q0));
        q0 = qpc_now();
        pool.parallel_for(T, [&](int64_t b, int64_t e, int) {
            for (int64_t t = b; t < e; ++t)
                for (int h = 0; h < HK; ++h) {
                    kern::gdn_l2norm(conv.data() + t * CH + h * D, D, cfg::RMS_EPS);
                    kern::gdn_l2norm(conv.data() + t * CH + QK + h * D, D, cfg::RMS_EPS);
                }
        });
        t_l2.push_back(qpc_to_ms(qpc_now() - q0));
        q0 = qpc_now();
        pool.parallel_for(HV, [&](int64_t hb, int64_t he, int) {
            for (int64_t h = hb; h < he; ++h)
                kern::gdn_recurrence_head(g.state.data() + h * D * D, conv.data() + (h % HK) * D, conv.data() + QK + (h % HK) * D,
                                          CH, conv.data() + 2 * QK + h * D, CH, gg.data() + h, beta.data() + h, HV,
                                          core.data() + h * D, INNER, T);
        });
        t_rec_old.push_back(qpc_to_ms(qpc_now() - q0));
        q0 = qpc_now();
        std::atomic<int> next{0};
        pool.run([&](int, int) {
            for (int it; (it = next.fetch_add(1)) < HV * 8;) {
                const int h = it / 8, j0 = (it % 8) * 16;
                kern::gdn_recurrence_rows(g.state.data() + h * D * D, conv.data() + (h % HK) * D,
                                          conv.data() + QK + (h % HK) * D, CH, conv.data() + 2 * QK + h * D, CH,
                                          eg.data() + h, beta.data() + h, HV, core.data() + h * D, INNER, T, j0, j0 + 16);
            }
        });
        t_rec_new.push_back(qpc_to_ms(qpc_now() - q0));
        q0 = qpc_now();
        pool.parallel_for(T, [&](int64_t b, int64_t e, int) {
            for (int64_t t = b; t < e; ++t)
                kern::gdn_gated_norm(core.data() + t * INNER, qkvz.data() + t * QKVZ + CH, g.norm_w.data(), gnorm.data() + t * INNER,
                                     HV, D, cfg::RMS_EPS);
        });
        t_gn.push_back(qpc_to_ms(qpc_now() - q0));
    }
    std::printf("  gates %.2f  conv4+silu %.2f (WP-1.2 %.2f)  l2norm %.2f  recurrence row-major %.2f (WP-1.2 head-major"
                " %.2f)  gated norm %.2f\n",
                median(t_gate), median(t_conv), median(t_conv_ref), median(t_l2), median(t_rec_new), median(t_rec_old),
                median(t_gn));
}

// prefetch distance / hint sweep over the cold B = 1 families (round-robin, medians)
void sweep(const Qwen4Weights& W, ThreadPool& pool, Store& s, int reps) {
    std::printf("\n[sweep] B = 1 trunk prefetch options, cold, round-robin, %d reps\n", reps);
    std::vector<Family> fam = trunk_families(W);
    BenchBufs bb;
    const tj::Options base = tj::options();
    const trunk::DispatchOptions dbase = trunk::dispatch_options();
    struct V {
        int mode, k, min_kib, ahead_kib, pf, hint;
        bool entry;
    };
    constexpr int G = trunk::DispatchOptions::kGuided, U = trunk::DispatchOptions::kUniform;
    const std::vector<V> vs = {
        {U, 2, 16, 1 << 20, 4096, 1, false},  // uniform chunks, always claim ahead
        {G, 2, 16, 128, 4096, 1, false},      // guided
        {G, 2, 16, 0, 4096, 1, false},        // guided, no claim-ahead
        {G, 3, 16, 128, 4096, 1, false},
        {G, 2, 32, 128, 4096, 1, false},
        {G, 2, 16, 128, 0, 1, false},         // no software prefetch
        {G, 2, 16, 128, 2048, 1, false},
        {G, 2, 16, 128, 8192, 1, false},
        {G, 2, 16, 128, 4096, 0, false},
        {G, 2, 16, 128, 4096, 2, false},
        {G, 2, 16, 128, 4096, 3, false},
        {G, 2, 16, 128, 4096, 1, true},       // + entry prefetch
        {G, 3, 16, 128, 4096, 0, false},
        {G, 3, 16, 128, 4096, 0, true},
        {U, 2, 16, 1 << 20, 4096, 0, true},
    };
    uint64_t total = 0;
    for (const auto& f : fam) total += f.bytes;
    std::vector<std::vector<double>> t(vs.size());
    for (int r = 0; r < reps; ++r)
        for (size_t v = 0; v < vs.size(); ++v) {
            tj::Options o = base;
            o.pf_bytes = vs[v].pf;
            o.pf_hint = vs[v].hint;
            o.entry_prefetch = vs[v].entry;
            tj::set_options(o);
            trunk::DispatchOptions d = dbase;
            d.mode = vs[v].mode;
            d.guided_k = vs[v].k;
            d.min_chunk_kib = vs[v].min_kib;
            d.claim_ahead_kib = vs[v].ahead_kib;
            trunk::set_dispatch_options(d);
            double ms = 0;
            for (const auto& f : fam) ms += run_family_new(f, pool, s, bb);
            t[v].push_back(ms);
        }
    tj::set_options(base);
    trunk::set_dispatch_options(dbase);
    static const char* hints[] = {"t0", "t1", "t2", "nta"};
    for (size_t v = 0; v < vs.size(); ++v)
        std::printf("  %-7s k %d min %2d KiB ahead<=%7d KiB  pf %5d %-3s entry %d : %8.3f ms  %6.2f GB/s\n",
                    vs[v].mode == G ? "guided" : "uniform", vs[v].k, vs[v].min_kib, vs[v].ahead_kib, vs[v].pf,
                    hints[vs[v].hint], vs[v].entry ? 1 : 0, median(t[v]), total / (median(t[v]) * 1e6));
}

// COFF object wrapping one code blob in .text (for llvm-objdump -d)
void write_coff(const std::string& path, const uint8_t* code, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    auto u16 = [&](uint16_t v) { std::fwrite(&v, 2, 1, f); };
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
    u16(0x8664);  // IMAGE_FILE_MACHINE_AMD64
    u16(1);       // sections
    u32(0);       // timestamp
    u32(0);       // symbol table
    u32(0);       // symbols
    u16(0);       // optional header
    u16(0);       // characteristics
    const char name[8] = {'.', 't', 'e', 'x', 't', 0, 0, 0};
    std::fwrite(name, 1, 8, f);
    u32(0);                              // virtual size
    u32(0);                              // virtual address
    u32(static_cast<uint32_t>(n));       // raw size
    u32(20 + 40);                        // raw data pointer
    u32(0);                              // relocations
    u32(0);                              // line numbers
    u16(0);
    u16(0);
    u32(0x60500020u);                    // CODE | EXECUTE | READ | ALIGN_16
    std::fwrite(code, 1, n, f);
    std::fclose(f);
}

void dump_code(const std::string& dir) {
    std::filesystem::create_directories(dir);
    for (int i = 0; i < tj::code_count(); ++i) {
        const tj::CodeInfo ci = tj::code_info(i);
        const std::string b = dir + "/" + ci.name;
        if (FILE* f = std::fopen((b + ".bin").c_str(), "wb")) {
            std::fwrite(ci.code, 1, ci.size, f);
            std::fclose(f);
        }
        if (FILE* f = std::fopen((b + ".loop.bin").c_str(), "wb")) {
            std::fwrite(ci.code + ci.loop_begin, 1, ci.loop_end - ci.loop_begin, f);
            std::fclose(f);
        }
        write_coff(b + ".loop.obj", ci.code + ci.loop_begin, ci.loop_end - ci.loop_begin);
        std::printf("  dumped %-28s %6zu bytes, inner loop [%zu, %zu) %zu bytes\n", ci.name, ci.size, ci.loop_begin,
                    ci.loop_end, ci.loop_end - ci.loop_begin);
    }
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--model" && (v = next()))
            o.model = v;
        else if (a == "--no-model")
            o.use_model = false;
        else if (a == "--bench")
            o.bench = true;
        else if (a == "--sweep")
            o.sweep = true;
        else if (a == "--reps" && (v = next()))
            o.reps = std::atoi(v);
        else if (a == "--threads" && (v = next()))
            o.threads = std::atoi(v);
        else if (a == "--dump-code" && (v = next()))
            o.dump_dir = v;
        else if (a == "--bench-hc")
            o.bench_hc = true;
        else if (a == "--hc-T" && (v = next()))
            o.hc_T = std::atoi(v);
        else
            return false;
    }
    return o.reps > 0 && o.threads > 0 && o.hc_T > 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        std::fprintf(stderr,
                     "usage: test_trunk_xbyak [--model PATH] [--no-model] [--bench] [--sweep] [--reps 5] [--threads 6]"
                     " [--dump-code DIR] [--bench-hc [--hc-T 512]]\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    try {
        if (!opt.dump_dir.empty()) dump_code(opt.dump_dir);
        ThreadPool pool(ThreadPoolOptions{opt.threads, 2000, true});
        if (opt.bench_hc) {  // WP-3.3 prefill hc_gemv benchmark only
            if (!SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS)) std::fprintf(stderr, "warning: SetPriorityClass failed\n");
            Qwen4Model m(opt.model);
            bench_hc_prefill(m.w, pool, opt.reps, opt.hc_T);
            std::printf("%s\n", g_all_ok ? "BENCH HC OK" : "BENCH HC FAILED");
            return g_all_ok ? 0 : 1;
        }
        Store store(64, 16384);
        bool ok = parity_acts();
        ok = parity_synthetic(store) && ok;
        ok = parity_hc() && ok;
        ok = parity_topk() && ok;
        ok = parity_gdn(pool) && ok;
        std::unique_ptr<Qwen4Model> model;
        if (opt.use_model) {
            model = std::make_unique<Qwen4Model>(opt.model);
            ok = parity_real(model->w, store) && ok;
            ok = parity_dispatch(model->w, pool, store) && ok;
            ok = parity_engine_seam(*model) && ok;
        }
        ok = ok && g_all_ok;
        std::printf("%s\n", ok ? "TRUNK XBYAK PARITY OK" : "TRUNK XBYAK PARITY FAILED");
        if (opt.bench || opt.sweep) {
            if (!SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS))
                std::fprintf(stderr, "warning: SetPriorityClass failed\n");
        }
        if (opt.bench) {
            bench_stream(pool, opt.reps);
            bench_hot();
            bench_gemm();
            bench_gdn(pool, opt.reps);
            bench_gdn_prefill(pool, opt.reps);
            if (model) bench_prefill_trunk(model->w, pool, opt.reps);
            if (model) bench_families(model->w, pool, store, opt.reps);
        }
        if (opt.sweep && model) sweep(model->w, pool, store, opt.reps);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
