// WP-1.3a unit test: every optimized QSA kernel is bit-identical to the oracle-literal
// reference kernel it replaces (no model needed).
//
//   1. zero-copy Q8_0 pooled-key scoring (single + tile-batched) == qsa_score_pools on the
//      dequantized keys, bit for bit;
//   2. exact Top-K (per-slice candidates + merge, 1..7 slices) == qsa_select_rows (the
//      std::partial_sort replay) on continuous, tie-heavy, zero-heavy, +inf and NaN scores;
//      a -1 (straddling tie) is only accepted when the boundary really is ambiguous;
//   3. GQA-8 sparse FA: the row-tiled single-thread kernel, the 3-phase decode split
//      (K pass / softmax / V pass over C = 1..6 slices) and the engine's dynamic decode
//      layout (shuffled row chunks, separate S items, per-block V items) ==
//      fa_q8_sparse_head per head;
//   4. M6 128k contexts (n_ctx 131,072 / 132,096): exact Top-K over 32,768 / 33,023 pools
//      with 1 / 6 / 12 slices, FA over rows up to cell 132,094, StateCache(132,096) layout
//      (bounds, disjoint slices, linear offsets past 2^16 / 2^17 cells, digest of the last cell).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/state_cache.hpp"

using namespace tritfabric;
using namespace tritfabric::kern;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            if (g_fail < 30) {                              \
                std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
                std::printf(__VA_ARGS__);                   \
                std::printf("\n");                          \
            }                                               \
            ++g_fail;                                       \
        }                                                   \
    } while (0)

// 64-byte aligned float buffer
struct AlignedF {
    std::vector<float> raw;
    float* p = nullptr;
    explicit AlignedF(size_t n) : raw(n + 16) {
        uintptr_t a = reinterpret_cast<uintptr_t>(raw.data());
        a = (a + 63) & ~uintptr_t{63};
        p = reinterpret_cast<float*>(a);
    }
};

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

void test_scoring(std::mt19937& rng) {
    std::printf("[1] zero-copy indexer scoring\n");
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int n_pool = 1000;
    std::vector<BlockQ8_0> pooled(static_cast<size_t>(n_pool) * kQsaIdxBlocks);
    AlignedF pooled_f32(static_cast<size_t>(n_pool) * kQsaIdxDim);
    std::vector<float> tmp(kQsaIdxDim);
    for (int p = 0; p < n_pool; ++p) {
        const float scale = (p % 7 == 0) ? 40.0f : 1.0f;  // some large keys
        for (auto& x : tmp) x = nd(rng) * scale;
        quantize_row_q8_0(tmp.data(), pooled.data() + static_cast<size_t>(p) * kQsaIdxBlocks, kQsaIdxDim);
        dequant_row_q8_0(pooled.data() + static_cast<size_t>(p) * kQsaIdxBlocks, pooled_f32.p + static_cast<size_t>(p) * kQsaIdxDim,
                         kQsaIdxDim);
    }
    const int T = 5;
    std::vector<float> q(static_cast<size_t>(T) * kQsaIdxHeads * kQsaIdxDim);
    for (auto& x : q) x = nd(rng);
    const float w = 1.0f / std::sqrt(128.0f);
    std::vector<float> ref(n_pool), opt(n_pool, -1.0f);
    int mism = 0;
    for (int t = 0; t < T; ++t) {
        const float* qt = q.data() + static_cast<size_t>(t) * kQsaIdxHeads * kQsaIdxDim;
        qsa_score_pools(qt, kQsaIdxHeads, kQsaIdxDim, pooled_f32.p, n_pool, w, ref.data());
        // split into uneven slices like the decode path
        const int cuts[] = {0, 1, 17, 333, 334, 999, 1000};
        for (int s = 0; s + 1 < 7; ++s) qsa_score_pools_q8(qt, pooled.data(), cuts[s], cuts[s + 1], w, opt.data());
        for (int p = 0; p < n_pool; ++p) mism += !same_bits(ref[p], opt[p]);
    }
    CHECK(mism == 0, "single scorer: %d mismatching scores", mism);

    // batched scorer: per-token nv
    std::vector<int> nv = {0, 1, 31, 500, 1000};
    const int ld = 1024;
    std::vector<float> bs(static_cast<size_t>(T) * ld, -7.0f);
    AlignedF tile(static_cast<size_t>(kQsaScoreTile) * kQsaIdxDim);
    qsa_score_pools_q8_batch(q.data(), kQsaIdxHeads * kQsaIdxDim, T, nv.data(), pooled.data(), w, bs.data(), ld, tile.p);
    int bm = 0;
    for (int t = 0; t < T; ++t) {
        qsa_score_pools(q.data() + static_cast<size_t>(t) * kQsaIdxHeads * kQsaIdxDim, kQsaIdxHeads, kQsaIdxDim, pooled_f32.p,
                        nv[static_cast<size_t>(t)], w, ref.data());
        for (int p = 0; p < nv[static_cast<size_t>(t)]; ++p) bm += !same_bits(ref[p], bs[static_cast<size_t>(t) * ld + p]);
        for (int p = nv[static_cast<size_t>(t)]; p < ld; ++p) bm += bs[static_cast<size_t>(t) * ld + p] != -7.0f;
    }
    CHECK(bm == 0, "batched scorer: %d mismatches", bm);
    std::printf("    single + batched scorers bit-identical (%d x %d scores)\n", T, n_pool);
}

int kpool_pad(int n_pool) {
    const int p = ((n_pool + 1 + 63) / 64) * 64;
    return std::max(64, p);
}

// engine-equivalent fast selection over S static slices; -1 = fallback requested
int fast_select(const std::vector<float>& sc, int nv, int n_top, int pos, int S, std::vector<int32_t>& rows, bool& bad_out) {
    const size_t MP = static_cast<size_t>(nv) + 16;
    std::vector<uint32_t> key(static_cast<size_t>(S) * MP), scratch(MP + 16), hist(static_cast<size_t>(S) * kQsaHistBins);
    std::vector<int32_t> pool(static_cast<size_t>(S) * MP);
    std::vector<int> cnt(static_cast<size_t>(S));
    bool bad = false;
    for (int s = 0; s < S; ++s) {  // ThreadPool::run_slice split
        const int q = nv / S, r = nv % S;
        const int b = s * q + std::min(s, r);
        const int e = b + q + (s < r ? 1 : 0);
        bool bs = false;
        cnt[static_cast<size_t>(s)] = qsa_topk_slice(sc.data(), b, e, n_top, hist.data() + static_cast<size_t>(s) * kQsaHistBins,
                                                     key.data() + s * MP, pool.data() + s * MP, &bs);
        bad = bad || bs;
    }
    bad_out = bad;
    if (bad) return -1;
    if (nv <= n_top) return qsa_rows_all(nv, pos, 4, rows.data());
    std::vector<const uint32_t*> kp(static_cast<size_t>(S));
    std::vector<const int32_t*> pp(static_cast<size_t>(S));
    for (int s = 0; s < S; ++s) {
        kp[static_cast<size_t>(s)] = key.data() + s * MP;
        pp[static_cast<size_t>(s)] = pool.data() + s * MP;
    }
    return qsa_topk_merge(kp.data(), pp.data(), cnt.data(), S, n_top, pos, 4, hist.data(), scratch.data(), rows.data());
}

void test_topk(std::mt19937& rng) {
    std::printf("[2] exact Top-K selection vs std::partial_sort replay\n");
    std::uniform_real_distribution<float> ud(0.0f, 10.0f);
    const int kinds = 8;
    const char* kind_name[kinds] = {"continuous", "coarse-ties", "zero-heavy", "few-values",
                                    "inf+ties",   "nan",         "ascending",  "descending"};
    int checked = 0, fallbacks = 0, ambiguous_ok = 0, replays = 0;
    for (int iter = 0; iter < 3000; ++iter) {
        const int kind = iter % kinds;
        const int nv_choices[] = {0, 1, 3, 100, 511, 512, 513, 600, 2048, 4097, 16384};
        const int nv = nv_choices[(iter / kinds) % 11];
        const int pos = nv * 4 + static_cast<int>(rng() % 4u);  // decode: nv = (pos+1)/4 unless pos+1 is a multiple
        const int nvv = std::min(nv, (pos + 1) / 4);
        const int n_pool = nvv;
        const int n_pool_pad = kpool_pad(n_pool);
        const int n_top = std::min(n_pool_pad, 512);
        std::vector<float> sc(static_cast<size_t>(n_pool_pad), -INFINITY);
        for (int p = 0; p < nvv; ++p) {
            float v = ud(rng);
            switch (kind) {
                case 1: v = std::floor(v * 20.0f) / 20.0f; break;              // 200 distinct values
                case 2: v = (rng() % 4u) ? 0.0f : v; break;                    // 75% exact zeros
                case 3: v = static_cast<float>(rng() % 3u); break;             // {0, 1, 2}
                case 4: v = (rng() % 50u == 0) ? INFINITY : std::floor(v); break;
                case 5: v = (p == nvv / 2) ? NAN : v; break;
                case 6: v = static_cast<float>(p / 3); break;            // ascending runs of 3 ties
                case 7: v = static_cast<float>((nvv - p) / 5); break;    // descending runs of 5 ties
                default: break;
            }
            sc[static_cast<size_t>(p)] = v;
        }
        std::vector<int32_t> ref_rows(static_cast<size_t>(4 * 512 + 8)), idx(static_cast<size_t>(n_pool_pad));
        std::vector<float> sc_ref = sc;
        const int n_ref = qsa_select_rows(sc_ref.data(), n_pool_pad, n_top, pos, 4, idx.data(), ref_rows.data());
        // the exact replay (engine fallback) must equal the reference on every input with nv > k
        if (nvv > n_top) {
            bool has_nan = false;
            for (int p = 0; p < nvv; ++p) has_nan = has_nan || std::isnan(sc[static_cast<size_t>(p)]);
            for (bool scalar : {false, true}) {
                if (has_nan && !scalar) continue;  // the engine replays NaN inputs with the scalar scan
                std::vector<int32_t> rows(static_cast<size_t>(4 * 512 + 8), -1), heap(static_cast<size_t>(n_top + 1));
                std::vector<uint64_t> bits(static_cast<size_t>(nvv / 64 + 2));
                const int n = qsa_topk_replay(sc.data(), nvv, n_top, pos, 4, scalar, heap.data(), bits.data(), rows.data());
                bool eq = n == n_ref;
                for (int i = 0; eq && i < n; ++i) eq = rows[static_cast<size_t>(i)] == ref_rows[static_cast<size_t>(i)];
                CHECK(eq, "replay differs (kind %s, nv %d, scalar %d): %d vs %d rows", kind_name[kind], nvv, scalar ? 1 : 0, n,
                      n_ref);
                ++replays;
            }
        } else if (kind == 5 && nvv > 0) {  // NaN with every pool kept: top_k_mask drops the NaN pool
            std::vector<int32_t> rows(static_cast<size_t>(4 * 512 + 8), -1);
            const int n = qsa_rows_valid(sc.data(), nvv, pos, 4, rows.data());
            bool eq = n == n_ref;
            for (int i = 0; eq && i < n; ++i) eq = rows[static_cast<size_t>(i)] == ref_rows[static_cast<size_t>(i)];
            CHECK(eq, "rows_valid differs (nv %d): %d vs %d rows", nvv, n, n_ref);
        }
        for (int S : {1, 2, 6, 7}) {
            std::vector<int32_t> rows(static_cast<size_t>(4 * 512 + 8), -1);
            bool bad = false;
            const int n = fast_select(sc, nvv, n_top, pos, S, rows, bad);
            ++checked;
            if (n < 0) {
                ++fallbacks;
                if (bad) {
                    CHECK(kind == 5, "bad flag on valid scores (kind %s, nv %d)", kind_name[kind], nvv);
                    continue;
                }
                // fallback is only legal if a tie straddles the k-th largest score
                std::vector<float> v(sc.begin(), sc.begin() + nvv);
                std::sort(v.begin(), v.end(), std::greater<float>());
                const float kth = v[static_cast<size_t>(n_top - 1)];
                const int ge = static_cast<int>(std::count_if(v.begin(), v.end(), [kth](float x) { return x >= kth; }));
                CHECK(ge > n_top, "spurious fallback (kind %s, nv %d, S %d)", kind_name[kind], nvv, S);
                ++ambiguous_ok;
                continue;
            }
            CHECK(kind != 5 || nvv <= 0, "NaN scores were not flagged (nv %d)", nvv);
            bool eq = n == n_ref;
            for (int i = 0; eq && i < n; ++i) eq = rows[static_cast<size_t>(i)] == ref_rows[static_cast<size_t>(i)];
            CHECK(eq, "row set differs (kind %s, nv %d, pos %d, S %d): %d vs %d rows", kind_name[kind], nvv, pos, S, n, n_ref);
        }
    }
    std::printf("    %d selections checked, %d exact fast-path matches, %d fallbacks (%d verified ambiguous ties)\n",
                checked, checked - fallbacks, fallbacks, ambiguous_ok);
    std::printf("    %d exact partial_sort replays identical to the reference\n", replays);
}

struct KvCache {
    int n_cells;
    std::vector<BlockQ8_0> k, v;  // [cell][2 heads][8 blocks]
};

// One FA case: the per-head reference vs (a) the row-tiled kernel, (b) the 3-phase decode split with C = 1..6 slices,
// (c) the engine's dynamic decode layout (CA = 7 / 12 chunks); rows ascending and unique. Returns mismatching outputs.
int fa_check_rows(const KvCache& kv, const std::vector<int32_t>& rows, const std::vector<float>& q, std::mt19937& rng,
                  AlignedF& scratch, int& cases);

void test_fa(std::mt19937& rng) {
    std::printf("[3] GQA-8 sparse FA vs per-head reference\n");
    std::normal_distribution<float> nd(0.0f, 1.0f);
    KvCache kv;
    kv.n_cells = 6000;
    const size_t CS = 16;
    kv.k.resize(static_cast<size_t>(kv.n_cells) * CS);
    kv.v.resize(static_cast<size_t>(kv.n_cells) * CS);
    std::vector<float> tmp(256);
    for (int c = 0; c < kv.n_cells; ++c)
        for (int h = 0; h < 2; ++h) {
            // occasional large keys force late running-max updates
            const float ks = (rng() % 97u == 0) ? 6.0f : 1.0f;
            for (auto& x : tmp) x = nd(rng) * ks;
            quantize_row_q8_0(tmp.data(), kv.k.data() + c * CS + h * 8, 256);
            for (auto& x : tmp) x = nd(rng) * 2.0f;
            quantize_row_q8_0(tmp.data(), kv.v.data() + c * CS + h * 8, 256);
        }
    const float scale = 1.0f / 16.0f;
    AlignedF scratch(kFaThreadFloats);
    int cases = 0, mism = 0;
    for (int n : {0, 1, 2, 3, 15, 16, 17, 100, 683, 2048, 2051}) {
        // ascending unique rows
        std::vector<int32_t> rows;
        std::vector<int32_t> all(static_cast<size_t>(kv.n_cells));
        for (int c = 0; c < kv.n_cells; ++c) all[static_cast<size_t>(c)] = c;
        std::shuffle(all.begin(), all.end(), rng);
        rows.assign(all.begin(), all.begin() + n);
        std::sort(rows.begin(), rows.end());
        std::vector<float> q(16 * 256);
        for (auto& x : q) x = nd(rng) * 3.0f;
        mism += fa_check_rows(kv, rows, q, rng, scratch, cases);
    }
    std::printf("    %d FA cases (tiled, 3-phase C=1..6, dynamic CA=7/12 layout) bit-identical: %s\n", cases,
                mism == 0 ? "yes" : "NO");

    // Opt-in fast_math accuracy check (including -INFINITY initial max)
    {
        const int n = 257;
        std::vector<int32_t> rows(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) rows[static_cast<size_t>(i)] = i * 3;
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> q(16 * 256);
        for (float& v : q) v = dist(rng);
        std::vector<float> o_ref(16 * 256), o_fm(16 * 256);
        AlignedF scr(kFaThreadFloats);
        for (int g = 0; g < 2; ++g) {
            fa_q8_sparse_gqa8(q.data() + g * 2048, kv.k.data() + g * 8, kv.v.data() + g * 8, CS, rows.data(), n, scale,
                              o_ref.data() + g * 2048, scr.p, false);
            fa_q8_sparse_gqa8(q.data() + g * 2048, kv.k.data() + g * 8, kv.v.data() + g * 8, CS, rows.data(), n, scale,
                              o_fm.data() + g * 2048, scr.p, true);
        }
        double err2 = 0.0, ref2 = 0.0;
        int nans = 0;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            if (!std::isfinite(o_fm[i])) ++nans;
            const double d = static_cast<double>(o_fm[i]) - static_cast<double>(o_ref[i]);
            err2 += d * d;
            ref2 += static_cast<double>(o_ref[i]) * static_cast<double>(o_ref[i]);
        }
        const double rl2 = ref2 > 0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        CHECK(nans == 0 && rl2 < 1e-6, "fa_q8_sparse_gqa8 fast_math: nans=%d rel_l2=%.3e", nans, rl2);
        std::printf("    fa_q8_sparse_gqa8 fast_math vs exact: nans=%d rel_l2=%.3e (%s)\n", nans, rl2,
                    (nans == 0 && rl2 < 1e-6) ? "ok" : "FAIL");
    }
}

int fa_check_rows(const KvCache& kv, const std::vector<int32_t>& rows, const std::vector<float>& q, std::mt19937& rng,
                  AlignedF& scratch, int& cases) {
    const size_t CS = 16;
    const float scale = 1.0f / 16.0f;
    const int n = static_cast<int>(rows.size());
    int mism = 0;
    {
        // reference: per head
        std::vector<float> ref(16 * 256);
        for (int h = 0; h < 16; ++h) {
            const int g = h / 8;
            fa_q8_sparse_head(q.data() + h * 256, kv.k.data() + g * 8, kv.v.data() + g * 8, CS, rows.data(), n, scale,
                              ref.data() + h * 256, 256);
        }
        // (a) single-thread tiled kernel
        std::vector<float> out(16 * 256, -1.0f);
        for (int g = 0; g < 2; ++g)
            fa_q8_sparse_gqa8(q.data() + g * 2048, kv.k.data() + g * 8, kv.v.data() + g * 8, CS, rows.data(), n, scale,
                              out.data() + g * 2048, scratch.p);
        int m = 0;
        for (int i = 0; i < 16 * 256; ++i) m += !same_bits(out[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]);
        CHECK(m == 0, "tiled kernel: n %d, %d mismatching outputs", n, m);
        mism += m;
        ++cases;
        // (b) the 3-phase decode split with C slices per KV group
        for (int C : {1, 2, 3, 4, 6}) {
            std::vector<float> o2(16 * 256, -1.0f);
            const size_t FR = static_cast<size_t>(n + 1) * 8;
            AlignedF s(2 * FR), msv(2 * FR), vsv(2 * FR), mloc(static_cast<size_t>(2 * C * 8));
            std::vector<uint8_t> nm(static_cast<size_t>(2 * (n + 1)));
            for (int g = 0; g < 2; ++g)
                for (int c = 0; c < C; ++c) {
                    const int r0 = n * c / C, r1 = n * (c + 1) / C;
                    FaQGroup qg;
                    fa_prepare_q(q.data() + g * 2048, qg);
                    fa_kdots_gqa8(kv.k.data() + g * 8, CS, rows.data() + r0, r1 - r0, qg, scale, s.p + g * FR + r0 * 8);
                    float* mm = mloc.p + (g * C + c) * 8;
                    for (int h = 0; h < 8; ++h) mm[h] = -INFINITY;
                    fa_rowmax_gqa8(s.p + g * FR + r0 * 8, r1 - r0, mm);
                }
            for (int g = 0; g < 2; ++g)
                for (int c = C - 1; c >= 0; --c) {  // any order: chunks are independent given the fold
                    const int r0 = n * c / C, r1 = n * (c + 1) / C;
                    alignas(32) float m8[8];
                    for (int h = 0; h < 8; ++h) m8[h] = -INFINITY;
                    fa_rowmax_gqa8(mloc.p + g * C * 8, c, m8);
                    const size_t o = g * FR + r0 * 8;
                    fa_softmax_gqa8(s.p + o, r1 - r0, m8, msv.p + o, vsv.p + o, nm.data() + g * (n + 1) + r0);
                }
            for (int g = 0; g < 2; ++g)
                for (int c = 0; c < C; ++c) {
                    const int b0 = 8 * c / C, b1 = 8 * (c + 1) / C;
                    if (b0 == b1) continue;
                    float* acc = scratch.p;
                    float* tile = acc + 8 * 256;
                    for (int h = 0; h < 8; ++h) std::memset(acc + h * 256 + b0 * 32, 0, sizeof(float) * (b1 - b0) * 32);
                    alignas(32) float s8[8] = {};
                    fa_vaccum_gqa8(kv.v.data() + g * 8, CS, rows.data(), n, msv.p + g * FR, vsv.p + g * FR,
                                   nm.data() + g * (n + 1), b0, b1, acc, s8, tile);
                    fa_finish_gqa8(acc, s8, b0, b1, o2.data() + g * 2048, 256);
                }
            int m2 = 0;
            for (int i = 0; i < 16 * 256; ++i) m2 += !same_bits(o2[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]);
            CHECK(m2 == 0, "3-phase split: n %d, C %d, %d mismatching outputs", n, C, m2);
            mism += m2;
            ++cases;
        }
        // (c) the engine's dynamic decode layout: CA row chunks claimed in arbitrary order, V-row
        //     prefetch in the K pass, S replayed by its own item (fa_ssum), one V item per block
        for (int CA : {7, 12}) {
            std::vector<float> o3(16 * 256, -1.0f);
            const size_t FR = static_cast<size_t>(n + 1) * 8;
            AlignedF s(2 * FR), msv(2 * FR), vsv(2 * FR), mloc(static_cast<size_t>(2 * CA * 8)), acc(2 * 2048),
                tile(kFaThreadFloats);
            std::vector<uint8_t> nm(static_cast<size_t>(2 * (n + 1)));
            std::vector<int> order(static_cast<size_t>(2 * CA));
            for (int i = 0; i < 2 * CA; ++i) order[static_cast<size_t>(i)] = i;
            std::shuffle(order.begin(), order.end(), rng);
            FaQGroup qg[2];
            for (int g = 0; g < 2; ++g) fa_prepare_q(q.data() + g * 2048, qg[g]);
            for (int it : order) {  // phase A
                const int g = it / CA, c = it % CA;
                const int r0 = n * c / CA, r1 = n * (c + 1) / CA;
                fa_kdots_gqa8(kv.k.data() + g * 8, CS, rows.data() + r0, r1 - r0, qg[g], scale, s.p + g * FR + r0 * 8,
                              kv.v.data() + g * 8);
                float* mm = mloc.p + (g * CA + c) * 8;
                for (int h = 0; h < 8; ++h) mm[h] = -INFINITY;
                fa_rowmax_gqa8(s.p + g * FR + r0 * 8, r1 - r0, mm);
            }
            std::shuffle(order.begin(), order.end(), rng);
            for (int it : order) {  // phase B
                const int g = it / CA, c = it % CA;
                const int r0 = n * c / CA, r1 = n * (c + 1) / CA;
                alignas(32) float m8[8];
                for (int h = 0; h < 8; ++h) m8[h] = -INFINITY;
                fa_rowmax_gqa8(mloc.p + g * CA * 8, c, m8);
                const size_t o = g * FR + r0 * 8;
                fa_softmax_gqa8(s.p + o, r1 - r0, m8, msv.p + o, vsv.p + o, nm.data() + g * (n + 1) + r0);
            }
            alignas(32) float ssum[2][8] = {};
            std::vector<int> items(18);
            for (int i = 0; i < 18; ++i) items[static_cast<size_t>(i)] = i;
            std::shuffle(items.begin(), items.end(), rng);
            for (int i : items) {  // phase C
                if (i < 2) {
                    fa_ssum_gqa8(msv.p + i * FR, vsv.p + i * FR, n, ssum[i]);
                    continue;
                }
                const int g = (i - 2) / 8, blk = (i - 2) % 8;
                for (int h = 0; h < 8; ++h) std::memset(acc.p + g * 2048 + h * 256 + blk * 32, 0, sizeof(float) * 32);
                fa_vaccum_gqa8(kv.v.data() + g * 8, CS, rows.data(), n, msv.p + g * FR, vsv.p + g * FR, nm.data() + g * (n + 1),
                               blk, blk + 1, acc.p + g * 2048, nullptr, tile.p);
            }
            for (int g = 0; g < 2; ++g) fa_finish_gqa8(acc.p + g * 2048, ssum[g], 0, 8, o3.data() + g * 2048, 256);
            int m3 = 0;
            for (int i = 0; i < 16 * 256; ++i) m3 += !same_bits(o3[static_cast<size_t>(i)], ref[static_cast<size_t>(i)]);
            CHECK(m3 == 0, "dynamic decode layout: n %d, CA %d, %d mismatching outputs", n, CA, m3);
            mism += m3;
            ++cases;
        }
    }
    return mism;
}

// ---------------------------------------------------------------------------------------------
// [4] M6 (WP-4.0): 128k contexts (n_ctx 131,072 and 132,096). Every index the decode / prefill paths derive from the
// position must stay exact past 65,536 cells / 16,384 pools: exact Top-K over 32,768 / 33,023 pools (1 / 6 / 12
// slices, the engine's 12-thread decode split), GQA-8 FA over rows up to cell 132,094 of a 132,096-cell Q8_0 cache, and
// the StateCache layout at max_ctx 132,096 (every slice in bounds and disjoint, contiguous across 2^16 / 2^17 cells,
// digest covering the last cell).
// ---------------------------------------------------------------------------------------------

void test_128k(std::mt19937& rng) {
    std::printf("[4] 128k context: Top-K over 32,768 / 33,023 pools, FA rows up to cell 132,094, StateCache(132,096)\n");
    // ---- (a) exact Top-K at the 128k pool counts (decode token at pos: nv = (pos + 1) / 4 complete pools + the tail)
    {
        std::uniform_real_distribution<float> ud(0.0f, 10.0f);
        int checked = 0, fallbacks = 0, replays = 0;
        for (const int pos : {131071, 132094}) {  // n_ctx 131,072: nv 32,768, no tail; 132,096: nv 33,023 + 3 tail cells
            const int nv = (pos + 1) / 4;
            const int n_pool_pad = kpool_pad(nv);
            const int n_top = std::min(n_pool_pad, 512);
            for (int kind = 0; kind < 4; ++kind) {  // continuous, coarse ties, zero-heavy, +inf + ties
                for (int rep = 0; rep < 3; ++rep) {
                    std::vector<float> sc(static_cast<size_t>(n_pool_pad), -INFINITY);
                    for (int p = 0; p < nv; ++p) {
                        float v = ud(rng);
                        if (kind == 1) v = std::floor(v * 20.0f) / 20.0f;
                        if (kind == 2) v = (rng() % 4u) ? 0.0f : v;
                        if (kind == 3) v = (rng() % 200u == 0) ? INFINITY : std::floor(v * 100.0f);  // ~165 +inf < k
                        sc[static_cast<size_t>(p)] = v;
                    }
                    // finite winners around the 2^16 / 2^17-cell boundaries and at the very end (kept in every kind)
                    for (int p : {0, 16383, 16384, 32767, nv - 1}) sc[static_cast<size_t>(p)] = 1e30f;
                    std::vector<int32_t> ref_rows(static_cast<size_t>(4 * 512 + 8)), idx(static_cast<size_t>(n_pool_pad));
                    std::vector<float> sc_ref = sc;
                    const int n_ref = qsa_select_rows(sc_ref.data(), n_pool_pad, n_top, pos, 4, idx.data(), ref_rows.data());
                    CHECK(n_ref == 4 * n_top + (pos + 1) % 4, "128k reference row count %d (pos %d)", n_ref, pos);
                    CHECK(ref_rows[static_cast<size_t>(n_ref - 1)] == (nv - 1) * 4 + 3 + (pos + 1) % 4,
                          "128k: last row %d is not the last cell (pos %d)", ref_rows[static_cast<size_t>(n_ref - 1)], pos);
                    for (bool scalar : {false, true}) {
                        std::vector<int32_t> rows(static_cast<size_t>(4 * 512 + 8), -1), heap(static_cast<size_t>(n_top + 1));
                        std::vector<uint64_t> bits(static_cast<size_t>(nv / 64 + 2));
                        const int n = qsa_topk_replay(sc.data(), nv, n_top, pos, 4, scalar, heap.data(), bits.data(), rows.data());
                        bool eq = n == n_ref;
                        for (int i = 0; eq && i < n; ++i) eq = rows[static_cast<size_t>(i)] == ref_rows[static_cast<size_t>(i)];
                        CHECK(eq, "128k replay differs (pos %d, kind %d, scalar %d)", pos, kind, scalar ? 1 : 0);
                        ++replays;
                    }
                    for (int S : {1, 6, 12}) {
                        std::vector<int32_t> rows(static_cast<size_t>(4 * 512 + 8), -1);
                        bool bad = false;
                        const int n = fast_select(sc, nv, n_top, pos, S, rows, bad);
                        ++checked;
                        CHECK(!bad, "128k: valid scores flagged bad (pos %d, kind %d)", pos, kind);
                        if (n < 0) {  // legal only when a tie straddles the k-th score (then the engine replays)
                            ++fallbacks;
                            std::vector<float> v(sc.begin(), sc.begin() + nv);
                            std::nth_element(v.begin(), v.begin() + (n_top - 1), v.end(), std::greater<float>());
                            const float kth = v[static_cast<size_t>(n_top - 1)];
                            const int ge = static_cast<int>(std::count_if(sc.begin(), sc.begin() + nv, [kth](float x) { return x >= kth; }));
                            CHECK(ge > n_top, "128k: spurious fallback (pos %d, kind %d, S %d)", pos, kind, S);
                            continue;
                        }
                        bool eq = n == n_ref;
                        for (int i = 0; eq && i < n; ++i) eq = rows[static_cast<size_t>(i)] == ref_rows[static_cast<size_t>(i)];
                        CHECK(eq, "128k row set differs (pos %d, kind %d, S %d): %d vs %d rows", pos, kind, S, n, n_ref);
                    }
                }
            }
        }
        std::printf("    Top-K: %d fast-path selections (%d legal tie fallbacks), %d exact replays == partial_sort reference\n",
                    checked, fallbacks, replays);
    }
    // ---- (b) GQA-8 FA over a 132,096-cell cache: 512 complete pools around the 2^16 / 2^17 cell boundaries + 3 tail cells
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int kCells = 132096;
        constexpr size_t CS = 16;
        KvCache kv;
        kv.n_cells = kCells;
        kv.k.assign(static_cast<size_t>(kCells) * CS, BlockQ8_0{});
        kv.v.assign(static_cast<size_t>(kCells) * CS, BlockQ8_0{});
        std::vector<int32_t> pools = {0, 16383, 16384, 32767, 32768, 33022};
        while (pools.size() < 512) {
            const int32_t p = static_cast<int32_t>(rng() % 33023u);
            if (std::find(pools.begin(), pools.end(), p) == pools.end()) pools.push_back(p);
        }
        std::sort(pools.begin(), pools.end());
        std::vector<int32_t> rows;
        for (int32_t p : pools)
            for (int k = 0; k < 4; ++k) rows.push_back(p * 4 + k);
        for (int32_t c : {132092, 132093, 132094}) rows.push_back(c);  // the tail of the token at pos 132,094
        std::vector<float> tmp(256);
        for (int32_t c : rows)
            for (int h = 0; h < 2; ++h) {
                for (auto& x : tmp) x = nd(rng);
                quantize_row_q8_0(tmp.data(), kv.k.data() + static_cast<size_t>(c) * CS + h * 8, 256);
                for (auto& x : tmp) x = nd(rng) * 2.0f;
                quantize_row_q8_0(tmp.data(), kv.v.data() + static_cast<size_t>(c) * CS + h * 8, 256);
            }
        std::vector<float> q(16 * 256);
        for (auto& x : q) x = nd(rng) * 3.0f;
        AlignedF scratch(kFaThreadFloats);
        int cases = 0;
        const int mism = fa_check_rows(kv, rows, q, rng, scratch, cases);
        std::printf("    FA: %zu rows (cells %d .. %d), %d layouts bit-identical to the per-head reference: %s\n", rows.size(), rows.front(),
                    rows.back(), cases, mism == 0 ? "yes" : "NO");
    }
    // ---- (c) StateCache at max_ctx 132,096: layout, bounds, digest over the last cell
    {
        constexpr int kCtx = 132096;
        StateCache sc(kCtx);
        CHECK(sc.max_ctx() == kCtx && sc.max_pools() == kCtx / 4, "StateCache(132096): max_pools %d", sc.max_pools());
        const size_t kv_expect = 2ull * cfg::N_QSA_LAYERS * kCtx * StateCache::kKvBlocksPerCell * sizeof(BlockQ8_0);
        CHECK(sc.kv_bytes() == kv_expect, "StateCache(132096): kv_bytes %zu != %zu", sc.kv_bytes(), kv_expect);
        struct Range {
            const char* name;
            int layer;
            uintptr_t b, e;
        };
        std::vector<Range> rs;
        auto add = [&rs](const char* name, int layer, const void* b, size_t bytes) {
            rs.push_back({name, layer, reinterpret_cast<uintptr_t>(b), reinterpret_cast<uintptr_t>(b) + bytes});
        };
        const size_t cell_bytes = StateCache::kKvBlocksPerCell * sizeof(BlockQ8_0);
        const size_t idx_bytes = StateCache::kIdxBlocks * sizeof(BlockQ8_0);
        for (int L = 0; L < cfg::N_QSA_LAYERS; ++L) {
            add("K", L, sc.k_cell(L, 0), static_cast<size_t>(kCtx) * cell_bytes);
            add("V", L, sc.v_cell(L, 0), static_cast<size_t>(kCtx) * cell_bytes);
            add("idx_raw", L, sc.idx_raw(L, 0), static_cast<size_t>(kCtx) * idx_bytes);
            add("idx_pooled", L, sc.idx_pooled(L, 0), static_cast<size_t>(sc.max_pools()) * idx_bytes);
            // the last cell / pool sits exactly where the slice ends, across the 2^16 / 2^17 cell boundaries
            for (int c : {65535, 65536, 131071, 131072, kCtx - 1}) {
                CHECK(reinterpret_cast<uintptr_t>(sc.k_cell(L, c)) == reinterpret_cast<uintptr_t>(sc.k_cell(L, 0)) + static_cast<size_t>(c) * cell_bytes,
                      "K cell %d of layer %d is not at its linear offset", c, L);
                CHECK(reinterpret_cast<uintptr_t>(sc.idx_raw(L, c)) == reinterpret_cast<uintptr_t>(sc.idx_raw(L, 0)) + static_cast<size_t>(c) * idx_bytes,
                      "indexer cell %d of layer %d is not at its linear offset", c, L);
            }
            CHECK(reinterpret_cast<uintptr_t>(sc.idx_pooled(L, sc.max_pools() - 1)) + idx_bytes == rs.back().e, "last pool of layer %d", L);
        }
        add("gdn_state", -1, sc.gdn_state(0), static_cast<size_t>(cfg::N_GDN_LAYERS) * StateCache::kGdnStateFloats * sizeof(float));
        add("gdn_conv", -1, sc.gdn_conv(0), static_cast<size_t>(cfg::N_GDN_LAYERS) * StateCache::kGdnConvFloats * sizeof(float));
        add("ple_hist", -1, sc.ple_hist(), static_cast<size_t>(StateCache::kPleHistFloats) * sizeof(float));
        add("tokens", -1, sc.tokens(), static_cast<size_t>(kCtx) * sizeof(int32_t));
        std::sort(rs.begin(), rs.end(), [](const Range& a, const Range& b) { return a.b < b.b; });
        int overlaps = 0;
        for (size_t i = 0; i + 1 < rs.size(); ++i) overlaps += rs[i].e > rs[i + 1].b;
        CHECK(overlaps == 0, "StateCache(132096): %d overlapping slices", overlaps);
        CHECK(rs.back().e - rs.front().b <= sc.bytes(), "StateCache(132096): slices span %zu bytes > arena %zu",
              static_cast<size_t>(rs.back().e - rs.front().b), sc.bytes());
        // the last cell of every cache is writable and part of the digest
        const int last = kCtx - 1;
        for (int L = 0; L < cfg::N_QSA_LAYERS; ++L) {
            std::memset(sc.k_cell(L, last), 0x11 + L, cell_bytes);
            std::memset(sc.v_cell(L, last), 0x21 + L, cell_bytes);
            std::memset(sc.idx_raw(L, last), 0x31 + L, idx_bytes);
            std::memset(sc.idx_pooled(L, sc.max_pools() - 1), 0x41 + L, idx_bytes);
        }
        sc.tokens()[last] = 248000;
        sc.set_n_past(kCtx);
        const uint64_t d0 = sc.digest();
        reinterpret_cast<uint8_t*>(sc.v_cell(cfg::N_QSA_LAYERS - 1, last))[cell_bytes - 1] ^= 0x80;
        const uint64_t d1 = sc.digest();
        reinterpret_cast<uint8_t*>(sc.v_cell(cfg::N_QSA_LAYERS - 1, last))[cell_bytes - 1] ^= 0x80;
        reinterpret_cast<uint8_t*>(sc.idx_pooled(cfg::N_QSA_LAYERS - 1, sc.max_pools() - 1))[0] ^= 0x01;
        const uint64_t d2 = sc.digest();
        reinterpret_cast<uint8_t*>(sc.idx_pooled(cfg::N_QSA_LAYERS - 1, sc.max_pools() - 1))[0] ^= 0x01;
        const uint64_t d3 = sc.digest();
        CHECK(d1 != d0 && d2 != d0 && d3 == d0, "StateCache(132096): digest does not cover the last V cell / pool");
        sc.rewind_to(131072);
        CHECK(sc.n_past() == 131072 && sc.digest() != d0, "StateCache(132096): rewind_to(131072)");
        bool threw = false;
        try {
            sc.rewind_to(131073);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, "StateCache: rewind past n_past was accepted");
        std::printf("    StateCache(132096): %zu slices in bounds and disjoint, KV %.1f MiB (Q8_0 K+V), arena %.1f MiB, "
                    "digest covers the last cell / pool: %s\n",
                    rs.size(), static_cast<double>(sc.kv_bytes()) / 1048576.0, static_cast<double>(sc.bytes()) / 1048576.0,
                    (d1 != d0 && d2 != d0 && d3 == d0) ? "yes" : "NO");
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261207u);
    test_scoring(rng);
    test_topk(rng);
    test_fa(rng);
    test_128k(rng);
    std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
