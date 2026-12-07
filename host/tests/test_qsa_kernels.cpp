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
//      fa_q8_sparse_head per head.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "tritfabric/kernels.hpp"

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

}  // namespace

int main() {
    std::mt19937 rng(20261207u);
    test_scoring(rng);
    test_topk(rng);
    test_fa(rng);
    std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
