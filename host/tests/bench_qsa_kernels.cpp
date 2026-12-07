// WP-1.3a kernel micro-benchmark: QSA indexer scoring, exact Top-K and the GQA-8 sparse FA
// phases at 64k context, with cold-DRAM data (10 synthetic layers cycled, like decode).
//
// Per layer-call it reports the median over many calls of:
//   indexer   zero-copy scoring of n_pool pooled keys (6-way slices)
//   topk      slice candidates + merge (and the exact replay, measured separately)
//   fa A/B/C  K pass / online-softmax pass / V pass of the 3-phase decode split
//   fa ref    the WP-1.2 per-head reference (16 heads in parallel) for comparison
//
// Usage: bench_qsa_kernels [--ctx 65536] [--iters 200] [--threads 6]
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "tritfabric/kernels.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/workspace.hpp"

using namespace tritfabric;
using namespace tritfabric::kern;

namespace {

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

struct Layer {
    BlockQ8_0* k;       // [cells][16]
    BlockQ8_0* v;
    BlockQ8_0* pooled;  // [pools][4]
};

}  // namespace

int main(int argc, char** argv) {
    int ctx = 65536, iters = 200, threads = 6;
    bool warm = false;  // --warm 1: reuse one layer (cache-resident data, compute-only timing)
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--ctx") ctx = std::atoi(argv[i + 1]);
        else if (a == "--iters") iters = std::atoi(argv[i + 1]);
        else if (a == "--threads") threads = std::atoi(argv[i + 1]);
        else if (a == "--warm") warm = std::atoi(argv[i + 1]) != 0;
    }
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    constexpr int kLayers = 10;
    const int n_pool = ctx / 4;
    const size_t CS = 16;
    ThreadPool pool(ThreadPoolOptions{threads, 2000, true});
    const int nth = pool.n_threads();

    // ---- data: 10 layers of Q8_0 KV + pooled keys (cold in DRAM when cycled)
    const size_t kv_blocks = static_cast<size_t>(ctx) * CS;
    const size_t pool_blocks = static_cast<size_t>(n_pool) * kQsaIdxBlocks;
    Workspace ws((2 * kv_blocks + pool_blocks) * sizeof(BlockQ8_0) * kLayers + (64u << 20));
    std::vector<Layer> layers(kLayers);
    for (auto& L : layers) {
        L.k = ws.alloc<BlockQ8_0>(kv_blocks);
        L.v = ws.alloc<BlockQ8_0>(kv_blocks);
        L.pooled = ws.alloc<BlockQ8_0>(pool_blocks);
    }
    pool.parallel_for(kLayers * 64, [&](int64_t b, int64_t e, int) {
        std::mt19937 rng(static_cast<uint32_t>(b * 7919 + 1));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        alignas(32) float buf[256];
        for (int64_t it = b; it < e; ++it) {
            const Layer& L = layers[static_cast<size_t>(it / 64)];
            const int c0 = static_cast<int>(it % 64) * (ctx / 64), c1 = c0 + ctx / 64;
            for (int c = c0; c < c1; ++c) {
                for (int h = 0; h < 2; ++h) {
                    for (float& x : buf) x = nd(rng);
                    quantize_row_q8_0(buf, L.k + c * CS + h * 8, 256);
                    for (float& x : buf) x = nd(rng);
                    quantize_row_q8_0(buf, L.v + c * CS + h * 8, 256);
                }
                if (c % 4 == 0) {
                    for (int i = 0; i < 128; ++i) buf[i] = nd(rng);
                    quantize_row_q8_0(buf, L.pooled + static_cast<size_t>(c / 4) * kQsaIdxBlocks, 128);
                }
            }
        }
    });

    // ---- scratch
    const size_t MP = static_cast<size_t>(n_pool) + 16;
    std::vector<float> score(MP);
    std::vector<uint32_t> tk_key(nth * MP), tk_scratch(MP), tk_hist(static_cast<size_t>(nth) * kQsaHistBins);
    std::vector<int32_t> tk_pool(nth * MP), heap(600), rows(4 * 512 + 8);
    std::vector<uint64_t> bits(MP / 64 + 2);
    std::vector<int> tk_cnt(static_cast<size_t>(nth));
    const int C = std::max(1, (nth + 1) / 2);
    const size_t FR = static_cast<size_t>(2052) * 8;
    float* fa_s = ws.alloc<float>(2 * FR);
    float* fa_ms = ws.alloc<float>(2 * FR);
    float* fa_vs = ws.alloc<float>(2 * FR);
    float* fa_mloc = ws.alloc<float>(static_cast<size_t>(2 * C * 8));
    float* fa_thr = ws.alloc<float>(static_cast<size_t>(nth) * kFaThreadFloats);
    uint8_t* fa_nm = ws.alloc<uint8_t>(2 * 2052);
    std::vector<float> q_idx(512), q(16 * 256), out(16 * 256);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& x : q_idx) x = nd(rng);
    for (auto& x : q) x = nd(rng) * 3.0f;
    const float w = 1.0f / std::sqrt(128.0f);

    std::vector<double> t_idx, t_topk, t_replay, t_a, t_b, t_c, t_fa, t_ref;
    for (int it = 0; it < iters; ++it) {
        const Layer& L = layers[warm ? 0 : static_cast<size_t>(it % kLayers)];
        // indexer
        int64_t q0 = qpc_now();
        pool.parallel_for(n_pool, [&](int64_t pb, int64_t pe, int) {
            qsa_score_pools_q8(q_idx.data(), L.pooled, static_cast<int>(pb), static_cast<int>(pe), w, score.data());
        });
        int64_t q1 = qpc_now();
        // top-k: slices + merge
        pool.parallel_for(n_pool, [&](int64_t pb, int64_t pe, int tid) {
            bool bad = false;
            tk_cnt[static_cast<size_t>(tid)] =
                qsa_topk_slice(score.data(), static_cast<int>(pb), static_cast<int>(pe), 512,
                               tk_hist.data() + static_cast<size_t>(tid) * kQsaHistBins, tk_key.data() + tid * MP,
                               tk_pool.data() + tid * MP, &bad);
        });
        const uint32_t* kp[64];
        const int32_t* pp[64];
        for (int i = 0; i < nth; ++i) {
            kp[i] = tk_key.data() + i * MP;
            pp[i] = tk_pool.data() + i * MP;
        }
        int n = qsa_topk_merge(kp, pp, tk_cnt.data(), nth, 512, ctx - 1, 4, tk_hist.data(), tk_scratch.data(), rows.data());
        int64_t q2 = qpc_now();
        const int n_replay =
            qsa_topk_replay(score.data(), n_pool, 512, ctx - 1, 4, false, heap.data(), bits.data(), rows.data());
        int64_t q3 = qpc_now();
        if (n != n_replay && n >= 0) std::printf("merge/replay row count mismatch %d vs %d\n", n, n_replay);
        n = n_replay;
        t_idx.push_back(qpc_to_ms(q1 - q0) * 1e3);
        t_topk.push_back(qpc_to_ms(q2 - q1) * 1e3);
        t_replay.push_back(qpc_to_ms(q3 - q2) * 1e3);

        // FA 3-phase decode split
        const Layer& LF = layers[warm ? 0 : static_cast<size_t>((it + 3) % kLayers)];  // different layer: cold KV
        const int32_t* r = rows.data();
        int64_t f0 = qpc_now();
        pool.parallel_for(2 * C, [&](int64_t ib, int64_t ie, int) {
            for (int64_t i = ib; i < ie; ++i) {
                const int g = static_cast<int>(i / C), c = static_cast<int>(i % C);
                const int r0 = n * c / C, r1 = n * (c + 1) / C;
                FaQGroup qg;
                fa_prepare_q(q.data() + g * 2048, qg);
                float* s = fa_s + g * FR + static_cast<size_t>(r0) * 8;
                fa_kdots_gqa8(LF.k + g * 8, CS, r + r0, r1 - r0, qg, 1.0f / 16.0f, s);
                float* m = fa_mloc + (g * C + c) * 8;
                for (int h = 0; h < 8; ++h) m[h] = -INFINITY;
                fa_rowmax_gqa8(s, r1 - r0, m);
            }
        });
        int64_t f1 = qpc_now();
        pool.parallel_for(2 * C, [&](int64_t ib, int64_t ie, int) {
            for (int64_t i = ib; i < ie; ++i) {
                const int g = static_cast<int>(i / C), c = static_cast<int>(i % C);
                const int r0 = n * c / C, r1 = n * (c + 1) / C;
                alignas(32) float m8[8];
                for (int h = 0; h < 8; ++h) m8[h] = -INFINITY;
                fa_rowmax_gqa8(fa_mloc + g * C * 8, c, m8);
                const size_t o = g * FR + static_cast<size_t>(r0) * 8;
                fa_softmax_gqa8(fa_s + o, r1 - r0, m8, fa_ms + o, fa_vs + o, fa_nm + g * 2052 + r0);
            }
        });
        int64_t f2 = qpc_now();
        pool.parallel_for(2 * C, [&](int64_t ib, int64_t ie, int tid) {
            for (int64_t i = ib; i < ie; ++i) {
                const int g = static_cast<int>(i / C), c = static_cast<int>(i % C);
                const int b0 = 8 * c / C, b1 = 8 * (c + 1) / C;
                float* acc = fa_thr + static_cast<size_t>(tid) * kFaThreadFloats;
                for (int h = 0; h < 8; ++h) std::memset(acc + h * 256 + b0 * 32, 0, sizeof(float) * (b1 - b0) * 32);
                alignas(32) float s8[8] = {};
                fa_vaccum_gqa8(LF.v + g * 8, CS, r, n, fa_ms + g * FR, fa_vs + g * FR, fa_nm + g * 2052, b0, b1, acc, s8,
                               acc + 8 * 256);
                fa_finish_gqa8(acc, s8, b0, b1, out.data() + g * 2048, 256);
            }
        });
        int64_t f3 = qpc_now();
        t_a.push_back(qpc_to_ms(f1 - f0) * 1e3);
        t_b.push_back(qpc_to_ms(f2 - f1) * 1e3);
        t_c.push_back(qpc_to_ms(f3 - f2) * 1e3);
        t_fa.push_back(qpc_to_ms(f3 - f0) * 1e3);

        if (it % 4 == 0) {  // reference: 16 heads over the pool (WP-1.2 path)
            const Layer& LR = layers[warm ? 0 : static_cast<size_t>((it + 6) % kLayers)];
            int64_t g0 = qpc_now();
            pool.parallel_for(16, [&](int64_t ib, int64_t ie, int) {
                for (int64_t h = ib; h < ie; ++h)
                    fa_q8_sparse_head(q.data() + h * 256, LR.k + (h / 8) * 8, LR.v + (h / 8) * 8, CS, r, n, 1.0f / 16.0f,
                                      out.data() + h * 256, 256);
            });
            t_ref.push_back(qpc_to_ms(qpc_now() - g0) * 1e3);
        }
    }
    std::printf("ctx %d (pools %d), threads %d, %d iterations, %s data, median us per layer call:\n", ctx, n_pool, nth,
                iters, warm ? "warm (cache-resident)" : "cold (10 layers cycled)");
    std::printf("  indexer scoring      %8.1f us   (%.1f MB pooled keys -> %.1f GB/s)\n", median(t_idx),
                static_cast<double>(pool_blocks * sizeof(BlockQ8_0)) / 1e6,
                static_cast<double>(pool_blocks * sizeof(BlockQ8_0)) / (median(t_idx) * 1e3));
    std::printf("  topk slices+merge    %8.1f us\n", median(t_topk));
    std::printf("  topk exact replay    %8.1f us   (serial fallback)\n", median(t_replay));
    std::printf("  fa phase A (K)       %8.1f us\n", median(t_a));
    std::printf("  fa phase B (softmax) %8.1f us\n", median(t_b));
    std::printf("  fa phase C (V)       %8.1f us\n", median(t_c));
    std::printf("  fa total (3-phase)   %8.1f us   (%.2f MB K+V -> %.1f GB/s)\n", median(t_fa), 2049.0 * 1088 / 1e6,
                2049.0 * 1088 / (median(t_fa) * 1e3));
    std::printf("  fa reference         %8.1f us   (WP-1.2 per-head path)\n", median(t_ref));
    return 0;
}
