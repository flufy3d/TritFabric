// TritFabric — WP-1.3c fused trunk projection dispatcher. See trunk_gemm.hpp.
#include "tritfabric/trunk_gemm.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "tritfabric/thread_pool.hpp"
#include "tritfabric/xbyak_trunk.hpp"

namespace tritfabric::trunk {

namespace {

constexpr int kMaxJobs = 16;

size_t wrow_bytes(GgmlType t, int64_t n_in) {
    return static_cast<size_t>(n_in / ggml_type_block_size(t) * ggml_type_byte_size(t));
}

// tinyBLAS-order batch: the oracle path of BF16 / F32 weights for an n_total >= 2 ubatch whose full matrix
// has n_out % 4 == 0 (WP-3.3: served by xjit::trunk::gemm_fp_tb)
bool tb_job(const Job& j) {
    return j.acts->n_total >= 2 && (j.type == GgmlType::BF16 || j.type == GgmlType::F32) && j.n_out_full % 4 == 0 &&
           xjit::trunk::gemm_fp_tb_enabled(j.type, j.n_in);
}

// Chunk rows: multiples of 8 (every kernel tile divides 8, and the vectorized epilogues need
// 8-aligned row ranges).
int64_t auto_chunk_rows(const Job& j, int T, int nth, uint64_t group_bytes) {
    const int64_t rows = j.row_end - j.row_begin;
    const uint64_t per_row = static_cast<uint64_t>(j.n_sub) * wrow_bytes(j.type, j.n_in);
    uint64_t target;
    if (T == 1) {
        // memory bound: ~8 chunks per thread over the whole group, 16 .. 256 KiB each
        target = std::clamp<uint64_t>(group_bytes / (static_cast<uint64_t>(nth) * 8), 16u << 10, 256u << 10);
    } else {
        // compute bound: ~48 KiB of weights per chunk (they stay in L2 while every token tile passes)
        target = 48u << 10;
    }
    // WP-3.3 tinyBLAS row chunks (HC up, 4 streams x 256 wide): ~64 KiB of weights stay in L2 while every packed
    // 6-token panel passes; multiples of 16 rows keep each stream's slice of a token row on whole cache lines
    // (the fused per-tile epilogues read / write them), <= 256 rows (tile-epilogue scratch)
    const bool tb = T > 1 && tb_job(j);
    const int64_t align = tb ? 16 : 8;
    if (tb) target = 64u << 10;
    int64_t c = static_cast<int64_t>(target / std::max<uint64_t>(per_row, 1));
    c = std::max<int64_t>(align, c - c % align);
    if (tb) c = std::min<int64_t>(c, 256);
    if (T > 1) {  // keep >= 4 chunks per thread when the matrix allows it
        while (c > align && (rows + c - 1) / c < 4 * nth) c = std::max<int64_t>(align, (c / 2) - (c / 2) % align);
    }
    return std::min<int64_t>(c, std::max<int64_t>(rows, 1));
}

// WP-3.3: wide-row, few-row tinyBLAS jobs (HC down_inject 260 x 8192, indexer q / k, beta_alpha, router) are cut
// into token chunks of one register tile (all host rows each): every chunk packs its tokens' activations once and
// streams the weights, instead of every row chunk streaming every token's 32 KiB activation row
bool token_split(const Job& j, int T) {
    return tb_job(j) && j.epi_tag < 0 && j.n_in >= 1024 && T >= 2 * xjit::trunk::kTbTileToks;
}

void run_rows_impl(const Job& j, int64_t r0, int64_t r1, int t0, int t1, const uint8_t* pf_next) {
    if (r1 <= r0 || t1 <= t0) return;
    const Acts& a = *j.acts;
    const ActView& av = a.of(j.type);
    const size_t rb = wrow_bytes(j.type, j.n_in);
    if (tb_job(j)) {  // WP-3.3: every sub-matrix of the chunk in one call (shared packed activation panels)
        const void* w[4];
        float* y[4];
        for (int s = 0; s < j.n_sub; ++s) {
            w[s] = j.sub[s].w + static_cast<size_t>(r0) * rb;
            y[s] = j.sub[s].y + static_cast<int64_t>(t0) * j.ldy + r0;
        }
        const bool lazy = av.data == nullptr;  // BF16: rounded from the f32 input while packing (kNeedBF16Lazy)
        // per-tile epilogue: the tile's rows go straight from the kernel's scratch tile to the job's consumer
        struct TileCtx {
            const Job* j;
            int64_t r0, r1;
            int t0;
            static void fn(void* c, int tt0, int nt, const float* tile, int64_t ld) {
                const TileCtx& x = *static_cast<const TileCtx*>(c);
                x.j->tile_epi(x.j->tile_ctx, x.r0, x.r1, x.t0 + tt0, x.t0 + tt0 + nt, tile, ld);
            }
        } tctx{&j, r0, r1, t0};
        const xjit::trunk::TbSink sink{&TileCtx::fn, &tctx};
        xjit::trunk::gemm_fp_tb(j.type, w, y, j.n_sub, j.n_in, r1 - r0,
                                lazy ? nullptr : static_cast<const uint8_t*>(av.data) + static_cast<size_t>(t0) * av.ld, av.ld,
                                lazy ? a.src + static_cast<int64_t>(t0) * a.ld_src : nullptr, a.ld_src, t1 - t0, j.ldy,
                                j.tile_epi ? &sink : nullptr);
        return;
    }
    const uint8_t* act = static_cast<const uint8_t*>(av.data);
    size_t act_ld = av.ld;
    if (j.type == GgmlType::BF16 && act == nullptr) {  // lazy BF16 view on a non-tinyBLAS path: round these tokens here
        thread_local std::vector<float> rounded;
        const size_t n = static_cast<size_t>(j.n_in);
        rounded.resize(static_cast<size_t>(a.T) * n);
        for (int t = t0; t < t1; ++t)
            xjit::trunk::bf16_act(a.src + static_cast<int64_t>(t) * a.ld_src, j.n_in, rounded.data() + static_cast<size_t>(t) * n,
                                  a.n_total == 1);
        act = reinterpret_cast<const uint8_t*>(rounded.data());
        act_ld = n * sizeof(float);
    }
    for (int s = 0; s < j.n_sub; ++s) {
        if (a.n_total == 1 && j.sub[s].for32 != nullptr) {
            const for32::Matrix& fm = *j.sub[s].for32;
            const int64_t gr0 = j.sub[s].for32_row0 + r0;
            const int64_t gr1 = j.sub[s].for32_row0 + r1;
            const uint8_t* nx = (s + 1 < j.n_sub && j.sub[s + 1].for32 != nullptr)
                                    ? j.sub[s + 1].for32->row_ptr(j.sub[s + 1].for32_row0 + r0)
                                    : pf_next;
            if (a.T == 1) {
                for32::gemv(fm, gr0, gr1, reinterpret_cast<const float*>(act), j.sub[s].y + r0, nx);
            } else {
                for32::gemv_multi(fm, gr0, gr1, act, act_ld, a.T, j.sub[s].y + r0, j.ldy, nx);
            }
            continue;
        }
        const uint8_t* w = j.sub[s].w + static_cast<size_t>(r0) * rb;
        const uint8_t* nx = s + 1 < j.n_sub ? j.sub[s + 1].w + static_cast<size_t>(r0) * rb : pf_next;
        if (a.n_total == 1 && a.T == 1) {
            xjit::trunk::gemv(j.type, w, j.n_in, r1 - r0, act, j.sub[s].y + r0, nx);
        } else if (a.n_total == 1) {
            // WP-1.5 decode numerics for T rows (speculative verify): B = 1 arithmetic for every
            // token, the chunk's weights streamed from DRAM once for all of them
            xjit::trunk::gemv_multi(j.type, w, j.n_in, r1 - r0, act, act_ld, a.T, j.sub[s].y + r0, j.ldy, nx);
        } else
            xjit::trunk::gemm(j.type, w, j.n_in, r1 - r0, j.n_out_full, act + static_cast<size_t>(t0) * act_ld, act_ld, t1 - t0,
                              a.n_total, a.t_off + t0, j.sub[s].y + static_cast<int64_t>(t0) * j.ldy + r0, j.ldy, nullptr);
    }
}

}  // namespace

size_t act_store_q8k_bytes(int max_tokens, int64_t max_n_in) {
    return static_cast<size_t>(max_tokens) * static_cast<size_t>(max_n_in / QK_K) * sizeof(kern::BlockQ8_K) + 64;
}
size_t act_store_bf16_floats(int max_tokens, int64_t max_n_in) {
    return static_cast<size_t>(max_tokens) * static_cast<size_t>(max_n_in) + 16;
}

unsigned act_need(GgmlType t) {
    switch (t) {
        case GgmlType::Q4_K:
        case GgmlType::Q6_K:
            return kNeedQ8K;
        case GgmlType::BF16:
            return kNeedBF16;
        case GgmlType::F32:
            return kNeedF32;
        default:
            std::fprintf(stderr, "trunk::act_need: unsupported weight type %s\n", ggml_type_name(t));
            std::abort();
    }
}

Acts prepare(ThreadPool* pool, const float* x, int64_t ldx, int64_t n_in, int T, int n_total, int t_off, unsigned need,
             const ActStore& store) {
    Acts a;
    a.T = T;
    a.n_total = n_total;
    a.t_off = t_off;
    a.n_in = n_in;
    a.src = x;
    a.ld_src = ldx;
    const size_t q8_ld = static_cast<size_t>(n_in / QK_K) * sizeof(kern::BlockQ8_K);
    // WP-3.3: a lazy BF16 view stays unmaterialized when the tinyBLAS kernels round while packing
    if (need & kNeedBF16Lazy) {
        const bool lazy = !(need & kNeedBF16) && n_total >= 2 && xjit::trunk::gemm_fp_tb_enabled(GgmlType::BF16, n_in);
        need = (need & ~static_cast<unsigned>(kNeedBF16Lazy)) | (lazy ? 0u : static_cast<unsigned>(kNeedBF16));
    }
    if (need & kNeedF32) a.f32 = {x, static_cast<size_t>(ldx) * sizeof(float)};
    if (need & kNeedQ8K) {
        if (q8_ld * static_cast<size_t>(T) > store.q8k_bytes) {
            std::fprintf(stderr, "trunk::prepare: Q8_K store too small\n");
            std::abort();
        }
        a.q8k = {store.q8k, q8_ld};
    }
    if (need & kNeedBF16) {
        if (static_cast<size_t>(n_in) * static_cast<size_t>(T) > store.bf16_floats) {
            std::fprintf(stderr, "trunk::prepare: bf16 store too small\n");
            std::abort();
        }
        a.bf16 = {store.bf16, static_cast<size_t>(n_in) * sizeof(float)};
    }
    const bool paired = n_total == 1;
    auto one = [&](int64_t t) {
        const float* xr = x + t * ldx;
        if (need & kNeedQ8K)
            xjit::trunk::quantize_q8_K(xr, n_in, reinterpret_cast<kern::BlockQ8_K*>(store.q8k + static_cast<size_t>(t) * q8_ld));
        if (need & kNeedBF16) xjit::trunk::bf16_act(xr, n_in, store.bf16 + t * n_in, paired);
    };
    if (T == 1 || !pool) {
        for (int t = 0; t < T; ++t) one(t);
    } else {
        pool->parallel_for(T, [&](int64_t b, int64_t e, int) {
            for (int64_t t = b; t < e; ++t) one(t);
        });
    }
    return a;
}

Job make_job(const kern::WeightRef& w, const Acts* acts, float* y, int64_t ldy, int64_t row_begin, int64_t row_end) {
    Job j;
    j.type = w.type;
    j.n_in = w.n_in;
    j.n_out_full = w.n_out;
    j.n_sub = 1;
    j.sub[0] = {static_cast<const uint8_t*>(w.data), y};
    j.ldy = ldy;
    j.row_begin = row_begin;
    j.row_end = row_end < 0 ? w.n_out : row_end;
    j.acts = acts;
    return j;
}

uint64_t job_bytes(const Job& j) {
    if (j.row_end <= j.row_begin) return 0;
    if (j.acts && j.acts->n_total == 1) {
        uint64_t sum = 0;
        const size_t rb = wrow_bytes(j.type, j.n_in);
        for (int s = 0; s < j.n_sub; ++s) {
            if (j.sub[s].for32 != nullptr) {
                sum += j.sub[s].for32->slice_bytes(j.sub[s].for32_row0 + j.row_begin,
                                                   j.sub[s].for32_row0 + j.row_end);
            } else {
                sum += static_cast<uint64_t>(j.row_end - j.row_begin) * rb;
            }
        }
        return sum;
    }
    return static_cast<uint64_t>(j.n_sub) * static_cast<uint64_t>(j.row_end - j.row_begin) *
           wrow_bytes(j.type, j.n_in);
}

void run_rows(const Job& j, int64_t r0, int64_t r1, const void* pf_next) {
    run_rows_impl(j, r0, r1, 0, j.acts->T, static_cast<const uint8_t*>(pf_next));
}

namespace {

DispatchOptions g_dopt;

struct Chunk {
    int32_t job;
    int64_t r0, r1;
    uint64_t bytes;
    int32_t t0 = 0, t1 = 0;  // token range (WP-3.3 token-split jobs; else every token of the group)
};
constexpr int kMaxChunks = 2048;

// B = 1 guided table: each chunk takes 1 / (guided_k * nth) of the bytes still unassigned (at
// least min_chunk), so every thread starts on one long contiguous stream and the group ends on
// small chunks that even out the finish (OpenMP "guided"). Rows stay multiples of 8 / 4.
int build_guided(const Job* jobs, int n_jobs, int nth, uint64_t group_bytes, Chunk* out) {
    uint64_t remaining = group_bytes;
    uint64_t min_bytes = static_cast<uint64_t>(std::max(g_dopt.min_chunk_kib, 1)) << 10;
    // a huge group would overflow the table: raise the floor (~guided_k * nth * ln(B / min) chunks)
    while (static_cast<double>(g_dopt.guided_k) * nth * std::log(std::max(2.0, static_cast<double>(group_bytes) / min_bytes)) +
               4.0 * n_jobs >
           kMaxChunks / 2)
        min_bytes *= 2;
    int n = 0;
    for (int ji = 0; ji < n_jobs; ++ji) {
        const Job& j = jobs[ji];
        const int64_t jrows = std::max<int64_t>(1, j.row_end - j.row_begin);
        const uint64_t per_row = std::max<uint64_t>(1, job_bytes(j) / static_cast<uint64_t>(jrows));
        const int64_t align = j.epi_tag >= 0 ? 8 : 4;
        int64_t r = j.row_begin;
        while (r < j.row_end) {
            const uint64_t target = std::max(min_bytes, remaining / (static_cast<uint64_t>(g_dopt.guided_k) * nth));
            int64_t rows = static_cast<int64_t>(target / std::max<uint64_t>(per_row, 1));
            rows = std::max(align, rows - rows % align);
            int64_t r1 = std::min(r + rows, j.row_end);
            if (j.row_end - r1 < align) r1 = j.row_end;  // no sliver at the job's end
            out[n++] = {ji, r, r1, static_cast<uint64_t>(r1 - r) * per_row, 0, j.acts->T};
            remaining -= static_cast<uint64_t>(r1 - r) * per_row;
            r = r1;
        }
    }
    return n;
}

int build_uniform(const Job* jobs, int n_jobs, int T, int nth, uint64_t group_bytes, Chunk* out) {
    int n = 0;
    for (int ji = 0; ji < n_jobs; ++ji) {
        const Job& j = jobs[ji];
        const uint64_t per_row = static_cast<uint64_t>(j.n_sub) * wrow_bytes(j.type, j.n_in);
        const int64_t rows = std::max<int64_t>(0, j.row_end - j.row_begin);
        if (rows > 0 && token_split(j, T)) {
            // chunks of one gemm_fp_tb pass (tb_group tiles sharing each weight pass); the last ~nth tiles go out one
            // tile at a time so the dispatch ends evenly
            const int tile = xjit::trunk::kTbTileToks;
            int tc = xjit::trunk::gemm_fp_tb_chunk_tokens(j.n_in);
            while ((T + tc - 1) / tc + nth + n > kMaxChunks) tc *= 2;
            const int fine_from = std::max(0, T - tile * nth);
            for (int t = 0; t < T;) {
                const int len = t >= fine_from ? tile : std::min(tc, fine_from - t);
                const int t1 = std::min(T, t + std::max(len, tile));
                out[n++] = {ji, j.row_begin, j.row_end, static_cast<uint64_t>(rows) * per_row, t, t1};
                t = t1;
            }
            continue;
        }
        int64_t c = j.chunk_rows > 0 ? j.chunk_rows : auto_chunk_rows(j, T, nth, group_bytes);
        while ((rows + c - 1) / c + n > kMaxChunks) c *= 2;
        for (int64_t r = j.row_begin; r < j.row_end; r += c) {
            const int64_t r1 = std::min(r + c, j.row_end);
            out[n++] = {ji, r, r1, static_cast<uint64_t>(r1 - r) * per_row, 0, T};
        }
    }
    return n;
}

}  // namespace

void set_dispatch_options(const DispatchOptions& o) { g_dopt = o; }
const DispatchOptions& dispatch_options() { return g_dopt; }

namespace {

void run_impl(ThreadPool& pool, const Job* jobs, int n_jobs, EpiFn epi, void* epi_ctx, PreFn pre, void* pre_ctx) {
    if (n_jobs <= 0) {
        if (pre) pre(pre_ctx);
        return;
    }
    if (n_jobs > kMaxJobs) {
        std::fprintf(stderr, "trunk::run: too many jobs (%d)\n", n_jobs);
        std::abort();
    }
    const int nth = pool.n_threads();
    const int T = jobs[0].acts->T;
    uint64_t group_bytes = 0;
    for (int i = 0; i < n_jobs; ++i) group_bytes += job_bytes(jobs[i]);
    thread_local Chunk table[kMaxChunks];
    // B = 1 and decode-numerics batches (n_total == 1, WP-1.5 verify) are memory-bound streams
    const bool guided = jobs[0].acts->n_total == 1 && g_dopt.mode == DispatchOptions::kGuided;
    const int total = guided ? build_guided(jobs, n_jobs, nth, group_bytes, table)
                             : build_uniform(jobs, n_jobs, T, nth, group_bytes, table);
    if (total == 0) {
        if (pre) pre(pre_ctx);
        return;
    }
    const Chunk* tab = table;
    auto start_of = [&](int c) -> const uint8_t* {
        if (c >= total) return nullptr;
        const Job& j = jobs[tab[c].job];
        if (j.acts->n_total == 1 && j.sub[0].for32 != nullptr)
            return j.sub[0].for32->row_ptr(j.sub[0].for32_row0 + tab[c].r0);
        return j.sub[0].w + static_cast<size_t>(tab[c].r0) * wrow_bytes(j.type, j.n_in);
    };
    const uint64_t ahead_max = static_cast<uint64_t>(g_dopt.claim_ahead_kib) << 10;
    std::atomic<int> next{0};
    pool.run([&](int tid, int) {
        // M5: the dispatching thread starts the device half here, once the other threads already
        // claim chunks (a slow doorbell IOCTL then overlaps their rows)
        if (pre && tid == 0) pre(pre_ctx);
        // claim-ahead (small chunks only): the next chunk is known while the current one runs,
        // so the kernel's prefetch stream continues into it; a large chunk is not held ahead
        // (a thread slowed by foreign load would sit on two of them)
        int c = next.fetch_add(1, std::memory_order_relaxed);
        while (c < total) {
            const Chunk& k = tab[c];
            int cn = -1;
            const uint8_t* pf = nullptr;
            if (k.bytes <= ahead_max) {
                cn = next.fetch_add(1, std::memory_order_relaxed);
                pf = start_of(cn);
            }
            const Job& j = jobs[k.job];
            run_rows_impl(j, k.r0, k.r1, k.t0, k.t1, pf);
            // (a WP-3.3 per-tile epilogue already consumed the chunk's rows inside run_rows_impl)
            if (epi && j.epi_tag >= 0 && !(j.tile_epi && tb_job(j))) epi(epi_ctx, j.epi_tag, k.r0, k.r1, tid);
            c = cn >= 0 ? cn : next.fetch_add(1, std::memory_order_relaxed);
        }
    });
}

}  // namespace

void run(ThreadPool& pool, const Job* jobs, int n_jobs, EpiFn epi, void* epi_ctx) {
    run_impl(pool, jobs, n_jobs, epi, epi_ctx, nullptr, nullptr);
}

void run_pre(ThreadPool& pool, const Job* jobs, int n_jobs, PreFn pre, void* pre_ctx, EpiFn epi, void* epi_ctx) {
    run_impl(pool, jobs, n_jobs, epi, epi_ctx, pre, pre_ctx);
}

}  // namespace tritfabric::trunk
