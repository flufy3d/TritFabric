// TritFabric — WP-1.3c fused trunk projection dispatcher.
//
// A "group" is every projection that reads the same input rows (e.g. GDN qkv_gate + beta_alpha,
// QSA wq + wk + wv + indexer q/k, the router + shared-expert gate/up). prepare() converts the
// input ONCE into each activation format the group's weight types need (Q8_K, bf16-as-f32, f32),
// and run() computes every projection of the group in ONE thread-pool dispatch:
//   * each job's row range [row_begin, row_end) is cut into chunks (whole kernel tiles);
//   * threads claim chunks dynamically from one atomic counter (a core slowed by foreign load
//     simply claims fewer chunks), claiming one chunk ahead so the software prefetch stream of
//     the current chunk runs on into the next one (B = 1);
//   * an optional epilogue callback runs right after a chunk's rows are final (fused per-row
//     post-processing: HC pre-gating, residual combine, SwiGLU, ...).
// Every output element is computed by exactly one kernel call with the oracle's arithmetic for
// the group's ubatch (n_total, t_off), so results never depend on the chunking or on the thread
// that ran a chunk.
//
// M5 tensor-parallel seam: a job's [row_begin, row_end) is the host slice of the full matrix; the
// default (NullCpuBackend, see fpga_device_iface.hpp) is [0, n_out). Splitting a matrix into
// [0, k) + [k, n_out) produces bit-identical rows (test_trunk_xbyak checks first_half +
// second_half == full).
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "tritfabric/bf16_for32.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/tensor_types.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::trunk {

// One activation format of a group's input: T rows, `ld` bytes apart.
struct ActView {
    const void* data = nullptr;
    size_t ld = 0;
};

// The group's input in every format (unused formats stay empty).
struct Acts {
    int T = 0;          // rows (tokens) in this call
    int n_total = 1;    // tokens of the oracle ubatch these rows belong to (n_total == 1 with
                        // T > 1: decode numerics per row, see Qwen4Engine::verify)
    int t_off = 0;      // global index of row 0 inside that ubatch
    int64_t n_in = 0;
    const float* src = nullptr;  // the f32 input (device descriptors ship it over PCIe)
    int64_t ld_src = 0;          // floats between its rows
    ActView q8k;        // Q4_K / Q6_K weights: BlockQ8_K rows
    ActView bf16;       // BF16 weights: bf16-rounded f32 (lane-paired iff n_total == 1)
    ActView f32;        // F32 weights: the input itself
    const ActView& of(GgmlType t) const { return t == GgmlType::BF16 ? bf16 : t == GgmlType::F32 ? f32 : q8k; }
};

// Caller-owned storage for prepare() (64-byte aligned; see act_store_bytes()).
struct ActStore {
    uint8_t* q8k = nullptr;
    size_t q8k_bytes = 0;
    float* bf16 = nullptr;
    size_t bf16_floats = 0;
};
size_t act_store_q8k_bytes(int max_tokens, int64_t max_n_in);
size_t act_store_bf16_floats(int max_tokens, int64_t max_n_in);

// kNeedBF16Lazy (WP-3.3): BF16 weights of an n_total >= 2 group whose tinyBLAS kernels (gemm_fp_tb) round the
// f32 input to bf16 while packing their activation panels: the bf16 view stays empty (data == nullptr) and no
// T x n_in pass is spent on it. Falls back to kNeedBF16 when that path is unavailable (n_total == 1, legacy kernels).
enum ActNeed : unsigned { kNeedQ8K = 1u, kNeedBF16 = 2u, kNeedF32 = 4u, kNeedBF16Lazy = 8u };
unsigned act_need(GgmlType weight_type);

// Converts x (T rows, ldx floats apart) into the requested formats. T == 1 runs on the calling
// thread; larger T is split over the pool. The F32 view aliases x.
Acts prepare(ThreadPool* pool, const float* x, int64_t ldx, int64_t n_in, int T, int n_total, int t_off, unsigned need,
             const ActStore& store);

// One matrix computed with its job's row partition.
struct Sub {
    const uint8_t* w = nullptr;  // row 0 of the matrix ([row_begin, row_end) indexes it)
    float* y = nullptr;          // output: y[t * ldy + r]
    const for32::Matrix* for32 = nullptr;  // optional lossless FOR-32 packed BF16 (used when n_total == 1)
    int64_t for32_row0 = 0;                // global row index corresponding to local row 0
};

struct Job {
    GgmlType type = GgmlType::F32;
    int64_t n_in = 0;
    int64_t n_out_full = 0;      // rows of the full weight matrix (oracle tinyBLAS rule)
    int n_sub = 1;               // up to 4 matrices / row groups sharing the partition
    Sub sub[4];
    int64_t ldy = 0;
    int64_t row_begin = 0;       // host slice [row_begin, row_end) (M5 TP seam)
    int64_t row_end = 0;
    int64_t chunk_rows = 0;      // 0 = automatic (whole kernel tiles)
    const Acts* acts = nullptr;
    int epi_tag = -1;            // >= 0: epilogue(tag, r0, r1) after each chunk of this job
    // WP-3.3 per-token-tile epilogue (tinyBLAS jobs only: BF16 / F32 rows of an n_total >= 2 group on the WP-3.3
    // kernels; otherwise the job's epi_tag epilogue runs as usual). The rows are NOT written to sub[].y: right after
    // a chunk's rows [r0, r1) of every sub are final for tokens [t0, t1) (one register tile), tile_epi receives them
    // in a per-thread scratch tile[(t - t0) * ld + s * (r1 - r0) + (r - r0)], with the data still in L1.
    using TileEpiFn = void (*)(void* ctx, int64_t r0, int64_t r1, int t0, int t1, const float* tile, int64_t ld);
    TileEpiFn tile_epi = nullptr;
    void* tile_ctx = nullptr;
};

// A job over rows [row_begin, row_end) of one 2-D weight (n_sub = 1).
Job make_job(const kern::WeightRef& w, const Acts* acts, float* y, int64_t ldy, int64_t row_begin = 0, int64_t row_end = -1);
// Bytes of weights a job streams.
uint64_t job_bytes(const Job& j);

// Scheduling (benchmarks / sweeps; defaults = best measured). B = 1 groups use a "guided" chunk
// table: each chunk takes 1 / (guided_k * n_threads) of the still-unassigned bytes (>= min_chunk),
// so threads start on long contiguous streams and the group finishes on small chunks; B > 1
// groups use uniform ~48 KiB chunks (weights stay in L2 while the token tiles pass).
struct DispatchOptions {
    enum Mode { kUniform = 0, kGuided = 1 };
    int mode = kGuided;
    int guided_k = 2;
    int min_chunk_kib = 16;
    int claim_ahead_kib = 128;  // claim the next chunk ahead (prefetch into it) when the current is <= this
};
void set_dispatch_options(const DispatchOptions& o);  // not thread-safe: call between dispatches
const DispatchOptions& dispatch_options();

using EpiFn = void (*)(void* ctx, int tag, int64_t r0, int64_t r1, int tid);

// Computes every job in ONE pool dispatch (see header comment). All jobs of one call must use the
// same Acts::T / n_total / t_off.
void run(ThreadPool& pool, const Job* jobs, int n_jobs, EpiFn epi = nullptr, void* epi_ctx = nullptr);

template <class F>
void run(ThreadPool& pool, const Job* jobs, int n_jobs, F&& epi) {
    using Fn = std::remove_reference_t<F>;
    run(pool, jobs, n_jobs,
        [](void* c, int tag, int64_t r0, int64_t r1, int tid) { (*static_cast<Fn*>(c))(tag, r0, r1, tid); },
        const_cast<void*>(static_cast<const void*>(&epi)));
}

// WP-3.1b: run() with a hook that the dispatching thread (tid 0) calls right after the dispatch is
// published, before it claims its first chunk (or once, directly, when there is nothing to compute).
// The M5 engine starts the device half of a projection group there (AcceleratorBackend::kick).
using PreFn = void (*)(void* ctx);
void run_pre(ThreadPool& pool, const Job* jobs, int n_jobs, PreFn pre, void* pre_ctx, EpiFn epi = nullptr, void* epi_ctx = nullptr);

template <class F>
void run_pre(ThreadPool& pool, const Job* jobs, int n_jobs, PreFn pre, void* pre_ctx, F&& epi) {
    using Fn = std::remove_reference_t<F>;
    run_pre(pool, jobs, n_jobs, pre, pre_ctx,
            [](void* c, int tag, int64_t r0, int64_t r1, int tid) { (*static_cast<Fn*>(c))(tag, r0, r1, tid); },
            const_cast<void*>(static_cast<const void*>(&epi)));
}

// Single-thread worker (tests / reference comparisons): rows [r0, r1) of one job, all tokens.
void run_rows(const Job& j, int64_t r0, int64_t r1, const void* pf_next = nullptr);

}  // namespace tritfabric::trunk
