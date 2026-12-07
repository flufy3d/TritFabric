// TritFabric — WP-1.3b Xbyak PTQ1_0 x Q8_0 microkernels for Haswell (AVX2/FMA/F16C).
//
// Numerical contract
// ------------------
// Every output is bit-identical to kern::dot_ptq1_0_q8_0 (== ggml_vec_dot_ptq1_0_q8_0, AVX2):
// per (row, token) the oracle keeps one 8-lane f32 accumulator; for each 32-wide Q8_0
// sub-block k (in order) lane L receives fma(float(P_kL), d_w * d_y[k], acc_L), where P_kL is
// the exact integer sum of (t - 1) * y over elements 32k + 4L .. 32k + 4L + 3, and the result
// is hsum_float_8(acc). The kernels below compute the same integers (any grouping of an exact
// integer sum is exact), feed every lane exactly the same FMA sequence and reproduce the
// hsum_float_8 addition order, so they match bit for bit (rel L2 == 0).
//
// Register tile (4 rows, one PTQ1_0 block of 128 weights = 26 trit bytes + fp16 scale per row)
// ------------------------------------------------------------------------------------------
// The 4 rows are interleaved per qword: A_lo = [a0[0:8] a1[0:8] | a2[0:8] a3[0:8]] (qs[0:8] of
// rows 0..3), A_hi (qs[8:16]), B (qs[16:24]) and H (qh, expanded). A whole source vector then
// needs ONE power of 3 per trit plane, so trit plane n+1 is 3 * plane n (two vpaddb, ports
// 1/5) instead of the oracle's per-lane vpmullw (port 0) + vpshufb (port 5) decode. In the
// signed "r" domain (r = q ^ 0x80) the trit is the sign of a dead zone: t - 1 = sign(r) if
// |r| > 42 else 0, applied to the activation with vpabsb + vpsubusb + 2 x vpsignb.
// The 16 trit vectors of a tile-block land in 4 accumulators P_j holding oracle lanes
// (2j, 2j+1) of the 4 rows; vector 4k + j carries sub-block k into P_j, so each P_j receives
// sub-blocks 0, 1, 2, 3 in order and every scale vector d_w * d_y[k] serves 4 FMAs.
//
// Kernels
// -------
//   gemv  (B = 1)      one pass: decode + dot, 4 rows per tile, software prefetch ahead.
//   gemm  (B >= 2)     per 4-row tile: decode once into an L1 scratch of 16 sign vectors per
//                      block, then stream token pairs (8 accumulators) over it — the decode is
//                      amortized over all tokens routed to the expert (expert-grouped batching).
// Activations are Q8_0 rows repacked as 32 int8 quants per block (64-byte lines never split an
// 8-byte group) plus one f32 scale per block (ActQ8). quantize_act produces them straight from
// f32 with exactly the arithmetic of kern::quantize_row_q8_0; act_pack converts existing Q8_0
// blocks. Blocks whose fp16 scale is 0 get zero quants and scale 1.0: their oracle contribution
// fma(P, d_w * 0, acc) == acc either way.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tritfabric/tensor_types.hpp"

namespace tritfabric::xjit {

inline constexpr int kTileRows = 4;          // rows per register tile
inline constexpr int kQ8PerBlock = QK_PTQ1_0 / QK8_0;  // 4 Q8_0 sub-blocks per PTQ1_0 block
inline constexpr size_t kScratchBlockBytes = 608;  // per PTQ1_0 block: 16 x 32 B signs + DW + M + E
inline constexpr int kGemmTokChunk = 32;     // gemm: tokens per pass (their activations stay in L2)

// One token's activation row as the kernels read it.
struct ActQ8 {
    const int8_t* qs = nullptr;  // n_in quants, 32 per Q8_0 block (zeroed where d == 0)
    const float* dy = nullptr;   // one f32 per block: fp16_to_fp32(d), 1.0f where d == 0
};
static_assert(sizeof(ActQ8) == 16, "the JIT token kernel indexes ActQ8 arrays with a 16-byte stride");

// x[0, n) (n % 32 == 0) -> packed quants + scales, bit-identical to kern::quantize_row_q8_0.
void quantize_act(const float* x, int64_t n, int8_t* qs, float* dy);
// Existing Q8_0 blocks -> packed form. Quants must lie in [-127, 127] (what quantize_row_q8_0
// produces; the kernels' vpsignb cannot negate -128).
void act_pack(const BlockQ8_0* q, int64_t n_blocks, int8_t* qs, float* dy);

// Kernel availability: nb = PTQ1_0 blocks per row (16 for K = 2048, 4 for K = 512).
bool supported(int nb);

// y[r] = W[r, :] . x for r in [0, n_rows), n_rows % 4 == 0; W rows contiguous (28 * nb bytes).
// pf_next: the row range the caller processes next (same nb); the software prefetch stream runs
// on into it, so consecutive calls do not start cold (nullptr: the rows right after this range).
void gemv(const void* w, int nb, int64_t n_rows, const ActQ8& x, float* y, const void* pf_next = nullptr);

// Multi-token: y[t][r] = W[r, :] . x[t] for r in [0, n_rows), t in [0, n_tok).
// scratch: gemm_scratch_bytes(nb) bytes, 64-byte aligned, private to the calling thread.
size_t gemm_scratch_bytes(int nb);
void gemm(const void* w, int nb, int64_t n_rows, int n_tok, const ActQ8* x, float* const* y, void* scratch);

// Variant switches (benchmarks / A-B tests). The default is the fastest measured variant.
// Defaults = best round-robin medians of test_ptq1_xbyak --sweep (cold 40-layer kernels, 6 threads).
struct Options {
    int  prefetch_tiles = 1;   // gemv: prefetch distance in K = 2048 tiles of 1792 B (0 = off);
                               //       K = 512 rows use the same byte distance (4 of their tiles)
    int  prefetch_hint = 1;    // 0 prefetcht0, 1 prefetcht1, 2 prefetcht2, 3 prefetchnta
    int  entry_prefetch = 1;   // gemv: request the first prefetch distance at kernel entry
    bool gemv_pipeline = true; // gemv: decode block i + 1 into an L1 slot while block i computes
    bool unpack_prefetch = true;  // gemm: the tile decode prefetches the next tile
    bool mant_madd = true;     // gemm: fold the weight scale mantissa into vpmaddwd (see ptq1_jit.cpp)
};
// Re-generates the kernels (not thread-safe: call before any kernel runs).
void set_options(const Options& o);
const Options& options();

// Generated machine code (llvm-mca / objdump). loop_* delimit the hot inner block loop.
struct CodeInfo {
    const char* name = nullptr;
    const uint8_t* code = nullptr;
    size_t size = 0;
    size_t loop_begin = 0;
    size_t loop_end = 0;
};
int code_count();
CodeInfo code_info(int i);

}  // namespace tritfabric::xjit
