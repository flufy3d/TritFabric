// TritFabric — WP-1.3c Xbyak trunk microkernels (BF16 / F32 / Q4_K / Q6_K) for Haswell.
//
// Numerical contract
// ------------------
// Every output is bit-identical to the WP-1.2 reference driver kern::matmul_rows() (which is
// itself bit-exact against the llama.cpp oracle) for the oracle kernel path selected by the
// ubatch size n_total:
//   BF16   n_total == 1 or n_out % 4 != 0: ggml_vec_dot_bf16 (4 accumulators over 32-wide steps,
//          mul then add, (c1 + c3) + (c2 + c4), hsum); else llamafile tinyBLAS (one 8-lane FMA
//          accumulator per output, k stepped by 8, hsum).
//   F32    the same split: ggml_vec_dot_f32 (4 FMA accumulators, hadd reduction) | tinyBLAS.
//   Q4_K   CPU_REPACK q4_K_8x8: the gemm order (one FMA per 64-wide sub-block pair) for global
//          tokens t < n_total - n_total % 4 when n_total > 3, the gemv order (one FMA per
//          256-block) otherwise; exact integer sums either way.
//   Q6_K   n_total >= 8: tiled K-quant GEMM (exact block integer, non-FMA epilogue);
//          else ggml_vec_dot_q6_K_q8_K (8 per-lane integer sums, per-lane FMA, hsum).
// Integer partial sums are exact, so any SIMD grouping of them is legal; every float operation
// is emitted in exactly the reference order (lane-wise vector ops replace scalar ones only where
// each lane carries one independent reference chain).
//
// Kernels
// -------
//   gemv_*  (B = 1)   register tiles of 4 rows (Q4_K, Q6_K) / 2 rows (BF16, F32: the oracle's
//                     four 8-lane chains per row need 4 accumulators, so 2 rows = 8 YMM) that
//                     share every activation load; a software prefetch stream runs ahead of the
//                     tile and continues into `pf_next` (the caller's next row range).
//   gemm_*  (B >= 2)  BF16 / F32: 4 rows x 3 tokens = 12 FMA accumulators (tinyBLAS order);
//                     Q4_K / Q6_K: 4 rows x 2 tokens, one lane per (row, token) for the float
//                     epilogue, the exact integer sums reduced by a vphaddd transpose tree.
// Activations: Q8_K blocks for Q4_K / Q6_K (quantize_q8_K, == kern::quantize_row_q8_K), bf16-rounded
// values stored as f32 for BF16 (bf16_act: natural order for tinyBLAS, "lane-paired" order for
// the B = 1 vec_dot kernel), the f32 input itself for F32.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tritfabric/kernels.hpp"
#include "tritfabric/tensor_types.hpp"

namespace tritfabric::xjit::trunk {

inline constexpr int kQkTileRows = 4;  // Q4_K / Q6_K tile height (gemv and gemm)
inline constexpr int kFpTileRows = 2;  // BF16 / F32 gemv tile height
inline constexpr int kFpGemmRows = 4;  // BF16 / F32 gemm tile height
inline constexpr int kFpGemmToks = 3;  // BF16 / F32 gemm tokens per tile

// ---- activation preparation (bit-exact with the reference quantizers) -----------------------
// == kern::quantize_row_q8_K (quantize_row_q8_K_ref) for every input, NaN / Inf included.
void quantize_q8_K(const float* x, int64_t n, kern::BlockQ8_K* y);
// ggml_cpu_fp32_to_bf16 rounding, result kept as f32 (bf16 << 16). lane_paired: every 16 values
// stored as [0..3, 8..11, 4..7, 12..15] (the B = 1 vec_dot_bf16 kernel's operand order).
void bf16_act(const float* x, int64_t n, float* y, bool lane_paired);

// ---- kernel availability ------------------------------------------------------------------
// The JIT kernels are generated per row length (n_in); supported() lists the shapes covered:
//   BF16 n_in % 32 == 0, F32 n_in % 32 == 0, Q4_K / Q6_K n_in % 256 == 0 (n_in <= 16384).
bool supported(GgmlType type, int64_t n_in);

// ---- B = 1 ----------------------------------------------------------------------------------
// y[r] = W[r, :] . x for r in [0, n_rows); W rows contiguous (row_bytes apart). Any n_rows >= 0
// (tails below the tile height run the reference arithmetic). pf_next: where the prefetch stream
// continues past the last row (nullptr: the bytes right after the range).
void gemv(GgmlType type, const void* w, int64_t n_in, int64_t n_rows, const void* act, float* y,
          const void* pf_next = nullptr);

// ---- B >= 2 ---------------------------------------------------------------------------------
// y[t * ldy + r] = W[r, :] . x_t for r in [0, n_rows), t in [0, n_tok), with the arithmetic of an
// n_total-token ubatch whose token 0 is global token t_off (Q4_K gemm/gemv split, Q6_K tiled
// threshold, BF16/F32 tinyBLAS when n_total >= 2 and n_out_full % 4 == 0). Activation rows are
// act_ld bytes apart (Q8_K blocks, bf16-as-f32 natural order, or f32).
// scratch: gemm_scratch_bytes() bytes, 64-byte aligned, private to the calling thread.
size_t gemm_scratch_bytes();
void gemm(GgmlType type, const void* w, int64_t n_in, int64_t n_rows, int64_t n_out_full, const void* act,
          size_t act_ld, int n_tok, int n_total, int t_off, float* y, int64_t ldy, void* scratch);

// Bytes per activation row in the format gemv / gemm expect for `type`.
size_t act_row_bytes(GgmlType type, int64_t n_in);

// ---- decode numerics for several tokens (WP-1.5 speculative verify) ------------------------
// y[t * ldy + r] = W[r, :] . x_t for r in [0, n_rows), t in [0, n_tok), with exactly gemv()'s
// arithmetic for every token (activations in gemv's format: Q8_K, lane-paired bf16-as-f32, f32;
// act_ld bytes apart), while the weights stream from memory once per call instead of once per
// token: Q4_K / Q6_K run gemm()'s gemv-order kernels (4 rows x 2 tokens; a 1-token ubatch never
// takes the repack-gemm or tiled path), BF16 / F32 a 1-row x 2-token vec_dot kernel (the row is
// re-read from L1 for further token pairs). A software prefetch stream runs one row group ahead
// and continues into pf_next (the caller's next range) like gemv's.
void gemv_multi(GgmlType type, const void* w, int64_t n_in, int64_t n_rows, const void* act, size_t act_ld, int n_tok,
                float* y, int64_t ldy, const void* pf_next = nullptr);

// ---- options (benchmarks / sweeps); defaults = best measured ------------------------------
struct Options {
    int pf_bytes = 4096;  // software prefetch distance ahead of the current tile (0 = off)
    int pf_hint = 1;      // 0 prefetcht0, 1 prefetcht1, 2 prefetcht2, 3 prefetchnta
    bool entry_prefetch = false;  // request the first pf_bytes at kernel entry
    bool kblock_wide = true;      // batched BF16 / F32 GEMMs of rows >= 4096 wide run in 1024-wide k-blocks
};
void set_options(const Options& o);  // re-generates the kernels (call before any kernel runs)
const Options& options();

// ---- generated code (llvm-mca / objdump) --------------------------------------------------
struct CodeInfo {
    const char* name = nullptr;
    const uint8_t* code = nullptr;
    size_t size = 0;
    size_t loop_begin = 0;  // hot inner loop [loop_begin, loop_end)
    size_t loop_end = 0;
};
// Generates (if needed) and lists every kernel for the Qwen4 trunk shapes.
int code_count();
CodeInfo code_info(int i);

}  // namespace tritfabric::xjit::trunk
