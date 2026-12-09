// TritFabric — WP-1.3c trunk JIT internals shared by bf16_jit.cpp, q4k_q6k_jit.cpp and
// trunk_jit.cpp (registry + public entry points). Private to host/src/xbyak.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "jit_common.hpp"
#include "tritfabric/xbyak_trunk.hpp"

namespace tritfabric::xjit::trunk::detail {

using ::tritfabric::xjit::detail::JitBase;

// JIT code pointer -> callable
template <class F>
F as_fn(const void* p) {
    return reinterpret_cast<F>(const_cast<void*>(p));
}

// gemv: void fn(const uint8_t* w, const void* act, float* y, int64_t n_tiles, const uint8_t* pf_next)
using GemvFn = void (*)(const uint8_t*, const void*, float*, int64_t, const uint8_t*);
// gemm (one row tile, a list of token groups of `toks` tokens each):
// void fn(const uint8_t* w_tile, const void* const* acts, float* const* ys, int64_t n_groups)
//   acts[g * toks + t] = activation row of token t of group g
//   ys[g * toks + t]   = output of that token at row 0 of the tile (rows are written contiguously)
using GemmFn = void (*)(const uint8_t*, const void* const*, float* const*, int64_t);

// Prefetch distance in whole tiles for a tile of `tile_bytes` bytes (0 = prefetch off).
inline int pf_tiles_for(const Options& o, int tile_bytes) {
    if (o.pf_bytes <= 0) return 0;
    const int t = (o.pf_bytes + tile_bytes / 2) / tile_bytes;
    return t < 1 ? 1 : t;
}

// ---- generators (bf16_jit.cpp) ----
std::unique_ptr<JitBase> make_gemv_bf16(int n_in, const Options& o);  // 2-row tiles, vec_dot_bf16
std::unique_ptr<JitBase> make_gemv_f32(int n_in, const Options& o);   // 2-row tiles, vec_dot_f32
std::unique_ptr<JitBase> make_gemm_fp(int n_in, bool bf16, int toks);  // 4 rows x toks (1..3), tinyBLAS
// k-blocked accumulate form: k loop over k_elems of row_elems-long rows, accumulators in memory
std::unique_ptr<JitBase> make_gemm_fp_kblock(int row_elems, int k_elems, bool bf16, int toks);
inline constexpr int kFpKBlock = 1024;  // k-block of wide BF16 / F32 rows in batched GEMMs

// ---- WP-3.3 tinyBLAS-order 2-row x toks-token BF16 / F32 GEMM (bf16_jit.cpp) ----
// void fn(const uint8_t* w, const float* act, float* y, int64_t n_pairs, float* acc, int64_t ldy_bytes)
// modes: kTbFull = zero accumulators -> k block -> hsum -> y; kTbFirst = zero -> acc; kTbMid = acc -> acc;
// kTbLast = acc -> hsum -> y (k-blocked rows: every lane's FMA chain continues exactly through `acc`)
enum TbMode : int { kTbFull = 0, kTbFirst = 1, kTbMid = 2, kTbLast = 3 };
inline constexpr int kTbToks = 6;  // tokens per register tile (2 rows x 6 tokens = 12 accumulators)
using GemmTbFn = void (*)(const uint8_t*, const float*, float*, int64_t, float*, int64_t);
// rb: weight row stride (bytes), as: activation token stride (bytes), ksteps: 8-element k steps per call
// unroll: k steps per loop iteration (a divisor of ksteps; == ksteps: straight-line code)
std::unique_ptr<JitBase> make_gemm_tb(bool bf16, int rb, int as, int ksteps, int toks, int mode, int unroll);

// ---- generators (q4k_q6k_jit.cpp) ----
std::unique_ptr<JitBase> make_gemv_q4k(int nb, const Options& o);      // 4-row tiles, repack gemv order
std::unique_ptr<JitBase> make_gemv_q6k(int nb, const Options& o);      // 4-row tiles, vec_dot_q6_K
std::unique_ptr<JitBase> make_gemm_q4k(int nb, bool gemm_order);       // 4 rows x 2 tokens
std::unique_ptr<JitBase> make_gemm_q6k(int nb, bool tiled);            // 4 rows x 2 tokens

}  // namespace tritfabric::xjit::trunk::detail
