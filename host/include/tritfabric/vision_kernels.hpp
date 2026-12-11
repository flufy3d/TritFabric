// TritFabric — kernels of the vision tower (AVX2 / FMA / F16C), bit-faithful to the ggml-cpu operators the
// llama.cpp oracle's mtmd library runs for a qwen3vl_merger projector (flufy3d/llama.cpp @ 104431274, MSVC
// /O2 /arch:AVX2, LLAMAFILE on, flash attention on). Internal to tritfabric_vision; public only so that
// tests/test_vision.cpp can check every kernel against a plain scalar-order reference.
//
// Numerical contract (each output element is one fixed chain of operations; tiling, threading and the
// order in which elements are produced are free):
//   linear, Q8_0 weights   ggml_mul_mat converts the f32 activations to Q8_0 (quantize_row_q8_0), then
//                          llamafile tinyBLAS_Q0_AVX: acc = fma(d_w * d_x, float(int32 lane sums of the
//                          32 int8 products), acc) per 32-value block, hsum of the 8 lanes
//   linear, F16 weights    llamafile tinyBLAS<8, __m256, __m256, fp16, float, float>: acc = fma(w, x, acc)
//                          over 8-wide steps of the row (weights widened exactly), hsum
//   patch conv             ggml_conv_2d: im2col to F16, then the same tinyBLAS element with the F16
//                          columns as the first operand
//   bias / residual        ggml_add after the product: (dot + bias) + residual, fused into the epilogue
//   layer norm             ggml_compute_forward_norm_f32, then ggml_mul / ggml_add by weight and bias
//   GELU                   ggml_vec_gelu_f32 with GGML_GELU_FP16 (64 Ki-entry F16 table)
//   RoPE                   ggml_rope_multi, GGML_ROPE_TYPE_VISION
//   attention              ggml_cast of K / V to F16, ggml_compute_forward_flash_attn_ext_tiled (no mask)
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#include <immintrin.h>

#include "tritfabric/tensor_types.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::vision::vk {

inline constexpr int kFaTile = 64;         // GGML_FA_TILE_Q == GGML_FA_TILE_KV
inline constexpr int kMaxQ8Blocks = 256;   // longest Q8_0 row the block kernels take (8192 values)

// 64-byte aligned scratch storage (grow-only, contents are not kept across a resize). Every activation
// tensor of the tower lives in one: rows are a multiple of 32 bytes long, so no 256-bit load of the
// kernels straddles a cache line.
template <class T>
class AlignedBuf {
public:
    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { resize(n); }
    ~AlignedBuf() { _mm_free(p_); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    void resize(size_t n) {
        if (n <= cap_) {
            n_ = n;
            return;
        }
        _mm_free(p_);
        p_ = static_cast<T*>(_mm_malloc(n * sizeof(T), 64));
        if (!p_) {
            cap_ = n_ = 0;
            throw std::bad_alloc();
        }
        cap_ = n_ = n;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    size_t size() const { return n_; }
    T& operator[](size_t i) { return p_[i]; }
    const T& operator[](size_t i) const { return p_[i]; }

private:
    T* p_ = nullptr;
    size_t n_ = 0, cap_ = 0;
};

// ---- Linear layers -----------------------------------------------------------------------------
struct Linear {
    GgmlType type = GgmlType::F32;  // Q8_0 or F16
    const void* w = nullptr;        // n_out rows of n_in values
    int64_t n_in = 0, n_out = 0;
    const float* b = nullptr;       // n_out, or nullptr
};

// Activations quantized to Q8_0, the 32 values of a block and its scale kept apart (aligned loads).
struct LinearScratch {
    AlignedBuf<int8_t> q;  // n_tok rows of nb * 32 values
    AlignedBuf<float> d;   // n_tok rows of nb block scales, widened to f32
};
// One row (n_in values, a multiple of 32) through ggml's quantize_row_q8_0.
void quantize_row(const float* x, int64_t n_in, int8_t* q, float* d);

// y[t * ldy + r] = (W[r] . x[t] + b[r]) + res[t * ld_res + r] for n_tok rows of x (ldx floats apart).
// res == nullptr leaves the residual out; res may alias y (each element is read before it is written).
void linear(const Linear& L, const float* x, int64_t ldx, int64_t n_tok, float* y, int64_t ldy, const float* res, int64_t ld_res,
            ThreadPool& pool, LinearScratch& s);

// Row-range workers (single thread): output rows [r0, r1) for every activation row.
// xq: n_tok rows of nb * 32 quantized values (32-byte aligned); xd: the blocks' scales as f32 (n_tok rows
// of nb floats).
void gemm_q8(const BlockQ8_0* w, int64_t r0, int64_t r1, const int8_t* xq, const float* xd, int64_t n_tok, int64_t nb,
             const float* bias, const float* res, int64_t ld_res, float* y, int64_t ldy);
void gemm_f16(const uint16_t* w, int64_t r0, int64_t r1, const float* x, int64_t ldx, int64_t n_tok, int64_t k, const float* bias,
              const float* res, int64_t ld_res, float* y, int64_t ldy);
// Patch conv: h[s * ldh + o] = cols[s] . kernel[o] for patches [s0, s1); cols are F16 rows of kdim
// values, kernel n_out f32 rows of kdim values.
void conv_patches(const uint16_t* cols, int64_t s0, int64_t s1, int64_t kdim, const float* kernel, int64_t n_out, float* h, int64_t ldh);

// ---- Element-wise ----------------------------------------------------------------------------------
// y = ((x - mean) * 1 / sqrt(var + eps)) * w + b for one row of n values
void layer_norm_row(const float* x, const float* w, const float* b, float* y, int n, float eps);
void layer_norm(const float* x, const float* w, const float* b, float* y, int64_t n_rows, int n, float eps, ThreadPool& pool);
std::vector<uint16_t> make_gelu_table();
void gelu_row(float* x, int64_t n, const uint16_t* table);
void gelu_rows(float* x, int64_t ld, int64_t n_rows, int64_t n, const uint16_t* table, ThreadPool& pool);

// ---- Attention -----------------------------------------------------------------------------------------
// cs: per patch d_head floats, (cos, sin) of each of its d_head / 2 rotated pairs
void rope_tables(const int32_t* py, const int32_t* px, int64_t n, int d_head, std::vector<float>& cs);
// rotates every head of one row in place (element s pairs with s + d_head / 2)
void rope_row(float* r, int n_head, int d_head, const float* cs);
// F32 -> F16 -> F32 in place
void round_f16_row(float* x, int64_t n);

struct FaScratch {
    AlignedBuf<float> kt;  // every head's K tiles, transposed: [n_head][tiles][d_head][64]
};
// out[s * ld_out + h * d_head + i] for n rows and n_head heads. q / k / v: rows `ld` floats apart (k and v
// already rounded to F16 values), each head's d_head floats side by side.
void flash_attention(const float* q, const float* k, const float* v, int64_t ld, float* out, int64_t ld_out, int64_t n, int n_head,
                     int d_head, float scale, ThreadPool& pool, FaScratch& s);

}  // namespace tritfabric::vision::vk
