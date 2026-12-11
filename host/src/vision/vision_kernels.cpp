// TritFabric — vision tower kernels. See tritfabric/vision_kernels.hpp for the numerical contract.
//
// Layout notes (performance only; every element keeps its one chain of operations):
//   * Q8_0 GEMM: the activation rows are walked in blocks that stay in L2 while the weight rows stream past
//     them; a 2 x 4 tile holds 8 accumulators. A GGUF Q8_0 block is 34 bytes, so half of the 256-bit loads
//     from the mapped weights would straddle a cache line: a weight pair is copied once per activation
//     block into an aligned L1 buffer (values and scales apart), and the activations are quantized into
//     the same split layout. The scale products d_w * d_x are multiplied out before the tile's loop, which
//     is then integer dot + convert + one FMA per element and block (llvm-mca: 16 cycles for the 8 dots).
//   * F16 GEMM: weight rows are 2 - 9 KiB and the activations up to 17 KiB per row, so the product is cut
//     along the row as well (256 values at a time). A 64 x 60 tile of outputs keeps its 8-lane accumulators
//     in memory between the cuts: the FMA chain of an element runs in the original order, only interleaved
//     with the chains of its neighbours. The cut of a weight pair is widened to f32 once per tile; the
//     micro-kernel runs 2 x 6 chains (12 accumulators cover the FMA latency on both ports).
//   * flash attention: each head's K tiles are transposed once per layer and shared by all query tiles.
#include "../kernels/simd_avx2.hpp"  // must precede other code: sets fp contract(off)

#include "tritfabric/vision_kernels.hpp"

#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tritfabric::vision::vk {

namespace {

using simd::hsum_float_8;

inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t f32_to_f16(float f) { return _cvtss_sh(f, 0); }

// (dot + bias) + residual, the two ggml_add nodes after a product
inline float epilogue(float dot, const float* bias, int64_t r, const float* res_row) {
    float v = dot;
    if (bias) v = v + bias[r];
    if (res_row) v = v + res_row[r];
    return v;
}

// ---------------------------------------------------------------------------------------------
// Q8_0 x Q8_0 tile: tinyBLAS_Q0_AVX element = hsum(acc), acc = fma(d_w * d_x, float(madd(1,
// maddubs(|w|, sign(x, w)))), acc) per block. prod[i * RN + j] holds the tile's scale products.
// ---------------------------------------------------------------------------------------------

// wq: RM rows of kMaxQ8Blocks aligned 32-value blocks; x: RN rows of nb aligned blocks
template <int RM, int RN>
inline void tile_q8(const int8_t* wqs, const int8_t* x, int64_t nb, const float (*prod)[kMaxQ8Blocks], float* out) {
    __m256 acc[RM][RN];
    for (int i = 0; i < RM; ++i)
        for (int j = 0; j < RN; ++j) acc[i][j] = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t b = 0; b < nb; ++b) {
        __m256i wq[RM], wa[RM];
        for (int i = 0; i < RM; ++i) {
            wq[i] = _mm256_load_si256(reinterpret_cast<const __m256i*>(wqs + (static_cast<int64_t>(i) * kMaxQ8Blocks + b) * QK8_0));
            wa[i] = _mm256_sign_epi8(wq[i], wq[i]);
        }
        for (int j = 0; j < RN; ++j) {
            const __m256i xq = _mm256_load_si256(reinterpret_cast<const __m256i*>(x + (j * nb + b) * QK8_0));
            for (int i = 0; i < RM; ++i) {
                const __m256 q = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, _mm256_maddubs_epi16(wa[i], _mm256_sign_epi8(xq, wq[i]))));
                acc[i][j] = _mm256_fmadd_ps(_mm256_broadcast_ss(&prod[i * RN + j][b]), q, acc[i][j]);
            }
        }
    }
    for (int i = 0; i < RM; ++i)
        for (int j = 0; j < RN; ++j) out[i * RN + j] = hsum_float_8(acc[i][j]);
}

// prod[i * RN + j][b] = wd[i][b] * xd[j][b]
template <int RM, int RN>
inline void scale_products(const float (*wd)[kMaxQ8Blocks], const float* xd, int64_t nb, float (*prod)[kMaxQ8Blocks]) {
    for (int i = 0; i < RM; ++i)
        for (int j = 0; j < RN; ++j) {
            const float* a = wd[i];
            const float* b = xd + j * nb;
            float* p = prod[i * RN + j];
            int64_t k = 0;
            for (; k + 8 <= nb; k += 8) _mm256_storeu_ps(p + k, _mm256_mul_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k)));
            for (; k < nb; ++k) p[k] = a[k] * b[k];
        }
}

template <int RM, int RN>
inline void run_q8(const int8_t* wqs, int64_t r, const float (*wd)[kMaxQ8Blocks], const int8_t* xq, const float* xd, int64_t j, int64_t nb,
                   const float* bias, const float* res, int64_t ld_res, float* y, int64_t ldy) {
    alignas(32) float prod[RM * RN][kMaxQ8Blocks];
    float out[RM * RN];
    scale_products<RM, RN>(wd, xd + j * nb, nb, prod);
    tile_q8<RM, RN>(wqs, xq + j * nb * QK8_0, nb, prod, out);
    for (int jj = 0; jj < RN; ++jj) {
        const float* rr = res ? res + (j + jj) * ld_res : nullptr;
        float* yr = y + (j + jj) * ldy;
        for (int ii = 0; ii < RM; ++ii) yr[r + ii] = epilogue(out[ii * RN + jj], bias, r + ii, rr);
    }
}

// ---------------------------------------------------------------------------------------------
// F32 x F32 cut of a tinyBLAS row product: continues the tile's accumulators over kc values.
// acc: [RM][RN] 8-lane accumulators, st floats apart along j (rows of the state tile along i).
// ---------------------------------------------------------------------------------------------

template <int RM, int RN>
inline void cut_f32(const float* a, int64_t lda, const float* b, int64_t ldb, int64_t kc, float* st, int64_t st_ld) {
    __m256 acc[RM][RN];
    for (int i = 0; i < RM; ++i)
        for (int j = 0; j < RN; ++j) acc[i][j] = _mm256_load_ps(st + i * st_ld + j * 8);
    for (int64_t l = 0; l < kc; l += 8) {
        __m256 av[RM];
        for (int i = 0; i < RM; ++i) av[i] = _mm256_loadu_ps(a + i * lda + l);
        for (int j = 0; j < RN; ++j) {
            const __m256 bv = _mm256_loadu_ps(b + j * ldb + l);
            for (int i = 0; i < RM; ++i) acc[i][j] = _mm256_fmadd_ps(av[i], bv, acc[i][j]);
        }
    }
    for (int i = 0; i < RM; ++i)
        for (int j = 0; j < RN; ++j) _mm256_store_ps(st + i * st_ld + j * 8, acc[i][j]);
}

constexpr int64_t kCutLen = 256;  // values of a row per cut
constexpr int kTileA = 64;        // F16 rows per tile
constexpr int kTileB = 60;        // f32 rows per tile (a multiple of the micro-kernel's 6)

struct AlignedFloats {
    float* p = nullptr;
    explicit AlignedFloats(size_t n) : p(static_cast<float*>(_mm_malloc(n * sizeof(float), 64))) {
        if (!p) throw std::bad_alloc();
    }
    ~AlignedFloats() { _mm_free(p); }
    AlignedFloats(const AlignedFloats&) = delete;
    AlignedFloats& operator=(const AlignedFloats&) = delete;
};

// dots of F16 rows a[i] (i in [i0, i1), lda values apart) with f32 rows b[j] (j in [0, n_b), ldb floats
// apart), k values each (a multiple of 8): emit(i, j, dot) once per pair.
template <class Emit>
void gemm_f16_f32(const uint16_t* a, int64_t lda, int64_t i0, int64_t i1, const float* b, int64_t ldb, int64_t n_b, int64_t k, Emit&& emit) {
    AlignedFloats state(static_cast<size_t>(kTileA) * kTileB * 8);
    AlignedFloats wide(2 * static_cast<size_t>(kCutLen));
    const int64_t st_ld = static_cast<int64_t>(kTileB) * 8;
    for (int64_t jb = 0; jb < n_b; jb += kTileB) {
        const int nj = static_cast<int>(std::min<int64_t>(kTileB, n_b - jb));
        for (int64_t ib = i0; ib < i1; ib += kTileA) {
            const int ni = static_cast<int>(std::min<int64_t>(kTileA, i1 - ib));
            std::memset(state.p, 0, static_cast<size_t>(ni) * static_cast<size_t>(st_ld) * sizeof(float));
            for (int64_t l0 = 0; l0 < k; l0 += kCutLen) {
                const int64_t kc = std::min(kCutLen, k - l0);
                const float* bc = b + jb * ldb + l0;
                int i = 0;
                for (; i + 2 <= ni; i += 2) {
                    for (int r = 0; r < 2; ++r) {
                        const uint16_t* src = a + (ib + i + r) * lda + l0;
                        for (int64_t l = 0; l < kc; l += 8)
                            _mm256_store_ps(wide.p + r * kCutLen + l, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + l))));
                    }
                    float* st = state.p + static_cast<int64_t>(i) * st_ld;
                    int j = 0;
                    for (; j + 6 <= nj; j += 6) cut_f32<2, 6>(wide.p, kCutLen, bc + j * ldb, ldb, kc, st + j * 8, st_ld);
                    for (; j + 2 <= nj; j += 2) cut_f32<2, 2>(wide.p, kCutLen, bc + j * ldb, ldb, kc, st + j * 8, st_ld);
                    for (; j < nj; ++j) cut_f32<2, 1>(wide.p, kCutLen, bc + j * ldb, ldb, kc, st + j * 8, st_ld);
                }
                for (; i < ni; ++i) {
                    const uint16_t* src = a + (ib + i) * lda + l0;
                    for (int64_t l = 0; l < kc; l += 8)
                        _mm256_store_ps(wide.p + l, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + l))));
                    float* st = state.p + static_cast<int64_t>(i) * st_ld;
                    int j = 0;
                    for (; j + 6 <= nj; j += 6) cut_f32<1, 6>(wide.p, kCutLen, bc + j * ldb, ldb, kc, st + j * 8, st_ld);
                    for (; j < nj; ++j) cut_f32<1, 1>(wide.p, kCutLen, bc + j * ldb, ldb, kc, st + j * 8, st_ld);
                }
            }
            for (int i = 0; i < ni; ++i)
                for (int j = 0; j < nj; ++j) emit(ib + i, jb + j, hsum_float_8(_mm256_load_ps(state.p + static_cast<int64_t>(i) * st_ld + j * 8)));
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// GEMM drivers
// ---------------------------------------------------------------------------------------------

void gemm_q8(const BlockQ8_0* w, int64_t r0, int64_t r1, const int8_t* xq, const float* xd, int64_t n_tok, int64_t nb,
             const float* bias, const float* res, int64_t ld_res, float* y, int64_t ldy) {
    if (nb <= 0 || nb > kMaxQ8Blocks) throw std::invalid_argument("vision gemm_q8: row length out of range");
    // activation block: ~144 KiB of quantized rows (L2), so the weights stream past it as few times as possible
    const int64_t xb = std::max<int64_t>(4, ((144 * 1024) / (nb * QK8_0)) & ~int64_t{3});
    // the weight pair in the tile's layout: aligned 32-value blocks, scales as f32
    AlignedBuf<int8_t> wq_buf(2 * static_cast<size_t>(kMaxQ8Blocks) * QK8_0);
    int8_t* wqs = wq_buf.data();
    alignas(32) float wd[2][kMaxQ8Blocks];
    const auto load_row = [&](int i, int64_t r) {
        const BlockQ8_0* src = w + r * nb;
        int8_t* dst = wqs + static_cast<int64_t>(i) * kMaxQ8Blocks * QK8_0;
        for (int64_t b = 0; b < nb; ++b) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + b * QK8_0), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src[b].qs)));
            wd[i][b] = f16_to_f32(src[b].d);
        }
    };
    for (int64_t jb = 0; jb < n_tok; jb += xb) {
        const int64_t je = std::min(n_tok, jb + xb);
        int64_t r = r0;
        for (; r + 2 <= r1; r += 2) {
            load_row(0, r);
            load_row(1, r + 1);
            int64_t j = jb;
            for (; j + 4 <= je; j += 4) run_q8<2, 4>(wqs, r, wd, xq, xd, j, nb, bias, res, ld_res, y, ldy);
            for (; j < je; ++j) run_q8<2, 1>(wqs, r, wd, xq, xd, j, nb, bias, res, ld_res, y, ldy);
        }
        for (; r < r1; ++r) {
            load_row(0, r);
            int64_t j = jb;
            for (; j + 4 <= je; j += 4) run_q8<1, 4>(wqs, r, wd, xq, xd, j, nb, bias, res, ld_res, y, ldy);
            for (; j < je; ++j) run_q8<1, 1>(wqs, r, wd, xq, xd, j, nb, bias, res, ld_res, y, ldy);
        }
    }
}

void quantize_row(const float* x, int64_t n_in, int8_t* q, float* d) {
    const int64_t nb = n_in / QK8_0;
    if (nb <= 0 || nb > kMaxQ8Blocks || n_in % QK8_0 != 0) throw std::invalid_argument("vision quantize_row: row length out of range");
    BlockQ8_0 tmp[kMaxQ8Blocks];
    kern::quantize_row_q8_0(x, tmp, n_in);
    for (int64_t b = 0; b < nb; ++b) {
        std::memcpy(q + b * QK8_0, tmp[b].qs, QK8_0);
        d[b] = f16_to_f32(tmp[b].d);
    }
}

void gemm_f16(const uint16_t* w, int64_t r0, int64_t r1, const float* x, int64_t ldx, int64_t n_tok, int64_t k, const float* bias,
              const float* res, int64_t ld_res, float* y, int64_t ldy) {
    if (k <= 0 || k % 8 != 0) throw std::invalid_argument("vision gemm_f16: the row length must be a multiple of 8");
    gemm_f16_f32(w, k, r0, r1, x, ldx, n_tok, k,
                 [&](int64_t r, int64_t t, float dot) { y[t * ldy + r] = epilogue(dot, bias, r, res ? res + t * ld_res : nullptr); });
}

void conv_patches(const uint16_t* cols, int64_t s0, int64_t s1, int64_t kdim, const float* kernel, int64_t n_out, float* h, int64_t ldh) {
    if (kdim <= 0 || kdim % 8 != 0) throw std::invalid_argument("vision conv_patches: the kernel size must be a multiple of 8");
    gemm_f16_f32(cols, kdim, s0, s1, kernel, kdim, n_out, kdim, [&](int64_t s, int64_t o, float dot) { h[s * ldh + o] = dot; });
}

void linear(const Linear& L, const float* x, int64_t ldx, int64_t n_tok, float* y, int64_t ldy, const float* res, int64_t ld_res,
            ThreadPool& pool, LinearScratch& s) {
    if (L.type == GgmlType::Q8_0) {
        const int64_t nb = L.n_in / QK8_0;
        s.q.resize(static_cast<size_t>(n_tok * L.n_in));
        s.d.resize(static_cast<size_t>(n_tok * nb));
        int8_t* xq = s.q.data();
        float* xd = s.d.data();
        pool.parallel_for(n_tok, [&](int64_t t0, int64_t t1, int) {
            for (int64_t t = t0; t < t1; ++t) quantize_row(x + t * ldx, L.n_in, xq + t * L.n_in, xd + t * nb);
        });
        const BlockQ8_0* w = static_cast<const BlockQ8_0*>(L.w);
        pool.parallel_for(L.n_out, [&](int64_t r0, int64_t r1, int) { gemm_q8(w, r0, r1, xq, xd, n_tok, nb, L.b, res, ld_res, y, ldy); });
    } else if (L.type == GgmlType::F16) {
        const uint16_t* w = static_cast<const uint16_t*>(L.w);
        pool.parallel_for(L.n_out, [&](int64_t r0, int64_t r1, int) { gemm_f16(w, r0, r1, x, ldx, n_tok, L.n_in, L.b, res, ld_res, y, ldy); });
    } else {
        throw std::invalid_argument("vision linear: unsupported weight type");
    }
}

// ---------------------------------------------------------------------------------------------
// Layer norm
// ---------------------------------------------------------------------------------------------

void layer_norm_row(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]);  // ggml_vec_sum_f32
    const float mean = static_cast<float>(sum) / static_cast<float>(n);

    double sq = 0.0;  // ggml_vec_cvar_f32
    int i = 0;
    const __m256 vmean = _mm256_set1_ps(mean);
    for (; i + 7 < n; i += 8) {
        __m256 val = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        _mm256_storeu_ps(y + i, val);
        val = _mm256_mul_ps(val, val);
        __m128 val2 = _mm_add_ps(_mm256_extractf128_ps(val, 1), _mm256_castps256_ps128(val));
        val2 = _mm_add_ps(val2, _mm_movehl_ps(val2, val2));
        val2 = _mm_add_ss(val2, _mm_movehdup_ps(val2));
        sq += static_cast<double>(_mm_cvtss_f32(val2));
    }
    for (; i < n; ++i) {
        float val = x[i] - mean;
        y[i] = val;
        val *= val;
        sq += static_cast<double>(val);
    }
    const float variance = static_cast<float>(sq / n);
    const float scale = 1.0f / std::sqrt(variance + eps);
    for (int k = 0; k < n; ++k) y[k] = ((y[k] * scale) * w[k]) + b[k];
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int64_t n_rows, int n, float eps, ThreadPool& pool) {
    pool.parallel_for(n_rows, [&](int64_t r0, int64_t r1, int) {
        for (int64_t r = r0; r < r1; ++r) layer_norm_row(x + r * n, w, b, y + r * n, n, eps);
    });
}

// ---------------------------------------------------------------------------------------------
// GELU
// ---------------------------------------------------------------------------------------------

std::vector<uint16_t> make_gelu_table() {
    constexpr float kCoefA = 0.044715f;
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
    std::vector<uint16_t> t(1 << 16);
    for (uint32_t i = 0; i < (1u << 16); ++i) {
        const float x = f16_to_f32(static_cast<uint16_t>(i));
        const float g = 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + kCoefA * x * x)));
        t[i] = f32_to_f16(g);
    }
    return t;
}

void gelu_row(float* v, int64_t n, const uint16_t* table) {
    int64_t i = 0;
    const __m256 lo = _mm256_set1_ps(-10.0f), hi = _mm256_set1_ps(10.0f);
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(v + i);
        alignas(16) uint16_t idx[8];
        _mm_store_si128(reinterpret_cast<__m128i*>(idx), _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        alignas(16) uint16_t val[8];
        for (int k = 0; k < 8; ++k) val[k] = table[idx[k]];
        __m256 y = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(val)));
        y = _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, hi, _CMP_GE_OQ));       // x >= 10: x
        y = _mm256_andnot_ps(_mm256_cmp_ps(x, lo, _CMP_LE_OQ), y);          // x <= -10: 0
        _mm256_storeu_ps(v + i, y);
    }
    for (; i < n; ++i) {
        const float f = v[i];
        if (f <= -10.0f) v[i] = 0.0f;
        else if (f >= 10.0f) v[i] = f;
        else v[i] = f16_to_f32(table[f32_to_f16(f)]);
    }
}

void gelu_rows(float* x, int64_t ld, int64_t n_rows, int64_t n, const uint16_t* table, ThreadPool& pool) {
    pool.parallel_for(n_rows, [&](int64_t r0, int64_t r1, int) {
        for (int64_t r = r0; r < r1; ++r) gelu_row(x + r * ld, n, table);
    });
}

// ---------------------------------------------------------------------------------------------
// 2-D RoPE: ggml_mrope_cache_init with independent sections [y, x, y, x] of d_head / 4 pairs over
// n_dims = d_head / 2 (pair s < d/4 turns by y * scale^s, pair s >= d/4 by x * scale^(s - d/4)),
// rotate_pairs with n_offset = d_head / 2.
// ---------------------------------------------------------------------------------------------

void rope_tables(const int32_t* py, const int32_t* px, int64_t n, int d_head, std::vector<float>& cs) {
    const int half = d_head / 2;
    const int sect = d_head / 4;
    const float theta_scale = std::pow(10000.0f, -2.0f / static_cast<float>(half));
    cs.resize(static_cast<size_t>(n) * static_cast<size_t>(d_head));
    for (int64_t p = 0; p < n; ++p) {
        float theta_t = static_cast<float>(py[p]);
        float theta_h = static_cast<float>(px[p]);
        float* c = cs.data() + p * d_head;
        for (int s = 0; s < half; ++s) {
            if (s == sect) theta_h = static_cast<float>(px[p]);
            const float theta = s < sect ? theta_t : theta_h;
            c[2 * s + 0] = std::cos(theta);
            c[2 * s + 1] = std::sin(theta);
            theta_t *= theta_scale;
            theta_h *= theta_scale;
        }
    }
}

void rope_row(float* r, int n_head, int d_head, const float* c) {
    const int half = d_head / 2;
    for (int h = 0; h < n_head; ++h, r += d_head) {
        for (int s = 0; s < half; ++s) {
            const float cos_theta = c[2 * s + 0];
            const float sin_theta = c[2 * s + 1];
            const float x0 = r[s];
            const float x1 = r[s + half];
            r[s] = x0 * cos_theta - x1 * sin_theta;
            r[s + half] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

void round_f16_row(float* x, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    for (; i < n; ++i) x[i] = f16_to_f32(f32_to_f16(x[i]));
}

// ---------------------------------------------------------------------------------------------
// Flash attention (ggml_compute_forward_flash_attn_ext_tiled, no mask). Per query row the K / V rows
// come in tiles of 64: scores by one FMA chain over the head dimension (simd_gemm), scaled; an online
// softmax (running max M; when the max grows the accumulator and S are rescaled by a scalar expf;
// ggml_v_expf weights; S summed through a double); V accumulated by one FMA chain over the tile's rows;
// at the end the accumulator times 1 / S.
// ---------------------------------------------------------------------------------------------

namespace {

// c[i][j .. j + 8 RN) = fma chain over kk of b[kk][j ..] * a[i][kk], continuing from c
template <int RM, int RN>
inline void acc_bloc(float* c, int64_t ldc, const float* a, int64_t lda, const float* b, int64_t ldb, int K) {
    __m256 acc[RM][RN];
    for (int i = 0; i < RM; ++i)
        for (int r = 0; r < RN; ++r) acc[i][r] = _mm256_loadu_ps(c + i * ldc + r * 8);
    for (int kk = 0; kk < K; ++kk) {
        __m256 bv[RN];
        for (int r = 0; r < RN; ++r) bv[r] = _mm256_loadu_ps(b + kk * ldb + r * 8);
        for (int i = 0; i < RM; ++i) {
            const __m256 p = _mm256_broadcast_ss(a + i * lda + kk);
            for (int r = 0; r < RN; ++r) acc[i][r] = _mm256_fmadd_ps(bv[r], p, acc[i][r]);
        }
    }
    for (int i = 0; i < RM; ++i)
        for (int r = 0; r < RN; ++r) _mm256_storeu_ps(c + i * ldc + r * 8, acc[i][r]);
}

// C[M x N] += A[M x K] * B[K x N], N a multiple of 8
void gemm_acc(float* c, int64_t ldc, const float* a, int64_t lda, const float* b, int64_t ldb, int M, int K, int N) {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        int j = 0;
        for (; j + 24 <= N; j += 24) acc_bloc<4, 3>(c + i * ldc + j, ldc, a + i * lda, lda, b + j, ldb, K);
        for (; j + 16 <= N; j += 16) acc_bloc<4, 2>(c + i * ldc + j, ldc, a + i * lda, lda, b + j, ldb, K);
        for (; j < N; j += 8) acc_bloc<4, 1>(c + i * ldc + j, ldc, a + i * lda, lda, b + j, ldb, K);
    }
    for (; i < M; ++i) {
        int j = 0;
        for (; j + 24 <= N; j += 24) acc_bloc<1, 3>(c + i * ldc + j, ldc, a + i * lda, lda, b + j, ldb, K);
        for (; j + 16 <= N; j += 16) acc_bloc<1, 2>(c + i * ldc + j, ldc, a + i * lda, lda, b + j, ldb, K);
        for (; j < N; j += 8) acc_bloc<1, 1>(c + i * ldc + j, ldc, a + i * lda, lda, b + j, ldb, K);
    }
}

constexpr int kFaQBlock = 4 * kFaTile;  // query rows a thread keeps in L2 while the K / V tiles stream past

// Query rows [q0, q0 + n_q) (n_q <= kFaQBlock) of one head; kt: the head's transposed K tiles,
// [tile][d_head][64]. The rows go through the K / V tiles in order, one 64-row query tile at a time per
// K / V tile (each row's sequence is the oracle's; rows never interact).
void fa_block(const float* q, const float* kt, const float* v, int64_t ld, float* out, int64_t ld_out, int64_t off, int64_t n_kv, int64_t q0,
              int n_q, int d_head, float scale, float* kq, float* acc) {
    float S[kFaQBlock], M[kFaQBlock];
    for (int i = 0; i < n_q; ++i) {
        S[i] = 0.0f;
        M[i] = -INFINITY;
    }
    std::memset(acc, 0, static_cast<size_t>(n_q) * static_cast<size_t>(d_head) * sizeof(float));
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256 ninf = _mm256_set1_ps(-INFINITY);
    for (int64_t ic = 0; ic < n_kv; ic += kFaTile, kt += static_cast<int64_t>(d_head) * kFaTile) {
        const int kv_tile = static_cast<int>(std::min<int64_t>(kFaTile, n_kv - ic));
        for (int t0 = 0; t0 < n_q; t0 += kFaTile) {
            const int nt = std::min(kFaTile, n_q - t0);
            std::memset(kq, 0, static_cast<size_t>(nt) * kFaTile * sizeof(float));
            gemm_acc(kq, kFaTile, q + (q0 + t0) * ld + off, ld, kt, kFaTile, nt, d_head, kFaTile);

            for (int tq = 0; tq < nt; ++tq) {
                float* row = kq + static_cast<size_t>(tq) * kFaTile;
                __m256 vm = ninf;
                for (int j = 0; j < kFaTile; j += 8) {
                    __m256 s = _mm256_mul_ps(_mm256_load_ps(row + j), vscale);
                    if (j + 8 > kv_tile) {  // columns past the last K row of a short tile score -inf
                        alignas(32) float t[8];
                        _mm256_store_ps(t, s);
                        for (int c = std::max(0, kv_tile - j); c < 8; ++c) t[c] = -INFINITY;
                        s = _mm256_load_ps(t);
                    }
                    _mm256_store_ps(row + j, s);
                    vm = _mm256_max_ps(vm, s);
                }
                __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(vm, 1), _mm256_castps256_ps128(vm));
                m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
                const float tile_max = _mm_cvtss_f32(m4);
                if (tile_max == -INFINITY) {
                    std::memset(row, 0, kFaTile * sizeof(float));
                    continue;
                }
                const float Mold = M[t0 + tq];
                const float Mnew = std::fmax(Mold, tile_max);
                if (Mnew > Mold) {
                    const float ms = std::exp(Mold - Mnew);
                    float* a = acc + static_cast<size_t>(t0 + tq) * d_head;
                    for (int j = 0; j < d_head; ++j) a[j] *= ms;
                    S[t0 + tq] *= ms;
                }
                M[t0 + tq] = Mnew;

                double sum = 0.0;
                const __m256 vmax = _mm256_set1_ps(Mnew);
                for (int j = 0; j < kFaTile; j += 8) {
                    const __m256 val = simd::v_expf(_mm256_sub_ps(_mm256_load_ps(row + j), vmax));
                    _mm256_store_ps(row + j, val);
                    sum += static_cast<double>(hsum_float_8(val));
                }
                S[t0 + tq] = static_cast<float>(static_cast<double>(S[t0 + tq]) + sum);
            }
            // the padded rows of a short last tile have weight exp(-inf) = 0: their FMAs add nothing
            gemm_acc(acc + static_cast<size_t>(t0) * d_head, d_head, kq, kFaTile, v + ic * ld + off, ld, nt, kv_tile, d_head);
        }
    }
    for (int tq = 0; tq < n_q; ++tq) {
        const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
        const float* a = acc + static_cast<size_t>(tq) * d_head;
        float* o = out + (q0 + tq) * ld_out + off;
        for (int j = 0; j < d_head; ++j) o[j] = a[j] * S_inv;
    }
}

}  // namespace

void flash_attention(const float* q, const float* k, const float* v, int64_t ld, float* out, int64_t ld_out, int64_t n, int n_head,
                     int d_head, float scale, ThreadPool& pool, FaScratch& s) {
    if (d_head % 8 != 0) throw std::invalid_argument("vision flash_attention: the head size must be a multiple of 8");
    const int64_t tiles = (n + kFaTile - 1) / kFaTile;
    const int64_t tile_floats = static_cast<int64_t>(d_head) * kFaTile;
    s.kt.resize(static_cast<size_t>(n_head * tiles * tile_floats));
    pool.parallel_for(static_cast<int64_t>(n_head) * tiles, [&](int64_t j0, int64_t j1, int) {
        for (int64_t j = j0; j < j1; ++j) {
            const int64_t h = j / tiles, ic = (j % tiles) * kFaTile;
            float* kt = s.kt.data() + j * tile_floats;
            const int kv_tile = static_cast<int>(std::min<int64_t>(kFaTile, n - ic));
            if (kv_tile < kFaTile) std::memset(kt, 0, static_cast<size_t>(tile_floats) * sizeof(float));
            for (int tk = 0; tk < kv_tile; ++tk) {
                const float* kr = k + (ic + tk) * ld + h * d_head;
                for (int dk = 0; dk < d_head; ++dk) kt[static_cast<int64_t>(dk) * kFaTile + tk] = kr[dk];
            }
        }
    });
    const int64_t blocks = (n + kFaQBlock - 1) / kFaQBlock;
    pool.parallel_for(static_cast<int64_t>(n_head) * blocks, [&](int64_t j0, int64_t j1, int) {
        AlignedBuf<float> scratch(static_cast<size_t>(kFaTile) * kFaTile + static_cast<size_t>(kFaQBlock) * d_head);
        float* kq = scratch.data();
        float* acc = kq + static_cast<size_t>(kFaTile) * kFaTile;
        for (int64_t j = j0; j < j1; ++j) {
            const int64_t h = j / blocks, q0 = (j % blocks) * kFaQBlock;
            fa_block(q, s.kt.data() + h * tiles * tile_floats, v, ld, out, ld_out, h * d_head, n, q0,
                     static_cast<int>(std::min<int64_t>(kFaQBlock, n - q0)), d_head, scale, kq, acc);
        }
    });
}

}  // namespace tritfabric::vision::vk
