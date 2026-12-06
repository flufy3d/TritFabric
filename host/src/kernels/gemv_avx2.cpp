// TritFabric — WP-1.2 quantizers, dequantizers, dot products and matmul driver.
//
// Each dot product is a line-by-line port of the ggml-cpu AVX2 kernel the
// oracle runs (arch/x86/quants.c, vec.cpp, llamafile/sgemm.cpp @ 104431274),
// so the integer partial sums land in the same lanes and the float reduction
// rounds identically. The *_x4 variants process four activation rows per
// weight row with exactly the per-row arithmetic of the single version.
#include "simd_avx2.hpp"  // must precede other code: sets fp contract(off)

#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace tritfabric::kern {

using simd::hsum_float_8;
using simd::mul_sum_i8_pairs_float;

// ---------------------------------------------------------------------------
// Scalar conversions
// ---------------------------------------------------------------------------

float fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }
uint16_t fp32_to_fp16(float f) { return _cvtss_sh(f, 0); }

uint16_t fp32_to_bf16(float s) {
    uint32_t u;
    std::memcpy(&u, &s, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64);  // quiet NaN
    return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// ---------------------------------------------------------------------------
// Activation quantizers
// ---------------------------------------------------------------------------

// ggml-cpu arch/x86/quants.c quantize_row_q8_0, AVX2 branch.
void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t k) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        const __m256 signBit = _mm256_set1_ps(-0.0f);
        __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float maxScalar = _mm_cvtss_f32(max4);

        const float d = maxScalar / 127.f;
        y[i].d = fp32_to_fp16(d);
        const float id = (maxScalar != 0.0f) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_mul_ps(v0, mul);
        v1 = _mm256_mul_ps(v1, mul);
        v2 = _mm256_mul_ps(v2, mul);
        v3 = _mm256_mul_ps(v3, mul);

        v0 = _mm256_round_ps(v0, _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(v1, _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(v2, _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(v3, _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[i].qs), i0);
    }
}

static inline int nearest_int(float fval) {
    const float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// ggml-quants.c quantize_row_q8_K_ref (the x86 quantize_row_q8_K forwards to it).
void quantize_row_q8_K(const float* x, BlockQ8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        float max = 0;
        float amax = 0;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) {
                amax = ax;
                max = x[j];
            }
        }
        if (!amax) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < QK_K; ++j) {
            const int v = nearest_int(iscale * x[j]);
            y[i].qs[j] = static_cast<int8_t>(std::min(127, v));
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = static_cast<int16_t>(sum);
        }
        y[i].d = 1 / iscale;
        x += QK_K;
    }
}

void convert_row_bf16(const float* x, uint16_t* y, int64_t k) {
    for (int64_t i = 0; i < k; ++i) y[i] = fp32_to_bf16(x[i]);
}

// ---------------------------------------------------------------------------
// Row dequantizers (ggml-quants.c reference)
// ---------------------------------------------------------------------------

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

void dequant_row_q4_K(const BlockQ4_K* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* q = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequant_row_q6_K(const BlockQ6_K* x, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_row_q5_0(const BlockQ5_0* x, float* y, int64_t k) {
    constexpr int qk = QK5_0;
    const int64_t nb = k / qk;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        uint32_t qh;
        std::memcpy(&qh, x[i].qh, sizeof(qh));
        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
            const uint8_t xh_1 = static_cast<uint8_t>(((qh >> (j + 12))) & 0x10);
            const int32_t x0 = ((x[i].qs[j] & 0x0F) | xh_0) - 16;
            const int32_t x1 = ((x[i].qs[j] >> 4) | xh_1) - 16;
            y[i * qk + j + 0] = static_cast<float>(x0) * d;
            y[i * qk + j + qk / 2] = static_cast<float>(x1) * d;
        }
    }
}

void dequant_row_q8_0(const BlockQ8_0* x, float* y, int64_t k) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_0; ++j) y[i * QK8_0 + j] = static_cast<float>(x[i].qs[j]) * d;
    }
}

void dequant_row_ptq1_0(const BlockPTQ1_0* x, float* y, int64_t k) {
    static constexpr size_t stages[3] = {32, 16, 8};
    static constexpr uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    const int64_t nb = k / QK_PTQ1_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = stages[s];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t q = static_cast<uint8_t>(x[i].qs[j + m] * pow3[n]);
                        const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
                        *y++ = static_cast<float>(xi - 1) * d;
                    }
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t q = static_cast<uint8_t>(x[i].qh[h] * pow3[n]);
                const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
                *y++ = static_cast<float>(xi - 1) * d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Q8_0 x Q8_0 (flash-attention K.Q)
// ---------------------------------------------------------------------------

float dot_q8_0_q8_0(int n, const BlockQ8_0* x, const BlockQ8_0* y) {
    const int nb = n / QK8_0;
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(fp16_to_fp32(x[ib].d) * fp16_to_fp32(y[ib].d));
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[ib].qs));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib].qs));
        const __m256 q = mul_sum_i8_pairs_float(qx, qy);
        acc = _mm256_fmadd_ps(d, q, acc);
    }
    return hsum_float_8(acc);
}

// ---------------------------------------------------------------------------
// Q4_K x Q8_K
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kmask1 = 0x3f3f3f3f;
constexpr uint32_t kmask2 = 0x0f0f0f0f;
constexpr uint32_t kmask3 = 0x03030303;

alignas(32) constexpr uint8_t k_shuffle_k4[256] = {
    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
    4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
    6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
    8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
    12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
    14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
inline __m256i get_scale_shuffle_k4(int i) {
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(k_shuffle_k4) + i);
}

alignas(16) constexpr uint8_t k_shuffle_q6[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
    14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
inline __m128i get_scale_shuffle(int i) {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(k_shuffle_q6) + i);
}

// NT activation rows against one Q4_K weight row; per row identical to ggml_vec_dot_q4_K_q8_K.
template <int NT>
inline void q4_K_dot_n(int n, const BlockQ4_K* x, const BlockQ8_K* const* ys, float* out) {
    const int nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    uint32_t utmp[4];
    for (int i = 0; i < nb; ++i) {
        const float xd = fp16_to_fp32(x[i].d);
        const float xdmin = fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]),
                          static_cast<int>(utmp[0])));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_K& y = ys[t][i];
            const float dmin = -y.d * xdmin;
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            sumi[t] = _mm256_setzero_si256();
        }

        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = ys[t][i].qs + 64 * j;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
                __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
                p16l = _mm256_madd_epi16(scale_l, p16l);
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 32));
                __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
                p16h = _mm256_madd_epi16(scale_h, p16h);
                const __m256i sumj = _mm256_add_epi32(p16l, p16h);
                sumi[t] = _mm256_add_epi32(sumi[t], sumj);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ys[t][i].d * xd;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 am = acc_m[t];
        am = _mm_add_ps(am, _mm_movehl_ps(am, am));
        am = _mm_add_ss(am, _mm_movehdup_ps(am));
        out[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(am);
    }
}

// NT activation rows against one Q6_K weight row; per row identical to ggml_vec_dot_q6_K_q8_K.
template <int NT>
inline void q6_K_dot_n(int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, float* out) {
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float xd = fp16_to_fp32(x[i].d);
        const uint8_t* q4 = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);

        __m256i sumi[NT];
        __m256i q8sclsub[NT];
        for (int t = 0; t < NT; ++t) {
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[t][i].bsums));
            q8sclsub[t] = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            sumi[t] = _mm256_setzero_si256();
        }

        int is = 0;
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i sc0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;

            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = ys[t][i].qs + 128 * j;
                const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
                const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 32));
                const __m256i q8_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 64));
                const __m256i q8_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 96));

                __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
                __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
                __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
                __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

                p16_0 = _mm256_madd_epi16(sc0, p16_0);
                p16_1 = _mm256_madd_epi16(sc1, p16_1);
                p16_2 = _mm256_madd_epi16(sc2, p16_2);
                p16_3 = _mm256_madd_epi16(sc3, p16_3);

                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16_0, p16_1));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16_2, p16_3));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ys[t][i].d * xd;
            const __m256i s = _mm256_sub_epi32(sumi[t], q8sclsub[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(s), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

// exact horizontal int32 sum (hsum_i32_8 in arch/x86/quants.c)
inline int hsum_i32_8(__m256i a) {
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    const __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64 = _mm_add_epi32(hi64, sum128);
    const __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

// Q6_K in the ggml-cpu "tiled" K-quant GEMM order (tiled/tiled-kernel.cpp, AVX2,
// SUBBLK=16, BIAS=32, ACTBIAS), taken by mul_mat when src1 has >= 8 rows and the
// weight is not repacked. Per 256-block the exact integer S_b is formed, then
//   res = d_w * float(S_b);  acc = fma(res, D_b, acc)
template <int NT>
inline void q6_K_tiled_n(int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, float* out) {
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float xd = fp16_to_fp32(x[i].d);
        const uint8_t* q4 = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);

        __m256i sumi[NT];
        __m256i q8sclsub[NT];
        for (int t = 0; t < NT; ++t) {
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[t][i].bsums));
            q8sclsub[t] = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            sumi[t] = _mm256_setzero_si256();
        }
        int is = 0;
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            qh += 32;
            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);
            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
            const __m256i sc0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = ys[t][i].qs + 128 * j;
                const __m256i p16_0 = _mm256_madd_epi16(sc0, _mm256_maddubs_epi16(q4_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8))));
                const __m256i p16_1 = _mm256_madd_epi16(sc1, _mm256_maddubs_epi16(q4_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 32))));
                const __m256i p16_2 = _mm256_madd_epi16(sc2, _mm256_maddubs_epi16(q4_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 64))));
                const __m256i p16_3 = _mm256_madd_epi16(sc3, _mm256_maddubs_epi16(q4_3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 96))));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16_0, p16_1));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16_2, p16_3));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const int32_t S = hsum_i32_8(_mm256_sub_epi32(sumi[t], q8sclsub[t]));  // exact block integer
            const float res = xd * static_cast<float>(S);
            // tiled-kernel.cpp does not include ggml-cpu-impl.h, so MSVC (which never defines
            // __FMA__ itself) compiles the non-FMA epilogue: buf + res*D, two roundings
            const float p = res * ys[t][i].d;
            acc[t] = acc[t] + p;
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t];
}

// ---- PTQ1_0 x Q8_0 ----------------------------------------------------------

inline __m256i ptq1_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16(static_cast<short>(0xFF00))), c);
    return _mm256_or_si256(lo, hi);
}
inline __m256i ptq1_trit(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8(static_cast<char>(0x80)));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8(static_cast<char>(85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8(static_cast<char>(170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(m1, m2));
}
inline __m256i ptq1_dot(__m256i t, __m256i y) {
    const __m256i s16 =
        _mm256_sub_epi16(_mm256_maddubs_epi16(t, y), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}

template <int NT>
inline void ptq1_dot_n(int n, const BlockPTQ1_0* x, const BlockQ8_0* const* ys, float* out) {
    const int nb = n / QK_PTQ1_0;
    const __m256i c0 = _mm256_setr_epi16(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i c1 = _mm256_setr_epi16(9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27);
    const __m256i c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 1, 1, 3, 3, 3, 3);
    const __m256i c3 = _mm256_setr_epi16(9, 9, 9, 9, 27, 27, 27, 27, 81, 81, 81, 81, 1, 3, 9, 27);
    const __m256i sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
    const __m256i sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                                         4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(&x[i]);
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 12));
        const __m256i aa = _mm256_broadcastsi128_si256(a);
        const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), sh2);
        const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), sh3);
        const __m256i t0 = ptq1_trit(ptq1_mul_u8(aa, c0));
        const __m256i t1 = ptq1_trit(ptq1_mul_u8(aa, c1));
        const __m256i t2 = ptq1_trit(ptq1_mul_u8(ab, c2));
        const __m256i t3 = ptq1_trit(ptq1_mul_u8(bb, c3));
        const float d0 = fp16_to_fp32(x[i].d);
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_0* yb = ys[t] + 4 * i;
            const __m256i p0 = ptq1_dot(t0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb[0].qs)));
            const __m256i p1 = ptq1_dot(t1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb[1].qs)));
            const __m256i p2 = ptq1_dot(t2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb[2].qs)));
            const __m256i p3 = ptq1_dot(t3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb[3].qs)));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0 * fp16_to_fp32(yb[0].d)), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d0 * fp16_to_fp32(yb[1].d)), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(d0 * fp16_to_fp32(yb[2].d)), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(d0 * fp16_to_fp32(yb[3].d)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

// ---- BF16 / F32 in llamafile tinyBLAS (AVX2, FMA) order --------------------
// One 8-lane accumulator per output, k stepped by 8 with FMA, then hsum.

template <int NT>
inline void bf16_dot_n(int n, const uint16_t* w, const uint16_t* const* as, float* out) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int l = 0;
    for (; l + 8 <= n; l += 8) {
        const __m256 wv = simd::load_bf16x8(w + l);
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(wv, simd::load_bf16x8(as[t] + l), acc[t]);
    }
    if (l < n) {  // load_partial: zero-padded remainder (never hit by Qwen4 shapes)
        alignas(32) uint16_t wb[8] = {}, ab[8] = {};
        std::memcpy(wb, w + l, static_cast<size_t>(n - l) * 2);
        const __m256 wv = simd::load_bf16x8(wb);
        for (int t = 0; t < NT; ++t) {
            std::memset(ab, 0, sizeof(ab));
            std::memcpy(ab, as[t] + l, static_cast<size_t>(n - l) * 2);
            acc[t] = _mm256_fmadd_ps(wv, simd::load_bf16x8(ab), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

template <int NT>
inline void f32_dot_n(int n, const float* w, const float* const* as, float* out) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int l = 0;
    for (; l + 8 <= n; l += 8) {
        const __m256 wv = _mm256_loadu_ps(w + l);
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(as[t] + l), acc[t]);
    }
    if (l < n) {
        alignas(32) float wb[8] = {}, ab[8] = {};
        std::memcpy(wb, w + l, static_cast<size_t>(n - l) * 4);
        const __m256 wv = _mm256_loadu_ps(wb);
        for (int t = 0; t < NT; ++t) {
            std::memset(ab, 0, sizeof(ab));
            std::memcpy(ab, as[t] + l, static_cast<size_t>(n - l) * 4);
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ab), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

// ---- Q4_K in CPU_REPACK (block_q4_Kx8) order -------------------------------
// On AVX2 the oracle repacks every Q4_K matmul weight (ne[1] % 8 == 0) and runs
// ggml_gemm_q4_K_8x8_q8_K on the first n - n%4 activation rows (n > 3) and
// ggml_gemv_q4_K_8x8_q8_K on the rest (arch/x86/repack.cpp). Per output both keep
// exact integer sums and differ only in where they convert to float:
//   gemv: per super-block   acc  = fma(float(sum_j sc_j*dot_j), d*D, acc)
//                           accm = fma(float(sum_j m_j*bsum_j), dmin*D, accm)
//   gemm: per 64-wide sb    the same with the two sub-blocks of that sb
// and the result is acc - accm.

template <int NT>
inline void q4_K_repack_n(int n, const BlockQ4_K* x, const BlockQ8_K* const* ys, const bool* gemm, float* out) {
    const int nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    float acc[NT], accm[NT];
    for (int t = 0; t < NT; ++t) acc[t] = accm[t] = 0.0f;
    uint32_t utmp[4];
    for (int i = 0; i < nb; ++i) {
        const float xd = fp16_to_fp32(x[i].d);
        const float xdmin = fp16_to_fp32(x[i].dmin);

        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]),
                          static_cast<int>(utmp[0])));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        int32_t isb[NT][4];
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
            q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = ys[t][i].qs + 64 * j;
                const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
                const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + 32));
                const __m256i p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                const __m256i p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                isb[t][j] = hsum_i32_8(_mm256_add_epi32(p16l, p16h));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const BlockQ8_K& y = ys[t][i];
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums));
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            alignas(16) int32_t msb[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(msb), _mm_madd_epi16(mins, q8s));
            const float dd = xd * y.d;
            const float dm = xdmin * y.d;
            if (gemm[t]) {
                for (int sb = 0; sb < 4; ++sb) {
                    acc[t] = std::fma(static_cast<float>(isb[t][sb]), dd, acc[t]);
                    accm[t] = std::fma(static_cast<float>(msb[sb]), dm, accm[t]);
                }
            } else {
                const int32_t I = isb[t][0] + isb[t][1] + isb[t][2] + isb[t][3];
                const int32_t M = msb[0] + msb[1] + msb[2] + msb[3];
                acc[t] = std::fma(static_cast<float>(I), dd, acc[t]);
                accm[t] = std::fma(static_cast<float>(M), dm, accm[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = acc[t] - accm[t];
}

// ggml_vec_dot_bf16, AVX2 branch (single activation row: llamafile sgemm is skipped
// for n < 2): 4 accumulators over 32-wide steps, mul then add, double tail.
inline float bf16_vecdot(int n, const uint16_t* x, const uint16_t* y) {
    __m256 c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps(), c4 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        c1 = _mm256_add_ps(_mm256_mul_ps(simd::load_bf16x8(x + i), simd::load_bf16x8(y + i)), c1);
        c2 = _mm256_add_ps(_mm256_mul_ps(simd::load_bf16x8(x + i + 8), simd::load_bf16x8(y + i + 8)), c2);
        c3 = _mm256_add_ps(_mm256_mul_ps(simd::load_bf16x8(x + i + 16), simd::load_bf16x8(y + i + 16)), c3);
        c4 = _mm256_add_ps(_mm256_mul_ps(simd::load_bf16x8(x + i + 24), simd::load_bf16x8(y + i + 24)), c4);
    }
    c1 = _mm256_add_ps(_mm256_add_ps(c1, c3), _mm256_add_ps(c2, c4));
    __m128 g = _mm_add_ps(_mm256_extractf128_ps(c1, 1), _mm256_castps256_ps128(c1));
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    double sumf = static_cast<double>(_mm_cvtss_f32(g));
    for (; i < n; ++i) sumf += static_cast<double>(bf16_to_fp32(x[i]) * bf16_to_fp32(y[i]));
    return static_cast<float>(sumf);
}

}  // namespace

float dot_q4_K_q8_K(int n, const BlockQ4_K* x, const BlockQ8_K* y) {
    float r;
    q4_K_dot_n<1>(n, x, &y, &r);
    return r;
}
float dot_q6_K_q8_K(int n, const BlockQ6_K* x, const BlockQ8_K* y) {
    float r;
    q6_K_dot_n<1>(n, x, &y, &r);
    return r;
}
float dot_ptq1_0_q8_0(int n, const BlockPTQ1_0* x, const BlockQ8_0* y) {
    float r;
    ptq1_dot_n<1>(n, x, &y, &r);
    return r;
}
float dot_bf16_tinyblas(int n, const uint16_t* w, const uint16_t* a) {
    float r;
    bf16_dot_n<1>(n, w, &a, &r);
    return r;
}
float dot_f32_tinyblas(int n, const float* w, const float* a) {
    float r;
    f32_dot_n<1>(n, w, &a, &r);
    return r;
}

// ggml_vec_dot_f32, AVX2 branch: GGML_F32_STEP=32, 4 accumulators, GGML_F32x8_REDUCE.
float dot_f32_ggml(int n, const float* x, const float* y) {
    const int np = n & ~31;
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < np; i += 32) {
        for (int j = 0; j < 4; j++) {
            const __m256 ax = _mm256_loadu_ps(x + i + j * 8);
            const __m256 ay = _mm256_loadu_ps(y + i + j * 8);
            sum[j] = _mm256_fmadd_ps(ax, ay, sum[j]);
        }
    }
    sum[0] = _mm256_add_ps(sum[0], sum[2]);
    sum[1] = _mm256_add_ps(sum[1], sum[3]);
    sum[0] = _mm256_add_ps(sum[0], sum[1]);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(sum[0]), _mm256_extractf128_ps(sum[0], 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    float sumf = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
    for (int i = np; i < n; ++i) sumf += x[i] * y[i];
    return sumf;
}

// ---------------------------------------------------------------------------
// Matmul driver
// ---------------------------------------------------------------------------

WeightRef weight_ref(const TensorView& t) {
    WeightRef w;
    w.type = t.type;
    w.data = t.data;
    w.n_in = t.ne[0];
    w.n_out = t.n_dims >= 2 ? t.ne[1] : 1;
    w.row_bytes = static_cast<size_t>(t.ne[0] / ggml_type_block_size(t.type) * ggml_type_byte_size(t.type));
    return w;
}

WeightRef expert_ref(const TensorView& t, int expert) {
    WeightRef w = weight_ref(t);
    w.data = static_cast<const uint8_t*>(t.data) + static_cast<size_t>(expert) * w.row_bytes * static_cast<size_t>(t.ne[1]);
    return w;
}

size_t act_row_bytes(GgmlType wt, int64_t n_in) {
    switch (wt) {
        case GgmlType::Q4_K:
        case GgmlType::Q6_K:
            return static_cast<size_t>(n_in / QK_K) * sizeof(BlockQ8_K);
        case GgmlType::Q8_0:
        case GgmlType::Q5_0:
        case GgmlType::PTQ1_0:
            return static_cast<size_t>(n_in / QK8_0) * sizeof(BlockQ8_0);
        case GgmlType::BF16:
            return static_cast<size_t>(n_in) * 2;
        case GgmlType::F32:
            return static_cast<size_t>(n_in) * 4;
        default:
            std::fprintf(stderr, "kern::act_row_bytes: unsupported weight type %s\n", ggml_type_name(wt));
            std::abort();
    }
}

static void quantize_one(GgmlType wt, const float* x, int64_t n_in, uint8_t* dst) {
    switch (wt) {
        case GgmlType::Q4_K:
        case GgmlType::Q6_K:
            quantize_row_q8_K(x, reinterpret_cast<BlockQ8_K*>(dst), n_in);
            break;
        case GgmlType::Q8_0:
        case GgmlType::Q5_0:
        case GgmlType::PTQ1_0:
            quantize_row_q8_0(x, reinterpret_cast<BlockQ8_0*>(dst), n_in);
            break;
        case GgmlType::BF16:
            convert_row_bf16(x, reinterpret_cast<uint16_t*>(dst), n_in);
            break;
        case GgmlType::F32:
            std::memcpy(dst, x, static_cast<size_t>(n_in) * 4);
            break;
        default:
            std::abort();
    }
}

const void* quantize_acts(GgmlType wt, const float* x, int64_t ldx, int64_t n_in, int n_tok, uint8_t* dst,
                          ThreadPool* pool) {
    const size_t rb = act_row_bytes(wt, n_in);
    if (pool && n_tok >= 8) {
        pool->parallel_for(n_tok, [&](int64_t b, int64_t e, int) {
            for (int64_t t = b; t < e; ++t) quantize_one(wt, x + t * ldx, n_in, dst + static_cast<size_t>(t) * rb);
        });
    } else {
        for (int t = 0; t < n_tok; ++t) quantize_one(wt, x + t * ldx, n_in, dst + static_cast<size_t>(t) * rb);
    }
    return dst;
}

namespace {

constexpr int kTokTile = 64;  // activation rows kept hot in L2 per weight sweep

// k4(n, row, ys[4], t, out[4]) / k1(n, row, ys[1], t, out[1]); t = local index of ys[0]
template <class XB, class YB, class Kern4, class Kern1>
inline void rows_driver(const WeightRef& w, const uint8_t* xq, size_t xrb, int n_tok, int64_t r0, int64_t r1,
                        float* y, int64_t ldy, Kern4&& k4, Kern1&& k1) {
    const int n = static_cast<int>(w.n_in);
    const uint8_t* base = static_cast<const uint8_t*>(w.data);
    for (int t0 = 0; t0 < n_tok; t0 += kTokTile) {
        const int t1 = std::min(n_tok, t0 + kTokTile);
        for (int64_t r = r0; r < r1; ++r) {
            const XB* xr = reinterpret_cast<const XB*>(base + static_cast<size_t>(r) * w.row_bytes);
            int t = t0;
            for (; t + 4 <= t1; t += 4) {
                const YB* ys[4];
                for (int k = 0; k < 4; ++k) ys[k] = reinterpret_cast<const YB*>(xq + static_cast<size_t>(t + k) * xrb);
                float out[4];
                k4(n, xr, ys, t, out);
                for (int k = 0; k < 4; ++k) y[static_cast<int64_t>(t + k) * ldy + r] = out[k];
            }
            for (; t < t1; ++t) {
                const YB* ys[1] = {reinterpret_cast<const YB*>(xq + static_cast<size_t>(t) * xrb)};
                float out[1];
                k1(n, xr, ys, t, out);
                y[static_cast<int64_t>(t) * ldy + r] = out[0];
            }
        }
    }
}

// Gathered variant: activation row t at xs[t], output row t at yo[t] (+ r).
template <class XB, class YB, class Kern4, class Kern1>
inline void rows_driver_g(const WeightRef& w, const void* const* xs, float* const* yo, int n_tok, int64_t r0, int64_t r1,
                          Kern4&& k4, Kern1&& k1) {
    const int n = static_cast<int>(w.n_in);
    const uint8_t* base = static_cast<const uint8_t*>(w.data);
    for (int t0 = 0; t0 < n_tok; t0 += kTokTile) {
        const int t1 = std::min(n_tok, t0 + kTokTile);
        for (int64_t r = r0; r < r1; ++r) {
            const XB* xr = reinterpret_cast<const XB*>(base + static_cast<size_t>(r) * w.row_bytes);
            int t = t0;
            for (; t + 4 <= t1; t += 4) {
                const YB* ys[4];
                for (int k = 0; k < 4; ++k) ys[k] = static_cast<const YB*>(xs[t + k]);
                float out[4];
                k4(n, xr, ys, out);
                for (int k = 0; k < 4; ++k) yo[t + k][r] = out[k];
            }
            for (; t < t1; ++t) {
                const YB* ys[1] = {static_cast<const YB*>(xs[t])};
                float out[1];
                k1(n, xr, ys, out);
                yo[t][r] = out[0];
            }
        }
    }
}

}  // namespace

void matmul_rows(const WeightRef& w, const void* xq_v, int n_tok, int64_t r0, int64_t r1, float* y, int64_t ldy,
                 int n_total, int t_off) {
    const uint8_t* xq = static_cast<const uint8_t*>(xq_v);
    const size_t xrb = act_row_bytes(w.type, w.n_in);
    if (n_total <= 0) n_total = n_tok;
    switch (w.type) {
        case GgmlType::Q4_K: {
            const int gemm_end = n_total > 3 ? n_total - n_total % 4 : 0;
            const auto is_gemm = [gemm_end, t_off](int t) { return t_off + t < gemm_end; };
            rows_driver<BlockQ4_K, BlockQ8_K>(
                w, xq, xrb, n_tok, r0, r1, y, ldy,
                [&](int n, const BlockQ4_K* x, const BlockQ8_K* const* ys, int t, float* o) {
                    const bool g[4] = {is_gemm(t), is_gemm(t + 1), is_gemm(t + 2), is_gemm(t + 3)};
                    q4_K_repack_n<4>(n, x, ys, g, o);
                },
                [&](int n, const BlockQ4_K* x, const BlockQ8_K* const* ys, int t, float* o) {
                    const bool g[1] = {is_gemm(t)};
                    q4_K_repack_n<1>(n, x, ys, g, o);
                });
            break;
        }
        case GgmlType::Q6_K:
            if (n_total >= 8) {  // ggml_compute_forward_mul_mat_tiled (batch floor 8)
                rows_driver<BlockQ6_K, BlockQ8_K>(
                    w, xq, xrb, n_tok, r0, r1, y, ldy,
                    [](int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, int, float* o) { q6_K_tiled_n<4>(n, x, ys, o); },
                    [](int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, int, float* o) { q6_K_tiled_n<1>(n, x, ys, o); });
            } else {  // ggml_vec_dot_q6_K_q8_K
                rows_driver<BlockQ6_K, BlockQ8_K>(
                    w, xq, xrb, n_tok, r0, r1, y, ldy,
                    [](int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, int, float* o) { q6_K_dot_n<4>(n, x, ys, o); },
                    [](int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, int, float* o) { q6_K_dot_n<1>(n, x, ys, o); });
            }
            break;
        case GgmlType::PTQ1_0:
            rows_driver<BlockPTQ1_0, BlockQ8_0>(
                w, xq, xrb, n_tok, r0, r1, y, ldy,
                [](int n, const BlockPTQ1_0* x, const BlockQ8_0* const* ys, int, float* o) { ptq1_dot_n<4>(n, x, ys, o); },
                [](int n, const BlockPTQ1_0* x, const BlockQ8_0* const* ys, int, float* o) { ptq1_dot_n<1>(n, x, ys, o); });
            break;
        case GgmlType::BF16:
            if (n_total >= 2 && w.n_out % 4 == 0) {  // llamafile tinyBLAS (prompt processing only)
                rows_driver<uint16_t, uint16_t>(
                    w, xq, xrb, n_tok, r0, r1, y, ldy,
                    [](int n, const uint16_t* x, const uint16_t* const* ys, int, float* o) { bf16_dot_n<4>(n, x, ys, o); },
                    [](int n, const uint16_t* x, const uint16_t* const* ys, int, float* o) { bf16_dot_n<1>(n, x, ys, o); });
            } else {  // ggml_vec_dot_bf16
                rows_driver<uint16_t, uint16_t>(
                    w, xq, xrb, n_tok, r0, r1, y, ldy,
                    [](int n, const uint16_t* x, const uint16_t* const* ys, int, float* o) {
                        for (int k = 0; k < 4; ++k) o[k] = bf16_vecdot(n, x, ys[k]);
                    },
                    [](int n, const uint16_t* x, const uint16_t* const* ys, int, float* o) { o[0] = bf16_vecdot(n, x, ys[0]); });
            }
            break;
        case GgmlType::F32:
            if (n_total >= 2 && w.n_out % 4 == 0) {  // llamafile tinyBLAS
                rows_driver<float, float>(
                    w, xq, xrb, n_tok, r0, r1, y, ldy,
                    [](int n, const float* x, const float* const* ys, int, float* o) { f32_dot_n<4>(n, x, ys, o); },
                    [](int n, const float* x, const float* const* ys, int, float* o) { f32_dot_n<1>(n, x, ys, o); });
            } else {  // ggml_vec_dot_f32
                rows_driver<float, float>(
                    w, xq, xrb, n_tok, r0, r1, y, ldy,
                    [](int n, const float* x, const float* const* ys, int, float* o) {
                        for (int k = 0; k < 4; ++k) o[k] = dot_f32_ggml(n, x, ys[k]);
                    },
                    [](int n, const float* x, const float* const* ys, int, float* o) { o[0] = dot_f32_ggml(n, x, ys[0]); });
            }
            break;
        default:
            std::fprintf(stderr, "kern::matmul_rows: unsupported weight type %s\n", ggml_type_name(w.type));
            std::abort();
    }
}

void matmul_rows_gather(const WeightRef& w, const void* const* xq, float* const* y, int n_tok, int64_t r0, int64_t r1) {
    switch (w.type) {
        case GgmlType::PTQ1_0:  // mul_mat_id: plain ggml_vec_dot_ptq1_0_q8_0 per (row, token)
            rows_driver_g<BlockPTQ1_0, BlockQ8_0>(
                w, xq, y, n_tok, r0, r1,
                [](int n, const BlockPTQ1_0* x, const BlockQ8_0* const* ys, float* o) { ptq1_dot_n<4>(n, x, ys, o); },
                [](int n, const BlockPTQ1_0* x, const BlockQ8_0* const* ys, float* o) { ptq1_dot_n<1>(n, x, ys, o); });
            break;
        case GgmlType::Q6_K:
            rows_driver_g<BlockQ6_K, BlockQ8_K>(
                w, xq, y, n_tok, r0, r1,
                [](int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, float* o) { q6_K_dot_n<4>(n, x, ys, o); },
                [](int n, const BlockQ6_K* x, const BlockQ8_K* const* ys, float* o) { q6_K_dot_n<1>(n, x, ys, o); });
            break;
        default:
            std::fprintf(stderr, "kern::matmul_rows_gather: unsupported weight type %s\n", ggml_type_name(w.type));
            std::abort();
    }
}

void matmul_preq(const WeightRef& w, const void* xq, int n_tok, float* y, int64_t ldy, ThreadPool* pool) {
    if (!pool || pool->n_threads() == 1) {
        matmul_rows(w, xq, n_tok, 0, w.n_out, y, ldy, n_tok, 0);
        return;
    }
    const int nth = pool->n_threads();
    if (w.n_out < 8 * nth && n_tok >= nth) {
        // few rows, many tokens: split the activation rows (token index kept global)
        const size_t xrb = act_row_bytes(w.type, w.n_in);
        pool->parallel_for(n_tok, [&](int64_t b, int64_t e, int) {
            if (b < e)
                matmul_rows(w, static_cast<const uint8_t*>(xq) + static_cast<size_t>(b) * xrb, static_cast<int>(e - b), 0,
                            w.n_out, y + b * ldy, ldy, n_tok, static_cast<int>(b));
        });
        return;
    }
    pool->parallel_for(w.n_out, [&](int64_t b, int64_t e, int) {
        if (b < e) matmul_rows(w, xq, n_tok, b, e, y, ldy, n_tok, 0);
    });
}

void matmul(const WeightRef& w, const float* x, int64_t ldx, int n_tok, float* y, int64_t ldy, KernelCtx& ctx) {
    const size_t need = act_scratch_bytes(w.type, w.n_in, n_tok);
    if (need > ctx.scratch_bytes) {
        std::fprintf(stderr, "kern::matmul: scratch too small (%zu > %zu)\n", need, ctx.scratch_bytes);
        std::abort();
    }
    const void* xq = quantize_acts(w.type, x, ldx, w.n_in, n_tok, ctx.scratch, ctx.pool);
    matmul_preq(w, xq, n_tok, y, ldy, ctx.pool);
}


}  // namespace tritfabric::kern
