// TritFabric — normalized Sylvester fast Walsh-Hadamard transform.
//
// Mirrors ggml_compute_forward_fwht (ggml-cpu/ops.cpp): every element is first
// scaled by 1/sqrt(n), then log2(n) butterfly passes run with len = 1, 2, 4, ...
// Each butterfly is an exact (u+v, u-v) pair, so the pass order fully defines
// the rounding (GGML_F32_VEC_FMA(u, v, -1) == u - v exactly); any schedule that
// applies the same passes in the same order is bit-identical to ggml's.
//
// WP-1.3b fast path (n = 64, 128, 256, 512), two passes over L1-resident data:
//   pass 1: each 64-element chunk lives in 8 YMM registers: scale, the three
//           in-vector passes (len 1, 2, 4) as (x ^ signmask) + permute(x), which
//           computes u + v in the low lane of a pair and (-v) + u == u - v in the
//           high lane, then len 8, 16, 32 across the 8 registers;
//   pass 2: column j (one YMM from each chunk, 8j apart) runs len 64, 128, 256.
// No spills, 2 loads + 2 stores per vector, versus 9 passes (3 of them scalar) before.
//
// Used for: the routed-expert implicit Hadamard (block 512, prism.hadamard),
// the Q8_0 KV-cache attention rotation (K: block 256, V: block 64).
#include "simd_avx2.hpp"

#include "tritfabric/kernels.hpp"

#include <climits>
#include <cmath>

namespace tritfabric::kern {

namespace {

// passes len = 1, 2, 4 inside one vector of 8 consecutive elements
inline __m256 fwht8(__m256 x) {
    const __m256 m1 = _mm256_castsi256_ps(_mm256_setr_epi32(0, INT_MIN, 0, INT_MIN, 0, INT_MIN, 0, INT_MIN));
    const __m256 m2 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, INT_MIN, INT_MIN, 0, 0, INT_MIN, INT_MIN));
    const __m256 m4 = _mm256_castsi256_ps(_mm256_setr_epi32(0, 0, 0, 0, INT_MIN, INT_MIN, INT_MIN, INT_MIN));
    x = _mm256_add_ps(_mm256_xor_ps(x, m1), _mm256_permute_ps(x, 0xB1));            // len 1
    x = _mm256_add_ps(_mm256_xor_ps(x, m2), _mm256_permute_ps(x, 0x4E));            // len 2
    x = _mm256_add_ps(_mm256_xor_ps(x, m4), _mm256_permute2f128_ps(x, x, 0x01));    // len 4
    return x;
}

inline void bfly(__m256& u, __m256& v) {
    const __m256 s = _mm256_add_ps(u, v);
    v = _mm256_sub_ps(u, v);
    u = s;
}

// scale + passes len = 1 .. 32 of one 64-element chunk
inline void fwht64(float* x, __m256 vs) {
    __m256 v0 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 0), vs));
    __m256 v1 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 8), vs));
    __m256 v2 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 16), vs));
    __m256 v3 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 24), vs));
    __m256 v4 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 32), vs));
    __m256 v5 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 40), vs));
    __m256 v6 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 48), vs));
    __m256 v7 = fwht8(_mm256_mul_ps(_mm256_loadu_ps(x + 56), vs));
    bfly(v0, v1), bfly(v2, v3), bfly(v4, v5), bfly(v6, v7);  // len 8
    bfly(v0, v2), bfly(v1, v3), bfly(v4, v6), bfly(v5, v7);  // len 16
    bfly(v0, v4), bfly(v1, v5), bfly(v2, v6), bfly(v3, v7);  // len 32
    _mm256_storeu_ps(x + 0, v0);
    _mm256_storeu_ps(x + 8, v1);
    _mm256_storeu_ps(x + 16, v2);
    _mm256_storeu_ps(x + 24, v3);
    _mm256_storeu_ps(x + 32, v4);
    _mm256_storeu_ps(x + 40, v5);
    _mm256_storeu_ps(x + 48, v6);
    _mm256_storeu_ps(x + 56, v7);
}

// passes len = 64 .. 32 * m over the m = n / 64 chunks, column by column (8 floats wide)
template <int M>
inline void fwht_columns(float* x) {
    for (int j = 0; j < 64; j += 8) {
        __m256 w[M];
        for (int c = 0; c < M; ++c) w[c] = _mm256_loadu_ps(x + 64 * c + j);
        for (int c = 0; c < M; c += 2) bfly(w[c], w[c + 1]);  // len 64
        if constexpr (M >= 4)
            for (int c = 0; c < M; c += 4) bfly(w[c], w[c + 2]), bfly(w[c + 1], w[c + 3]);  // len 128
        if constexpr (M >= 8)
            for (int c = 0; c < 4; ++c) bfly(w[c], w[c + 4]);  // len 256
        for (int c = 0; c < M; ++c) _mm256_storeu_ps(x + 64 * c + j, w[c]);
    }
}

}  // namespace

void fwht_inplace_ref(float* x, int n) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(n));
    int j = 0;
    const __m256 vs = _mm256_set1_ps(scale);
    for (; j + 8 <= n; j += 8) _mm256_storeu_ps(x + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vs));
    for (; j < n; ++j) x[j] = x[j] * scale;

    // scalar passes (len < GGML_F32_EPR = 8)
    for (int len = 1; len < 8 && len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int k = 0; k < len; k++) {
                const float u = x[i + k];
                const float v = x[i + len + k];
                x[i + k] = u + v;
                x[i + len + k] = u - v;
            }
        }
    }
    // vector passes
    for (int len = 8; len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int k = 0; k < len; k += 8) {
                const __m256 u = _mm256_loadu_ps(x + i + k);
                const __m256 v = _mm256_loadu_ps(x + i + len + k);
                _mm256_storeu_ps(x + i + k, _mm256_add_ps(u, v));
                _mm256_storeu_ps(x + i + len + k, _mm256_sub_ps(u, v));
            }
        }
    }
}

void fwht_inplace(float* x, int n) {
    if (n != 64 && n != 128 && n != 256 && n != 512) {
        fwht_inplace_ref(x, n);
        return;
    }
    const __m256 vs = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(n)));
    for (int c = 0; c < n; c += 64) fwht64(x + c, vs);
    switch (n) {
        case 128: fwht_columns<2>(x); break;
        case 256: fwht_columns<4>(x); break;
        case 512: fwht_columns<8>(x); break;
        default: break;
    }
}

void fwht_rows(float* x, int64_t n_elems, int block) {
    for (int64_t off = 0; off + block <= n_elems; off += block) fwht_inplace(x + off, block);
}

}  // namespace tritfabric::kern
