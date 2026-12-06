// TritFabric — normalized Sylvester fast Walsh-Hadamard transform.
//
// Mirrors ggml_compute_forward_fwht (ggml-cpu/ops.cpp): every element is first
// scaled by 1/sqrtf(n), then log2(n) butterfly passes run with len = 1, 2, 4, ...
// Each butterfly is an exact (u+v, u-v) pair, so the pass order fully defines
// the rounding and the AVX2 passes below are bit-identical to ggml's
// (GGML_F32_VEC_FMA(u, v, -1) == u - v exactly).
//
// Used for: the routed-expert implicit Hadamard (block 512, prism.hadamard),
// the Q8_0 KV-cache attention rotation (K: block 256, V: block 64).
#include "simd_avx2.hpp"

#include "tritfabric/kernels.hpp"

#include <cmath>

namespace tritfabric::kern {

void fwht_inplace(float* x, int n) {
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

void fwht_rows(float* x, int64_t n_elems, int block) {
    for (int64_t off = 0; off + block <= n_elems; off += block) fwht_inplace(x + off, block);
}

}  // namespace tritfabric::kern
