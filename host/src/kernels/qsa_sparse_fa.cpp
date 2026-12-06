// TritFabric — QSA lightning indexer scoring, Top-K block selection with the
// incomplete tail, and Q8_0 sparse flash attention over a compact kv_rows list.
//
// Oracle equivalents (llama.cpp @ 104431274):
//   qsa_score_pools    ggml_compute_forward_lightning_indexer (K = dequantized pooled keys,
//                      weights = 1/sqrt(head_dim), visible-pool mask 0)
//   qsa_select_rows    ggml_compute_forward_top_k (std::partial_sort, data[a] > data[b])
//                      + ggml_compute_forward_top_k_mask (live pools' 4 cells + tail cells)
//   fa_q8_sparse_head  ggml_compute_forward_flash_attn_ext_f16_one_chunk with Q8_0 K/V:
//                      Q quantized to Q8_0, K.Q via ggml_vec_dot_q8_0_q8_0, online softmax
//                      in ascending cell order, V dequantized and accumulated with
//                      ggml_vec_mad_f32 (FMA). Masked (-inf) cells are skipped in ggml,
//                      so visiting only the kept rows in ascending order is identical.
#include "simd_avx2.hpp"

#include "tritfabric/kernels.hpp"

#include <algorithm>
#include <cmath>

namespace tritfabric::kern {

void qsa_score_pools(const float* q, int n_heads, int head_dim, const float* pooled, int nv, float w, float* score) {
    for (int p = 0; p < nv; ++p) {
        const float* k = pooled + static_cast<int64_t>(p) * head_dim;
        float sc = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            const float qk = dot_f32_ggml(head_dim, q + h * head_dim, k);
            sc += (qk > 0.0f ? qk : 0.0f) * w;
        }
        score[p] = sc + 0.0f;
    }
}

int qsa_select_rows(const float* score, int n_pool_pad, int n_top, int pos, int kpool, int32_t* idx, int32_t* rows_out) {
    for (int j = 0; j < n_pool_pad; ++j) idx[j] = j;
    std::partial_sort(idx, idx + n_top, idx + n_pool_pad, [score](int32_t a, int32_t b) { return score[a] > score[b]; });
    int n = 0;
    for (int j = 0; j < n_top; ++j) {
        const int32_t p = idx[j];
        if (!(score[p] > -INFINITY)) continue;
        for (int k = 0; k < kpool; ++k) rows_out[n++] = p * kpool + k;
    }
    const int n_tail = (pos + 1) % kpool;
    for (int k = 0; k < n_tail; ++k) rows_out[n++] = pos - k;
    std::sort(rows_out, rows_out + n);
    return n;
}

void fa_q8_sparse_head(const float* q, const BlockQ8_0* k_head, const BlockQ8_0* v_head, size_t cell_stride_blocks,
                       const int32_t* rows, int n_rows, float scale, float* out, int head_dim) {
    constexpr int kMaxD = 256;
    alignas(32) BlockQ8_0 qq[kMaxD / QK8_0];
    alignas(32) float vkq[kMaxD];
    alignas(32) float v32[kMaxD];
    const int D = head_dim;
    quantize_row_q8_0(q, qq, D);
    for (int i = 0; i < D; ++i) vkq[i] = 0.0f;

    float S = 0.0f;
    float M = -INFINITY;
    for (int r = 0; r < n_rows; ++r) {
        const size_t cell = static_cast<size_t>(rows[r]);
        const BlockQ8_0* kb = k_head + cell * cell_stride_blocks;
        float s = dot_q8_0_q8_0(D, kb, qq);
        s = s * scale;
        s += 0.0f;  // kept cell: mask value 0

        const float Mold = M;
        float ms = 1.0f;
        float vs = 1.0f;
        if (s > M) {
            M = s;
            ms = std::exp(Mold - M);
            const __m256 vm = _mm256_set1_ps(ms);
            for (int i = 0; i < D; i += 8) _mm256_storeu_ps(vkq + i, _mm256_mul_ps(_mm256_loadu_ps(vkq + i), vm));
        } else {
            vs = std::exp(s - M);
        }
        dequant_row_q8_0(v_head + cell * cell_stride_blocks, v32, D);
        const __m256 vv = _mm256_set1_ps(vs);
        for (int i = 0; i < D; i += 8)
            _mm256_storeu_ps(vkq + i, _mm256_fmadd_ps(_mm256_loadu_ps(v32 + i), vv, _mm256_loadu_ps(vkq + i)));
        S = S * ms + vs;
    }
    const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
    const __m256 vi = _mm256_set1_ps(S_inv);
    for (int i = 0; i < D; i += 8) _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(vkq + i), vi));
}

}  // namespace tritfabric::kern
