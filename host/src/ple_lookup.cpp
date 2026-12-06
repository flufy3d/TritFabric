// TritFabric — Qwen4 PLE (per-layer n-gram hash embedding) helpers.
//
// Exact replica of llm_graph_input_qwen4exp_ple::set_input + build_inp_ple +
// the dilated depthwise conv in build_ple (src/models/qwen4exp.cpp @ 104431274):
//   ctx = [t, t-1, t-2]; an EOS (or a missing predecessor) at or before slot s
//   replaces slots s.. with EOS; the token's own EOS does not cut its context.
//   mixed_n = (ctx0*m0) ^ ... ^ (ctx_{n-1}*m_{n-1})   (uint64 wrap-around)
//   row[h]  = mixed_n % vocab[h] + offset[h]          (h = (n-2)*8 + g)
// The 16 Q5_0 rows (128 each) are gathered head-major: emb[h*128 + d].
#include "kernels/simd_avx2.hpp"

#include "tritfabric/config.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

#include <cmath>

namespace tritfabric::kern {

void ple_hash_rows(int32_t tok, int32_t prev1, int32_t prev2, int32_t* rows16) {
    constexpr int64_t eos = cfg::PLE_EOS_TOKEN;
    int64_t ctx[cfg::PLE_NGRAM];
    ctx[0] = tok;
    const int32_t prev[2] = {prev1, prev2};  // s = 1 -> one back, s = 2 -> two back
    bool cut = false;
    for (int s = 1; s < cfg::PLE_NGRAM; ++s) {
        const int32_t t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= cfg::PLE_NGRAM; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg::PLE_LAYER_MULTIPLIERS[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg::PLE_LAYER_MULTIPLIERS[static_cast<size_t>(j)];
        const int base = (n - 2) * cfg::PLE_HEADS_PER_NGRAM;
        for (int g = 0; g < cfg::PLE_HEADS_PER_NGRAM; ++g) {
            const size_t h = static_cast<size_t>(base + g);
            rows16[h] = static_cast<int32_t>(mixed % cfg::PLE_HEAD_VOCAB_SIZES[h] + cfg::PLE_HEAD_OFFSETS[h]);
        }
    }
}

void ple_gather_rows(const TensorView& table, const int32_t* rows16, float* emb) {
    constexpr int64_t D = cfg::PLE_HEAD_DIM;
    const size_t row_bytes = static_cast<size_t>(D / QK5_0) * sizeof(BlockQ5_0);
    const uint8_t* base = static_cast<const uint8_t*>(table.data);
    for (int h = 0; h < cfg::PLE_N_HEADS; ++h) {
        const auto* row = reinterpret_cast<const BlockQ5_0*>(base + static_cast<size_t>(rows16[h]) * row_bytes);
        dequant_row_q5_0(row, emb + h * D, D);
    }
}

// out[c, t] = sum_k w[c][k] * x[c, t - (3-k)*3], computed as ggml does: im2col (f32),
// src1 converted to BF16 (vec_dot_type), ggml_vec_dot_bf16 tail loop (double sum),
// because the one-row BF16 weight misses tinyBLAS (m % 4 != 0).
void ple_dilated_conv_silu(const float* x, int T, float* hist, const uint16_t* w, float* y, int C, ThreadPool* pool) {
    constexpr int K = cfg::PLE_CONV;            // 4
    constexpr int DIL = cfg::PLE_NGRAM;         // 3
    constexpr int H = (K - 1) * DIL;            // 9
    auto body = [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
            float wf[K];
            for (int k = 0; k < K; ++k) wf[k] = bf16_to_fp32(w[c * K + k]);
            auto padded = [&](int idx) -> float {
                return idx < H ? hist[static_cast<int64_t>(idx) * C + c] : x[static_cast<int64_t>(idx - H) * C + c];
            };
            for (int t = 0; t < T; ++t) {
                double sumf = 0.0;
                for (int k = 0; k < K; ++k) {
                    const float a = bf16_to_fp32(fp32_to_bf16(padded(t + k * DIL)));
                    sumf += static_cast<double>(wf[k] * a);
                }
                y[static_cast<int64_t>(t) * C + c] = static_cast<float>(sumf);
            }
            // new history = last H entries of [hist | x]
            for (int j = 0; j < H; ++j) hist[static_cast<int64_t>(j) * C + c] = padded(T + j);
        }
    };
    if (pool) {
        pool->parallel_for(C, [&](int64_t b, int64_t e, int) { body(b, e); });
        pool->parallel_for(T, [&](int64_t b, int64_t e, int) {
            for (int64_t t = b; t < e; ++t) silu_vec(y + t * C, y + t * C, C);
        });
    } else {
        body(0, C);
        for (int t = 0; t < T; ++t) silu_vec(y + static_cast<int64_t>(t) * C, y + static_cast<int64_t>(t) * C, C);
    }
}

}  // namespace tritfabric::kern
