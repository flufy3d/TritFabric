// TritFabric — Gated DeltaNet (GDN) layer kernels, f32 state.
//
//   conv4 + SiLU   ggml_compute_forward_ssm_conv_f32 (float sum, k = 0..3) + ggml_vec_silu_f32
//   L2 norm        build_gdn_l2_norm: rms_norm(x, eps/n) * (1/sqrtf(n))
//   recurrence     ggml_compute_forward_gated_delta_net_one_chunk (non-KDA, K = 1):
//                    S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; o = (S^T q) / sqrt(d)
//                  with ggml_vec_dot_f32 / ggml_vec_mad_f32 / ggml_vec_scale_f32 arithmetic.
//                  The state is stored transposed exactly like ggml: s[j*128 + i] = S[i][j].
//                  v-head h reads q/k head (h % n_k_heads)  (ggml broadcast iq1 = iv1 % neq1).
//   gated norm     build_norm_gated: (rms_norm(o) * w) * sigmoid(z)
#include "simd_avx2.hpp"

#include "tritfabric/config.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tritfabric::kern {

void gdn_conv4_silu(const float* x, int64_t ldx, int T, float* state, const float* w, float* y, int C,
                    ThreadPool* pool) {
    constexpr int K = cfg::GDN_CONV;  // 4
    auto body = [&](int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
            const float w0 = w[c * K + 0], w1 = w[c * K + 1], w2 = w[c * K + 2], w3 = w[c * K + 3];
            // sliding window over [state(3) | x(T)] for this channel
            float h0 = state[0 * C + c], h1 = state[1 * C + c], h2 = state[2 * C + c];
            for (int t = 0; t < T; ++t) {
                const float xt = x[static_cast<int64_t>(t) * ldx + c];
                float sumf = 0.0f;
                sumf += h0 * w0;
                sumf += h1 * w1;
                sumf += h2 * w2;
                sumf += xt * w3;
                y[static_cast<int64_t>(t) * C + c] = sumf;
                h0 = h1;
                h1 = h2;
                h2 = xt;
            }
            state[0 * C + c] = h0;
            state[1 * C + c] = h1;
            state[2 * C + c] = h2;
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

void gdn_l2norm(float* x, int n, float eps) {
    const float nf = static_cast<float>(n);
    const float scale = rms_scale(x, n, eps / nf);
    for (int i = 0; i < n; ++i) x[i] = x[i] * scale;
    const float s2 = 1.0f / std::sqrt(nf);
    for (int i = 0; i < n; ++i) x[i] = x[i] * s2;
}

void gdn_recurrence_head(float* s, const float* q, const float* k, int64_t qk_ld, const float* v, int64_t v_ld,
                         const float* g, const float* beta, int64_t gb_ld, float* out, int64_t out_ld, int T) {
    constexpr int D = cfg::GDN_STATE;  // 128
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    alignas(32) float delta[D];
    for (int t = 0; t < T; ++t) {
        const float* q_d = q + t * qk_ld;
        const float* k_d = k + t * qk_ld;
        const float* v_d = v + t * v_ld;
        const float beta_val = beta[t * gb_ld];
        const float eg = std::exp(g[t * gb_ld]);

        // ggml_vec_scale_f32(S_v*S_v, s, expf(g))
        const __m256 vg = _mm256_set1_ps(eg);
        for (int i = 0; i < D * D; i += 8) _mm256_storeu_ps(s + i, _mm256_mul_ps(_mm256_loadu_ps(s + i), vg));

        for (int j = 0; j < D; ++j) {
            const float sum = dot_f32_ggml(D, s + j * D, k_d);
            delta[j] = (v_d[j] - sum) * beta_val;
        }
        for (int j = 0; j < D; ++j) {  // ggml_vec_mad_f32: s_j = fma(k, delta_j, s_j)
            float* sj = s + j * D;
            const __m256 vd = _mm256_set1_ps(delta[j]);
            for (int i = 0; i < D; i += 8)
                _mm256_storeu_ps(sj + i, _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i), vd, _mm256_loadu_ps(sj + i)));
        }
        float* o = out + t * out_ld;
        for (int j = 0; j < D; ++j) {
            const float sum = dot_f32_ggml(D, s + j * D, q_d);
            o[j] = sum * scale;
        }
    }
}

void gdn_gated_norm(const float* x, const float* z, const float* w, float* y, int n_heads, int head_dim, float eps) {
    for (int h = 0; h < n_heads; ++h) {
        const float* xh = x + h * head_dim;
        const float* zh = z + h * head_dim;
        float* yh = y + h * head_dim;
        const float scale = rms_scale(xh, head_dim, eps);
        for (int i = 0; i < head_dim; ++i) {
            const float normalized = (xh[i] * scale) * w[i];
            yh[i] = normalized * sigmoid_scalar(zh[i]);
        }
    }
}

}  // namespace tritfabric::kern
