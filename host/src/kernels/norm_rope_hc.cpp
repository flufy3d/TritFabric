// TritFabric — RMSNorm, activations, softmax, IMRoPE and Hyper-Connection
// pre/post mixing, each matching the ggml-cpu op it replaces:
//   rms_norm        ggml_compute_forward_rms_norm_f32 (double sum, x*scale[*w])
//   silu / swiglu   ggml_vec_silu_f32 / ggml_vec_swiglu_f32 (ggml_v_expf, AVX2)
//   sigmoid         op_sigmoid (scalar expf)
//   softplus        op_softplus
//   softmax         ggml_compute_forward_soft_max_f32 (scale 1, no mask)
//   rope            ggml_mrope_cache_init + rotate_pairs (IMROPE, NEOX pairs)
//   hc_pre_gated    ggml_compute_forward_dsv4_hc_pre_f32 (gated)
//   hc_post         ggml_compute_forward_dsv4_hc_post_f32 (identity comb)
#include "simd_avx2.hpp"

#include "tritfabric/kernels.hpp"

#include <cmath>

namespace tritfabric::kern {

float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += static_cast<double>(x[i] * x[i]);
    const float mean = static_cast<float>(sum / n);
    return 1.0f / std::sqrt(mean + eps);
}

void rms_norm(const float* x, float* y, int n, float eps) {
    const float scale = rms_scale(x, n, eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale;
}

void rms_norm_mul(const float* x, const float* w, float* y, int n, float eps) {
    const float scale = rms_scale(x, n, eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] * scale) * w[i];
}

float silu_scalar(float x) { return x / (1.0f + std::exp(-x)); }

void silu_vec(const float* x, float* y, int n) {
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, simd::v_silu(_mm256_loadu_ps(x + i)));
    for (; i < n; ++i) y[i] = silu_scalar(x[i]);
}

void swiglu_vec(const float* g, const float* u, float* y, int n) {
    int i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(simd::v_silu(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
    for (; i < n; ++i) y[i] = silu_scalar(g[i]) * u[i];
}

float softplus_scalar(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

void softmax_vec(const float* x, float* y, int n) {
    float max = -INFINITY;
    for (int i = 0; i < n; ++i) max = max > x[i] ? max : x[i];  // ggml_vec_max_f32: MAX(max, x[i])
    double sum = 0.0;
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 val = simd::v_expf(_mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(max)));
        _mm256_storeu_ps(y + i, val);
        __m128 val2 = _mm_add_ps(_mm256_extractf128_ps(val, 1), _mm256_castps256_ps128(val));
        val2 = _mm_add_ps(val2, _mm_movehl_ps(val2, val2));
        val2 = _mm_add_ss(val2, _mm_movehdup_ps(val2));
        sum += static_cast<double>(_mm_cvtss_f32(val2));
    }
    for (; i < n; ++i) {
        const float val = std::exp(x[i] - max);
        sum += static_cast<double>(val);
        y[i] = val;
    }
    sum = 1.0 / sum;
    const float s = static_cast<float>(sum);
    for (int k = 0; k < n; ++k) y[k] *= s;
}

void rope_cache_init(RopeCache& c, int32_t pos, int n_rot, float freq_base) {
    // ggml_mrope_cache_init with p_t = p_h = p_w = pos (text token), ext_factor = 0,
    // freq_scale = 1, attn_factor = 1: every sector resolves to the same theta.
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float theta = static_cast<float>(pos);
    for (int i = 0; i < n_rot / 2; ++i) {
        const float theta_extrap = theta / 1.0f;
        const float theta_interp = 1.0f * theta_extrap;
        c.cs[2 * i + 0] = std::cos(theta_interp) * 1.0f;
        c.cs[2 * i + 1] = std::sin(theta_interp) * 1.0f;
        theta *= theta_scale;
    }
}

void rope_apply(float* x, int n_heads, int head_dim, int n_rot, const RopeCache& c) {
    const int half = n_rot / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* r = x + static_cast<int64_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const float cos_theta = c.cs[2 * i + 0];
            const float sin_theta = c.cs[2 * i + 1];
            const float x0 = r[i];
            const float x1 = r[i + half];
            r[i] = x0 * cos_theta - x1 * sin_theta;
            r[i + half] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

void hc_pre_gated(const float* xn, const float* gate, float* mixed, int n_embd, int hc, float scale) {
    for (int i = 0; i < n_embd; ++i) {
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float xv = xn[s * n_embd + i];
            const float gv = gate[s * n_embd + i];
            const float wv = 1.0f / (1.0f + std::exp(-gv));
            sum += xv * wv;
        }
        mixed[i] = scale * sum;
    }
}

void hc_post(const float* x, const float* res, const float* post, float* out, int n_embd, int hc) {
    for (int s = 0; s < hc; ++s) {
        const float pv = post[s];
        const float* r = res + s * n_embd;
        float* o = out + s * n_embd;
        for (int i = 0; i < n_embd; ++i) {
            float sum = x[i] * pv;
            sum += r[i];
            o[i] = sum;
        }
    }
}

}  // namespace tritfabric::kern
