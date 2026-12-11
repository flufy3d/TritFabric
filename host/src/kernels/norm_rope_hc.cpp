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

#include <algorithm>
#include <cmath>
#include <memory>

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

void mul_sigmoid_vec(float* x, const float* gate, int n, bool fast_math) {
    int i = 0;
    if (fast_math) {
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const __m256 gv = _mm256_loadu_ps(gate + i);
            const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, simd::v_expf(_mm256_sub_ps(zero, gv))));
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sig));
        }
    }
    for (; i < n; ++i) x[i] = x[i] * sigmoid_scalar(gate[i]);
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

void topk_desc(const float* pr, int n, int k, int32_t* sel) {
    constexpr int kMax = 16;
    if (k >= 1 && k < kMax && n > k) {
        float v[kMax];
        int32_t ix[kMax];
        int m = 0;
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            const float x = pr[i];
            if (x != x) {  // NaN: the comparator is not a strict weak order, replay std::sort
                ok = false;
                break;
            }
            if (m == k + 1 && !(x > v[k])) continue;
            int p = m < k + 1 ? m++ : k;
            while (p > 0 && x > v[p - 1]) {
                v[p] = v[p - 1];
                ix[p] = ix[p - 1];
                --p;
            }
            v[p] = x;
            ix[p] = i;
        }
        for (int i = 0; ok && i < k; ++i) ok = v[i] > v[i + 1];
        if (ok) {
            for (int i = 0; i < k; ++i) sel[i] = ix[i];
            return;
        }
    }
    int32_t idx[512];
    int32_t* id = idx;
    std::unique_ptr<int32_t[]> big;
    if (n > 512) {
        big = std::make_unique<int32_t[]>(static_cast<size_t>(n));
        id = big.get();
    }
    for (int i = 0; i < n; ++i) id[i] = i;
    std::sort(id, id + n, [pr](int32_t a, int32_t c) { return pr[a] > pr[c]; });
    for (int i = 0; i < k && i < n; ++i) sel[i] = id[i];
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

void rope_cache_init3(RopeCache& c, int32_t pos_t, int32_t pos_h, int32_t pos_w, int n_rot, float freq_base) {
    // ggml_mrope_cache_init, is_imrope: sector = pair index (n_rot / 2 == the 32 pairs of the sections),
    // sector % 3 picks t / h / w (every sector of this model is below 3 * its section size), and all
    // three thetas are scaled on every step.
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    float theta[3] = {static_cast<float>(pos_t), static_cast<float>(pos_h), static_cast<float>(pos_w)};
    for (int i = 0; i < n_rot / 2; ++i) {
        const float theta_extrap = theta[i % 3] / 1.0f;
        const float theta_interp = 1.0f * theta_extrap;
        c.cs[2 * i + 0] = std::cos(theta_interp) * 1.0f;
        c.cs[2 * i + 1] = std::sin(theta_interp) * 1.0f;
        theta[0] *= theta_scale;
        theta[1] *= theta_scale;
        theta[2] *= theta_scale;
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

// ---------------------------------------------------------------------------------------------
// WP-1.3c vectorized forms
// ---------------------------------------------------------------------------------------------

void rms_scale_rows(const float* x, int64_t ld, int n_rows, int n, float eps, float* scale) {
    if (n_rows <= 0) return;
    // lane r = row r (rows beyond n_rows replicate row 0 and are discarded); every lane is the
    // reference's chain sum = ((0 + q_0) + q_1) + ... with q_i = (double)(x_i * x_i)
    const float* p[4];
    for (int r = 0; r < 4; ++r) p[r] = x + (r < n_rows ? r : 0) * ld;
    __m256d acc = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 r0 = _mm_loadu_ps(p[0] + i), r1 = _mm_loadu_ps(p[1] + i), r2 = _mm_loadu_ps(p[2] + i),
               r3 = _mm_loadu_ps(p[3] + i);
        r0 = _mm_mul_ps(r0, r0);
        r1 = _mm_mul_ps(r1, r1);
        r2 = _mm_mul_ps(r2, r2);
        r3 = _mm_mul_ps(r3, r3);
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);  // r_k = [row0[i+k], row1[i+k], row2[i+k], row3[i+k]]
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(r0));
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(r1));
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(r2));
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(r3));
    }
    alignas(32) double s[4];
    _mm256_store_pd(s, acc);
    for (int r = 0; r < n_rows; ++r) {
        double sum = s[r];
        for (int k = i; k < n; ++k) sum += static_cast<double>(p[r][k] * p[r][k]);
        const float mean = static_cast<float>(sum / n);
        scale[r] = 1.0f / std::sqrt(mean + eps);
    }
}

void hc_norm_apply(const float* x, const float* scale, const float* w, float* y, int n_embd, int hc) {
    for (int s = 0; s < hc; ++s) {
        const __m256 sc = _mm256_set1_ps(scale[s]);
        const float* xs = x + s * n_embd;
        const float* ws = w + s * n_embd;
        float* ys = y + s * n_embd;
        int i = 0;
        for (; i + 8 <= n_embd; i += 8)
            _mm256_storeu_ps(ys + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + i), sc), _mm256_loadu_ps(ws + i)));
        for (; i < n_embd; ++i) ys[i] = (xs[i] * scale[s]) * ws[i];
    }
}

void hc_pre_gated_range(const float* xn, const float* gate, float* mixed, int n_embd, int hc, float scale, int i0,
                        int i1, bool fast_math) {
    constexpr int kMaxHc = 8;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 vs = _mm256_set1_ps(scale);
    int i = i0;
    if (fast_math) {
        const __m256 zero = _mm256_setzero_ps();
        for (; i + 8 <= i1; i += 8) {
            __m256 sum = _mm256_setzero_ps();
            for (int s = 0; s < hc; ++s) {
                const __m256 gv = _mm256_loadu_ps(gate + s * n_embd + i);
                const __m256 ev = simd::v_expf(_mm256_sub_ps(zero, gv));
                const __m256 wv = _mm256_div_ps(one, _mm256_add_ps(one, ev));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(xn + s * n_embd + i), wv));
            }
            _mm256_storeu_ps(mixed + i, _mm256_mul_ps(vs, sum));
        }
    } else {
        for (; i + 8 <= i1; i += 8) {
            // sigmoid(g) = 1 / (1 + expf(-g)): the expf calls stay scalar (UCRT, oracle-identical)
            alignas(32) float e[kMaxHc][8];
            for (int s = 0; s < hc; ++s)
                for (int k = 0; k < 8; ++k) e[s][k] = std::exp(-gate[s * n_embd + i + k]);
            __m256 sum = _mm256_setzero_ps();
            for (int s = 0; s < hc; ++s) {
                const __m256 wv = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_load_ps(e[s])));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(xn + s * n_embd + i), wv));
            }
            _mm256_storeu_ps(mixed + i, _mm256_mul_ps(vs, sum));
        }
    }
    for (; i < i1; ++i) {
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

void hc_pre_gated_strided(const float* xn, int64_t xn_ld, const float* gate, int64_t gate_ld, float* mixed, int n, int hc,
                          float scale, bool fast_math) {
    constexpr int kMaxHc = 8;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 vs = _mm256_set1_ps(scale);
    int i = 0;
    if (fast_math) {
        const __m256 zero = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m256 sum = _mm256_setzero_ps();
            for (int s = 0; s < hc; ++s) {
                const __m256 gv = _mm256_loadu_ps(gate + s * gate_ld + i);
                const __m256 ev = simd::v_expf(_mm256_sub_ps(zero, gv));
                const __m256 wv = _mm256_div_ps(one, _mm256_add_ps(one, ev));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(xn + s * xn_ld + i), wv));
            }
            _mm256_storeu_ps(mixed + i, _mm256_mul_ps(vs, sum));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            // sigmoid(g) = 1 / (1 + expf(-g)): the expf calls stay scalar (UCRT, oracle-identical)
            alignas(32) float e[kMaxHc][8];
            for (int s = 0; s < hc; ++s)
                for (int k = 0; k < 8; ++k) e[s][k] = std::exp(-gate[s * gate_ld + i + k]);
            __m256 sum = _mm256_setzero_ps();
            for (int s = 0; s < hc; ++s) {
                const __m256 wv = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_load_ps(e[s])));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(xn + s * xn_ld + i), wv));
            }
            _mm256_storeu_ps(mixed + i, _mm256_mul_ps(vs, sum));
        }
    }
    for (; i < n; ++i) {
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const float xv = xn[s * xn_ld + i];
            const float gv = gate[s * gate_ld + i];
            const float wv = 1.0f / (1.0f + std::exp(-gv));
            sum += xv * wv;
        }
        mixed[i] = scale * sum;
    }
}

void hc_post_range(const float* x, const float* res, const float* post, float* out, int n_embd, int hc, int i0, int i1) {
    for (int s = 0; s < hc; ++s) {
        const __m256 pv = _mm256_set1_ps(post[s]);
        const float* r = res + s * n_embd;
        float* o = out + s * n_embd;
        int i = i0;
        for (; i + 8 <= i1; i += 8)
            _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), pv), _mm256_loadu_ps(r + i)));
        for (; i < i1; ++i) {
            float sum = x[i] * post[s];
            sum += r[i];
            o[i] = sum;
        }
    }
}

}  // namespace tritfabric::kern
