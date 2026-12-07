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
#include "tritfabric/xbyak_trunk.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace tritfabric::kern {

namespace {

// [C][4] conv weights of channels c..c+7 as 4 per-tap vectors (4x4 transposes inside the lanes)
inline void conv_taps8(const float* w, int64_t c, __m256* wt) {
    const __m256 a = _mm256_loadu_ps(w + 4 * c);        // ch c, c+1
    const __m256 b = _mm256_loadu_ps(w + 4 * c + 8);    // ch c+2, c+3
    const __m256 cc = _mm256_loadu_ps(w + 4 * c + 16);  // ch c+4, c+5
    const __m256 d = _mm256_loadu_ps(w + 4 * c + 24);   // ch c+6, c+7
    const __m256 ac_lo = _mm256_permute2f128_ps(a, cc, 0x20);
    const __m256 ac_hi = _mm256_permute2f128_ps(a, cc, 0x31);
    const __m256 bd_lo = _mm256_permute2f128_ps(b, d, 0x20);
    const __m256 bd_hi = _mm256_permute2f128_ps(b, d, 0x31);
    const __m256 t0 = _mm256_unpacklo_ps(ac_lo, ac_hi);
    const __m256 t1 = _mm256_unpackhi_ps(ac_lo, ac_hi);
    const __m256 t2 = _mm256_unpacklo_ps(bd_lo, bd_hi);
    const __m256 t3 = _mm256_unpackhi_ps(bd_lo, bd_hi);
    wt[0] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t2)));
    wt[1] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t2)));
    wt[2] = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t1), _mm256_castps_pd(t3)));
    wt[3] = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t1), _mm256_castps_pd(t3)));
}

}  // namespace

// Batched form: blocks of 16 channels (one cache line of every token row) with the tokens inner,
// SiLU fused; per channel exactly the reference's ((0 + h0 w0) + h1 w1) + h2 w2) + x w3 and v_silu.
void gdn_conv4_silu(const float* x, int64_t ldx, int T, float* state, const float* w, float* y, int C,
                    ThreadPool* pool) {
    if (C % 8 != 0) {
        gdn_conv4_silu_ref(x, ldx, T, state, w, y, C, pool);
        return;
    }
    const int64_t n_blk = (C + 15) / 16;
    auto body = [&](int64_t b0, int64_t b1) {
        for (int64_t blk = b0; blk < b1; ++blk) {
            const int64_t c0 = blk * 16;
            const int nh = c0 + 16 <= C ? 2 : 1;  // 8-channel halves in this block
            __m256 wt[2][4], h0[2], h1[2], h2[2];
            for (int k = 0; k < nh; ++k) {
                const int64_t c = c0 + 8 * k;
                conv_taps8(w, c, wt[k]);
                h0[k] = _mm256_loadu_ps(state + 0 * static_cast<int64_t>(C) + c);
                h1[k] = _mm256_loadu_ps(state + 1 * static_cast<int64_t>(C) + c);
                h2[k] = _mm256_loadu_ps(state + 2 * static_cast<int64_t>(C) + c);
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < nh; ++k) {
                    const int64_t c = c0 + 8 * k;
                    const __m256 xt = _mm256_loadu_ps(x + static_cast<int64_t>(t) * ldx + c);
                    __m256 s = _mm256_setzero_ps();
                    s = _mm256_add_ps(s, _mm256_mul_ps(h0[k], wt[k][0]));
                    s = _mm256_add_ps(s, _mm256_mul_ps(h1[k], wt[k][1]));
                    s = _mm256_add_ps(s, _mm256_mul_ps(h2[k], wt[k][2]));
                    s = _mm256_add_ps(s, _mm256_mul_ps(xt, wt[k][3]));
                    _mm256_storeu_ps(y + static_cast<int64_t>(t) * C + c, simd::v_silu(s));
                    h0[k] = h1[k];
                    h1[k] = h2[k];
                    h2[k] = xt;
                }
            }
            for (int k = 0; k < nh; ++k) {
                const int64_t c = c0 + 8 * k;
                _mm256_storeu_ps(state + 0 * static_cast<int64_t>(C) + c, h0[k]);
                _mm256_storeu_ps(state + 1 * static_cast<int64_t>(C) + c, h1[k]);
                _mm256_storeu_ps(state + 2 * static_cast<int64_t>(C) + c, h2[k]);
            }
        }
    };
    if (pool)
        pool->parallel_for(n_blk, [&](int64_t b, int64_t e, int) { body(b, e); });
    else
        body(0, n_blk);
}

void gdn_conv4_silu_ref(const float* x, int64_t ldx, int T, float* state, const float* w, float* y, int C,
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

void gdn_gated_norm(const float* x, const float* z, const float* w, float* y, int n_heads, int head_dim, float eps,
                    bool fast_math) {
    if (fast_math) {
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        for (int h = 0; h < n_heads; ++h) {
            const float* xh = x + h * head_dim;
            const float* zh = z + h * head_dim;
            float* yh = y + h * head_dim;
            const float scale = rms_scale(xh, head_dim, eps);
            const __m256 vsc = _mm256_set1_ps(scale);
            int i = 0;
            for (; i + 8 <= head_dim; i += 8) {
                const __m256 norm = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xh + i), vsc), _mm256_loadu_ps(w + i));
                const __m256 ev = simd::v_expf(_mm256_sub_ps(zero, _mm256_loadu_ps(zh + i)));
                const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, ev));
                _mm256_storeu_ps(yh + i, _mm256_mul_ps(norm, sig));
            }
            for (; i < head_dim; ++i) {
                const float normalized = (xh[i] * scale) * w[i];
                yh[i] = normalized * sigmoid_scalar(zh[i]);
            }
        }
        return;
    }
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

// ---------------------------------------------------------------------------------------------
// WP-1.3c decode GDN token mixer (see kernels.hpp)
// ---------------------------------------------------------------------------------------------

namespace {

constexpr int kD = cfg::GDN_STATE;        // 128
constexpr int kHv = cfg::GDN_V_HEADS;     // 32
constexpr int kHk = cfg::GDN_K_HEADS;     // 16
constexpr int kQk = cfg::GDN_QK_DIM;      // 2048
constexpr int kCh = cfg::GDN_CONV_CH;     // 8192
constexpr int kHalf = kD / 2;             // state rows per work item

// ggml_vec_dot_f32 reduction of the four 8-lane chains
inline float reduce_ggml(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    s0 = _mm256_add_ps(s0, s1);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    return _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
}

// conv4 (k = 0..3, mul then add, as ssm_conv) + SiLU of channels [c0, c0 + n), n % 8 == 0, T == 1;
// the time-major history state[k][C] shifts by one token.
void conv_silu_channels(const float* x, float* state, const float* w, float* y, int c0, int n) {
    for (int c = c0; c < c0 + n; c += 8) {
        // w is [C][4]: transpose the 8 x 4 block into per-tap vectors
        const __m256 a = _mm256_loadu_ps(w + 4 * c);       // ch c..c+1   taps 0..3
        const __m256 b = _mm256_loadu_ps(w + 4 * c + 8);   // ch c+2..c+3
        const __m256 cc = _mm256_loadu_ps(w + 4 * c + 16);  // ch c+4..c+5
        const __m256 d = _mm256_loadu_ps(w + 4 * c + 24);   // ch c+6..c+7
        // per 128-bit lane: a.lo = ch c (taps 0-3), a.hi = ch c+1, ...
        const __m256 ac_lo = _mm256_permute2f128_ps(a, cc, 0x20);  // [ch c | ch c+4]
        const __m256 ac_hi = _mm256_permute2f128_ps(a, cc, 0x31);  // [ch c+1 | ch c+5]
        const __m256 bd_lo = _mm256_permute2f128_ps(b, d, 0x20);   // [ch c+2 | ch c+6]
        const __m256 bd_hi = _mm256_permute2f128_ps(b, d, 0x31);   // [ch c+3 | ch c+7]
        // 4x4 transposes inside the lanes -> tap k for channels (c, c+1, c+2, c+3 | c+4 .. c+7)
        const __m256 t0 = _mm256_unpacklo_ps(ac_lo, ac_hi);  // [w0(c) w0(c+1) w1(c) w1(c+1) | ...]
        const __m256 t1 = _mm256_unpackhi_ps(ac_lo, ac_hi);  // [w2(c) w2(c+1) w3(c) w3(c+1) | ...]
        const __m256 t2 = _mm256_unpacklo_ps(bd_lo, bd_hi);
        const __m256 t3 = _mm256_unpackhi_ps(bd_lo, bd_hi);
        const __m256 w0 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t2)));
        const __m256 w1 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t0), _mm256_castps_pd(t2)));
        const __m256 w2 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(t1), _mm256_castps_pd(t3)));
        const __m256 w3 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(t1), _mm256_castps_pd(t3)));
        const __m256 h0 = _mm256_loadu_ps(state + 0 * kCh + c);
        const __m256 h1 = _mm256_loadu_ps(state + 1 * kCh + c);
        const __m256 h2 = _mm256_loadu_ps(state + 2 * kCh + c);
        const __m256 xt = _mm256_loadu_ps(x + c);
        __m256 sum = _mm256_setzero_ps();
        sum = _mm256_add_ps(sum, _mm256_mul_ps(h0, w0));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(h1, w1));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(h2, w2));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(xt, w3));
        _mm256_storeu_ps(y + c, simd::v_silu(sum));
        _mm256_storeu_ps(state + 0 * kCh + c, h1);
        _mm256_storeu_ps(state + 1 * kCh + c, h2);
        _mm256_storeu_ps(state + 2 * kCh + c, xt);
    }
}

// Rows [j0, j1) of one head's transposed state, each in one pass (see kernels.hpp).
void gdn_rows(float* s, const float* q, const float* k, const float* v, float eg, float beta, float* out, int j0, int j1,
              int pf_rows) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    const __m256 vg = _mm256_set1_ps(eg);
    for (int j = j0; j < j1; ++j) {
        float* sj = s + j * kD;
        if (pf_rows > 0 && j + pf_rows < j1) {
            const char* pf = reinterpret_cast<const char*>(sj + pf_rows * kD);
            for (int l = 0; l < kD * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        }
        __m256 x[16];
        for (int i = 0; i < 16; ++i) x[i] = _mm256_mul_ps(_mm256_loadu_ps(sj + 8 * i), vg);  // ggml_vec_scale_f32
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int st = 0; st < 4; ++st) {  // ggml_vec_dot_f32(s_j, k)
            a0 = _mm256_fmadd_ps(x[4 * st + 0], _mm256_loadu_ps(k + 32 * st + 0), a0);
            a1 = _mm256_fmadd_ps(x[4 * st + 1], _mm256_loadu_ps(k + 32 * st + 8), a1);
            a2 = _mm256_fmadd_ps(x[4 * st + 2], _mm256_loadu_ps(k + 32 * st + 16), a2);
            a3 = _mm256_fmadd_ps(x[4 * st + 3], _mm256_loadu_ps(k + 32 * st + 24), a3);
        }
        const float sk = reduce_ggml(a0, a1, a2, a3);
        const float delta = (v[j] - sk) * beta;
        const __m256 vd = _mm256_set1_ps(delta);
        for (int i = 0; i < 16; ++i) {  // ggml_vec_mad_f32: s = fma(k, delta, s)
            x[i] = _mm256_fmadd_ps(_mm256_loadu_ps(k + 8 * i), vd, x[i]);
            _mm256_storeu_ps(sj + 8 * i, x[i]);
        }
        a0 = a1 = a2 = a3 = _mm256_setzero_ps();
        for (int st = 0; st < 4; ++st) {  // ggml_vec_dot_f32(s_j, q)
            a0 = _mm256_fmadd_ps(x[4 * st + 0], _mm256_loadu_ps(q + 32 * st + 0), a0);
            a1 = _mm256_fmadd_ps(x[4 * st + 1], _mm256_loadu_ps(q + 32 * st + 8), a1);
            a2 = _mm256_fmadd_ps(x[4 * st + 2], _mm256_loadu_ps(q + 32 * st + 16), a2);
            a3 = _mm256_fmadd_ps(x[4 * st + 3], _mm256_loadu_ps(q + 32 * st + 24), a3);
        }
        out[j] = reduce_ggml(a0, a1, a2, a3) * scale;
    }
}

inline __m128 fold256(__m256 s) {
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

inline __m128 reduce_ggml_128(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    s0 = _mm256_add_ps(s0, s1);
    return fold256(s0);
}

// One 32-float stripe (offset lane_off, stride 32, st = 0..3) of the fused cross-token step
// (mad_k(t) + dot_q(t) + scale(t+1) + dot_k(t+1)) across 2 independent state rows sharing kt/qt/kn.
// Keeps 14 YMM live (0 spills on Haswell) while preserving the exact 4-chain ggml_vec_dot_f32 order.
inline void gdn_stripe_fused_2rows(float* r0, float* r1, const float* kt, const float* qt, const float* kn, __m256 vd0,
                                   __m256 vd1, __m256 vgn, int lane_off, __m256& q0, __m256& q1, __m256& k0, __m256& k1) {
    q0 = q1 = k0 = k1 = _mm256_setzero_ps();
    for (int st = 0; st < 4; ++st) {
        const int off = 32 * st + lane_off;
        const __m256 vk = _mm256_load_ps(kt + off);
        const __m256 vq = _mm256_load_ps(qt + off);
        const __m256 vn = _mm256_load_ps(kn + off);

        __m256 x0 = _mm256_fmadd_ps(vk, vd0, _mm256_load_ps(r0 + off));
        q0 = _mm256_fmadd_ps(x0, vq, q0);
        x0 = _mm256_mul_ps(x0, vgn);
        _mm256_store_ps(r0 + off, x0);
        k0 = _mm256_fmadd_ps(x0, vn, k0);

        __m256 x1 = _mm256_fmadd_ps(vk, vd1, _mm256_load_ps(r1 + off));
        q1 = _mm256_fmadd_ps(x1, vq, q1);
        x1 = _mm256_mul_ps(x1, vgn);
        _mm256_store_ps(r1 + off, x1);
        k1 = _mm256_fmadd_ps(x1, vn, k1);
    }
}

template <int kPairs>
void gdn_tile_pairs(float* s, const float (*qkb)[2 * kD], const float (*vb)[16], float (*ob)[16], const float* egb,
                    const float* bb, int nt, int j, int jj, float scale) {
    constexpr int R = 2 * kPairs;
    alignas(32) float rb[R][kD];
    float sk[R];

    // Prologue: scale(0) + dot_k(0)
    {
        const float* kt = qkb[0] + kD;
        const __m256 vg = _mm256_set1_ps(egb[0]);
        for (int p = 0; p < kPairs; ++p) {
            const int b = 2 * p;
            const float* s0 = s + (j + b + 0) * kD;
            const float* s1 = s + (j + b + 1) * kD;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            for (int st = 0; st < 4; ++st) {
                const int off = 32 * st;
                __m256 vk = _mm256_load_ps(kt + off + 0);
                __m256 x0 = _mm256_mul_ps(_mm256_loadu_ps(s0 + off + 0), vg);
                __m256 x1 = _mm256_mul_ps(_mm256_loadu_ps(s1 + off + 0), vg);
                _mm256_store_ps(rb[b + 0] + off + 0, x0);
                _mm256_store_ps(rb[b + 1] + off + 0, x1);
                a0 = _mm256_fmadd_ps(x0, vk, a0);
                b0 = _mm256_fmadd_ps(x1, vk, b0);

                vk = _mm256_load_ps(kt + off + 8);
                x0 = _mm256_mul_ps(_mm256_loadu_ps(s0 + off + 8), vg);
                x1 = _mm256_mul_ps(_mm256_loadu_ps(s1 + off + 8), vg);
                _mm256_store_ps(rb[b + 0] + off + 8, x0);
                _mm256_store_ps(rb[b + 1] + off + 8, x1);
                a1 = _mm256_fmadd_ps(x0, vk, a1);
                b1 = _mm256_fmadd_ps(x1, vk, b1);

                vk = _mm256_load_ps(kt + off + 16);
                x0 = _mm256_mul_ps(_mm256_loadu_ps(s0 + off + 16), vg);
                x1 = _mm256_mul_ps(_mm256_loadu_ps(s1 + off + 16), vg);
                _mm256_store_ps(rb[b + 0] + off + 16, x0);
                _mm256_store_ps(rb[b + 1] + off + 16, x1);
                a2 = _mm256_fmadd_ps(x0, vk, a2);
                b2 = _mm256_fmadd_ps(x1, vk, b2);

                vk = _mm256_load_ps(kt + off + 24);
                x0 = _mm256_mul_ps(_mm256_loadu_ps(s0 + off + 24), vg);
                x1 = _mm256_mul_ps(_mm256_loadu_ps(s1 + off + 24), vg);
                _mm256_store_ps(rb[b + 0] + off + 24, x0);
                _mm256_store_ps(rb[b + 1] + off + 24, x1);
                a3 = _mm256_fmadd_ps(x0, vk, a3);
                b3 = _mm256_fmadd_ps(x1, vk, b3);
            }
            const __m128 u = _mm_hadd_ps(reduce_ggml_128(a0, a1, a2, a3), reduce_ggml_128(b0, b1, b2, b3));
            const __m128 r2 = _mm_hadd_ps(u, u);
            sk[b + 0] = _mm_cvtss_f32(r2);
            sk[b + 1] = _mm_cvtss_f32(_mm_shuffle_ps(r2, r2, 1));
        }
    }

    // Main fused loop across tokens: 1 L1 read + 1 L1 write per state row per token
    for (int t = 0; t < nt - 1; ++t) {
        const float* qt = qkb[t];
        const float* kt = qkb[t] + kD;
        const float* kn = qkb[t + 1] + kD;
        const __m256 vgn = _mm256_set1_ps(egb[t + 1]);
        for (int p = 0; p < kPairs; ++p) {
            const int b = 2 * p;
            const __m256 vd0 = _mm256_set1_ps((vb[t][jj + b + 0] - sk[b + 0]) * bb[t]);
            const __m256 vd1 = _mm256_set1_ps((vb[t][jj + b + 1] - sk[b + 1]) * bb[t]);
            __m256 q0_02, q1_02, k0_02, k1_02;
            __m256 q0_13, q1_13, k0_13, k1_13;
            __m256 tq0, tq1, tk0, tk1;

            gdn_stripe_fused_2rows(rb[b + 0], rb[b + 1], kt, qt, kn, vd0, vd1, vgn, 0, q0_02, q1_02, k0_02, k1_02);
            gdn_stripe_fused_2rows(rb[b + 0], rb[b + 1], kt, qt, kn, vd0, vd1, vgn, 16, tq0, tq1, tk0, tk1);
            q0_02 = _mm256_add_ps(q0_02, tq0);
            q1_02 = _mm256_add_ps(q1_02, tq1);
            k0_02 = _mm256_add_ps(k0_02, tk0);
            k1_02 = _mm256_add_ps(k1_02, tk1);

            gdn_stripe_fused_2rows(rb[b + 0], rb[b + 1], kt, qt, kn, vd0, vd1, vgn, 8, q0_13, q1_13, k0_13, k1_13);
            gdn_stripe_fused_2rows(rb[b + 0], rb[b + 1], kt, qt, kn, vd0, vd1, vgn, 24, tq0, tq1, tk0, tk1);
            q0_13 = _mm256_add_ps(q0_13, tq0);
            q1_13 = _mm256_add_ps(q1_13, tq1);
            k0_13 = _mm256_add_ps(k0_13, tk0);
            k1_13 = _mm256_add_ps(k1_13, tk1);

            const __m128 qu = _mm_hadd_ps(fold256(_mm256_add_ps(q0_02, q0_13)), fold256(_mm256_add_ps(q1_02, q1_13)));
            const __m128 ku = _mm_hadd_ps(fold256(_mm256_add_ps(k0_02, k0_13)), fold256(_mm256_add_ps(k1_02, k1_13)));
            const __m128 all4 = _mm_hadd_ps(qu, ku);
            ob[t][jj + b + 0] = _mm_cvtss_f32(all4) * scale;
            ob[t][jj + b + 1] = _mm_cvtss_f32(_mm_shuffle_ps(all4, all4, 1)) * scale;
            sk[b + 0] = _mm_cvtss_f32(_mm_shuffle_ps(all4, all4, 2));
            sk[b + 1] = _mm_cvtss_f32(_mm_shuffle_ps(all4, all4, 3));
        }
    }

    // Epilogue: mad_k(nt-1) + dot_q(nt-1) -> store updated state rows to s
    {
        const int t = nt - 1;
        const float* qt = qkb[t];
        const float* kt = qkb[t] + kD;
        for (int p = 0; p < kPairs; ++p) {
            const int b = 2 * p;
            float* s0 = s + (j + b + 0) * kD;
            float* s1 = s + (j + b + 1) * kD;
            const __m256 vd0 = _mm256_set1_ps((vb[t][jj + b + 0] - sk[b + 0]) * bb[t]);
            const __m256 vd1 = _mm256_set1_ps((vb[t][jj + b + 1] - sk[b + 1]) * bb[t]);
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            for (int st = 0; st < 4; ++st) {
                const int off = 32 * st;
                __m256 vk = _mm256_load_ps(kt + off + 0), vq = _mm256_load_ps(qt + off + 0);
                __m256 x0 = _mm256_fmadd_ps(vk, vd0, _mm256_load_ps(rb[b + 0] + off + 0));
                __m256 x1 = _mm256_fmadd_ps(vk, vd1, _mm256_load_ps(rb[b + 1] + off + 0));
                _mm256_storeu_ps(s0 + off + 0, x0);
                _mm256_storeu_ps(s1 + off + 0, x1);
                a0 = _mm256_fmadd_ps(x0, vq, a0);
                b0 = _mm256_fmadd_ps(x1, vq, b0);

                vk = _mm256_load_ps(kt + off + 8);
                vq = _mm256_load_ps(qt + off + 8);
                x0 = _mm256_fmadd_ps(vk, vd0, _mm256_load_ps(rb[b + 0] + off + 8));
                x1 = _mm256_fmadd_ps(vk, vd1, _mm256_load_ps(rb[b + 1] + off + 8));
                _mm256_storeu_ps(s0 + off + 8, x0);
                _mm256_storeu_ps(s1 + off + 8, x1);
                a1 = _mm256_fmadd_ps(x0, vq, a1);
                b1 = _mm256_fmadd_ps(x1, vq, b1);

                vk = _mm256_load_ps(kt + off + 16);
                vq = _mm256_load_ps(qt + off + 16);
                x0 = _mm256_fmadd_ps(vk, vd0, _mm256_load_ps(rb[b + 0] + off + 16));
                x1 = _mm256_fmadd_ps(vk, vd1, _mm256_load_ps(rb[b + 1] + off + 16));
                _mm256_storeu_ps(s0 + off + 16, x0);
                _mm256_storeu_ps(s1 + off + 16, x1);
                a2 = _mm256_fmadd_ps(x0, vq, a2);
                b2 = _mm256_fmadd_ps(x1, vq, b2);

                vk = _mm256_load_ps(kt + off + 24);
                vq = _mm256_load_ps(qt + off + 24);
                x0 = _mm256_fmadd_ps(vk, vd0, _mm256_load_ps(rb[b + 0] + off + 24));
                x1 = _mm256_fmadd_ps(vk, vd1, _mm256_load_ps(rb[b + 1] + off + 24));
                _mm256_storeu_ps(s0 + off + 24, x0);
                _mm256_storeu_ps(s1 + off + 24, x1);
                a3 = _mm256_fmadd_ps(x0, vq, a3);
                b3 = _mm256_fmadd_ps(x1, vq, b3);
            }
            const __m128 u = _mm_hadd_ps(reduce_ggml_128(a0, a1, a2, a3), reduce_ggml_128(b0, b1, b2, b3));
            const __m128 r2 = _mm_hadd_ps(u, u);
            ob[t][jj + b + 0] = _mm_cvtss_f32(r2) * scale;
            ob[t][jj + b + 1] = _mm_cvtss_f32(_mm_shuffle_ps(r2, r2, 1)) * scale;
        }
    }
}

void gdn_tile_one(float* s, const float (*qkb)[2 * kD], const float (*vb)[16], float (*ob)[16], const float* egb,
                  const float* bb, int nt, int j, int jj, float scale) {
    float* sj = s + j * kD;
    alignas(32) float r[kD];
    float sk = 0.0f;
    {
        const float* kt = qkb[0] + kD;
        const __m256 vg = _mm256_set1_ps(egb[0]);
        __m256 k0 = _mm256_setzero_ps(), k1 = _mm256_setzero_ps(), k2 = _mm256_setzero_ps(), k3 = _mm256_setzero_ps();
        for (int st = 0; st < 4; ++st) {
            const int off = 32 * st;
            __m256 x0 = _mm256_mul_ps(_mm256_loadu_ps(sj + off + 0), vg);
            __m256 x1 = _mm256_mul_ps(_mm256_loadu_ps(sj + off + 8), vg);
            __m256 x2 = _mm256_mul_ps(_mm256_loadu_ps(sj + off + 16), vg);
            __m256 x3 = _mm256_mul_ps(_mm256_loadu_ps(sj + off + 24), vg);
            _mm256_store_ps(r + off + 0, x0);
            _mm256_store_ps(r + off + 8, x1);
            _mm256_store_ps(r + off + 16, x2);
            _mm256_store_ps(r + off + 24, x3);
            k0 = _mm256_fmadd_ps(x0, _mm256_load_ps(kt + off + 0), k0);
            k1 = _mm256_fmadd_ps(x1, _mm256_load_ps(kt + off + 8), k1);
            k2 = _mm256_fmadd_ps(x2, _mm256_load_ps(kt + off + 16), k2);
            k3 = _mm256_fmadd_ps(x3, _mm256_load_ps(kt + off + 24), k3);
        }
        sk = reduce_ggml(k0, k1, k2, k3);
    }
    for (int t = 0; t < nt - 1; ++t) {
        const float* qt = qkb[t];
        const float* kt = qkb[t] + kD;
        const float* kn = qkb[t + 1] + kD;
        const __m256 vd = _mm256_set1_ps((vb[t][jj] - sk) * bb[t]);
        const __m256 vgn = _mm256_set1_ps(egb[t + 1]);
        __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps(), q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
        __m256 k0 = _mm256_setzero_ps(), k1 = _mm256_setzero_ps(), k2 = _mm256_setzero_ps(), k3 = _mm256_setzero_ps();
        for (int st = 0; st < 4; ++st) {
            const int off = 32 * st;
            __m256 x0 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 0), vd, _mm256_load_ps(r + off + 0));
            q0 = _mm256_fmadd_ps(x0, _mm256_load_ps(qt + off + 0), q0);
            x0 = _mm256_mul_ps(x0, vgn);
            _mm256_store_ps(r + off + 0, x0);
            k0 = _mm256_fmadd_ps(x0, _mm256_load_ps(kn + off + 0), k0);

            __m256 x1 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 8), vd, _mm256_load_ps(r + off + 8));
            q1 = _mm256_fmadd_ps(x1, _mm256_load_ps(qt + off + 8), q1);
            x1 = _mm256_mul_ps(x1, vgn);
            _mm256_store_ps(r + off + 8, x1);
            k1 = _mm256_fmadd_ps(x1, _mm256_load_ps(kn + off + 8), k1);

            __m256 x2 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 16), vd, _mm256_load_ps(r + off + 16));
            q2 = _mm256_fmadd_ps(x2, _mm256_load_ps(qt + off + 16), q2);
            x2 = _mm256_mul_ps(x2, vgn);
            _mm256_store_ps(r + off + 16, x2);
            k2 = _mm256_fmadd_ps(x2, _mm256_load_ps(kn + off + 16), k2);

            __m256 x3 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 24), vd, _mm256_load_ps(r + off + 24));
            q3 = _mm256_fmadd_ps(x3, _mm256_load_ps(qt + off + 24), q3);
            x3 = _mm256_mul_ps(x3, vgn);
            _mm256_store_ps(r + off + 24, x3);
            k3 = _mm256_fmadd_ps(x3, _mm256_load_ps(kn + off + 24), k3);
        }
        const __m128 u = _mm_hadd_ps(reduce_ggml_128(q0, q1, q2, q3), reduce_ggml_128(k0, k1, k2, k3));
        const __m128 both = _mm_hadd_ps(u, u);
        ob[t][jj] = _mm_cvtss_f32(both) * scale;
        sk = _mm_cvtss_f32(_mm_shuffle_ps(both, both, 1));
    }
    {
        const int t = nt - 1;
        const float* qt = qkb[t];
        const float* kt = qkb[t] + kD;
        const __m256 vd = _mm256_set1_ps((vb[t][jj] - sk) * bb[t]);
        __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps(), q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
        for (int st = 0; st < 4; ++st) {
            const int off = 32 * st;
            __m256 x0 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 0), vd, _mm256_load_ps(r + off + 0));
            __m256 x1 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 8), vd, _mm256_load_ps(r + off + 8));
            __m256 x2 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 16), vd, _mm256_load_ps(r + off + 16));
            __m256 x3 = _mm256_fmadd_ps(_mm256_load_ps(kt + off + 24), vd, _mm256_load_ps(r + off + 24));
            _mm256_storeu_ps(sj + off + 0, x0);
            _mm256_storeu_ps(sj + off + 8, x1);
            _mm256_storeu_ps(sj + off + 16, x2);
            _mm256_storeu_ps(sj + off + 24, x3);
            q0 = _mm256_fmadd_ps(x0, _mm256_load_ps(qt + off + 0), q0);
            q1 = _mm256_fmadd_ps(x1, _mm256_load_ps(qt + off + 8), q1);
            q2 = _mm256_fmadd_ps(x2, _mm256_load_ps(qt + off + 16), q2);
            q3 = _mm256_fmadd_ps(x3, _mm256_load_ps(qt + off + 24), q3);
        }
        ob[t][jj] = reduce_ggml(q0, q1, q2, q3) * scale;
    }
}

}  // namespace

void gdn_recurrence_rows(float* s, const float* q, const float* k, int64_t qk_ld, const float* v, int64_t v_ld,
                         const float* eg, const float* beta, int64_t gb_ld, float* out, int64_t out_ld, int T, int j0,
                         int j1) {
    // Token rows of q / k / v / out sit 32-48 KiB apart in the engine (multiples of 4 KiB: every
    // token maps to the same L1 set and two L2 sets), so each tile's operands are gathered into
    // compact L1-resident buffers (qkb 16 KiB + vb/ob 2 KiB + rb 4 KiB = 22 KiB < 32 KiB L1D on
    // Haswell). Interleaving 4 independent row pairs across tokens hides the dot->delta serial
    // latency chain and eliminates the 68 YMM register spills while staying bit-identical to
    // gdn_recurrence_head.
    constexpr int kTile = 16;
    constexpr int kRowChunk = 16;
    if (T <= 0 || j1 <= j0) return;
    alignas(32) float qkb[kTile][2 * kD];  // q | k per token (16 KiB)
    alignas(32) float vb[kTile][kRowChunk];
    alignas(32) float ob[kTile][kRowChunk];
    float egb[kTile], bb[kTile];
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int t1 = std::min(T, t0 + kTile);
        const int nt = t1 - t0;
        for (int t = 0; t < nt; ++t) {
            std::memcpy(qkb[t], q + (t0 + t) * qk_ld, kD * sizeof(float));
            std::memcpy(qkb[t] + kD, k + (t0 + t) * qk_ld, kD * sizeof(float));
            egb[t] = eg[(t0 + t) * gb_ld];
            bb[t] = beta[(t0 + t) * gb_ld];
        }
        for (int jb = j0; jb < j1; jb += kRowChunk) {
            const int je = std::min(j1, jb + kRowChunk);
            const int nr = je - jb;
            for (int t = 0; t < nt; ++t)
                std::memcpy(vb[t], v + (t0 + t) * v_ld + jb, static_cast<size_t>(nr) * sizeof(float));
            int j = jb;
            for (; j + 8 <= je; j += 8) gdn_tile_pairs<4>(s, qkb, vb, ob, egb, bb, nt, j, j - jb, scale);
            for (; j + 2 <= je; j += 2) gdn_tile_pairs<1>(s, qkb, vb, ob, egb, bb, nt, j, j - jb, scale);
            for (; j < je; ++j) gdn_tile_one(s, qkb, vb, ob, egb, bb, nt, j, j - jb, scale);
            for (int t = 0; t < nt; ++t)
                std::memcpy(out + (t0 + t) * out_ld + jb, ob[t], static_cast<size_t>(nr) * sizeof(float));
        }
    }
}

void gdn_decode(ThreadPool& pool, const GdnDecode& a) {
    constexpr int kPrep = kHk;            // q/k head items
    constexpr int kRec = kHv * 2;         // half-head items
    constexpr int kItems = kPrep + kRec;
    struct alignas(64) Flag {
        std::atomic<int32_t> v{0};
    };
    Flag ready[kHk];         // q/k head h (and gates of v-heads h, h + 16) published
    Flag head_done[kHv];     // halves of v-head h finished
    Flag blk_done[kHv / 2];  // heads of a 256-wide gnorm block finished
    alignas(32) float beta[kHv], eg[kHv];
    std::atomic<int> next{0};
    pool.run([&](int, int) {
        for (;;) {
            const int it = next.fetch_add(1, std::memory_order_relaxed);
            if (it >= kItems) break;
            if (it < kPrep) {
                const int h = it;
                // q_h and k_h: conv4 + SiLU, L2 norm (build_gdn_l2_norm)
                conv_silu_channels(a.qkvz, a.conv_state, a.conv_w, a.conv_out, h * kD, kD);
                conv_silu_channels(a.qkvz, a.conv_state, a.conv_w, a.conv_out, kQk + h * kD, kD);
                gdn_l2norm(a.conv_out + h * kD, kD, a.eps);
                gdn_l2norm(a.conv_out + kQk + h * kD, kD, a.eps);
                for (const int hv : {h, h + kHk}) {
                    beta[hv] = sigmoid_scalar(a.ba[hv]);
                    const float alpha_biased = a.ba[kHv + hv] + a.dt_bias[hv];
                    const float g = softplus_scalar(alpha_biased) * a.a[hv];
                    eg[hv] = std::exp(g);
                }
                ready[h].v.store(1, std::memory_order_release);
                continue;
            }
            const int hv = (it - kPrep) / 2;
            const int half = (it - kPrep) % 2;
            const int j0 = half * kHalf;
            const int hk = hv % kHk;  // ggml broadcast: iq1 = iv1 % neq1
            // own v channels: conv4 + SiLU
            const int vc = 2 * kQk + hv * kD;
            conv_silu_channels(a.qkvz, a.conv_state, a.conv_w, a.conv_out, vc + j0, kHalf);
            while (!ready[hk].v.load(std::memory_order_acquire)) _mm_pause();
            gdn_rows(a.state + static_cast<size_t>(hv) * kD * kD, a.conv_out + hk * kD, a.conv_out + kQk + hk * kD,
                     a.conv_out + vc, eg[hv], beta[hv], a.core + hv * kD, j0, j0 + kHalf, a.pf_rows);
            // the second finisher of the head runs its gated norm (acq_rel: sees the other half's rows)
            if (head_done[hv].v.fetch_add(1, std::memory_order_acq_rel) == 1) {
                gdn_gated_norm(a.core + hv * kD, a.qkvz + kCh + hv * kD, a.norm_w, a.gnorm + hv * kD, 1, kD, a.eps,
                               a.fast_math);
                if (a.gnorm_q8 && blk_done[hv / 2].v.fetch_add(1, std::memory_order_acq_rel) == 1) {
                    const int blk = hv / 2;
                    xjit::trunk::quantize_q8_K(a.gnorm + blk * QK_K, QK_K, a.gnorm_q8 + blk);
                }
            }
        }
    });
}

}  // namespace tritfabric::kern
