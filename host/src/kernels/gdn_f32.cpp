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

}  // namespace

void gdn_recurrence_rows(float* s, const float* q, const float* k, int64_t qk_ld, const float* v, int64_t v_ld,
                         const float* eg, const float* beta, int64_t gb_ld, float* out, int64_t out_ld, int T, int j0,
                         int j1) {
    // Token rows of q / k / v / out sit 32-48 KiB apart in the engine (multiples of 4 KiB: every
    // token maps to the same L1 set and two L2 sets), so each tile's operands are gathered into
    // contiguous buffers once and the outputs scattered once, instead of per state row.
    constexpr int kTile = 32;
    const int nr = j1 - j0;
    if (nr <= 0) return;
    alignas(32) float qkb[kTile][2 * kD];  // q | k per token (32 KiB)
    alignas(32) float vb[kTile][kD];
    alignas(32) float ob[kTile][kD];
    float egb[kTile], bb[kTile];
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    for (int t0 = 0; t0 < T; t0 += kTile) {
        const int t1 = std::min(T, t0 + kTile);
        for (int t = t0; t < t1; ++t) {
            std::memcpy(qkb[t - t0], q + t * qk_ld, kD * sizeof(float));
            std::memcpy(qkb[t - t0] + kD, k + t * qk_ld, kD * sizeof(float));
            std::memcpy(vb[t - t0], v + t * v_ld + j0, static_cast<size_t>(nr) * sizeof(float));
            egb[t - t0] = eg[t * gb_ld];
            bb[t - t0] = beta[t * gb_ld];
        }
        for (int j = j0; j < j1; ++j) {
            float* sj = s + j * kD;
            __m256 x[16];
            for (int i = 0; i < 16; ++i) x[i] = _mm256_loadu_ps(sj + 8 * i);
            for (int t = t0; t < t1; ++t) {
                const float* qt = qkb[t - t0];
                const float* kt = qkb[t - t0] + kD;
                const __m256 vg = _mm256_set1_ps(egb[t - t0]);
                for (int i = 0; i < 16; ++i) x[i] = _mm256_mul_ps(x[i], vg);  // ggml_vec_scale_f32
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                for (int st = 0; st < 4; ++st) {
                    a0 = _mm256_fmadd_ps(x[4 * st + 0], _mm256_loadu_ps(kt + 32 * st + 0), a0);
                    a1 = _mm256_fmadd_ps(x[4 * st + 1], _mm256_loadu_ps(kt + 32 * st + 8), a1);
                    a2 = _mm256_fmadd_ps(x[4 * st + 2], _mm256_loadu_ps(kt + 32 * st + 16), a2);
                    a3 = _mm256_fmadd_ps(x[4 * st + 3], _mm256_loadu_ps(kt + 32 * st + 24), a3);
                }
                const float sk = reduce_ggml(a0, a1, a2, a3);
                const float delta = (vb[t - t0][j - j0] - sk) * bb[t - t0];
                const __m256 vd = _mm256_set1_ps(delta);
                for (int i = 0; i < 16; ++i) x[i] = _mm256_fmadd_ps(_mm256_loadu_ps(kt + 8 * i), vd, x[i]);
                a0 = a1 = a2 = a3 = _mm256_setzero_ps();
                for (int st = 0; st < 4; ++st) {
                    a0 = _mm256_fmadd_ps(x[4 * st + 0], _mm256_loadu_ps(qt + 32 * st + 0), a0);
                    a1 = _mm256_fmadd_ps(x[4 * st + 1], _mm256_loadu_ps(qt + 32 * st + 8), a1);
                    a2 = _mm256_fmadd_ps(x[4 * st + 2], _mm256_loadu_ps(qt + 32 * st + 16), a2);
                    a3 = _mm256_fmadd_ps(x[4 * st + 3], _mm256_loadu_ps(qt + 32 * st + 24), a3);
                }
                ob[t - t0][j - j0] = reduce_ggml(a0, a1, a2, a3) * scale;
            }
            for (int i = 0; i < 16; ++i) _mm256_storeu_ps(sj + 8 * i, x[i]);
        }
        for (int t = t0; t < t1; ++t) std::memcpy(out + t * out_ld + j0, ob[t - t0], static_cast<size_t>(nr) * sizeof(float));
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
                gdn_gated_norm(a.core + hv * kD, a.qkvz + kCh + hv * kD, a.norm_w, a.gnorm + hv * kD, 1, kD, a.eps);
                if (a.gnorm_q8 && blk_done[hv / 2].v.fetch_add(1, std::memory_order_acq_rel) == 1) {
                    const int blk = hv / 2;
                    xjit::trunk::quantize_q8_K(a.gnorm + blk * QK_K, QK_K, a.gnorm_q8 + blk);
                }
            }
        }
    });
}

}  // namespace tritfabric::kern
