// TritFabric — QSA lightning indexer scoring, exact Top-K block selection with the
// incomplete tail, and GQA-8 Q8_0 sparse flash attention over a compact kv_rows list.
//
// Oracle equivalents (llama.cpp @ 104431274):
//   qsa_score_pools*   ggml_compute_forward_lightning_indexer (K = dequantized pooled keys,
//                      weights = 1/sqrt(head_dim), visible-pool mask 0)
//   qsa_select_rows /  ggml_compute_forward_top_k (std::partial_sort, data[a] > data[b])
//   qsa_topk_*           + ggml_compute_forward_top_k_mask (live pools' 4 cells + tail cells)
//   fa_*               ggml_compute_forward_flash_attn_ext_f16_one_chunk with Q8_0 K/V and
//                      kv_rows: Q quantized to Q8_0, K.Q via ggml_vec_dot_q8_0_q8_0, online
//                      softmax in ascending cell order (scalar expf), V dequantized and
//                      accumulated with ggml_vec_scale_f32 / ggml_vec_mad_f32 (FMA). Masked
//                      (-inf) cells are skipped in ggml, so visiting only the kept rows in
//                      ascending order is identical.
//
// WP-1.3a optimized paths and why they stay bit-identical to the reference functions:
//   * zero-copy scoring dequantizes a Q8_0 pooled key in registers: int8 * fp16 scale is
//     exact in f32, so the operands of every FMA are the same as on the f32 copy, and the
//     4-accumulator ggml_vec_dot_f32 lane order + reduction tree is kept verbatim;
//   * Top-K only needs the selected *set* (the rows are sorted afterwards). When exactly k
//     pools score >= the k-th largest score the set is unique, so the candidate/merge
//     selection equals std::partial_sort's; any straddling tie falls back to the replay;
//   * the GQA-8 FA kernels run each head's exact operation sequence, only interleaving the
//     8 heads (shared K/V loads) and splitting work along exact boundaries (see kernels.hpp).
#include "simd_avx2.hpp"

#include "tritfabric/kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace tritfabric::kern {

using simd::hsum_float_8;

// ===========================================================================
// Reference kernels (oracle-literal)
// ===========================================================================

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

// ===========================================================================
// Optimized indexer scoring
// ===========================================================================

namespace {

// One Q8_0 block -> 32 f32 (dequantize_row_q8_0: float(q) * d, exact).
inline void dequant_block_q8_0(const BlockQ8_0& b, float* y) {
    const __m256 d = _mm256_set1_ps(_cvtsh_ss(b.d));
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs + 16));
    _mm256_store_ps(y + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d));
    _mm256_store_ps(y + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), d));
    _mm256_store_ps(y + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d));
    _mm256_store_ps(y + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), d));
}

// ggml_vec_dot_f32 (AVX2 branch) for n = 128: GGML_F32_STEP 32 with 4 accumulators, then
// GGML_F32x8_REDUCE — the instruction sequence of dot_f32_ggml(128, x, y).
inline float dot128_ggml(const float* x, const float* y) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < kQsaIdxDim; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 0), _mm256_load_ps(y + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_load_ps(y + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_load_ps(y + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_load_ps(y + i + 24), s3);
    }
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    s0 = _mm256_add_ps(s0, s1);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    return _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
}

// lightning indexer score of one (dequantized, 32-byte aligned) key against the 4 heads
inline float score_key(const float* q, const float* k, float w) {
    float sc = 0.0f;
    for (int h = 0; h < kQsaIdxHeads; ++h) {
        const float qk = dot128_ggml(q + h * kQsaIdxDim, k);
        sc += (qk > 0.0f ? qk : 0.0f) * w;
    }
    return sc + 0.0f;
}

inline void dequant_pool(const BlockQ8_0* kb, float* k) {
    for (int b = 0; b < kQsaIdxBlocks; ++b) dequant_block_q8_0(kb[b], k + b * QK8_0);
}

}  // namespace

void qsa_score_pools_q8(const float* q, const BlockQ8_0* pooled, int p0, int p1, float w, float* score) {
    alignas(32) float k[kQsaIdxDim];
    for (int p = p0; p < p1; ++p) {
        dequant_pool(pooled + static_cast<size_t>(p) * kQsaIdxBlocks, k);
        score[p] = score_key(q, k, w);
    }
}

void qsa_score_pools_q8_batch(const float* q, int64_t ldq, int n_tok, const int* nv, const BlockQ8_0* pooled, float w,
                              float* score, int64_t ld_score, float* tile) {
    int nv_max = 0;
    for (int t = 0; t < n_tok; ++t) nv_max = std::max(nv_max, nv[t]);
    for (int p0 = 0; p0 < nv_max; p0 += kQsaScoreTile) {
        const int p1 = std::min(nv_max, p0 + kQsaScoreTile);
        for (int p = p0; p < p1; ++p)
            dequant_pool(pooled + static_cast<size_t>(p) * kQsaIdxBlocks, tile + static_cast<size_t>(p - p0) * kQsaIdxDim);
        for (int t = 0; t < n_tok; ++t) {
            const int pe = std::min(p1, nv[t]);
            const float* qt = q + static_cast<int64_t>(t) * ldq;
            float* st = score + static_cast<int64_t>(t) * ld_score;
            for (int p = p0; p < pe; ++p) st[p] = score_key(qt, tile + static_cast<size_t>(p - p0) * kQsaIdxDim, w);
        }
    }
}

// ===========================================================================
// Exact Top-K: per-slice candidates + merge
// ===========================================================================

namespace {

// Valid scores are non-negative floats (ReLU-weighted sums; +inf allowed). Their IEEE bit
// patterns order like the values, and every other pattern (NaN, negative, -0.0) is larger
// than +inf's 0x7F800000 when read as unsigned, so one compare validates.
constexpr uint32_t kMaxValidKey = 0x7F800000u;

inline uint32_t key_of(float s) { return std::bit_cast<uint32_t>(s); }

// k-th largest key (1 <= k <= n) by a 3-level radix select (12 + 10 + 10 bits), with the
// exact counts of keys above it and equal to it. key(i) yields key i (all <= kMaxValidKey);
// buf (capacity n) receives the in-place compactions and may alias the key source when the
// source is a uint32 array read in order.
template <class Key>
uint32_t kth_largest(int n, int k, Key&& key, uint32_t* hist, uint32_t* buf, int* c_gt, int* c_eq) {
    std::memset(hist, 0, static_cast<size_t>(kQsaHistBins) * sizeof(uint32_t));
    uint32_t kmax = 0;
    for (int i = 0; i < n; ++i) {
        const uint32_t u = key(i);
        hist[u >> 20]++;
        kmax = std::max(kmax, u);
    }
    int above = 0;
    int b1 = static_cast<int>(kmax >> 20);
    while (above + static_cast<int>(hist[b1]) < k) above += static_cast<int>(hist[b1--]);

    int m = 0;
    for (int i = 0; i < n; ++i) {
        const uint32_t u = key(i);
        if (static_cast<int>(u >> 20) == b1) buf[m++] = u;
    }
    std::memset(hist, 0, 1024 * sizeof(uint32_t));
    for (int i = 0; i < m; ++i) hist[(buf[i] >> 10) & 1023u]++;
    int b2 = 1023;
    while (above + static_cast<int>(hist[b2]) < k) above += static_cast<int>(hist[b2--]);

    int m2 = 0;
    for (int i = 0; i < m; ++i)
        if (static_cast<int>((buf[i] >> 10) & 1023u) == b2) buf[m2++] = buf[i];
    std::memset(hist, 0, 1024 * sizeof(uint32_t));
    for (int i = 0; i < m2; ++i) hist[buf[i] & 1023u]++;
    int b3 = 1023;
    while (above + static_cast<int>(hist[b3]) < k) above += static_cast<int>(hist[b3--]);

    *c_gt = above;
    *c_eq = static_cast<int>(hist[b3]);
    return (static_cast<uint32_t>(b1) << 20) | (static_cast<uint32_t>(b2) << 10) | static_cast<uint32_t>(b3);
}

inline int emit_tail(int pos, int kpool, int32_t* rows, int n) {
    const int n_tail = (pos + 1) % kpool;
    for (int k = n_tail - 1; k >= 0; --k) rows[n++] = pos - k;
    return n;
}

inline int emit_pool(int32_t p, int kpool, int32_t* rows, int n) {
    for (int k = 0; k < kpool; ++k) rows[n++] = p * kpool + k;
    return n;
}

}  // namespace

int qsa_topk_slice(const float* score, int p0, int p1, int k, uint32_t* hist, uint32_t* cand_key, int32_t* cand_pool,
                   bool* bad) {
    const int n = p1 - p0;
    const float* s = score + p0;
    uint32_t kmax = 0;
    for (int i = 0; i < n; ++i) kmax = std::max(kmax, key_of(s[i]));
    *bad = kmax > kMaxValidKey;
    if (*bad) return 0;
    if (n <= k) {
        for (int i = 0; i < n; ++i) {
            cand_key[i] = key_of(s[i]);
            cand_pool[i] = p0 + i;
        }
        return n;
    }
    int c_gt = 0, c_eq = 0;
    // cand_key doubles as the radix compaction buffer (capacity n); keys are re-read from s
    const uint32_t u = kth_largest(n, k, [s](int i) { return key_of(s[i]); }, hist, cand_key, &c_gt, &c_eq);
    int c = 0;
    for (int i = 0; i < n; ++i) {
        const uint32_t ki = key_of(s[i]);
        if (ki >= u) {
            cand_key[c] = ki;
            cand_pool[c] = p0 + i;
            ++c;
        }
    }
    return c;  // == c_gt + c_eq >= k
}

int qsa_topk_merge(const uint32_t* const* cand_key, const int32_t* const* cand_pool, const int* cand_cnt, int n_slices,
                   int k, int pos, int kpool, uint32_t* hist, uint32_t* scratch, int32_t* rows_out) {
    int total = 0;
    for (int s = 0; s < n_slices; ++s) {
        std::memcpy(scratch + total, cand_key[s], static_cast<size_t>(cand_cnt[s]) * sizeof(uint32_t));
        total += cand_cnt[s];
    }
    if (total < k) return -1;
    int c_gt = 0, c_eq = 0;
    const uint32_t v = kth_largest(total, k, [scratch](int i) { return scratch[i]; }, hist, scratch, &c_gt, &c_eq);
    if (c_gt + c_eq != k) return -1;  // a tie straddles the boundary: replay the oracle's order
    int n = 0;
    for (int s = 0; s < n_slices; ++s) {
        const uint32_t* ck = cand_key[s];
        const int32_t* cp = cand_pool[s];
        for (int i = 0; i < cand_cnt[s]; ++i)
            if (ck[i] >= v) n = emit_pool(cp[i], kpool, rows_out, n);
    }
    return emit_tail(pos, kpool, rows_out, n);
}

int qsa_rows_all(int nv, int pos, int kpool, int32_t* rows_out) {
    int n = 0;
    for (int p = 0; p < nv; ++p) n = emit_pool(p, kpool, rows_out, n);
    return emit_tail(pos, kpool, rows_out, n);
}

int qsa_rows_valid(const float* score, int nv, int pos, int kpool, int32_t* rows_out) {
    int n = 0;
    for (int p = 0; p < nv; ++p)
        if (score[p] > -INFINITY) n = emit_pool(p, kpool, rows_out, n);  // top_k_mask: !(s > -inf) is dropped
    return emit_tail(pos, kpool, rows_out, n);
}

int qsa_topk_replay(const float* score, int nv, int k, int pos, int kpool, bool scalar_scan, int32_t* heap,
                    uint64_t* bits, int32_t* rows_out) {
    // std::partial_sort(idx, idx + k, idx + n_pool_pad, score[a] > score[b]) with idx = iota:
    // make_heap over [0, k), then for every later index x with score[x] > score[top] the top
    // is replaced through _Pop_heap_hole_unchecked(first, mid, next, x). std::pop_heap over
    // [first, mid] with *mid = x runs the identical _Pop_heap_hole_by_index(first, 0, k, x)
    // (only the evicted element's destination differs). Indices >= nv hold -inf and never
    // pass the test, and the final _Sort_heap only permutes the selected set.
    auto pred = [score](int32_t a, int32_t b) { return score[a] > score[b]; };
    for (int i = 0; i < k; ++i) heap[i] = i;
    std::make_heap(heap, heap + k, pred);
    auto offer = [&](int32_t x) {
        if (pred(x, heap[0])) {
            heap[k] = x;
            std::pop_heap(heap, heap + k + 1, pred);
        }
    };
    int x = k;
    if (!scalar_scan) {
        // Without NaN the top score never decreases, so an element that fails against an
        // earlier top fails against every later one: test 8 at a time, re-test the hits.
        __m256 top = _mm256_set1_ps(score[heap[0]]);
        for (; x + 8 <= nv; x += 8) {
            unsigned m = static_cast<unsigned>(
                _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(score + x), top, _CMP_GT_OQ)));
            if (!m) continue;
            while (m) {
                offer(x + std::countr_zero(m));
                m &= m - 1;
            }
            top = _mm256_set1_ps(score[heap[0]]);
        }
    }
    for (; x < nv; ++x) offer(x);

    const int nw = (nv + 63) / 64;
    std::memset(bits, 0, static_cast<size_t>(nw) * sizeof(uint64_t));
    for (int i = 0; i < k; ++i) {
        const int32_t p = heap[i];
        if (score[p] > -INFINITY) bits[p >> 6] |= uint64_t{1} << (p & 63);
    }
    int n = 0;
    for (int w = 0; w < nw; ++w)
        for (uint64_t b = bits[w]; b; b &= b - 1) n = emit_pool(w * 64 + std::countr_zero(b), kpool, rows_out, n);
    return emit_tail(pos, kpool, rows_out, n);
}

// ===========================================================================
// GQA-8 compact-row Q8_0 sparse flash attention
// ===========================================================================

namespace {

constexpr int kKPrefetchRows = 3;  // K rows prefetched ahead in the K pass

template <auto Hint = _MM_HINT_T0>
inline void prefetch_row272(const BlockQ8_0* p) {  // 8 blocks = 272 B, 5 cache lines at any 16-B offset
    const char* c = reinterpret_cast<const char*>(p);
    _mm_prefetch(c, Hint);
    _mm_prefetch(c + 64, Hint);
    _mm_prefetch(c + 128, Hint);
    _mm_prefetch(c + 192, Hint);
    _mm_prefetch(c + 256, Hint);
}

inline void prefetch_blocks(const BlockQ8_0* p, int nb) {
    const char* c = reinterpret_cast<const char*>(p);
    const int bytes = nb * static_cast<int>(sizeof(BlockQ8_0));
    for (int off = 0; off < bytes + 63; off += 64) _mm_prefetch(c + std::min(off, bytes - 1), _MM_HINT_T0);
}

}  // namespace

void fa_prepare_q(const float* q, FaQGroup& g) {
    for (int h = 0; h < kFaGqa; ++h) {
        quantize_row_q8_0(q + h * kFaHeadDim, g.qq[h], kFaHeadDim);
        for (int b = 0; b < kFaBlocks; ++b) g.dq[b][h] = _cvtsh_ss(g.qq[h][b].d);
    }
}

void fa_kdots_gqa8(const BlockQ8_0* k_head, size_t cell_stride_blocks, const int32_t* rows, int n, const FaQGroup& g,
                   float scale, float* s, const BlockQ8_0* v_prefetch) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int i = 0; i < std::min(n, kKPrefetchRows); ++i)
        prefetch_row272(k_head + static_cast<size_t>(rows[i]) * cell_stride_blocks);
    for (int i = 0; i < n; ++i) {
        if (i + kKPrefetchRows < n) {
            const size_t off = static_cast<size_t>(rows[i + kKPrefetchRows]) * cell_stride_blocks;
            prefetch_row272(k_head + off);
            // warm the V row for the later V pass (the softmax pass in between touches no KV)
            if (v_prefetch) prefetch_row272<_MM_HINT_T1>(v_prefetch + off);
        }
        const BlockQ8_0* kb = k_head + static_cast<size_t>(rows[i]) * cell_stride_blocks;
        __m256 acc[kFaGqa];
        for (int h = 0; h < kFaGqa; ++h) acc[h] = _mm256_setzero_ps();
        for (int b = 0; b < kFaBlocks; ++b) {
            // ggml_vec_dot_q8_0_q8_0 (x = K row, y = Q): d = fp16(x.d) * fp16(y.d),
            // q = sum_i16_pairs(maddubs(|x|, sign(y, x))), acc = fma(d, q, acc)
            const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kb[b].qs));
            const __m256i ax = _mm256_sign_epi8(qx, qx);
            const __m256 d8 = _mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(kb[b].d)), _mm256_load_ps(g.dq[b]));
            for (int h = 0; h < kFaGqa; ++h) {
                const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g.qq[h][b].qs));
                const __m256i sy = _mm256_sign_epi8(qy, qx);
                const __m256 qv = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, _mm256_maddubs_epi16(ax, sy)));
                const __m256 d = _mm256_permutevar8x32_ps(d8, _mm256_set1_epi32(h));
                acc[h] = _mm256_fmadd_ps(d, qv, acc[h]);
            }
        }
        float* si = s + static_cast<size_t>(i) * kFaGqa;
        for (int h = 0; h < kFaGqa; ++h) {
            float v = hsum_float_8(acc[h]);
            v = v * scale;
            v += 0.0f;  // kept cell: mask value 0
            si[h] = v;
        }
    }
}

void fa_rowmax_gqa8(const float* s, int n, float* m8) {
    __m256 M = _mm256_loadu_ps(m8);
    for (int i = 0; i < n; ++i) {
        const __m256 sv = _mm256_loadu_ps(s + static_cast<size_t>(i) * kFaGqa);
        M = _mm256_blendv_ps(M, sv, _mm256_cmp_ps(sv, M, _CMP_GT_OQ));  // s > M ? s : M
    }
    _mm256_storeu_ps(m8, M);
}

void fa_softmax_gqa8(const float* s, int n, float* m8, float* ms, float* vs, uint8_t* nm, bool fast_math) {
    __m256 M = _mm256_loadu_ps(m8);
    const __m256 one = _mm256_set1_ps(1.0f);
    if (fast_math) {
        for (int i = 0; i < n; ++i) {
            const __m256 sv = _mm256_loadu_ps(s + static_cast<size_t>(i) * kFaGqa);
            const __m256 gt = _mm256_cmp_ps(sv, M, _CMP_GT_OQ);
            const __m256 arg = _mm256_blendv_ps(_mm256_sub_ps(sv, M), _mm256_sub_ps(M, sv), gt);
            M = _mm256_blendv_ps(M, sv, gt);
            const __m256 ev = simd::v_expf(arg);
            _mm256_storeu_ps(ms + static_cast<size_t>(i) * kFaGqa, _mm256_blendv_ps(one, ev, gt));
            _mm256_storeu_ps(vs + static_cast<size_t>(i) * kFaGqa, _mm256_blendv_ps(ev, one, gt));
            nm[i] = static_cast<uint8_t>(_mm256_movemask_ps(gt));
        }
        _mm256_storeu_ps(m8, M);
        return;
    }
    alignas(32) float arg[kFaGqa];
    alignas(32) float e[kFaGqa];
    for (int i = 0; i < n; ++i) {
        const __m256 sv = _mm256_loadu_ps(s + static_cast<size_t>(i) * kFaGqa);
        const __m256 gt = _mm256_cmp_ps(sv, M, _CMP_GT_OQ);
        // new max: expf(Mold - M) with M = s ; otherwise expf(s - M)
        _mm256_store_ps(arg, _mm256_blendv_ps(_mm256_sub_ps(sv, M), _mm256_sub_ps(M, sv), gt));
        M = _mm256_blendv_ps(M, sv, gt);
        for (int h = 0; h < kFaGqa; ++h) e[h] = std::exp(arg[h]);
        const __m256 ev = _mm256_load_ps(e);
        _mm256_storeu_ps(ms + static_cast<size_t>(i) * kFaGqa, _mm256_blendv_ps(one, ev, gt));
        _mm256_storeu_ps(vs + static_cast<size_t>(i) * kFaGqa, _mm256_blendv_ps(ev, one, gt));
        nm[i] = static_cast<uint8_t>(_mm256_movemask_ps(gt));
    }
    _mm256_storeu_ps(m8, M);
}

void fa_vaccum_gqa8(const BlockQ8_0* v_head, size_t cell_stride_blocks, const int32_t* rows, int n, const float* ms,
                    const float* vs, const uint8_t* nm, int b0, int b1, float* acc, float* s8, float* tile) {
    const int nb = b1 - b0;
    __m256 S = s8 ? _mm256_loadu_ps(s8) : _mm256_setzero_ps();
    for (int i = 0; i < std::min(n, kFaTileRows); ++i)
        prefetch_blocks(v_head + static_cast<size_t>(rows[i]) * cell_stride_blocks + b0, nb);
    for (int t0 = 0; t0 < n; t0 += kFaTileRows) {
        const int cnt = std::min(kFaTileRows, n - t0);
        // prefetch the next tile's V blocks of this thread's block range
        for (int i = t0 + kFaTileRows; i < std::min(n, t0 + 2 * kFaTileRows); ++i)
            prefetch_blocks(v_head + static_cast<size_t>(rows[i]) * cell_stride_blocks + b0, nb);
        // dequantize (v_to_float = dequantize_row_q8_0) the tile once for all 8 heads
        for (int i = 0; i < cnt; ++i) {
            const BlockQ8_0* vb = v_head + static_cast<size_t>(rows[t0 + i]) * cell_stride_blocks;
            for (int j = 0; j < nb; ++j) dequant_block_q8_0(vb[b0 + j], tile + (static_cast<size_t>(i) * nb + j) * QK8_0);
        }
        // S = S*ms + vs per row (two roundings, like the oracle's scalar update)
        if (s8)
            for (int i = 0; i < cnt; ++i) {
                const size_t r = static_cast<size_t>(t0 + i) * kFaGqa;
                S = _mm256_add_ps(_mm256_mul_ps(S, _mm256_loadu_ps(ms + r)), _mm256_loadu_ps(vs + r));
            }
        // VKQ: per head pair and block, the accumulators live in registers across the tile
        for (int hp = 0; hp < kFaGqa / 2; ++hp) {
            const int h0 = 2 * hp;
            const int h1 = 2 * hp + 1;
            for (int j = 0; j < nb; ++j) {
                float* p0 = acc + static_cast<size_t>(h0) * kFaHeadDim + (b0 + j) * QK8_0;
                float* p1 = acc + static_cast<size_t>(h1) * kFaHeadDim + (b0 + j) * QK8_0;
                __m256 a0 = _mm256_load_ps(p0), a1 = _mm256_load_ps(p0 + 8), a2 = _mm256_load_ps(p0 + 16),
                       a3 = _mm256_load_ps(p0 + 24);
                __m256 c0 = _mm256_load_ps(p1), c1 = _mm256_load_ps(p1 + 8), c2 = _mm256_load_ps(p1 + 16),
                       c3 = _mm256_load_ps(p1 + 24);
                for (int i = 0; i < cnt; ++i) {
                    const size_t r = static_cast<size_t>(t0 + i);
                    const unsigned m = (static_cast<unsigned>(nm[r]) >> h0) & 3u;
                    if (m) [[unlikely]] {  // new running max: ggml_vec_scale_f32(VKQ, ms)
                        if (m & 1u) {
                            const __m256 f = _mm256_set1_ps(ms[r * kFaGqa + h0]);
                            a0 = _mm256_mul_ps(a0, f);
                            a1 = _mm256_mul_ps(a1, f);
                            a2 = _mm256_mul_ps(a2, f);
                            a3 = _mm256_mul_ps(a3, f);
                        }
                        if (m & 2u) {
                            const __m256 f = _mm256_set1_ps(ms[r * kFaGqa + h1]);
                            c0 = _mm256_mul_ps(c0, f);
                            c1 = _mm256_mul_ps(c1, f);
                            c2 = _mm256_mul_ps(c2, f);
                            c3 = _mm256_mul_ps(c3, f);
                        }
                    }
                    // ggml_vec_mad_f32(VKQ, V32, vs): VKQ = fma(V32, vs, VKQ)
                    const float* v = tile + (static_cast<size_t>(i) * nb + j) * QK8_0;
                    const __m256 w0 = _mm256_broadcast_ss(vs + r * kFaGqa + h0);
                    const __m256 w1 = _mm256_broadcast_ss(vs + r * kFaGqa + h1);
                    const __m256 v0 = _mm256_load_ps(v), v1 = _mm256_load_ps(v + 8), v2 = _mm256_load_ps(v + 16),
                                 v3 = _mm256_load_ps(v + 24);
                    a0 = _mm256_fmadd_ps(v0, w0, a0);
                    a1 = _mm256_fmadd_ps(v1, w0, a1);
                    a2 = _mm256_fmadd_ps(v2, w0, a2);
                    a3 = _mm256_fmadd_ps(v3, w0, a3);
                    c0 = _mm256_fmadd_ps(v0, w1, c0);
                    c1 = _mm256_fmadd_ps(v1, w1, c1);
                    c2 = _mm256_fmadd_ps(v2, w1, c2);
                    c3 = _mm256_fmadd_ps(v3, w1, c3);
                }
                _mm256_store_ps(p0, a0);
                _mm256_store_ps(p0 + 8, a1);
                _mm256_store_ps(p0 + 16, a2);
                _mm256_store_ps(p0 + 24, a3);
                _mm256_store_ps(p1, c0);
                _mm256_store_ps(p1 + 8, c1);
                _mm256_store_ps(p1 + 16, c2);
                _mm256_store_ps(p1 + 24, c3);
            }
        }
    }
    if (s8) _mm256_storeu_ps(s8, S);
}

void fa_ssum_gqa8(const float* ms, const float* vs, int n, float* s8) {
    __m256 S = _mm256_loadu_ps(s8);
    for (int i = 0; i < n; ++i) {
        const size_t r = static_cast<size_t>(i) * kFaGqa;
        S = _mm256_add_ps(_mm256_mul_ps(S, _mm256_loadu_ps(ms + r)), _mm256_loadu_ps(vs + r));
    }
    _mm256_storeu_ps(s8, S);
}

void fa_finish_gqa8(const float* acc, const float* s8, int b0, int b1, float* out, int64_t ld) {
    for (int h = 0; h < kFaGqa; ++h) {
        const float S = s8[h];
        const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
        const __m256 vi = _mm256_set1_ps(S_inv);
        const float* a = acc + static_cast<size_t>(h) * kFaHeadDim;
        float* o = out + static_cast<int64_t>(h) * ld;
        for (int j = b0 * QK8_0; j < b1 * QK8_0; j += 8) _mm256_storeu_ps(o + j, _mm256_mul_ps(_mm256_load_ps(a + j), vi));
    }
}

void fa_q8_sparse_gqa8(const float* q, const BlockQ8_0* k_head, const BlockQ8_0* v_head, size_t cell_stride_blocks,
                       const int32_t* rows, int n_rows, float scale, float* out, float* scratch, bool fast_math) {
    FaQGroup g;
    fa_prepare_q(q, g);
    float* acc = scratch;                                               // [8][256]
    float* tile = acc + kFaGqa * kFaHeadDim;                            // [16][256]
    float* s = tile + kFaTileRows * kFaHeadDim;                         // [16][8]
    float* ms = s + kFaTileRows * kFaGqa;
    float* vs = ms + kFaTileRows * kFaGqa;
    uint8_t* nm = reinterpret_cast<uint8_t*>(vs + kFaTileRows * kFaGqa);  // [16]
    std::memset(acc, 0, sizeof(float) * kFaGqa * kFaHeadDim);
    alignas(32) float m8[kFaGqa];
    alignas(32) float s8[kFaGqa];
    for (int h = 0; h < kFaGqa; ++h) {
        m8[h] = -INFINITY;
        s8[h] = 0.0f;
    }
    for (int t0 = 0; t0 < n_rows; t0 += kFaTileRows) {
        const int cnt = std::min(kFaTileRows, n_rows - t0);
        fa_kdots_gqa8(k_head, cell_stride_blocks, rows + t0, cnt, g, scale, s);
        fa_softmax_gqa8(s, cnt, m8, ms, vs, nm, fast_math);
        fa_vaccum_gqa8(v_head, cell_stride_blocks, rows + t0, cnt, ms, vs, nm, 0, kFaBlocks, acc, s8, tile);
    }
    fa_finish_gqa8(acc, s8, 0, kFaBlocks, out, kFaHeadDim);
}

}  // namespace tritfabric::kern
