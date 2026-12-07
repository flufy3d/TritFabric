// TritFabric — Host-side lossless FOR-32 BF16 Decode packer & AVX2+BMI2 GEMV kernels.
// See bf16_for32.hpp for the wire layout and numerical contract.
#include "simd_avx2.hpp"  // must precede other code: clang fp contract(off)

#include "tritfabric/bf16_for32.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace tritfabric::for32 {

namespace {

// Lane-paired permutation of 32 weights so that:
//   W0 = unpacklo_epi8(raw_rot, exp) -> bf0 = rotr16(W0, 1) -> f0/f1 = unpack{lo,hi}_epi16(0, bf0)
//   W1 = unpackhi_epi8(raw_rot, exp) -> bf1 = rotr16(W1, 1) -> f2/f3 = unpack{lo,hi}_epi16(0, bf1)
// lands in the exact lane-paired activation order [0..3,8..11], [4..7,12..15], [16..19,24..27],
// [20..23,28..31] expected by ggml_vec_dot_bf16 / xjit::trunk::bf16_act(..., lane_paired=true).
constexpr int kPerm32[32] = {
    0,  1,  2,  3,  4,  5,  6,  7,
    16, 17, 18, 19, 20, 21, 22, 23,
    8,  9,  10, 11, 12, 13, 14, 15,
    24, 25, 26, 27, 28, 29, 30, 31,
};

constexpr uint64_t kEvenBits = 0x5555555555555555ULL;
constexpr uint64_t kOddBits  = 0xAAAAAAAAAAAAAAAAULL;

void encode_block(const uint16_t* w, uint8_t& out_min, uint8_t& out_k, std::vector<uint8_t>& out) {
    uint32_t lo = 255, hi = 0;
    uint8_t exps[32];
    uint8_t raws[32];
    for (int p = 0; p < 32; ++p) {
        const uint16_t x = w[kPerm32[p]];
        const uint32_t e = (x >> 7) & 0xFFu;
        lo = std::min(lo, e);
        hi = std::max(hi, e);
        exps[p] = static_cast<uint8_t>(e);
        // Rotate (sign:1 | mant:7) left by 1 into (mant:7 | sign:1) so that 16-bit word
        // [exp:8 | mant:7 | sign:1] rotates right by 1 directly into IEEE BF16 [sign|exp|mant].
        raws[p] = static_cast<uint8_t>(((x & 0x7Fu) << 1) | ((x >> 15) & 1u));
    }
    const uint32_t k = static_cast<uint32_t>(std::bit_width(hi - lo));
    out_min = static_cast<uint8_t>(lo);
    out_k = static_cast<uint8_t>(k);

    const size_t pos = out.size();
    out.resize(pos + 32 + 4 * static_cast<size_t>(k), 0);
    std::memcpy(out.data() + pos, raws, 32);
    uint8_t* dp = out.data() + pos + 32;

    if (k == 0) return;
    if (k == 1) {
        uint32_t b0 = 0;
        for (int p = 0; p < 32; ++p) {
            const uint32_t d = exps[p] - lo;
            const int q = (p & 7) * 4 + (p >> 3);
            b0 |= (d & 1u) << q;
        }
        std::memcpy(dp, &b0, 4);
        return;
    }

    // k >= 2: first 8 bytes hold packed 2-bit low deltas (bits 1..0) matching vpbroadcastq+vpsrlvd.
    uint8_t lo2[8] = {};
    for (int p = 0; p < 32; ++p) {
        const uint32_t d = exps[p] - lo;
        lo2[p & 7] |= static_cast<uint8_t>((d & 3u) << ((p >> 3) * 2));
    }
    std::memcpy(dp, lo2, 8);
    // Bitplanes 2..k-1: 4 bytes each, bit q = (p & 7) * 4 + (p >> 3) pairs cleanly via _pdep_u64.
    for (uint32_t bit = 2; bit < k; ++bit) {
        uint32_t plane = 0;
        for (int p = 0; p < 32; ++p) {
            const uint32_t d = exps[p] - lo;
            const int q = (p & 7) * 4 + (p >> 3);
            plane |= ((d >> bit) & 1u) << q;
        }
        std::memcpy(dp + 8 + 4 * static_cast<size_t>(bit - 2), &plane, 4);
    }
}

inline __m256i unpack_2bit_u64(uint64_t packed, __m256i v_shift, __m256i v_03) {
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi64x(static_cast<int64_t>(packed)), v_shift), v_03);
}

// Rare fallback for k in {0, 1, 5, 6, 7, 8} (<0.25% of blocks on Qwen4 BF16).
__m256i decode_exp_slow(const uint8_t* dp, uint32_t min_exp, uint32_t k, __m256i v_shift, __m256i v_03) {
    __m256i delta = _mm256_setzero_si256();
    if (k == 1) {
        uint32_t b0 = 0;
        std::memcpy(&b0, dp, 4);
        delta = unpack_2bit_u64(_pdep_u64(b0, kEvenBits), v_shift, v_03);
    } else if (k >= 5) {
        uint64_t lo2 = 0;
        uint32_t b2 = 0, b3 = 0, b4 = 0, b5 = 0;
        std::memcpy(&lo2, dp, 8);
        std::memcpy(&b2, dp + 8, 4);
        std::memcpy(&b3, dp + 12, 4);
        std::memcpy(&b4, dp + 16, 4);
        if (k >= 6) std::memcpy(&b5, dp + 20, 4);
        const uint64_t hi2 = _pdep_u64(b2, kEvenBits) | _pdep_u64(b3, kOddBits);
        const uint64_t hi4 = _pdep_u64(b4, kEvenBits) | _pdep_u64(b5, kOddBits);
        delta = _mm256_or_si256(unpack_2bit_u64(lo2, v_shift, v_03),
                                _mm256_slli_epi16(unpack_2bit_u64(hi2, v_shift, v_03), 2));
        delta = _mm256_or_si256(delta, _mm256_slli_epi16(unpack_2bit_u64(hi4, v_shift, v_03), 4));
        if (k >= 7) {
            uint32_t b6 = 0, b7 = 0;
            std::memcpy(&b6, dp + 24, 4);
            if (k >= 8) std::memcpy(&b7, dp + 28, 4);
            const uint64_t hi6 = _pdep_u64(b6, kEvenBits) | _pdep_u64(b7, kOddBits);
            delta = _mm256_or_si256(delta, _mm256_slli_epi16(unpack_2bit_u64(hi6, v_shift, v_03), 6));
        }
    }
    return _mm256_add_epi8(delta, _mm256_set1_epi8(static_cast<char>(min_exp)));
}

// Fast branchless exponent unpack for k in {2, 3, 4} (99.79% of all Qwen4 BF16 blocks).
inline __m256i decode_exp(const uint8_t* dp, uint32_t min_exp, uint32_t k, __m256i v_shift, __m256i v_03) {
    if (k >= 2 && k <= 4) [[likely]] {
        static constexpr uint32_t kMask2[5] = {0, 0, 0, ~0u, ~0u};
        static constexpr uint32_t kMask3[5] = {0, 0, 0, 0, ~0u};
        uint64_t lo2;
        uint32_t b2, b3;
        std::memcpy(&lo2, dp, 8);
        std::memcpy(&b2, dp + 8, 4);
        std::memcpy(&b3, dp + 12, 4);
        b2 &= kMask2[k];
        b3 &= kMask3[k];
        const uint64_t hi2 = _pdep_u64(b2, kEvenBits) | _pdep_u64(b3, kOddBits);
        const __m256i v0 = unpack_2bit_u64(lo2, v_shift, v_03);
        const __m256i v1 = _mm256_slli_epi16(unpack_2bit_u64(hi2, v_shift, v_03), 2);
        return _mm256_add_epi8(_mm256_or_si256(v0, v1), _mm256_set1_epi8(static_cast<char>(min_exp)));
    }
    return decode_exp_slow(dp, min_exp, k, v_shift, v_03);
}

inline void accum_block_1tok(const uint8_t*& p, uint32_t min_exp, uint32_t k, const float* a, __m256* c,
                             __m256i v_shift, __m256i v_03, __m256i z) {
    const __m256i v_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i v_exp = decode_exp(p + 32, min_exp, k, v_shift, v_03);
    p += 32 + 4 * static_cast<size_t>(k);

    const __m256i w0 = _mm256_unpacklo_epi8(v_raw, v_exp);
    const __m256i bf0 = _mm256_or_si256(_mm256_srli_epi16(w0, 1), _mm256_slli_epi16(w0, 15));
    const __m256 f0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, bf0));
    const __m256 f1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, bf0));
    c[0] = _mm256_add_ps(_mm256_mul_ps(f0, _mm256_loadu_ps(a + 0)), c[0]);
    c[1] = _mm256_add_ps(_mm256_mul_ps(f1, _mm256_loadu_ps(a + 8)), c[1]);

    const __m256i w1 = _mm256_unpackhi_epi8(v_raw, v_exp);
    const __m256i bf1 = _mm256_or_si256(_mm256_srli_epi16(w1, 1), _mm256_slli_epi16(w1, 15));
    const __m256 f2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, bf1));
    const __m256 f3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, bf1));
    c[2] = _mm256_add_ps(_mm256_mul_ps(f2, _mm256_loadu_ps(a + 16)), c[2]);
    c[3] = _mm256_add_ps(_mm256_mul_ps(f3, _mm256_loadu_ps(a + 24)), c[3]);
}

inline void accum_block_2tok(const uint8_t*& p, uint32_t min_exp, uint32_t k, const float* a0, const float* a1,
                             __m256* c0, __m256* c1, __m256i v_shift, __m256i v_03, __m256i z) {
    const __m256i v_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i v_exp = decode_exp(p + 32, min_exp, k, v_shift, v_03);
    p += 32 + 4 * static_cast<size_t>(k);

    const __m256i w0 = _mm256_unpacklo_epi8(v_raw, v_exp);
    const __m256i bf0 = _mm256_or_si256(_mm256_srli_epi16(w0, 1), _mm256_slli_epi16(w0, 15));
    const __m256 f0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, bf0));
    const __m256 f1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, bf0));
    c0[0] = _mm256_add_ps(_mm256_mul_ps(f0, _mm256_loadu_ps(a0 + 0)), c0[0]);
    c1[0] = _mm256_add_ps(_mm256_mul_ps(f0, _mm256_loadu_ps(a1 + 0)), c1[0]);
    c0[1] = _mm256_add_ps(_mm256_mul_ps(f1, _mm256_loadu_ps(a0 + 8)), c0[1]);
    c1[1] = _mm256_add_ps(_mm256_mul_ps(f1, _mm256_loadu_ps(a1 + 8)), c1[1]);

    const __m256i w1 = _mm256_unpackhi_epi8(v_raw, v_exp);
    const __m256i bf1 = _mm256_or_si256(_mm256_srli_epi16(w1, 1), _mm256_slli_epi16(w1, 15));
    const __m256 f2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, bf1));
    const __m256 f3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, bf1));
    c0[2] = _mm256_add_ps(_mm256_mul_ps(f2, _mm256_loadu_ps(a0 + 16)), c0[2]);
    c1[2] = _mm256_add_ps(_mm256_mul_ps(f2, _mm256_loadu_ps(a1 + 16)), c1[2]);
    c0[3] = _mm256_add_ps(_mm256_mul_ps(f3, _mm256_loadu_ps(a0 + 24)), c0[3]);
    c1[3] = _mm256_add_ps(_mm256_mul_ps(f3, _mm256_loadu_ps(a1 + 24)), c1[3]);
}

// Exact ggml_vec_dot_bf16 / bf16_row_paired reduction tree.
inline float reduce_paired(const __m256* c) {
    const __m256 p = _mm256_add_ps(c[0], c[2]);
    const __m256 q = _mm256_add_ps(c[1], c[3]);
    const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
    const __m128 hi = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
    __m128 g = _mm_add_ps(hi, lo);
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    return _mm_cvtss_f32(g);
}

inline void prefetch_ahead(const uint8_t* p, const uint8_t* p_end, const uint8_t* pf_next) {
    constexpr ptrdiff_t kAhead = 4096;
    const uint8_t* t = p + kAhead;
    if (t < p_end) {
        _mm_prefetch(reinterpret_cast<const char*>(t), _MM_HINT_T1);
        _mm_prefetch(reinterpret_cast<const char*>(t + 64), _MM_HINT_T1);
    } else if (pf_next) {
        const ptrdiff_t over = t - p_end;
        if (over < kAhead) {
            _mm_prefetch(reinterpret_cast<const char*>(pf_next + over), _MM_HINT_T1);
            _mm_prefetch(reinterpret_cast<const char*>(pf_next + over + 64), _MM_HINT_T1);
        }
    }
}

}  // namespace

Matrix pack(const uint16_t* bf16, int64_t row_begin, int64_t row_end, int64_t n_in) {
    Matrix m;
    const int64_t nr = std::max<int64_t>(0, row_end - row_begin);
    m.n_rows = nr;
    m.row_base = row_begin;
    m.n_in = n_in;
    m.row_off.resize(static_cast<size_t>(nr) + 1, 0);
    if (nr == 0 || !supported(n_in)) return m;

    // Reserve ~75% of raw BF16 bytes to avoid reallocations.
    m.data.reserve(static_cast<size_t>(nr) * static_cast<size_t>(n_in) * 3 / 2 + 128);
    for (int64_t r = 0; r < nr; ++r) {
        m.row_off[static_cast<size_t>(r)] = m.data.size();
        const uint16_t* row = bf16 + static_cast<size_t>(row_begin + r) * static_cast<size_t>(n_in);
        for (int64_t i = 0; i < n_in; i += 64) {
            const size_t hpos = m.data.size();
            m.data.resize(hpos + 3);
            uint8_t min0 = 0, k0 = 0, min1 = 0, k1 = 0;
            encode_block(row + i, min0, k0, m.data);
            encode_block(row + i + 32, min1, k1, m.data);
            m.data[hpos + 0] = min0;
            m.data[hpos + 1] = min1;
            m.data[hpos + 2] = static_cast<uint8_t>(k0 | (k1 << 4));
        }
    }
    m.row_off[static_cast<size_t>(nr)] = m.data.size();
    m.data.resize(m.data.size() + 64, 0);  // safe tail pad for 16-byte fast-path delta reads
    return m;
}

void unpack_rows(const Matrix& m, int64_t r0, int64_t r1, uint16_t* dst) {
    if (r1 <= r0) return;
    const __m256i v_shift = _mm256_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6);
    const __m256i v_03 = _mm256_set1_epi8(0x03);
    const uint8_t* p = m.row_ptr(r0);
    const int64_t n_in = m.n_in;
    alignas(32) uint8_t raw_b[32], exp_b[32];

    for (int64_t r = r0; r < r1; ++r) {
        uint16_t* out = dst + static_cast<size_t>(r - r0) * static_cast<size_t>(n_in);
        for (int64_t i = 0; i < n_in; i += 64) {
            const uint32_t min0 = p[0], min1 = p[1], kk = p[2];
            p += 3;
            const uint32_t mins[2] = {min0, min1};
            const uint32_t ks[2] = {kk & 0xFu, kk >> 4};
            for (int blk = 0; blk < 2; ++blk) {
                std::memcpy(raw_b, p, 32);
                const __m256i ve = decode_exp(p + 32, mins[blk], ks[blk], v_shift, v_03);
                _mm256_store_si256(reinterpret_cast<__m256i*>(exp_b), ve);
                p += 32 + 4 * static_cast<size_t>(ks[blk]);
                uint16_t* ob = out + i + blk * 32;
                for (int q = 0; q < 32; ++q) {
                    const uint16_t w = static_cast<uint16_t>((static_cast<uint16_t>(exp_b[q]) << 8) | raw_b[q]);
                    ob[kPerm32[q]] = static_cast<uint16_t>((w >> 1) | (w << 15));
                }
            }
        }
    }
}

void gemv(const Matrix& m, int64_t r0, int64_t r1, const float* act, float* y, const uint8_t* pf_next) {
    if (r1 <= r0) return;
    const __m256i v_shift = _mm256_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6);
    const __m256i v_03 = _mm256_set1_epi8(0x03);
    const __m256i z = _mm256_setzero_si256();
    const uint8_t* p = m.row_ptr(r0);
    const uint8_t* p_end = m.row_ptr(r1);
    const int64_t n_in = m.n_in;

    for (int64_t r = r0; r < r1; ++r) {
        __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int64_t i = 0; i < n_in; i += 64) {
            prefetch_ahead(p, p_end, pf_next);
            const uint32_t min0 = p[0], min1 = p[1], kk = p[2];
            p += 3;
            accum_block_1tok(p, min0, kk & 0xFu, act + i, c, v_shift, v_03, z);
            accum_block_1tok(p, min1, kk >> 4, act + i + 32, c, v_shift, v_03, z);
        }
        y[r - r0] = reduce_paired(c);
    }
}

void gemv_multi(const Matrix& m, int64_t r0, int64_t r1, const void* act, size_t act_ld, int n_tok, float* y,
                int64_t ldy, const uint8_t* pf_next) {
    if (r1 <= r0 || n_tok <= 0) return;
    if (n_tok == 1) {
        gemv(m, r0, r1, static_cast<const float*>(act), y, pf_next);
        return;
    }
    const __m256i v_shift = _mm256_setr_epi32(0, 0, 2, 2, 4, 4, 6, 6);
    const __m256i v_03 = _mm256_set1_epi8(0x03);
    const __m256i z = _mm256_setzero_si256();
    const auto* ab = static_cast<const uint8_t*>(act);
    const uint8_t* p_end = m.row_ptr(r1);
    const int64_t n_in = m.n_in;

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* row_p = m.row_ptr(r);
        prefetch_ahead(row_p, p_end, pf_next);
        int t = 0;
        for (; t + 1 < n_tok; t += 2) {
            const uint8_t* p = row_p;
            const auto* a0 = reinterpret_cast<const float*>(ab + static_cast<size_t>(t) * act_ld);
            const auto* a1 = reinterpret_cast<const float*>(ab + static_cast<size_t>(t + 1) * act_ld);
            __m256 c0[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 c1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int64_t i = 0; i < n_in; i += 64) {
                if (t == 0) prefetch_ahead(p, p_end, pf_next);
                const uint32_t min0 = p[0], min1 = p[1], kk = p[2];
                p += 3;
                accum_block_2tok(p, min0, kk & 0xFu, a0 + i, a1 + i, c0, c1, v_shift, v_03, z);
                accum_block_2tok(p, min1, kk >> 4, a0 + i + 32, a1 + i + 32, c0, c1, v_shift, v_03, z);
            }
            y[static_cast<int64_t>(t) * ldy + (r - r0)] = reduce_paired(c0);
            y[static_cast<int64_t>(t + 1) * ldy + (r - r0)] = reduce_paired(c1);
        }
        if (t < n_tok) {
            const uint8_t* p = row_p;
            const auto* a = reinterpret_cast<const float*>(ab + static_cast<size_t>(t) * act_ld);
            __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int64_t i = 0; i < n_in; i += 64) {
                const uint32_t min0 = p[0], min1 = p[1], kk = p[2];
                p += 3;
                accum_block_1tok(p, min0, kk & 0xFu, a + i, c, v_shift, v_03, z);
                accum_block_1tok(p, min1, kk >> 4, a + i + 32, c, v_shift, v_03, z);
            }
            y[static_cast<int64_t>(t) * ldy + (r - r0)] = reduce_paired(c);
        }
    }
}

}  // namespace tritfabric::for32
