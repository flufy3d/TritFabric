// PTQ1_0 GEMV at the real FFN shape (M = 17408, K = 5120), 1/2/4 queries.
//
// Two weight layouts are measured:
//
//   native       block_ptq1_0 as stored by ggml (28 B / 128 weights, 1.75 bpw).
//                The AVX2 inner loop is a port of ggml_vec_dot_ptq1_0_q8_0()
//                from flufy3d/llama.cpp @18e1fa823 (see ptq.h).
//
//   reorder      load-time lossless reorder to 2 bits per trit (4 trits/byte)
//                + one fp16 scale per 128 weights (2.125 bpw, +21% bytes).
//                Within a 128-weight group, byte b holds trits at element
//                positions {b, b+32, b+64, b+96}, slot s in bits [2s, 2s+1].
//                Slot s therefore unpacks to a consecutive 32-element vector
//                (v = (byte >> 2s) & 3) that lines up exactly with one Q8
//                sub-block: the query permutation is the identity and the
//                unpack costs 7 integer uops per 128 weights.
//
// Two activation quantisations are measured against the reordered layout:
//   q8_0   32-value groups with an fp16 scale, exactly what the engine feeds
//          ggml_vec_dot_ptq1_0_q8_0
//   g128   one scale per 128 values. Same int8 dot, but the four sub-block
//          results fold with three vpaddd and are scaled once, which removes
//          four cvt+FMA+scale sequences per query per block.
//
// Trits are unsigned 0..2 in the packed form, so
//     sum((t-1) * q) = sum(t*q) - sum(q)
// and the second term is row-independent: it is precomputed per query per
// block as bias = d_q * sum(q8) and applied once per 128-block.
//
// Weights are synthetic ternary with 50% zeros / 25% -1 / 25% +1 and a random
// per-block fp16 scale. Bytes are produced by the same base-3 packer the
// reference encoder uses (--selftest proves byte equality), so the decoder is
// exercised on exactly the format the engine stores, not on a toy layout.
#include <cstdio>
#include <cstring>

#include "bench.h"
#include "common.h"
#include "ptq.h"

namespace {

constexpr int K_DIM = 5120;
constexpr int NB    = K_DIM / ptq::QK;  // 40 blocks per row

// --------------------------------------------------------------- Q8 query ---

struct Q8Query {
    alignas(64) int8_t q[K_DIM];
    float d[K_DIM / 32];
    float bias[NB];  // sum over the 4 sub-blocks of d_q * sum(q8)

    void quantize(const float* x) {
        for (int b = 0; b < K_DIM / 32; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
            const float dd = amax / 127.0f;
            const float id = dd ? 1.0f / dd : 0.0f;
            d[b] = dd;
            for (int j = 0; j < 32; ++j) {
                int v = (int)std::lroundf(x[b * 32 + j] * id);
                v = std::max(-127, std::min(127, v));
                q[b * 32 + j] = (int8_t)v;
            }
        }
        for (int b = 0; b < NB; ++b) {
            float s = 0.0f;
            for (int sub = 0; sub < 4; ++sub) {
                const int sb = b * 4 + sub;
                int qs = 0;
                for (int j = 0; j < 32; ++j) qs += q[sb * 32 + j];
                s += d[sb] * (float)qs;
            }
            bias[b] = s;
        }
    }
};

struct Q8Query128 {
    alignas(64) int8_t q[K_DIM];
    float d[NB];
    float bias[NB];  // d * sum(q) over the 128 values

    void quantize(const float* x) {
        for (int b = 0; b < NB; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(x[b * 128 + j]));
            const float dd = amax / 127.0f;
            const float id = dd ? 1.0f / dd : 0.0f;
            d[b] = dd;
            int sum = 0;
            for (int j = 0; j < 128; ++j) {
                int v = (int)std::lroundf(x[b * 128 + j] * id);
                v = std::max(-127, std::min(127, v));
                q[b * 128 + j] = (int8_t)v;
                sum += v;
            }
            bias[b] = dd * (float)sum;
        }
    }
};

// ------------------------------------------------------------- references ---

double ref_dot(const uint8_t* row_native, const Q8Query& qq) {
    double acc = 0.0;
    float  w[ptq::QK];
    for (int b = 0; b < NB; ++b) {
        ptq::dequantize_row((const ptq::block*)(row_native + (size_t)b * sizeof(ptq::block)), w, ptq::QK);
        for (int j = 0; j < ptq::QK; ++j) {
            const int k = b * ptq::QK + j;
            acc += (double)w[j] * (double)(qq.d[k / 32] * (float)qq.q[k]);
        }
    }
    return acc;
}

double ref_dot128(const uint8_t* row_native, const Q8Query128& qq) {
    double acc = 0.0;
    float  w[ptq::QK];
    for (int b = 0; b < NB; ++b) {
        ptq::dequantize_row((const ptq::block*)(row_native + (size_t)b * sizeof(ptq::block)), w, ptq::QK);
        for (int j = 0; j < ptq::QK; ++j) {
            acc += (double)w[j] * (double)(qq.d[b] * (float)qq.q[b * 128 + j]);
        }
    }
    return acc;
}

// Decode one reordered 128-weight group back to trits (verification only).
void reorder_trits(const uint8_t* group, int8_t out[ptq::QK]) {
    for (int b = 0; b < 32; ++b) {
        const uint8_t byte = group[b];
        out[b]      = (int8_t)((byte >> 0) & 3) - 1;
        out[32 + b] = (int8_t)((byte >> 2) & 3) - 1;
        out[64 + b] = (int8_t)((byte >> 4) & 3) - 1;
        out[96 + b] = (int8_t)((byte >> 6) & 3) - 1;
    }
}

// ------------------------------------------------------------ native AVX2 ---
// Port of ggml_vec_dot_ptq1_0_q8_0()'s AVX2 branch.

static inline __m256i ptq_mul_u8(__m256i x, __m256i c) {
    const __m256i lo = _mm256_and_si256(_mm256_mullo_epi16(x, c), _mm256_set1_epi16(0x00FF));
    const __m256i hi = _mm256_mullo_epi16(_mm256_and_si256(x, _mm256_set1_epi16((short)0xFF00)), c);
    return _mm256_or_si256(lo, hi);
}

static inline __m256i ptq_trit(__m256i v) {
    const __m256i vs = _mm256_xor_si256(v, _mm256_set1_epi8((char)0x80));
    const __m256i m1 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char)(85 ^ 0x80)));
    const __m256i m2 = _mm256_cmpgt_epi8(vs, _mm256_set1_epi8((char)(170 ^ 0x80)));
    return _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(m1, m2));
}

static inline __m256i ptq_dot(__m256i t, __m256i y) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i s16 = _mm256_sub_epi16(_mm256_maddubs_epi16(t, y),
                                         _mm256_maddubs_epi16(ones8, y));
    return _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
}

struct NativeConsts {
    __m256i c0, c1, c2, c3, sh2, sh3;
    NativeConsts() {
        c0 = _mm256_setr_epi16(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3);
        c1 = _mm256_setr_epi16(9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27);
        c2 = _mm256_setr_epi16(81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 1, 1, 3, 3, 3, 3);
        c3 = _mm256_setr_epi16(9, 9, 9, 9, 27, 27, 27, 27, 81, 81, 81, 81, 1, 3, 9, 27);
        sh2 = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                               4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
        sh3 = _mm256_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11,
                               4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
    }
};
const NativeConsts NC;

static inline void native_decode(const uint8_t* xb, const NativeConsts& nc,
                                 __m256i& t0, __m256i& t1, __m256i& t2, __m256i& t3) {
    const __m128i a = _mm_loadu_si128((const __m128i*)xb);
    const __m128i b = _mm_loadu_si128((const __m128i*)(xb + 12));
    const __m256i aa = _mm256_broadcastsi128_si256(a);
    const __m256i ab = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1), nc.sh2);
    const __m256i bb = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b), nc.sh3);
    t0 = ptq_trit(ptq_mul_u8(aa, nc.c0));
    t1 = ptq_trit(ptq_mul_u8(aa, nc.c1));
    t2 = ptq_trit(ptq_mul_u8(ab, nc.c2));
    t3 = ptq_trit(ptq_mul_u8(bb, nc.c3));
}

template <int NQ>
double gemv_native_t(const uint8_t* base, int64_t rows, const Q8Query* qq,
                     float* out, int nthreads) {
    const size_t row_bytes = (size_t)NB * sizeof(ptq::block);
    return tf::timed_parallel(nthreads, rows, [&](int, int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const uint8_t* xb = base + (size_t)r * row_bytes;
            __m256 acc[NQ];
            for (int i = 0; i < NQ; ++i) acc[i] = _mm256_setzero_ps();
            for (int blk = 0; blk < NB; ++blk) {
                const uint8_t* bp = xb + (size_t)blk * sizeof(ptq::block);
                __m256i t0, t1, t2, t3;
                native_decode(bp, NC, t0, t1, t2, t3);
                const float d0 = tf::f16_to_f32(((const ptq::block*)bp)->d);
                for (int qi = 0; qi < NQ; ++qi) {
                    const int8_t* y = qq[qi].q + blk * 128;
                    // ptq_dot already subtracts sum(q) (trits are 0..2), so no
                    // extra bias term here unlike the reordered kernels.
                    const __m256i p0 = ptq_dot(t0, _mm256_loadu_si256((const __m256i*)(y + 0)));
                    const __m256i p1 = ptq_dot(t1, _mm256_loadu_si256((const __m256i*)(y + 32)));
                    const __m256i p2 = ptq_dot(t2, _mm256_loadu_si256((const __m256i*)(y + 64)));
                    const __m256i p3 = ptq_dot(t3, _mm256_loadu_si256((const __m256i*)(y + 96)));
                    acc[qi] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0),
                                              _mm256_set1_ps(d0 * qq[qi].d[blk * 4 + 0]), acc[qi]);
                    acc[qi] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1),
                                              _mm256_set1_ps(d0 * qq[qi].d[blk * 4 + 1]), acc[qi]);
                    acc[qi] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2),
                                              _mm256_set1_ps(d0 * qq[qi].d[blk * 4 + 2]), acc[qi]);
                    acc[qi] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3),
                                              _mm256_set1_ps(d0 * qq[qi].d[blk * 4 + 3]), acc[qi]);
                }
            }
            for (int qi = 0; qi < NQ; ++qi) out[r * NQ + qi] = tf::hsum8(acc[qi]);
        }
    });
}

// -------------------------------------------------------------- reordered ---
// q2: 32 bytes per 128 weights, d: one fp16 per 128 weights right after the q2
// plane of the row.

template <int NQ>
double gemv_reorder_t(const uint8_t* base, int64_t rows, size_t stride,
                      const Q8Query* qq, float* out, int nthreads) {
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);

    return tf::timed_parallel(nthreads, rows, [&](int, int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const uint8_t*  q2 = base + (size_t)r * stride;
            const uint16_t* ds = (const uint16_t*)(q2 + K_DIM / 4);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            float  b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;

            for (int blk = 0; blk < NB; ++blk) {
                const __m256i pk = _mm256_loadu_si256((const __m256i*)(q2 + (size_t)blk * 32));
                const __m256i v0 = _mm256_and_si256(pk, m3);
                const __m256i v1 = _mm256_and_si256(_mm256_srli_epi16(pk, 2), m3);
                const __m256i v2 = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m3);
                // the 16-bit shift pulls bits from the high byte into the low
                // byte, so this one needs the mask as well
                const __m256i v3 = _mm256_and_si256(_mm256_srli_epi16(pk, 6), m3);

                const float  dw  = tf::f16_to_f32(ds[blk]);
                const __m256 sdw = _mm256_set1_ps(dw);

#define TF_QSTEP(QI, ACC, BIAS)                                                             \
    do {                                                                                    \
        const int8_t* y = qq[QI].q + blk * 128;                                             \
        const __m256i p0 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v0, _mm256_loadu_si256((const __m256i*)(y + 0))), ones);    \
        const __m256i p1 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v1, _mm256_loadu_si256((const __m256i*)(y + 32))), ones);   \
        const __m256i p2 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v2, _mm256_loadu_si256((const __m256i*)(y + 64))), ones);   \
        const __m256i p3 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v3, _mm256_loadu_si256((const __m256i*)(y + 96))), ones);   \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0),                                        \
              _mm256_mul_ps(sdw, _mm256_broadcastss_ps(                                      \
                  _mm_load_ss(&qq[QI].d[blk * 4 + 0]))), ACC);                               \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1),                                        \
              _mm256_mul_ps(sdw, _mm256_broadcastss_ps(                                      \
                  _mm_load_ss(&qq[QI].d[blk * 4 + 1]))), ACC);                               \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2),                                        \
              _mm256_mul_ps(sdw, _mm256_broadcastss_ps(                                      \
                  _mm_load_ss(&qq[QI].d[blk * 4 + 2]))), ACC);                               \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3),                                        \
              _mm256_mul_ps(sdw, _mm256_broadcastss_ps(                                      \
                  _mm_load_ss(&qq[QI].d[blk * 4 + 3]))), ACC);                               \
        BIAS += dw * qq[QI].bias[blk];                                                       \
    } while (0)

                TF_QSTEP(0, acc0, b0);
                if constexpr (NQ > 1) TF_QSTEP(1, acc1, b1);
                if constexpr (NQ > 2) TF_QSTEP(2, acc2, b2);
                if constexpr (NQ > 3) TF_QSTEP(3, acc3, b3);
#undef TF_QSTEP
            }
            out[r * NQ + 0] = tf::hsum8(acc0) - b0;
            if constexpr (NQ > 1) out[r * NQ + 1] = tf::hsum8(acc1) - b1;
            if constexpr (NQ > 2) out[r * NQ + 2] = tf::hsum8(acc2) - b2;
            if constexpr (NQ > 3) out[r * NQ + 3] = tf::hsum8(acc3) - b3;
        }
    });
}

template <int NQ>
double gemv_reorder_g128_t(const uint8_t* base, int64_t rows, size_t stride,
                           const Q8Query128* qq, float* out, int nthreads) {
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);

    return tf::timed_parallel(nthreads, rows, [&](int, int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const uint8_t*  q2 = base + (size_t)r * stride;
            const uint16_t* ds = (const uint16_t*)(q2 + K_DIM / 4);
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            float  b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;

            for (int blk = 0; blk < NB; ++blk) {
                const __m256i pk = _mm256_loadu_si256((const __m256i*)(q2 + (size_t)blk * 32));
                const __m256i v0 = _mm256_and_si256(pk, m3);
                const __m256i v1 = _mm256_and_si256(_mm256_srli_epi16(pk, 2), m3);
                const __m256i v2 = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m3);
                const __m256i v3 = _mm256_and_si256(_mm256_srli_epi16(pk, 6), m3);
                const float  dw  = tf::f16_to_f32(ds[blk]);
                const __m256 sdw = _mm256_set1_ps(dw);

#define TF_QSTEP128(QI, ACC, BIAS)                                                          \
    do {                                                                                    \
        const int8_t* y = qq[QI].q + blk * 128;                                             \
        const __m256i p0 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v0, _mm256_loadu_si256((const __m256i*)(y + 0))), ones);    \
        const __m256i p1 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v1, _mm256_loadu_si256((const __m256i*)(y + 32))), ones);   \
        const __m256i p2 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v2, _mm256_loadu_si256((const __m256i*)(y + 64))), ones);   \
        const __m256i p3 = _mm256_madd_epi16(                                               \
            _mm256_maddubs_epi16(v3, _mm256_loadu_si256((const __m256i*)(y + 96))), ones);   \
        const __m256i s   = _mm256_add_epi32(_mm256_add_epi32(p0, p1),                      \
                                             _mm256_add_epi32(p2, p3));                     \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s),                                        \
              _mm256_mul_ps(sdw, _mm256_broadcastss_ps(_mm_load_ss(&qq[QI].d[blk]))), ACC); \
        BIAS += dw * qq[QI].bias[blk];                                                      \
    } while (0)

                TF_QSTEP128(0, acc0, b0);
                if constexpr (NQ > 1) TF_QSTEP128(1, acc1, b1);
                if constexpr (NQ > 2) TF_QSTEP128(2, acc2, b2);
                if constexpr (NQ > 3) TF_QSTEP128(3, acc3, b3);
#undef TF_QSTEP128
            }
            out[r * NQ + 0] = tf::hsum8(acc0) - b0;
            if constexpr (NQ > 1) out[r * NQ + 1] = tf::hsum8(acc1) - b1;
            if constexpr (NQ > 2) out[r * NQ + 2] = tf::hsum8(acc2) - b2;
            if constexpr (NQ > 3) out[r * NQ + 3] = tf::hsum8(acc3) - b3;
        }
    });
}

// -------------------------------------------------------------- generation ---

inline void gen_trits(int8_t t[ptq::QK], tf::SplitMix64& rng) {
    static const int8_t lut[4] = {0, 1, -1, 0};  // 50% zero, 25% +1, 25% -1
    for (int i = 0; i < ptq::QK; i += 32) {
        const uint64_t r = rng.next();
        for (int j = 0; j < 32; ++j) t[i + j] = lut[(r >> (2 * j)) & 3];
    }
}

}  // namespace

void build_ptq_arrays(const GemvConfig& cfg, int nthreads,
                      std::vector<uint8_t>& native, std::vector<uint8_t>& reordered,
                      int64_t* rows_out, int64_t* nrb_out, int64_t* rrb_out) {
    const int64_t rows = (int64_t)cfg.M * cfg.replicas;
    const int64_t nrb  = (int64_t)NB * (int64_t)sizeof(ptq::block);
    const int64_t rrb  = cfg.K / 4 + cfg.K / 64;

    native.assign((size_t)(rows * nrb), 0);
    reordered.assign((size_t)(rows * rrb), 0);

    tf::parallel_do(nthreads, rows, [&](int, int64_t b, int64_t e) {
        int8_t  t[ptq::QK];
        uint8_t pk[32];
        for (int64_t r = b; r < e; ++r) {
            tf::SplitMix64 rng(cfg.seed ^ (uint64_t)r * 0x9E3779B97F4A7C15ull);
            uint8_t*  nrow = native.data() + (size_t)r * nrb;
            uint8_t*  rrow = reordered.data() + (size_t)r * rrb;
            uint16_t* drow = (uint16_t*)(rrow + cfg.K / 4);
            for (int blk = 0; blk < NB; ++blk) {
                gen_trits(t, rng);
                const float    d  = 0.02f * (0.5f + (float)rng.uniform());
                const uint16_t dh = tf::f32_to_f16(d);

                ptq::block blk_out;
                ptq::pack_from_trits(t, dh, blk_out);
                std::memcpy(nrow + (size_t)blk * sizeof(ptq::block), &blk_out, sizeof(blk_out));

                for (int bb = 0; bb < 32; ++bb) {
                    const uint8_t c0 = (uint8_t)(t[bb] + 1);
                    const uint8_t c1 = (uint8_t)(t[32 + bb] + 1);
                    const uint8_t c2 = (uint8_t)(t[64 + bb] + 1);
                    const uint8_t c3 = (uint8_t)(t[96 + bb] + 1);
                    pk[bb] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                }
                std::memcpy(rrow + (size_t)blk * 32, pk, 32);
                drow[blk] = dh;
            }
        }
    });

    *rows_out = rows;
    *nrb_out  = nrb;
    *rrb_out  = rrb;
}

void run_gemv(const GemvConfig& cfg, std::vector<int> thread_counts,
              std::vector<tf::GemvRow>& out, std::vector<tf::ParityRow>& parity,
              std::string* layout_notes) {
    if (cfg.K != K_DIM) {
        std::fprintf(stderr, "this harness is compiled for K=%d\n", K_DIM);
        std::exit(2);
    }

    std::vector<uint8_t> native, reordered;
    int64_t rows = 0, nrb = 0, rrb = 0;
    const double t0 = tf::now_s();
    build_ptq_arrays(cfg, 12, native, reordered, &rows, &nrb, &rrb);
    const double tgen = tf::now_s() - t0;

    std::printf("  PTQ1_0 matrix: %lld rows x %d weights = %.3f G weights (%d copies of %dx%d)\n",
                (long long)rows, cfg.K, (double)rows * cfg.K / 1e9, cfg.replicas, cfg.M, cfg.K);
    std::printf("    native    %7.2f MiB  %6.0f B/row  %.4f bpw   (built in %.2f s)\n",
                (double)native.size() / 1048576.0, (double)nrb, 8.0 * 28.0 / 128.0, tgen);
    std::printf("    reordered %7.2f MiB  %6.0f B/row  %.4f bpw\n",
                (double)reordered.size() / 1048576.0, (double)rrb, 8.0 * (double)rrb / cfg.K);
    if ((double)native.size() < 512.0 * 1048576.0 || (double)reordered.size() < 512.0 * 1048576.0) {
        std::fprintf(stderr, "  WARNING: packed weights below 512 MiB; not DRAM-bound\n");
    }

    // ---- reorder losslessness: decode both layouts, compare trits ----------
    {
        int checked = 0, bad = 0;
        for (int i = 0; i < 64; ++i) {
            const int64_t r = (int64_t)(((uint64_t)i * 7919ull + 13ull) % (uint64_t)rows);
            for (int blk = 0; blk < NB; ++blk) {
                int8_t ta[ptq::QK], tb[ptq::QK];
                ptq::block_trits(*(const ptq::block*)(native.data() + (size_t)r * nrb +
                                                     (size_t)blk * sizeof(ptq::block)), ta);
                reorder_trits(reordered.data() + (size_t)r * rrb + (size_t)blk * 32, tb);
                ++checked;
                if (std::memcmp(ta, tb, ptq::QK) != 0) ++bad;
            }
        }
        std::printf("    reorder check: %d blocks decoded both ways, %d mismatching trits\n", checked, bad);
        if (layout_notes) {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "%d blocks checked, %d mismatching", checked, bad);
            *layout_notes += buf;
        }
        parity.push_back({"reorder_lossless", 0, checked, 0.0, 0.0, true, bad == 0});
    }

    // ---- queries ----------------------------------------------------------
    Q8Query    q[4];
    Q8Query128 q128[4];
    for (int k = 0; k < 4; ++k) {
        std::vector<float> x((size_t)cfg.K);
        tf::SplitMix64 rng(0xA5A5F00Dull + (uint64_t)k * 1315423911ull);
        for (int i = 0; i < cfg.K; ++i) x[(size_t)i] = (float)(rng.uniform() * 2.0 - 1.0);
        q[k].quantize(x.data());
        q128[k].quantize(x.data());
    }

    // ---- measurement ------------------------------------------------------
    enum Fam { NATIVE = 0, REORDER_Q8_0 = 1, REORDER_G128 = 2 };
    struct Spec { const char* kernel; const char* format; int nq; int fam; };
    const std::vector<Spec> specs = {
        {"native_dot",     "ptq1_0_5trit",   1, NATIVE},
        {"native_dot",     "ptq1_0_5trit",   4, NATIVE},
        {"reorder2b",      "2bit_trit_q8_0", 1, REORDER_Q8_0},
        {"reorder2b",      "2bit_trit_q8_0", 2, REORDER_Q8_0},
        {"reorder2b",      "2bit_trit_q8_0", 4, REORDER_Q8_0},
        {"reorder2b_g128", "2bit_trit_g128", 1, REORDER_G128},
        {"reorder2b_g128", "2bit_trit_g128", 2, REORDER_G128},
        {"reorder2b_g128", "2bit_trit_g128", 4, REORDER_G128},
    };
    const double macs_per_pass = (double)rows * (double)cfg.K;
    std::vector<float> bufs[3][5];
    auto& buf_native  = bufs[NATIVE];
    auto& buf_reorder = bufs[REORDER_Q8_0];
    auto& buf_g128    = bufs[REORDER_G128];

    for (int nt : thread_counts) {
        for (const Spec& s : specs) {
            const size_t rowlen = (s.fam == NATIVE) ? (size_t)nrb : (size_t)rrb;
            std::vector<float>& store = bufs[s.fam][s.nq];
            if (store.empty()) store.assign((size_t)rows * s.nq, 0.f);
            float* obuf = store.data();

            auto once = [&]() -> double {
                if (s.fam == NATIVE) {
                    switch (s.nq) {
                        case 1: return gemv_native_t<1>(native.data(), rows, q, obuf, nt);
                        default: return gemv_native_t<4>(native.data(), rows, q, obuf, nt);
                    }
                }
                if (s.fam == REORDER_Q8_0) {
                    switch (s.nq) {
                        case 1: return gemv_reorder_t<1>(reordered.data(), rows, rowlen, q, obuf, nt);
                        case 2: return gemv_reorder_t<2>(reordered.data(), rows, rowlen, q, obuf, nt);
                        default: return gemv_reorder_t<4>(reordered.data(), rows, rowlen, q, obuf, nt);
                    }
                }
                switch (s.nq) {
                    case 1: return gemv_reorder_g128_t<1>(reordered.data(), rows, rowlen, q128, obuf, nt);
                    case 2: return gemv_reorder_g128_t<2>(reordered.data(), rows, rowlen, q128, obuf, nt);
                    default: return gemv_reorder_g128_t<4>(reordered.data(), rows, rowlen, q128, obuf, nt);
                }
            };

            once();  // warmup (also faults in the output buffer)

            tf::GemvRow row;
            row.kernel = s.kernel;
            row.format = s.format;
            row.nq = s.nq;
            row.threads = nt;
            row.bytes_per_row = (double)rowlen;
            row.macs = macs_per_pass * s.nq;

            std::printf("  %-15s nq=%d t=%2d  %5.0f B/row ", s.kernel, s.nq, nt, row.bytes_per_row);
            double last = 0;
            for (int r = 0; r < cfg.reps; ++r) {
                last = once();
                row.reps_s.push_back(last);
                std::printf(" %7.2f ms", last * 1e3);
            }
            row.median_s = tf::median_of(row.reps_s);
            row.median_gmacs = row.macs / row.median_s / 1e9;
            row.median_gbs = (double)rows * row.bytes_per_row / row.median_s / 1e9;
            std::printf("  | med %7.2f ms  %7.1f GMAC/s  %6.2f GB/s\n",
                        row.median_s * 1e3, row.median_gmacs, row.median_gbs);
            out.push_back(row);
            (void)last;
        }
    }

    // ---- parity: 8 random rows against the scalar double reference --------
    // Relative error is normalised by the largest reference magnitude over the
    // sampled rows, so a row whose dot lands near zero cannot manufacture a
    // meaningless ratio.
    const int NPAR = 8;
    int64_t prow[NPAR];
    tf::SplitMix64 prng(0xDEADBEEFull);
    for (int i = 0; i < NPAR; ++i) prow[i] = (int64_t)(prng.next() % (uint64_t)rows);

    for (const Spec& s : specs) {
        const std::vector<float>& store = bufs[s.fam][s.nq];
        if (store.empty()) continue;
        double refs[NPAR][4] = {};
        double maxmag = 0.0;
        for (int i = 0; i < NPAR; ++i) {
            const uint8_t* rp = native.data() + (size_t)prow[i] * nrb;
            for (int qi = 0; qi < s.nq; ++qi) {
                refs[i][qi] = (s.fam == REORDER_G128) ? ref_dot128(rp, q128[qi]) : ref_dot(rp, q[qi]);
                maxmag = std::max(maxmag, std::fabs(refs[i][qi]));
            }
        }
        const double floor_rel = std::max(1e-6 * maxmag, 1e-30);
        tf::ParityRow pr;
        pr.kernel = s.kernel;
        pr.nq = s.nq;
        pr.nrows = NPAR;
        bool finite = true;
        for (int i = 0; i < NPAR; ++i) {
            for (int qi = 0; qi < s.nq; ++qi) {
                const double got = (double)store[(size_t)prow[i] * s.nq + qi];
                if (!std::isfinite(got)) finite = false;
                const double ab = std::fabs(got - refs[i][qi]);
                pr.max_abs = std::max(pr.max_abs, ab);
                pr.max_rel = std::max(pr.max_rel, ab / std::max(std::fabs(refs[i][qi]), floor_rel));
            }
        }
        pr.finite = finite;
        pr.pass = finite && pr.max_abs < 1e-4 * std::max(maxmag, 1e-30);
        std::printf("  parity %-15s nq=%d  max_abs=%.3e  max_rel=%.3e  %s\n",
                    s.kernel, s.nq, pr.max_abs, pr.max_rel, pr.pass ? "PASS" : "FAIL");
        parity.push_back(pr);
    }

    // ---- cross-check between layouts, normalised by the largest dot --------
    // native and q8_0 evaluate the same quantised query, so they must agree to
    // rounding. g128 quantises the activation into 128-wide groups, so a
    // difference here is quantisation, not a kernel defect.
    {
        struct XC { const char* name; std::vector<float>* a; std::vector<float>* b; double tol; };
        std::vector<XC> xcs;
        if (!buf_reorder[1].empty())
            xcs.push_back({"native_vs_q8_0", &buf_native[1], &buf_reorder[1], 1e-5});
        if (!buf_g128[1].empty())
            xcs.push_back({"q8_0_vs_g128_quant", &buf_reorder[1], &buf_g128[1], 1e-2});
        double maxmag = 0;
        for (int64_t r = 0; r < rows; ++r)
            maxmag = std::max(maxmag, std::fabs((double)buf_native[1][(size_t)r]));
        for (const XC& xc : xcs) {
            double max_abs = 0;
            for (int64_t r = 0; r < rows; ++r) {
                const double a = (double)(*xc.a)[(size_t)r];
                const double b = (double)(*xc.b)[(size_t)r];
                max_abs = std::max(max_abs, std::fabs(a - b));
            }
            const double norm = max_abs / std::max(maxmag, 1e-30);
            std::printf("  cross-check %-20s (all %lld rows): max_abs=%.3e  max_abs/maxmag=%.3e\n",
                        xc.name, (long long)rows, max_abs, norm);
            parity.push_back({xc.name, 1, (int)std::min<int64_t>(rows, 1 << 30),
                              max_abs, norm, true, norm < xc.tol});
        }
    }
}
