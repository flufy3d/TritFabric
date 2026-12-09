// TritFabric — WP-1.3c trunk JIT registry, public entry points (gemv / gemm with exact tails)
// and the bit-exact vectorized activation preparation. See xbyak_trunk.hpp.
#include "../kernels/simd_avx2.hpp"  // must precede other code: fp contract(off) (quantizer mul + add)

#include "trunk_jit_internal.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace tritfabric::xjit::trunk {

using detail::GemmFn;
using detail::GemvFn;
using detail::JitBase;

namespace {

enum Kind : int {
    kGemvBf16,
    kGemvF32,
    kGemvQ4k,
    kGemvQ6k,
    kGemmBf16T1,  // + toks - 1
    kGemmF32T1 = kGemmBf16T1 + 3,
    kGemmQ4kGemm = kGemmF32T1 + 3,
    kGemmQ4kGemv,
    kGemmQ6kTiled,
    kGemmQ6kVec,
    kGemmBf16KbT1,  // k-blocked accumulate forms (+ toks - 1), n_in = full row length
    kGemmF32KbT1 = kGemmBf16KbT1 + 3,
    kKindEnd = kGemmF32KbT1 + 3,
};

struct Entry {
    int kind = -1;
    int n_in = 0;
    std::unique_ptr<JitBase> gen;
    const void* fn = nullptr;
    char name[40] = {};
};

constexpr int kMaxEntries = 128;
Entry g_tab[kMaxEntries];
std::atomic<int> g_n{0};
std::mutex g_mu;
Options g_opts;

const char* kind_name(int k) {
    switch (k) {
        case kGemvBf16: return "gemv_bf16";
        case kGemvF32: return "gemv_f32";
        case kGemvQ4k: return "gemv_q4k";
        case kGemvQ6k: return "gemv_q6k";
        case kGemmBf16T1: return "gemm_bf16_t1";
        case kGemmBf16T1 + 1: return "gemm_bf16_t2";
        case kGemmBf16T1 + 2: return "gemm_bf16_t3";
        case kGemmF32T1: return "gemm_f32_t1";
        case kGemmF32T1 + 1: return "gemm_f32_t2";
        case kGemmF32T1 + 2: return "gemm_f32_t3";
        case kGemmQ4kGemm: return "gemm_q4k_gemm";
        case kGemmQ4kGemv: return "gemm_q4k_gemv";
        case kGemmQ6kTiled: return "gemm_q6k_tiled";
        case kGemmQ6kVec: return "gemm_q6k_vec";
        case kGemmBf16KbT1: return "gemm_bf16_kb_t1";
        case kGemmBf16KbT1 + 1: return "gemm_bf16_kb_t2";
        case kGemmBf16KbT1 + 2: return "gemm_bf16_kb_t3";
        case kGemmF32KbT1: return "gemm_f32_kb_t1";
        case kGemmF32KbT1 + 1: return "gemm_f32_kb_t2";
        case kGemmF32KbT1 + 2: return "gemm_f32_kb_t3";
    }
    return "?";
}

std::unique_ptr<JitBase> generate(int kind, int n_in) {
    switch (kind) {
        case kGemvBf16: return detail::make_gemv_bf16(n_in, g_opts);
        case kGemvF32: return detail::make_gemv_f32(n_in, g_opts);
        case kGemvQ4k: return detail::make_gemv_q4k(n_in / QK_K, g_opts);
        case kGemvQ6k: return detail::make_gemv_q6k(n_in / QK_K, g_opts);
        case kGemmQ4kGemm: return detail::make_gemm_q4k(n_in / QK_K, true);
        case kGemmQ4kGemv: return detail::make_gemm_q4k(n_in / QK_K, false);
        case kGemmQ6kTiled: return detail::make_gemm_q6k(n_in / QK_K, true);
        case kGemmQ6kVec: return detail::make_gemm_q6k(n_in / QK_K, false);
        default:
            if (kind >= kGemmBf16T1 && kind < kGemmBf16T1 + 3) return detail::make_gemm_fp(n_in, true, kind - kGemmBf16T1 + 1);
            if (kind >= kGemmF32T1 && kind < kGemmF32T1 + 3) return detail::make_gemm_fp(n_in, false, kind - kGemmF32T1 + 1);
            if (kind >= kGemmBf16KbT1 && kind < kGemmBf16KbT1 + 3)
                return detail::make_gemm_fp_kblock(n_in, detail::kFpKBlock, true, kind - kGemmBf16KbT1 + 1);
            if (kind >= kGemmF32KbT1 && kind < kGemmF32KbT1 + 3)
                return detail::make_gemm_fp_kblock(n_in, detail::kFpKBlock, false, kind - kGemmF32KbT1 + 1);
    }
    std::fprintf(stderr, "xjit::trunk: bad kernel kind %d\n", kind);
    std::abort();
}

// Lock-free lookup, locked insertion (kernels are generated on first use, from any thread).
const Entry& get(int kind, int n_in) {
    int n = g_n.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i)
        if (g_tab[i].kind == kind && g_tab[i].n_in == n_in) return g_tab[i];
    std::lock_guard<std::mutex> lk(g_mu);
    n = g_n.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i)
        if (g_tab[i].kind == kind && g_tab[i].n_in == n_in) return g_tab[i];
    if (n >= kMaxEntries) {
        std::fprintf(stderr, "xjit::trunk: kernel table full\n");
        std::abort();
    }
    Entry& e = g_tab[n];
    e.gen = generate(kind, n_in);
    e.fn = e.gen->getCode();
    e.kind = kind;
    e.n_in = n_in;
    std::snprintf(e.name, sizeof(e.name), "%s_k%d", kind_name(kind), n_in);
    g_n.store(n + 1, std::memory_order_release);
    return e;
}

size_t row_bytes(GgmlType type, int64_t n_in) {
    return static_cast<size_t>(n_in / ggml_type_block_size(type) * ggml_type_byte_size(type));
}

// ---- exact per-row fallbacks (tails, unsupported shapes) ------------------------------------

inline float hsum8(__m256 x) { return simd::hsum_float_8(x); }

// ggml_vec_dot_bf16 on lane-paired bf16-as-f32 activations (the gemv JIT's arithmetic)
float bf16_row_paired(const uint16_t* w, const float* a, int64_t n) {
    __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256i z = _mm256_setzero_si256();
    for (int64_t i = 0; i < n; i += 32) {
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        const __m256 v[4] = {_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, w0)), _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, w0)),
                             _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, w1)), _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, w1))};
        for (int k = 0; k < 4; ++k) c[k] = _mm256_add_ps(_mm256_mul_ps(v[k], _mm256_loadu_ps(a + i + 8 * k)), c[k]);
    }
    const __m256 p = _mm256_add_ps(c[0], c[2]);
    const __m256 q = _mm256_add_ps(c[1], c[3]);
    const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
    const __m128 hi = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
    __m128 g = _mm_add_ps(hi, lo);
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    return _mm_cvtss_f32(g);
}

// ggml_vec_dot_bf16 on natural-order bf16-as-f32 activations
float bf16_row_natural(const uint16_t* w, const float* a, int64_t n) {
    __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int64_t i = 0; i < n; i += 32)
        for (int k = 0; k < 4; ++k)
            c[k] = _mm256_add_ps(_mm256_mul_ps(simd::load_bf16x8(w + i + 8 * k), _mm256_loadu_ps(a + i + 8 * k)), c[k]);
    const __m256 s = _mm256_add_ps(_mm256_add_ps(c[0], c[2]), _mm256_add_ps(c[1], c[3]));
    __m128 g = _mm_add_ps(_mm256_extractf128_ps(s, 1), _mm256_castps256_ps128(s));
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    return _mm_cvtss_f32(g);
}

// tinyBLAS: one FMA accumulator over k steps of 8, hsum
float fp_row_tinyblas(const uint8_t* w, bool bf16, const float* a, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t k = 0; k < n; k += 8) {
        const __m256 wv = bf16 ? simd::load_bf16x8(reinterpret_cast<const uint16_t*>(w) + k)
                               : _mm256_loadu_ps(reinterpret_cast<const float*>(w) + k);
        acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a + k), acc);
    }
    return hsum8(acc);
}

kern::WeightRef wref(GgmlType type, const void* w, int64_t n_in, int64_t n_rows) {
    kern::WeightRef r;
    r.type = type;
    r.data = w;
    r.n_in = n_in;
    r.n_out = n_rows;
    r.row_bytes = row_bytes(type, n_in);
    return r;
}

constexpr int kTokTile = 32;  // gemm: tokens whose activations stay in L2 while a row range streams

}  // namespace

// ---------------------------------------------------------------------------------------------
// Activation preparation
// ---------------------------------------------------------------------------------------------

void quantize_q8_K(const float* x, int64_t n, kern::BlockQ8_K* y) {
    const int64_t nb = n / QK_K;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff);
    const __m256i off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i lowb = _mm256_set1_epi32(0xFF);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        kern::BlockQ8_K& b = y[i];
        // amax over |x| skipping NaN (the reference's `ax > amax`): max(|x|, acc) returns acc on NaN
        __m256 vm = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) vm = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)), vm);
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_movehdup_ps(m));
        const float amax = _mm_cvtss_f32(m);
        if (amax == 0.0f) {
            b.d = 0;
            std::memset(b.qs, 0, sizeof(b.qs));
            std::memset(b.bsums, 0, sizeof(b.bsums));
            continue;
        }
        // the reference keeps the signed value of the FIRST element reaching amax
        const __m256 va = _mm256_set1_ps(amax);
        int jmax = 0;
        for (int j = 0; j < QK_K; j += 8) {
            const int mk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)), va, _CMP_EQ_OQ));
            if (mk) {
                jmax = j + std::countr_zero(static_cast<unsigned>(mk));
                break;
            }
        }
        const float iscale = -127.f / x[jmax];
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                // nearest_int(iscale * x): fval + 12582912.f, (bits & 0x7fffff) - 0x400000, min(127, .)
                const __m256 f = _mm256_add_ps(_mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q)), magic);
                const __m256i iv = _mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(f), mant), off);
                v[q] = _mm256_and_si256(_mm256_min_epi32(iv, c127), lowb);  // int8 cast = low byte
            }
            const __m256i p01 = _mm256_packus_epi32(v[0], v[1]);
            const __m256i p23 = _mm256_packus_epi32(v[2], v[3]);
            const __m256i p = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b.qs + j), p);
            // bsums of the two 16-groups: sum(q) = sum(q ^ 0x80) - 16 * 128 (vpsadbw)
            alignas(32) uint64_t sad[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(sad),
                               _mm256_sad_epu8(_mm256_xor_si256(p, bias), _mm256_setzero_si256()));
            b.bsums[j / 16] = static_cast<int16_t>(static_cast<int>(sad[0] + sad[1]) - 2048);
            b.bsums[j / 16 + 1] = static_cast<int16_t>(static_cast<int>(sad[2] + sad[3]) - 2048);
        }
        b.d = 1 / iscale;
    }
}

void bf16_act(const float* x, int64_t n, float* y, bool lane_paired) {
    const __m256i absm = _mm256_set1_epi32(0x7fffffff);
    const __m256i inf = _mm256_set1_epi32(0x7f800000);
    const __m256i r7f = _mm256_set1_epi32(0x7fff);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i hi = _mm256_set1_epi32(static_cast<int>(0xffff0000u));
    const __m256i qnan = _mm256_set1_epi32(0x00400000);
    auto round8 = [&](const float* p) {
        const __m256i u = _mm256_castps_si256(_mm256_loadu_ps(p));
        const __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, absm), inf);
        const __m256i rne = _mm256_add_epi32(_mm256_add_epi32(u, r7f), _mm256_and_si256(_mm256_srli_epi32(u, 16), one));
        const __m256i nv = _mm256_or_si256(_mm256_and_si256(u, hi), qnan);
        return _mm256_castsi256_ps(_mm256_and_si256(_mm256_blendv_epi8(rne, nv, nan), hi));
    };
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a = round8(x + i);
        const __m256 b = round8(x + i + 8);
        if (lane_paired) {
            _mm256_storeu_ps(y + i, _mm256_permute2f128_ps(a, b, 0x20));      // [0-3, 8-11]
            _mm256_storeu_ps(y + i + 8, _mm256_permute2f128_ps(a, b, 0x31));  // [4-7, 12-15]
        } else {
            _mm256_storeu_ps(y + i, a);
            _mm256_storeu_ps(y + i + 8, b);
        }
    }
    for (; i < n; ++i) y[i] = bf16_to_f32(kern::fp32_to_bf16(x[i]));  // (unpaired tail only)
}

size_t act_row_bytes(GgmlType type, int64_t n_in) {
    switch (type) {
        case GgmlType::Q4_K:
        case GgmlType::Q6_K:
            return static_cast<size_t>(n_in / QK_K) * sizeof(kern::BlockQ8_K);
        case GgmlType::BF16:
        case GgmlType::F32:
            return static_cast<size_t>(n_in) * sizeof(float);
        default:
            return 0;
    }
}

bool supported(GgmlType type, int64_t n_in) {
    switch (type) {
        case GgmlType::BF16:
        case GgmlType::F32:
            return n_in > 0 && n_in % 64 == 0 && n_in <= 65536;
        case GgmlType::Q4_K:
        case GgmlType::Q6_K:
            return n_in > 0 && n_in % QK_K == 0 && n_in <= 16384;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------------------------
// B = 1
// ---------------------------------------------------------------------------------------------

void gemv(GgmlType type, const void* w, int64_t n_in, int64_t n_rows, const void* act, float* y, const void* pf_next) {
    if (n_rows <= 0) return;
    const size_t rb = row_bytes(type, n_in);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    const bool fp = type == GgmlType::BF16 || type == GgmlType::F32;
    const int tile = fp ? kFpTileRows : kQkTileRows;
    const int64_t nt = supported(type, n_in) ? n_rows / tile : 0;
    if (nt > 0) {
        const int kind = type == GgmlType::BF16 ? kGemvBf16
                         : type == GgmlType::F32 ? kGemvF32
                         : type == GgmlType::Q4_K ? kGemvQ4k
                                                  : kGemvQ6k;
        const GemvFn fn = detail::as_fn<GemvFn>(get(kind, static_cast<int>(n_in)).fn);
        const uint8_t* nx = static_cast<const uint8_t*>(pf_next);
        if (!nx || nt * tile < n_rows) nx = wb + static_cast<size_t>(n_rows) * rb;
        fn(wb, act, y, nt, nx);
    }
    for (int64_t r = nt * tile; r < n_rows; ++r) {
        const uint8_t* row = wb + static_cast<size_t>(r) * rb;
        switch (type) {
            case GgmlType::BF16:
                y[r] = bf16_row_paired(reinterpret_cast<const uint16_t*>(row), static_cast<const float*>(act), n_in);
                break;
            case GgmlType::F32:
                y[r] = kern::dot_f32_ggml(static_cast<int>(n_in), reinterpret_cast<const float*>(row),
                                          static_cast<const float*>(act));
                break;
            case GgmlType::Q4_K:
            case GgmlType::Q6_K:
                kern::matmul_rows(wref(type, row, n_in, 1), act, 1, 0, 1, y + r, 1, 1, 0);
                break;
            default:
                std::fprintf(stderr, "xjit::trunk::gemv: unsupported type %s\n", ggml_type_name(type));
                std::abort();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// B >= 2
// ---------------------------------------------------------------------------------------------

size_t gemm_scratch_bytes() { return 64; }

void gemm(GgmlType type, const void* w, int64_t n_in, int64_t n_rows, int64_t n_out_full, const void* act,
          size_t act_ld, int n_tok, int n_total, int t_off, float* y, int64_t ldy, void* /*scratch*/) {
    if (n_tok <= 0 || n_rows <= 0) return;
    const size_t rb = row_bytes(type, n_in);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    const uint8_t* ab = static_cast<const uint8_t*>(act);
    const bool ok = supported(type, n_in);
    float dummy[8];

    if (type == GgmlType::BF16 || type == GgmlType::F32) {
        const bool bf16 = type == GgmlType::BF16;
        if (!(n_total >= 2 && n_out_full % 4 == 0)) {  // ggml_vec_dot_* per (row, token)
            for (int t = 0; t < n_tok; ++t) {
                const float* a = reinterpret_cast<const float*>(ab + static_cast<size_t>(t) * act_ld);
                for (int64_t r = 0; r < n_rows; ++r) {
                    const uint8_t* row = wb + static_cast<size_t>(r) * rb;
                    y[t * ldy + r] = bf16 ? bf16_row_natural(reinterpret_cast<const uint16_t*>(row), a, n_in)
                                          : kern::dot_f32_ggml(static_cast<int>(n_in), reinterpret_cast<const float*>(row), a);
                }
            }
            return;
        }
        if (gemm_fp_tb_enabled(type, n_in)) {  // WP-3.3 2 x 6 kernels (same arithmetic)
            const void* wv[1] = {w};
            float* yv[1] = {y};
            gemm_fp_tb(type, wv, yv, 1, n_in, n_rows, act, act_ld, nullptr, 0, n_tok, ldy, nullptr);
            return;
        }
        const int64_t nt = ok ? n_rows / kFpGemmRows : 0;
        // wide rows (8192: HC down_inject) are k-blocked: per row tile the 1024-wide k-blocks run in
        // order over a 32-token tile whose block activations (128 KiB) stay in L2, the accumulators
        // parked in memory between blocks (every lane's FMA chain continues exactly)
        const bool kblock =
            g_opts.kblock_wide && nt > 0 && n_in >= 4 * detail::kFpKBlock && n_in % detail::kFpKBlock == 0;
        const int base = kblock ? (bf16 ? kGemmBf16KbT1 : kGemmF32KbT1) : (bf16 ? kGemmBf16T1 : kGemmF32T1);
        const void* acts[kTokTile];
        float* ys[kTokTile];
        alignas(32) float accb[kTokTile * kFpGemmRows * 8];  // k-blocked: 4 x toks accumulators per group
        // token tile: its f32 activations (act_ld bytes each) stay in L2 next to the row tile's weights
        const int tt = kblock ? kTokTile
                              : static_cast<int>(std::clamp<size_t>((160u << 10) / std::max<size_t>(act_ld, 1), 3, kTokTile));
        const size_t esz = bf16 ? 2 : 4;
        for (int t0 = 0; t0 < n_tok; t0 += tt) {
            const int nt_tok = std::min(tt, n_tok - t0);
            // token groups of 3; a remainder of 1 borrows one token from a group of 3 (2 + 2 keeps
            // the weight row loads shared, a lone 4 x 1 tile is load-port bound)
            int full = nt_tok / kFpGemmToks;
            int rem = nt_tok % kFpGemmToks;
            int pairs = 0;
            if (rem == 1 && full > 0) {
                full -= 1;
                pairs = 2;
                rem = 0;
            } else if (rem == 2) {
                pairs = 1;
                rem = 0;
            }
            const int n_in_i = static_cast<int>(n_in);
            const GemmFn f3 = nt > 0 && full > 0 ? detail::as_fn<GemmFn>(get(base + 2, n_in_i).fn) : nullptr;
            const GemmFn f2 = nt > 0 && pairs > 0 ? detail::as_fn<GemmFn>(get(base + 1, n_in_i).fn) : nullptr;
            const GemmFn f1 = nt > 0 && rem > 0 ? detail::as_fn<GemmFn>(get(base, n_in_i).fn) : nullptr;
            const int o2 = full * kFpGemmToks;
            const int o1 = o2 + 2 * pairs;
            for (int64_t tile = 0; tile < nt; ++tile) {
                const int64_t r0 = tile * kFpGemmRows;
                const uint8_t* wt = wb + static_cast<size_t>(r0) * rb;
                if (!kblock) {
                    for (int t = 0; t < nt_tok; ++t) {
                        acts[t] = ab + static_cast<size_t>(t0 + t) * act_ld;
                        ys[t] = y + static_cast<int64_t>(t0 + t) * ldy + r0;
                    }
                    if (f3) f3(wt, acts, ys, full);
                    if (f2) f2(wt, acts + o2, ys + o2, pairs);
                    if (f1) f1(wt, acts + o1, ys + o1, 1);
                    continue;
                }
                // group g's accumulator block (4 x toks_g x 8 floats) at accb + 32 * (first token of g)
                std::memset(accb, 0, sizeof(float) * static_cast<size_t>(nt_tok) * kFpGemmRows * 8);
                for (int t = 0; t < nt_tok; ++t) ys[t] = accb + static_cast<size_t>(t) * kFpGemmRows * 8;
                for (int64_t kb = 0; kb < n_in / detail::kFpKBlock; ++kb) {
                    const size_t ko = static_cast<size_t>(kb) * detail::kFpKBlock;
                    for (int t = 0; t < nt_tok; ++t) acts[t] = ab + static_cast<size_t>(t0 + t) * act_ld + ko * sizeof(float);
                    const uint8_t* wk = wt + ko * esz;
                    if (f3) f3(wk, acts, ys, full);
                    if (f2) f2(wk, acts + o2, ys + o2, pairs);
                    if (f1) f1(wk, acts + o1, ys + o1, 1);
                }
                auto reduce = [&](int first, int toks) {  // hsum_float_8 of accumulator r * toks + t
                    const float* blk = accb + static_cast<size_t>(first) * kFpGemmRows * 8;
                    for (int r = 0; r < kFpGemmRows; ++r)
                        for (int t = 0; t < toks; ++t)
                            y[static_cast<int64_t>(t0 + first + t) * ldy + r0 + r] = hsum8(_mm256_load_ps(blk + 8 * (r * toks + t)));
                };
                for (int g = 0; g < full; ++g) reduce(g * kFpGemmToks, kFpGemmToks);
                for (int g = 0; g < pairs; ++g) reduce(o2 + 2 * g, 2);
                if (rem) reduce(o1, 1);
            }
            for (int64_t r = nt * kFpGemmRows; r < n_rows; ++r)
                for (int t = 0; t < nt_tok; ++t)
                    y[static_cast<int64_t>(t0 + t) * ldy + r] = fp_row_tinyblas(
                        wb + static_cast<size_t>(r) * rb, bf16, reinterpret_cast<const float*>(ab + static_cast<size_t>(t0 + t) * act_ld), n_in);
        }
        return;
    }

    if (type != GgmlType::Q4_K && type != GgmlType::Q6_K) {
        std::fprintf(stderr, "xjit::trunk::gemm: unsupported type %s\n", ggml_type_name(type));
        std::abort();
    }
    const int64_t nt = ok ? n_rows / kQkTileRows : 0;
    const int gemm_end = n_total > 3 ? n_total - n_total % 4 : 0;  // Q4_K repack gemm/gemv split
    const void* acts[kTokTile + 2];
    float* ys[kTokTile + 2];
    for (int t0 = 0; t0 < n_tok; t0 += kTokTile) {
        const int nt_tok = std::min(kTokTile, n_tok - t0);
        if (nt > 0) {
            // token pairs of a single kernel mode; a lone token is paired with itself (dummy output)
            struct Run {
                int t_begin, t_end, kind;
            } runs[3];
            int n_runs = 0;
            if (type == GgmlType::Q4_K) {
                const int split = std::clamp(gemm_end - t_off - t0, 0, nt_tok);  // local tokens [0, split): gemm order
                if (split > 0) runs[n_runs++] = {0, split, kGemmQ4kGemm};
                if (split < nt_tok) runs[n_runs++] = {split, nt_tok, kGemmQ4kGemv};
            } else {
                runs[n_runs++] = {0, nt_tok, n_total >= 8 ? kGemmQ6kTiled : kGemmQ6kVec};
            }
            for (int ri = 0; ri < n_runs; ++ri) {
                const Run& run = runs[ri];
                const GemmFn fn = detail::as_fn<GemmFn>(get(run.kind, static_cast<int>(n_in)).fn);
                const int cnt = run.t_end - run.t_begin;
                const int pairs = (cnt + 1) / 2;
                for (int64_t tile = 0; tile < nt; ++tile) {
                    const int64_t r0 = tile * kQkTileRows;
                    for (int k = 0; k < 2 * pairs; ++k) {
                        const int t = run.t_begin + std::min(k, cnt - 1);
                        acts[k] = ab + static_cast<size_t>(t0 + t) * act_ld;
                        ys[k] = k < cnt ? y + static_cast<int64_t>(t0 + t) * ldy + r0 : dummy;
                    }
                    fn(wb + static_cast<size_t>(r0) * rb, acts, ys, pairs);
                }
            }
        }
        if (nt * kQkTileRows < n_rows)  // row tail: the reference driver (same activation format)
            kern::matmul_rows(wref(type, w, n_in, n_rows), ab + static_cast<size_t>(t0) * act_ld, nt_tok, nt * kQkTileRows,
                              n_rows, y + static_cast<int64_t>(t0) * ldy, ldy, n_total, t_off + t0);
    }
}

// ---------------------------------------------------------------------------------------------
// WP-3.3 batched BF16 / F32 GEMM: 2 rows x 6 tokens tinyBLAS tiles (see bf16_jit.cpp GemmTbJit)
// ---------------------------------------------------------------------------------------------

namespace {

struct TbKey {
    int bf16, rb, as, ksteps, toks, mode, unroll;
    bool operator==(const TbKey&) const = default;
};
// k steps per loop iteration: Options::tb_unroll (0 = 8, the measured best: 4 leaves loop overhead, straight-line
// code for a whole 256-wide row runs out of the uop cache)
int tb_unroll_for(int ksteps) {
    int u = g_opts.tb_unroll > 0 ? g_opts.tb_unroll : 8;
    while (u > 1 && ksteps % u != 0) --u;
    return u;
}
struct TbEntry {
    TbKey key{};
    std::unique_ptr<JitBase> gen;
    const void* fn = nullptr;
};
constexpr int kMaxTb = 512;
TbEntry g_tb[kMaxTb];
std::atomic<int> g_ntb{0};

// Lock-free lookup, locked insertion (generated on first use, from any thread; independent of Options).
detail::GemmTbFn get_tb(const TbKey& k) {
    int n = g_ntb.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i)
        if (g_tb[i].key == k) return detail::as_fn<detail::GemmTbFn>(g_tb[i].fn);
    std::lock_guard<std::mutex> lk(g_mu);
    n = g_ntb.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i)
        if (g_tb[i].key == k) return detail::as_fn<detail::GemmTbFn>(g_tb[i].fn);
    if (n >= kMaxTb) {
        std::fprintf(stderr, "xjit::trunk: tinyBLAS kernel table full\n");
        std::abort();
    }
    TbEntry& e = g_tb[n];
    e.gen = detail::make_gemm_tb(k.bf16 != 0, k.rb, k.as, k.ksteps, k.toks, k.mode, k.unroll);
    e.fn = e.gen->getCode();
    e.key = k;
    g_ntb.store(n + 1, std::memory_order_release);
    return detail::as_fn<detail::GemmTbFn>(e.fn);
}

constexpr int kTbKcMax = 1024;
constexpr int kTbMaxGroup = 3;      // token tiles sharing one pass over a weight sub-block (Options::tb_group)
constexpr int kTbAccPairs = 768;    // accumulator capacity: (tile, sub-matrix, row pair) x 12 YMM per k-blocked pass
constexpr int kTbMaxSub = 4;
constexpr int kTbSinkFloats = detail::kTbToks * kTbMaxGroup * kTbMaxSub * 256;  // tile-epilogue scratch (<= 256 rows)
constexpr int64_t kTbWeightL2 = 64 << 10;  // weight bytes per sub-block re-read from L2 by the group's other tiles

// Per-thread scratch: packed activation panels (group x 6 x kc floats), k-blocked accumulators, odd-row tails and
// the tile-epilogue output tile.
struct TbScratch {
    float* panel = nullptr;
    float* acc = nullptr;
    float* tail = nullptr;
    float* sink = nullptr;
    TbScratch() {
        constexpr size_t panel_f = static_cast<size_t>(kTbMaxGroup) * detail::kTbToks * kTbKcMax;
        constexpr size_t acc_f = static_cast<size_t>(kTbAccPairs) * 2 * detail::kTbToks * 8;
        constexpr size_t tail_f = static_cast<size_t>(kTbMaxGroup) * kTbMaxSub * detail::kTbToks * 8;
        constexpr size_t sink_f = static_cast<size_t>(kTbSinkFloats);
        panel = static_cast<float*>(_mm_malloc((panel_f + acc_f + tail_f + sink_f) * sizeof(float), 64));
        if (!panel) {
            std::fprintf(stderr, "xjit::trunk: out of memory (gemm_fp_tb scratch)\n");
            std::abort();
        }
        acc = panel + panel_f;
        tail = acc + acc_f;
        sink = tail + tail_f;
    }
    ~TbScratch() { _mm_free(panel); }
    TbScratch(const TbScratch&) = delete;
    TbScratch& operator=(const TbScratch&) = delete;
};

TbScratch& tb_scratch() {
    thread_local TbScratch s;
    return s;
}

// panel[t * kc + i] = activation (token t, k0 + i) for t < nt: copied from gemm()'s format, or rounded to
// bf16 (bf16_act natural order) / copied (F32) from the raw f32 rows
void tb_pack(float* panel, int64_t kc, int nt, const uint8_t* act, size_t act_ld, const float* src, int64_t src_ld,
             bool round, int64_t k0) {
    for (int t = 0; t < nt; ++t) {
        float* d = panel + static_cast<size_t>(t) * static_cast<size_t>(kc);
        if (act) {
            std::memcpy(d, reinterpret_cast<const float*>(act + static_cast<size_t>(t) * act_ld) + k0,
                        static_cast<size_t>(kc) * sizeof(float));
        } else if (round) {
            bf16_act(src + t * src_ld + k0, kc, d, false);
        } else {
            std::memcpy(d, src + t * src_ld + k0, static_cast<size_t>(kc) * sizeof(float));
        }
    }
}

int64_t tb_kc_for(int64_t n_in) {  // the largest multiple of 64 <= Options::tb_kc that divides n_in
    int64_t kc = std::clamp<int64_t>(g_opts.tb_kc, 64, kTbKcMax);
    kc -= kc % 64;
    while (n_in % kc != 0) kc -= 64;
    return kc;
}

}  // namespace

bool gemm_fp_tb_enabled(GgmlType type, int64_t n_in) {
    return g_opts.prefill_gemm == 1 && (type == GgmlType::BF16 || type == GgmlType::F32) && n_in > 0 && n_in % 64 == 0 &&
           n_in <= 65536;
}

int gemm_fp_tb_chunk_tokens(int64_t n_in) {
    return tb_kc_for(n_in) < n_in ? detail::kTbToks * std::clamp(g_opts.tb_group, 1, kTbMaxGroup) : detail::kTbToks;
}

void gemm_fp_tb(GgmlType type, const void* const* w, float* const* y, int n_sub, int64_t n_in, int64_t n_rows,
                const void* act, size_t act_ld, const float* src, int64_t src_ld, int n_tok, int64_t ldy, const TbSink* sink) {
    if (n_tok <= 0 || n_rows <= 0 || n_sub <= 0) return;
    constexpr int TT = detail::kTbToks;
    if (n_in % 64 != 0) {
        std::fprintf(stderr, "xjit::trunk::gemm_fp_tb: n_in %lld is not a multiple of 64\n", static_cast<long long>(n_in));
        std::abort();
    }
    const int64_t kc = tb_kc_for(n_in);
    const int nkb = static_cast<int>(n_in / kc);
    // k-blocked rows: G token tiles share every pass over an L2-sized weight sub-block
    const int G = nkb == 1 ? 1 : std::clamp(g_opts.tb_group, 1, kTbMaxGroup);
    if (n_sub > kTbMaxSub || (!act && !src) || (sink && static_cast<int64_t>(TT) * G * n_sub * n_rows > kTbSinkFloats)) {
        std::fprintf(stderr, "xjit::trunk::gemm_fp_tb: unsupported call (n_sub %d, n_in %lld, rows %lld)\n", n_sub,
                     static_cast<long long>(n_in), static_cast<long long>(n_rows));
        std::abort();
    }
    const bool bf16 = type == GgmlType::BF16;
    const int esz = bf16 ? 2 : 4;
    const size_t rb = static_cast<size_t>(n_in) * static_cast<size_t>(esz);
    const int64_t pairs = n_rows / 2;
    const bool odd = (n_rows & 1) != 0;
    // k-blocked passes keep every (tile, sub, pair) accumulator in the scratch: row blocks bounded by its capacity
    const int64_t pblk = nkb == 1 ? std::max<int64_t>(pairs, 1) : std::max<int64_t>(1, kTbAccPairs / (G * n_sub));
    const int64_t n_pblk = std::max<int64_t>(1, (pairs + pblk - 1) / pblk);
    const int64_t psub = nkb == 1 ? pblk : std::max<int64_t>(1, kTbWeightL2 / (static_cast<int64_t>(n_sub) * 2 * kc * esz));
    TbScratch& sc = tb_scratch();
    const uint8_t* const* wb = reinterpret_cast<const uint8_t* const*>(w);
    // outputs: y[s][t * ldy + r], or the tile-epilogue scratch out[(t - t_tile) * out_ld + s * n_rows + r]
    const int64_t out_ld = sink ? static_cast<int64_t>(n_sub) * n_rows : ldy;
    const int64_t out_ldb = out_ld * static_cast<int64_t>(sizeof(float));
    auto out_ptr = [&](int s, int t_abs, int64_t r) -> float* {
        if (sink) return sc.sink + static_cast<int64_t>(t_abs % (TT * G)) * out_ld + static_cast<int64_t>(s) * n_rows + r;
        return y[s] + static_cast<int64_t>(t_abs) * ldy + r;
    };
    for (int t0 = 0; t0 < n_tok; t0 += TT * G) {
        int nt[kTbMaxGroup] = {};
        int ng = 0;
        for (int g = 0; g < G && t0 + TT * g < n_tok; ++g) nt[ng++] = std::min(TT, n_tok - t0 - TT * g);
        for (int64_t b = 0; b < n_pblk; ++b) {
            const int64_t p0 = b * pblk;
            const int64_t np = std::max<int64_t>(0, std::min(pblk, pairs - p0));
            const bool tail = odd && b == n_pblk - 1;  // the odd last row rides with the last row block
            for (int kb = 0; kb < nkb; ++kb) {
                const int64_t k0 = static_cast<int64_t>(kb) * kc;
                for (int g = 0; g < ng; ++g) {
                    const int tg = t0 + TT * g;
                    tb_pack(sc.panel + static_cast<size_t>(g) * TT * static_cast<size_t>(kc), kc, nt[g],
                            act ? static_cast<const uint8_t*>(act) + static_cast<size_t>(tg) * act_ld : nullptr, act_ld,
                            act ? nullptr : src + tg * src_ld, src_ld, bf16, k0);
                }
                const int mode = nkb == 1 ? detail::kTbFull
                                 : kb == 0 ? detail::kTbFirst
                                 : kb == nkb - 1 ? detail::kTbLast
                                                 : detail::kTbMid;
                detail::GemmTbFn fn[kTbMaxGroup] = {};
                for (int g = 0; g < ng && np > 0; ++g)
                    fn[g] = get_tb({bf16 ? 1 : 0, static_cast<int>(rb), static_cast<int>(kc * 4), static_cast<int>(kc / 8), nt[g], mode,
                                    tb_unroll_for(static_cast<int>(kc / 8))});
                for (int64_t ps = 0; ps < np; ps += psub) {
                    const int64_t npp = std::min(psub, np - ps);
                    for (int g = 0; g < ng; ++g)
                        for (int s = 0; s < n_sub; ++s)
                            fn[g](wb[s] + static_cast<size_t>(p0 + ps) * 2 * rb + static_cast<size_t>(k0) * esz,
                                  sc.panel + static_cast<size_t>(g) * TT * static_cast<size_t>(kc),
                                  out_ptr(s, t0 + TT * g, 2 * (p0 + ps)), npp,
                                  sc.acc + (static_cast<size_t>(g) * n_sub + s) * static_cast<size_t>(np) * 2 * TT * 8 +
                                      static_cast<size_t>(ps) * 2 * nt[g] * 8,
                                  out_ldb);
                }
                if (tail) {  // row n_rows - 1: one tinyBLAS FMA chain per (tile, sub, token), continued across k blocks
                    for (int g = 0; g < ng; ++g)
                        for (int s = 0; s < n_sub; ++s) {
                            const uint8_t* wr = wb[s] + static_cast<size_t>(n_rows - 1) * rb + static_cast<size_t>(k0) * esz;
                            for (int t = 0; t < nt[g]; ++t) {
                                float* ta = sc.tail + ((static_cast<size_t>(g) * kTbMaxSub + s) * TT + t) * 8;
                                __m256 acc = kb == 0 ? _mm256_setzero_ps() : _mm256_load_ps(ta);
                                const float* x = sc.panel + (static_cast<size_t>(g) * TT + t) * static_cast<size_t>(kc);
                                for (int64_t k = 0; k < kc; k += 8) {
                                    const __m256 wv = bf16 ? simd::load_bf16x8(reinterpret_cast<const uint16_t*>(wr) + k)
                                                           : _mm256_loadu_ps(reinterpret_cast<const float*>(wr) + k);
                                    acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + k), acc);
                                }
                                if (kb == nkb - 1)
                                    *out_ptr(s, t0 + TT * g + t, n_rows - 1) = hsum8(acc);
                                else
                                    _mm256_store_ps(ta, acc);
                            }
                        }
                }
            }
        }
        if (sink)
            for (int g = 0; g < ng; ++g)
                sink->fn(sink->ctx, t0 + TT * g, nt[g], sc.sink + static_cast<int64_t>(TT) * g * out_ld, out_ld);
    }
}

// ---------------------------------------------------------------------------------------------
// Decode numerics for several tokens (WP-1.5)
// ---------------------------------------------------------------------------------------------

namespace {

// bf16_row_paired for two tokens sharing every weight load / conversion (same per-token chains)
void bf16_row_paired2(const uint16_t* w, const float* a0, const float* a1, int64_t n, float* y0, float* y1) {
    __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 d[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    const __m256i z = _mm256_setzero_si256();
    for (int64_t i = 0; i < n; i += 32) {
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        const __m256 v[4] = {_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, w0)), _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, w0)),
                             _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, w1)), _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, w1))};
        for (int k = 0; k < 4; ++k) {
            c[k] = _mm256_add_ps(_mm256_mul_ps(v[k], _mm256_loadu_ps(a0 + i + 8 * k)), c[k]);
            d[k] = _mm256_add_ps(_mm256_mul_ps(v[k], _mm256_loadu_ps(a1 + i + 8 * k)), d[k]);
        }
    }
    auto red = [](const __m256* x) {
        const __m256 p = _mm256_add_ps(x[0], x[2]);
        const __m256 q = _mm256_add_ps(x[1], x[3]);
        const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(p), _mm256_extractf128_ps(p, 1));
        const __m128 hi = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
        __m128 g = _mm_add_ps(hi, lo);
        g = _mm_add_ps(g, _mm_movehl_ps(g, g));
        g = _mm_add_ss(g, _mm_movehdup_ps(g));
        return _mm_cvtss_f32(g);
    };
    *y0 = red(c);
    *y1 = red(d);
}

// kern::dot_f32_ggml (n % 32 == 0) for two tokens sharing every weight load
void f32_row2(const float* w, const float* a0, const float* a1, int64_t n, float* y0, float* y1) {
    __m256 c[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 d[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int64_t i = 0; i < n; i += 32) {
        for (int k = 0; k < 4; ++k) {
            const __m256 wv = _mm256_loadu_ps(w + i + 8 * k);
            c[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a0 + i + 8 * k), c[k]);
            d[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(a1 + i + 8 * k), d[k]);
        }
    }
    auto red = [](__m256* x) {
        x[0] = _mm256_add_ps(x[0], x[2]);
        x[1] = _mm256_add_ps(x[1], x[3]);
        x[0] = _mm256_add_ps(x[0], x[1]);
        const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(x[0]), _mm256_extractf128_ps(x[0], 1));
        const __m128 t1 = _mm_hadd_ps(t0, t0);
        return _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
    };
    *y0 = red(c);
    *y1 = red(d);
}

}  // namespace

void gemv_multi(GgmlType type, const void* w, int64_t n_in, int64_t n_rows, const void* act, size_t act_ld, int n_tok,
                float* y, int64_t ldy, const void* pf_next) {
    if (n_tok <= 0 || n_rows <= 0) return;
    if (n_tok == 1) {
        gemv(type, w, n_in, n_rows, act, y, pf_next);
        return;
    }
    const size_t rb = row_bytes(type, n_in);
    const auto* wb = static_cast<const uint8_t*>(w);
    // software prefetch stream (the B >= 2 kernels have none): the bytes [b, b + n) of the range,
    // continuing into pf_next past its end, requested into L2 one row group ahead of the compute
    const size_t total = static_cast<size_t>(n_rows) * rb;
    const auto prefetch = [&](size_t b, size_t n) {
        for (size_t o = b & ~size_t{63}; o < b + n; o += 64) {
            const char* p = o < total ? reinterpret_cast<const char*>(wb + o)
                                      : (pf_next ? static_cast<const char*>(pf_next) + (o - total) : nullptr);
            if (!p || (o >= total && o - total >= 4096)) break;
            _mm_prefetch(p, _MM_HINT_T1);
        }
    };
    if (type == GgmlType::Q4_K || type == GgmlType::Q6_K) {
        // a 1-token ubatch: Q4_K gemv order, Q6_K vec_dot order (== gemv) for every token, in groups
        // of 4 tiles while the next group streams in
        constexpr int64_t kGroup = 4 * kQkTileRows;
        const size_t gb = static_cast<size_t>(kGroup) * rb;
        prefetch(0, std::min(gb, total));
        for (int64_t r = 0; r < n_rows; r += kGroup) {
            const int64_t nr = std::min(kGroup, n_rows - r);
            prefetch(static_cast<size_t>(r + kGroup) * rb, gb);
            gemm(type, wb + static_cast<size_t>(r) * rb, n_in, nr, nr, act, act_ld, n_tok, 1, 0, y + r, ldy, nullptr);
        }
        return;
    }
    if ((type != GgmlType::BF16 && type != GgmlType::F32) || n_in % 32 != 0) {
        for (int t = 0; t < n_tok; ++t)
            gemv(type, w, n_in, n_rows, static_cast<const uint8_t*>(act) + static_cast<size_t>(t) * act_ld, y + t * ldy);
        return;
    }
    const auto* ab = static_cast<const uint8_t*>(act);
    const bool bf16 = type == GgmlType::BF16;
    const size_t ahead = std::max<size_t>(4096, rb);  // at least one row ahead
    prefetch(0, std::min(ahead, total));
    for (int64_t r = 0; r < n_rows; ++r) {
        const uint8_t* row = wb + static_cast<size_t>(r) * rb;
        prefetch(static_cast<size_t>(r) * rb + ahead, rb);
        int t = 0;
        for (; t + 1 < n_tok; t += 2) {
            const auto* a0 = reinterpret_cast<const float*>(ab + static_cast<size_t>(t) * act_ld);
            const auto* a1 = reinterpret_cast<const float*>(ab + static_cast<size_t>(t + 1) * act_ld);
            if (bf16)
                bf16_row_paired2(reinterpret_cast<const uint16_t*>(row), a0, a1, n_in, y + t * ldy + r, y + (t + 1) * ldy + r);
            else
                f32_row2(reinterpret_cast<const float*>(row), a0, a1, n_in, y + t * ldy + r, y + (t + 1) * ldy + r);
        }
        if (t < n_tok) {
            const auto* a = reinterpret_cast<const float*>(ab + static_cast<size_t>(t) * act_ld);
            y[t * ldy + r] = bf16 ? bf16_row_paired(reinterpret_cast<const uint16_t*>(row), a, n_in)
                                  : kern::dot_f32_ggml(static_cast<int>(n_in), reinterpret_cast<const float*>(row), a);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Options / code dumps
// ---------------------------------------------------------------------------------------------

void set_options(const Options& o) {
    std::lock_guard<std::mutex> lk(g_mu);
    const int n = g_n.load(std::memory_order_relaxed);
    g_n.store(0, std::memory_order_release);
    for (int i = 0; i < n; ++i) {
        g_tab[i].gen.reset();
        g_tab[i].fn = nullptr;
        g_tab[i].kind = -1;
    }
    g_opts = o;
}

const Options& options() { return g_opts; }

namespace {
struct Shape {
    int kind, n_in;
};
// Every kernel the Qwen4 trunk runs (B = 1 and the batch paths).
constexpr Shape kShapes[] = {
    {kGemvBf16, 8192},      {kGemvBf16, 256},       {kGemvBf16, 2048},      {kGemvF32, 2048},
    {kGemvQ4k, 2048},       {kGemvQ4k, 4096},       {kGemvQ4k, 512},        {kGemvQ6k, 2048},
    {kGemvQ6k, 512},        {kGemmBf16T1 + 2, 8192}, {kGemmBf16T1 + 2, 256}, {kGemmBf16T1 + 2, 2048},
    {kGemmF32T1 + 2, 2048}, {kGemmQ4kGemm, 2048},   {kGemmQ4kGemm, 4096},   {kGemmQ4kGemv, 2048},
    {kGemmQ6kTiled, 2048},  {kGemmQ6kVec, 2048},
};

// WP-3.3 tinyBLAS 2 x 6 kernels of the prefill shapes (k-blocked HC down_inject / router, HC up, indexer q / k)
struct TbShape {
    const char* name;
    TbKey key;
};
constexpr TbShape kTbShapes[] = {
    {"gemm_tb_bf16_k8192_mid_t6", {1, 16384, 2048, 64, 6, detail::kTbMid, 8}},
    {"gemm_tb_bf16_k256_full_t6", {1, 512, 1024, 32, 6, detail::kTbFull, 8}},
    {"gemm_tb_bf16_k2048_mid_t6", {1, 4096, 2048, 64, 6, detail::kTbMid, 8}},
    {"gemm_tb_f32_k2048_mid_t6", {0, 8192, 2048, 64, 6, detail::kTbMid, 8}},
};
}  // namespace

int code_count() { return static_cast<int>(std::size(kShapes) + std::size(kTbShapes)); }

CodeInfo code_info(int i) {
    CodeInfo ci;
    if (i < 0 || i >= code_count()) return ci;
    if (i >= static_cast<int>(std::size(kShapes))) {
        const TbShape& sh = kTbShapes[static_cast<size_t>(i) - std::size(kShapes)];
        get_tb(sh.key);
        for (int k = 0; k < g_ntb.load(std::memory_order_acquire); ++k)
            if (g_tb[k].key == sh.key) {
                ci.name = sh.name;
                ci.code = g_tb[k].gen->getCode();
                ci.size = g_tb[k].gen->getSize();
                ci.loop_begin = g_tb[k].gen->loop_begin;
                ci.loop_end = g_tb[k].gen->loop_end;
            }
        return ci;
    }
    const Entry& e = get(kShapes[i].kind, kShapes[i].n_in);
    ci.name = e.name;
    ci.code = e.gen->getCode();
    ci.size = e.gen->getSize();
    ci.loop_begin = e.gen->loop_begin;
    ci.loop_end = e.gen->loop_end;
    return ci;
}

}  // namespace tritfabric::xjit::trunk
