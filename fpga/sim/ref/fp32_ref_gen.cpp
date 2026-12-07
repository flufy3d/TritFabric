// TritFabric WP-2.2a - x86 reference vectors for the RTL FP32 units (tb_fp32_units.sv).
//
// Every expected value is produced by the same hardware instructions the M3 engine uses
// (SSE/AVX2/FMA/F16C, MXCSR default = RNE, no FTZ/DAZ): _mm_add_ss / _mm_sub_ss, _mm_fmadd_ss,
// _mm_div_ss, the ggml_v_expf / ggml_v_silu AVX2 sequence (copied verbatim from
// host/src/kernels/simd_avx2.hpp) and the quantize_row_q8_0 AVX2 branch (gemv_avx2.cpp).
//
// Build (clang-cl, from fpga/sim/run_fp_unit.ps1):
//   clang-cl /nologo /O2 /arch:AVX2 /fp:precise fp32_ref_gen.cpp /Fe:fp32_ref_gen.exe
// Run:   fp32_ref_gen.exe <out_dir> [n_random]
#define _CRT_SECURE_NO_WARNINGS
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace {

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float fl(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

float add_ss(float a, float b) { return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))); }
float sub_ss(float a, float b) { return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b))); }
float mul_ss(float a, float b) { return _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))); }
float div_ss(float a, float b) { return _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(a), _mm_set_ss(b))); }
float fma_ss(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

// ggml_v_expf / ggml_v_silu (vec.h AVX2+FMA), verbatim from host/src/kernels/simd_avx2.hpp
inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                       _mm256_set1_epi32(static_cast<int>(0x82000000u)));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}
inline __m256 v_silu(__m256 x) {
    const __m256 one = _mm256_set1_ps(1);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 neg_x = _mm256_sub_ps(zero, x);
    const __m256 exp_neg_x = v_expf(neg_x);
    const __m256 one_plus_exp_neg_x = _mm256_add_ps(one, exp_neg_x);
    return _mm256_div_ps(x, one_plus_exp_neg_x);
}

// quantize_row_q8_0, x86 AVX2 branch (one 32-element block)
void quant_q8_0(const float* x, uint16_t* d16, int8_t* qs) {
    __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16),
           v3 = _mm256_loadu_ps(x + 24);
    const __m256 signBit = _mm256_set1_ps(-0.0f);
    __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
    maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
    maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
    maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));
    __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
    max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
    max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
    const float maxScalar = _mm_cvtss_f32(max4);
    const float d = maxScalar / 127.f;
    *d16 = _cvtss_sh(d, 0);
    const float id = (maxScalar != 0.0f) ? 127.f / maxScalar : 0.0f;
    const __m256 mul = _mm256_set1_ps(id);
    v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_ROUND_NEAREST);
    v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_ROUND_NEAREST);
    v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_ROUND_NEAREST);
    v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_ROUND_NEAREST);
    __m256i i0 = _mm256_cvtps_epi32(v0), i1 = _mm256_cvtps_epi32(v1), i2 = _mm256_cvtps_epi32(v2),
            i3 = _mm256_cvtps_epi32(v3);
    i0 = _mm256_packs_epi32(i0, i1);
    i2 = _mm256_packs_epi32(i2, i3);
    i0 = _mm256_packs_epi16(i0, i2);
    i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs), i0);
}

std::mt19937_64 rng(0x7F1A2B3C4D5E6F70ull);
uint32_t r32() { return static_cast<uint32_t>(rng()); }

// mixed operand generator: random finite bit patterns, normal-range values, subnormals, zeros,
// powers of two, values close to another operand (cancellation), extreme exponents
float gen(int cls, float other) {
    switch (cls % 10) {
        case 0: { uint32_t u = r32(); if (((u >> 23) & 0xFF) == 0xFF) u &= 0xBFFFFFFFu; return fl(u); }
        case 1: { uint32_t u = (r32() & 0x807FFFFFu) | ((100u + r32() % 56u) << 23); return fl(u); }
        case 2: { uint32_t u = (r32() & 0x807FFFFFu) | ((120u + r32() % 16u) << 23); return fl(u); }
        case 3: return fl(r32() & 0x807FFFFFu);  // subnormal / zero
        case 4: return fl(((r32() & 1u) << 31) | ((1u + r32() % 253u) << 23));
        case 5: { uint32_t u = bits(other) ^ (r32() & 0x1Fu); return fl(u ^ 0x80000000u); }   // near -other
        case 6: { uint32_t u = bits(other) + (r32() % 64u) - 32u; if (((u >> 23) & 0xFF) == 0xFF) u = bits(other); return fl(u); }
        case 7: { uint32_t u = (r32() & 0x807FFFFFu) | ((1u + r32() % 4u) << 23); return fl(u); }      // tiny normal
        case 8: { uint32_t u = (r32() & 0x807FFFFFu) | ((250u + r32() % 4u) << 23); return fl(u); }    // huge
        default: return (r32() & 1u) ? 0.0f : -0.0f;
    }
}

FILE* open(const std::string& dir, const char* name) {
    const std::string p = dir + "/" + name;
    FILE* f = std::fopen(p.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", p.c_str()); std::exit(1); }
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: fp32_ref_gen <out_dir> [n]\n"); return 1; }
    const std::string dir = argv[1];
    const int N = argc > 2 ? std::atoi(argv[2]) : 200000;

    // ---- add / sub: "a b sub r" ---------------------------------------------------------
    {
        FILE* f = open(dir, "fp_add.hex");
        const float sp[] = {0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY, fl(1u), fl(0x80000001u), fl(0x00800000u),
                            fl(0x007FFFFFu), fl(0x7F7FFFFFu), fl(0xFF7FFFFFu), NAN};
        for (float a : sp) for (float b : sp) for (int s = 0; s < 2; ++s)
            std::fprintf(f, "%08x %08x %d %08x\n", bits(a), bits(b), s, bits(s ? sub_ss(a, b) : add_ss(a, b)));
        for (int i = 0; i < N; ++i) {
            const float a = gen(static_cast<int>(rng() % 9), 1.0f);
            const float b = gen(static_cast<int>(rng() % 10), a);
            const int s = static_cast<int>(rng() & 1u);
            std::fprintf(f, "%08x %08x %d %08x\n", bits(a), bits(b), s, bits(s ? sub_ss(a, b) : add_ss(a, b)));
        }
        std::fclose(f);
    }
    // ---- fma / mul: "a b c r" -------------------------------------------------------------
    {
        FILE* f = open(dir, "fp_fma.hex");
        const float sp[] = {0.0f, -0.0f, 1.0f, -1.5f, INFINITY, -INFINITY, fl(1u), fl(0x007FFFFFu), fl(0x7F7FFFFFu), NAN};
        for (float a : sp) for (float b : sp) for (float c : sp)
            std::fprintf(f, "%08x %08x %08x %08x\n", bits(a), bits(b), bits(c), bits(fma_ss(a, b, c)));
        for (int i = 0; i < N; ++i) {
            const int k = static_cast<int>(rng() % 6);
            float a = gen(static_cast<int>(rng() % 9), 1.0f), b = gen(static_cast<int>(rng() % 9), 1.0f), c;
            if (k == 0) c = -0.0f;                                   // plain multiply
            else if (k == 1) c = fl(bits(mul_ss(a, b)) ^ 0x80000000u ^ (r32() & 0xFu));  // cancellation
            else if (k == 2) { a = gen(2, 1.0f); b = gen(2, 1.0f); c = gen(2, 1.0f); }   // typical range
            else c = gen(static_cast<int>(rng() % 10), mul_ss(a, b));
            std::fprintf(f, "%08x %08x %08x %08x\n", bits(a), bits(b), bits(c), bits(fma_ss(a, b, c)));
        }
        std::fclose(f);
    }
    // ---- div: "a b r" -----------------------------------------------------------------------
    {
        FILE* f = open(dir, "fp_div.hex");
        const float sp[] = {0.0f, -0.0f, 1.0f, -3.0f, 127.0f, INFINITY, -INFINITY, fl(1u), fl(0x007FFFFFu), fl(0x7F7FFFFFu), NAN};
        for (float a : sp) for (float b : sp) std::fprintf(f, "%08x %08x %08x\n", bits(a), bits(b), bits(div_ss(a, b)));
        for (int i = 0; i < N; ++i) {
            float a = gen(static_cast<int>(rng() % 9), 1.0f), b = gen(static_cast<int>(rng() % 9), 1.0f);
            if (rng() % 4 == 0) b = 127.0f;
            if (rng() % 4 == 0) a = 127.0f;
            std::fprintf(f, "%08x %08x %08x\n", bits(a), bits(b), bits(div_ss(a, b)));
        }
        std::fclose(f);
    }
    // ---- silu * u: "g u h" (ggml_v_silu, 8 lanes at a time) ---------------------------------
    {
        FILE* f = open(dir, "fp_silu.hex");
        std::vector<float> g, u;
        const float sp[] = {0.0f, -0.0f, 1.0f, -1.0f, 87.0f, -87.0f, 88.7f, -88.7f, 89.0f, -89.0f, 100.0f, -100.0f,
                            130.0f, -130.0f, 150.0f, -150.0f, fl(1u), fl(0x80000001u), 1e-30f, -1e-30f};
        for (float x : sp) { g.push_back(x); u.push_back(1.0f); }
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < N / 4; ++i) {
            const int cls = static_cast<int>(rng() % 8);
            float x;
            if (cls < 4) x = nd(rng) * (cls == 0 ? 0.1f : cls == 1 ? 1.0f : cls == 2 ? 4.0f : 20.0f);
            else if (cls == 4) x = (nd(rng) > 0 ? 1.0f : -1.0f) * (80.0f + 120.0f * std::fabs(nd(rng)));
            else x = gen(static_cast<int>(rng() % 9), 1.0f);
            if (std::isnan(x) || std::isinf(x)) x = 0.5f;
            g.push_back(x);
            u.push_back(nd(rng) * 2.0f);
        }
        while (g.size() % 8) { g.push_back(0.25f); u.push_back(1.0f); }
        for (size_t i = 0; i < g.size(); i += 8) {
            const __m256 s = v_silu(_mm256_loadu_ps(&g[i]));
            const __m256 h = _mm256_mul_ps(s, _mm256_loadu_ps(&u[i]));
            float hv[8];
            _mm256_storeu_ps(hv, h);
            for (int l = 0; l < 8; ++l) std::fprintf(f, "%08x %08x %08x\n", bits(g[i + l]), bits(u[i + l]), bits(hv[l]));
        }
        std::fclose(f);
    }
    // ---- quantize_row_q8_0: 32 x f32, then d16, then 32 x qs (one block per line) ------------
    {
        FILE* f = open(dir, "fp_q80.hex");
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int blk = 0; blk < N / 64; ++blk) {
            float x[32];
            const int cls = blk % 6;
            const float sc = cls == 0 ? 1e-3f : cls == 1 ? 0.05f : cls == 2 ? 1.0f : cls == 3 ? 37.0f : 1e-20f;
            for (int i = 0; i < 32; ++i) x[i] = cls == 5 ? (i == 7 ? 3.5f : 0.0f) : nd(rng) * sc;
            if (blk % 97 == 0) for (int i = 0; i < 32; ++i) x[i] = 0.0f;               // all-zero block
            if (blk % 89 == 0) for (int i = 0; i < 32; ++i) x[i] = (i % 3 - 1) * 0.5f;  // exact ties
            uint16_t d16;
            int8_t qs[32];
            quant_q8_0(x, &d16, qs);
            for (int i = 0; i < 32; ++i) std::fprintf(f, "%08x ", bits(x[i]));
            std::fprintf(f, "%04x", d16);
            for (int i = 0; i < 32; ++i) std::fprintf(f, " %02x", static_cast<uint8_t>(qs[i]));
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }
    // ---- fp16 <-> fp32 (F16C): "h f32(h) | f f16(f)" -------------------------------------------
    {
        FILE* f = open(dir, "fp_cvt.hex");
        for (uint32_t h = 0; h < 65536; h += 1) {
            const float x = _cvtsh_ss(static_cast<uint16_t>(h));
            const float y = gen(static_cast<int>(rng() % 9), 1.0f) * ((h & 1) ? 1e-4f : 1.0f);
            std::fprintf(f, "%04x %08x %08x %04x\n", h, bits(x), bits(y), _cvtss_sh(y, 0));
        }
        std::fclose(f);
    }
    std::printf("fp32_ref_gen: wrote vectors to %s (N=%d)\n", dir.c_str(), N);
    return 0;
}
