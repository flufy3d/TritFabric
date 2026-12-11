// TritFabric — vision tower tests.
//
//   test_vision                                   unit tests (no model files): preprocessing, every tower kernel
//                                                 against a plain reference of the oracle's arithmetic, the engine
//                                                 state's image spans (positions, keys, rewind, snapshot round trip)
//                                                 and the 3-section RoPE cache
//   test_vision --oracle-dir <dir> [--mmproj <gguf>] [--threads N] [--verbose] [--optional]
//       <dir> is a dump of tools/oracle_dumper --mmproj ... --image ... [--vit-dump]: decodes the manifest's
//       image, runs the tower and requires the embeddings (image_0.embd.bin) and every dumped intermediate
//       tensor (vit/*.bin) to equal the oracle's bit for bit. --mmproj overrides the manifest's path; --optional
//       passes when the dump or the projector is not on this machine.
//   test_vision --kbench <cpu> [--priority high]  single-thread kernel rates on cache-resident data
//   test_vision --bench <image> --mmproj <gguf> [--max-tokens N] [--threads N] [--reps N]
//       encode timing (median of reps), no comparison.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <intrin.h>

#include <immintrin.h>

#include "tritfabric/json_lite.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/vision.hpp"
#include "tritfabric/vision_kernels.hpp"

#ifndef TRITFABRIC_REPO_ROOT
#define TRITFABRIC_REPO_ROOT "."
#endif

using namespace tritfabric;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p.string());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const fs::path& p) {
    const std::vector<uint8_t> b = read_bytes(p);
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

struct Diff {
    size_t n = 0, n_diff = 0, first = 0;
    double max_abs = 0, ref_l2 = 0, err_l2 = 0;
    bool same() const { return n_diff == 0; }
};

// bitwise comparison, except that +0 and -0 count as equal
Diff compare(const float* a, const float* ref, size_t n) {
    Diff d;
    d.n = n;
    for (size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(a[i]) - static_cast<double>(ref[i]);
        d.ref_l2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        d.err_l2 += e * e;
        if (std::memcmp(&a[i], &ref[i], sizeof(float)) != 0 && !(a[i] == 0.0f && ref[i] == 0.0f)) {
            if (d.n_diff == 0) d.first = i;
            ++d.n_diff;
            d.max_abs = std::max(d.max_abs, std::fabs(e));
        }
    }
    return d;
}

// a path the oracle dumper recorded relative to the repository root
fs::path resolve(const std::string& p) {
    const fs::path a(p);
    if (a.is_absolute() || fs::exists(a)) return a;
    return fs::path(TRITFABRIC_REPO_ROOT) / a;
}

// ---- unit tests ------------------------------------------------------------------------------

void unit_tests() {
    // resize to the same size is a copy; a constant image stays constant through both passes
    vision::ImageU8 a;
    a.width = 50;
    a.height = 30;
    a.rgb.resize(50 * 30 * 3);
    for (size_t i = 0; i < a.rgb.size(); ++i) a.rgb[i] = static_cast<uint8_t>((i * 37) & 0xff);
    vision::ImageU8 b;
    vision::resize_bicubic(a, b, 50, 30);
    CHECK(b.rgb == a.rgb);
    vision::ImageU8 c;
    c.width = 40;
    c.height = 20;
    c.rgb.assign(40 * 20 * 3, 137);
    vision::ImageU8 d;
    vision::resize_bicubic(c, d, 96, 64);
    CHECK(d.width == 96 && d.height == 64 && d.rgb.size() == 96u * 64u * 3u);
    CHECK(std::all_of(d.rgb.begin(), d.rgb.end(), [](uint8_t v) { return v == 137; }));
    vision::resize_bicubic(c, d, 17, 9);
    CHECK(std::all_of(d.rgb.begin(), d.rgb.end(), [](uint8_t v) { return v == 137; }));
    // a horizontal ramp downsampled 2x keeps its mean and stays monotonic
    vision::ImageU8 r;
    r.width = 128;
    r.height = 4;
    r.rgb.resize(128 * 4 * 3);
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 128; ++x)
            for (int ch = 0; ch < 3; ++ch) r.rgb[(static_cast<size_t>(y) * 128 + x) * 3 + ch] = static_cast<uint8_t>(x * 2);
    vision::resize_bicubic(r, d, 64, 4);
    bool mono = true;
    for (int x = 1; x < 64; ++x) mono = mono && d.rgb[static_cast<size_t>(x) * 3] >= d.rgb[static_cast<size_t>(x - 1) * 3];
    CHECK(mono);
    CHECK(std::abs(static_cast<int>(d.rgb[32 * 3]) - 129) <= 2);

    // undecodable bytes are refused with a reason
    const uint8_t junk[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    vision::ImageU8 e;
    std::string err;
    CHECK(!vision::decode_image(junk, e, &err) && !err.empty());
    int w = 0, h = 0;
    CHECK(!vision::image_info(junk, w, h));
    std::printf("preprocessing: %s\n", g_fail ? "FAILED" : "ok");
}

// ---- kernels against plain references ---------------------------------------------------------------
// The references spell out one output element at a time in the oracle's order (they are the first, unblocked
// form of each kernel, which test_vision --oracle-dir showed bit-identical to the oracle's dumps).

bool same_bits(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0 && !(a[i] == 0.0f && b[i] == 0.0f)) return false;
    return true;
}

float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// tinyBLAS F16 x F32 element
float ref_dot_f16(const uint16_t* w, const float* x, int64_t k) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t l = 0; l < k; l += 8)
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + l))), _mm256_loadu_ps(x + l), acc);
    return hsum8(acc);
}

void kernel_tests() {
    using namespace vision;
    const int before = g_fail;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    ThreadPoolOptions po;
    po.n_threads = 4;
    po.pin_threads = false;
    ThreadPool pool(po);

    // ---- Q8_0 linear: quantize_row_q8_0 + ggml_vec_dot_q8_0_q8_0 order (== tinyBLAS_Q0_AVX), bias, residual
    for (const int n_in : {64, 1152}) {
        const int n_out = 37, n_tok = 23, nb = n_in / QK8_0;
        std::vector<BlockQ8_0> w(static_cast<size_t>(n_out) * nb);
        for (BlockQ8_0& b : w) {
            b.d = kern::fp32_to_fp16(0.003f + 0.01f * std::fabs(uf(rng)));
            for (int8_t& q : b.qs) q = static_cast<int8_t>(std::lround(uf(rng) * 127.0f));
        }
        w[3].qs[5] = -128;  // not produced by the quantizer, but a legal byte: the kernel must not depend on its absence
        std::vector<float> bias(static_cast<size_t>(n_out));
        for (float& v : bias) v = uf(rng);
        vk::AlignedBuf<float> x(static_cast<size_t>(n_tok) * n_in), y(static_cast<size_t>(n_tok) * n_out), res(static_cast<size_t>(n_tok) * n_out);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 3.0f * uf(rng);
        for (size_t i = 0; i < res.size(); ++i) res[i] = uf(rng);
        std::vector<float> want(static_cast<size_t>(n_tok) * n_out), want_res(want.size());
        std::vector<BlockQ8_0> xq(static_cast<size_t>(nb));
        for (int t = 0; t < n_tok; ++t) {
            kern::quantize_row_q8_0(x.data() + static_cast<size_t>(t) * n_in, xq.data(), n_in);
            for (int r = 0; r < n_out; ++r) {
                const float dot = kern::dot_q8_0_q8_0(n_in, w.data() + static_cast<size_t>(r) * nb, xq.data());
                want[static_cast<size_t>(t) * n_out + r] = dot + bias[static_cast<size_t>(r)];
                want_res[static_cast<size_t>(t) * n_out + r] = (dot + bias[static_cast<size_t>(r)]) + res[static_cast<size_t>(t) * n_out + r];
            }
        }
        vk::Linear L;
        L.type = GgmlType::Q8_0;
        L.w = w.data();
        L.n_in = n_in;
        L.n_out = n_out;
        L.b = bias.data();
        vk::LinearScratch ls;
        vk::linear(L, x.data(), n_in, n_tok, y.data(), n_out, nullptr, 0, pool, ls);
        CHECK(same_bits(y.data(), want.data(), want.size()));
        vk::linear(L, x.data(), n_in, n_tok, res.data(), n_out, res.data(), n_out, pool, ls);  // residual in place
        CHECK(same_bits(res.data(), want_res.data(), want_res.size()));
    }

    // ---- F16 linear and the patch conv: tinyBLAS element order, across the 256-value cuts and tile edges
    for (const int n_in : {64, 776, 4304}) {
        const int n_out = 131, n_tok = 67;
        std::vector<uint16_t> w(static_cast<size_t>(n_out) * n_in);
        for (uint16_t& v : w) v = kern::fp32_to_fp16(uf(rng));
        std::vector<float> bias(static_cast<size_t>(n_out));
        for (float& v : bias) v = uf(rng);
        vk::AlignedBuf<float> x(static_cast<size_t>(n_tok) * n_in), y(static_cast<size_t>(n_tok) * n_out);
        for (size_t i = 0; i < x.size(); ++i) x[i] = 2.0f * uf(rng);
        std::vector<float> want(static_cast<size_t>(n_tok) * n_out), want_conv(want.size());
        for (int t = 0; t < n_tok; ++t)
            for (int r = 0; r < n_out; ++r) {
                const float dot = ref_dot_f16(w.data() + static_cast<size_t>(r) * n_in, x.data() + static_cast<size_t>(t) * n_in, n_in);
                want[static_cast<size_t>(t) * n_out + r] = dot + bias[static_cast<size_t>(r)];
                want_conv[static_cast<size_t>(r) * n_tok + t] = dot;
            }
        vk::Linear L;
        L.type = GgmlType::F16;
        L.w = w.data();
        L.n_in = n_in;
        L.n_out = n_out;
        L.b = bias.data();
        vk::LinearScratch ls;
        vk::linear(L, x.data(), n_in, n_tok, y.data(), n_out, nullptr, 0, pool, ls);
        CHECK(same_bits(y.data(), want.data(), want.size()));
        // the conv is the same product with the F16 rows as "patches" and the f32 rows as "kernels"
        vk::AlignedBuf<float> h(static_cast<size_t>(n_out) * n_tok);
        vk::conv_patches(w.data(), 0, n_out, n_in, x.data(), n_tok, h.data(), n_tok);
        CHECK(same_bits(h.data(), want_conv.data(), want_conv.size()));
    }

    // ---- GELU: the vector path and the scalar tail agree with the table lookup, the +-10 bypass included
    {
        const std::vector<uint16_t> table = vk::make_gelu_table();
        std::vector<float> v(1003), want(1003);
        for (size_t i = 0; i < v.size(); ++i) v[i] = 14.0f * uf(rng);
        v[0] = 10.0f;
        v[1] = -10.0f;
        v[2] = 0.0f;
        v[3] = -0.0f;
        v[4] = 9.9999f;
        v[5] = 1e-30f;
        for (size_t i = 0; i < v.size(); ++i)
            want[i] = v[i] <= -10.0f ? 0.0f : v[i] >= 10.0f ? v[i] : kern::fp16_to_fp32(table[kern::fp32_to_fp16(v[i])]);
        vk::gelu_row(v.data(), static_cast<int64_t>(v.size()), table.data());
        CHECK(same_bits(v.data(), want.data(), want.size()));
        CHECK(kern::fp16_to_fp32(table[kern::fp32_to_fp16(1.0f)]) > 0.84f && kern::fp16_to_fp32(table[kern::fp32_to_fp16(1.0f)]) < 0.85f);
    }

    // ---- flash attention (its exact arithmetic is pinned by the oracle dumps; here: the mathematics and the invariances)
    for (const int n : {64, 150, 333}) {
        const int n_head = 3, d = 24, E = n_head * d, ld = 3 * E;
        vk::AlignedBuf<float> qkv(static_cast<size_t>(n) * ld), out(static_cast<size_t>(n) * E);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 4.0f * uf(rng);
        for (int s = 0; s < n; ++s) vk::round_f16_row(qkv.data() + static_cast<size_t>(s) * ld + E, 2 * E);
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        vk::FaScratch fs;
        vk::flash_attention(qkv.data(), qkv.data() + E, qkv.data() + 2 * E, ld, out.data(), E, n, n_head, d, scale, pool, fs);
        // properties that pin the kernel down without a second copy of ggml_v_expf: every output row is a convex
        // combination of the V rows (weights from the scores), so it reproduces a direct double-precision softmax
        // attention to float accuracy, and the result does not depend on the thread count or on the block split
        double worst = 0.0;
        for (int h = 0; h < n_head; ++h)
            for (int qi = 0; qi < n; ++qi) {
                const float* q = qkv.data() + static_cast<size_t>(qi) * ld + h * d;
                std::vector<double> sc(static_cast<size_t>(n));
                double mx = -1e300;
                for (int kj = 0; kj < n; ++kj) {
                    const float* k = qkv.data() + static_cast<size_t>(kj) * ld + E + h * d;
                    double a = 0;
                    for (int j = 0; j < d; ++j) a += static_cast<double>(k[j]) * q[j];
                    sc[static_cast<size_t>(kj)] = a * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(kj)]);
                }
                double den = 0;
                for (double& v : sc) {
                    v = std::exp(v - mx);
                    den += v;
                }
                for (int j = 0; j < d; ++j) {
                    double a = 0;
                    for (int kj = 0; kj < n; ++kj) a += sc[static_cast<size_t>(kj)] * qkv[static_cast<size_t>(kj) * ld + 2 * E + h * d + j];
                    worst = std::max(worst, std::fabs(a / den - out[static_cast<size_t>(qi) * E + h * d + j]));
                }
            }
        CHECK(worst < 2e-5);
        ThreadPoolOptions p1;
        p1.n_threads = 1;
        p1.pin_threads = false;
        ThreadPool one(p1);
        vk::AlignedBuf<float> out1(static_cast<size_t>(n) * E);
        vk::flash_attention(qkv.data(), qkv.data() + E, qkv.data() + 2 * E, ld, out1.data(), E, n, n_head, d, scale, one, fs);
        CHECK(same_bits(out.data(), out1.data(), static_cast<size_t>(n) * E));
        // a prefix of the rows as queries over the same K / V (rows never interact): identical values
        if (n > 64) {
            vk::AlignedBuf<float> q2(static_cast<size_t>(n) * ld);
            std::memcpy(q2.data(), qkv.data(), static_cast<size_t>(n) * ld * sizeof(float));
            for (int s = 0; s < n; ++s)  // permute the query rows only: output rows follow their query
                std::memcpy(q2.data() + static_cast<size_t>(s) * ld, qkv.data() + static_cast<size_t>(n - 1 - s) * ld, static_cast<size_t>(E) * sizeof(float));
            vk::AlignedBuf<float> out2(static_cast<size_t>(n) * E);
            vk::flash_attention(q2.data(), qkv.data() + E, qkv.data() + 2 * E, ld, out2.data(), E, n, n_head, d, scale, pool, fs);
            bool perm = true;
            for (int s = 0; s < n; ++s) perm = perm && same_bits(out2.data() + static_cast<size_t>(s) * E, out.data() + static_cast<size_t>(n - 1 - s) * E, static_cast<size_t>(E));
            CHECK(perm);
        }
    }

    // ---- layer norm and RoPE basics
    {
        std::vector<float> x(1152), w(1152, 1.0f), b(1152, 0.0f), y(1152);
        for (float& v : x) v = 5.0f + 2.0f * uf(rng);
        vk::layer_norm_row(x.data(), w.data(), b.data(), y.data(), 1152, 1e-6f);
        double mean = 0, var = 0;
        for (float v : y) mean += v;
        mean /= 1152;
        for (float v : y) var += (v - mean) * (v - mean);
        CHECK(std::fabs(mean) < 1e-5 && std::fabs(var / 1152 - 1.0) < 1e-4);
        const int32_t py[2] = {0, 7}, px[2] = {0, 3};
        std::vector<float> cs;
        vk::rope_tables(py, px, 2, 72, cs);
        CHECK(cs.size() == 144u && cs[0] == 1.0f && cs[1] == 0.0f);                       // position (0, 0): identity
        CHECK(cs[72 + 0] == std::cos(7.0f) && cs[72 + 1] == std::sin(7.0f));              // first pair turns by y
        CHECK(cs[72 + 36] == std::cos(3.0f) && cs[72 + 37] == std::sin(3.0f));            // pair 18 restarts at x
        float r[72], r0[72];
        for (int i = 0; i < 72; ++i) r[i] = r0[i] = uf(rng);
        vk::rope_row(r, 1, 72, cs.data());
        CHECK(same_bits(r, r0, 72));
        vk::rope_row(r, 1, 72, cs.data() + 72);
        double n0 = 0, n1 = 0;
        for (int i = 0; i < 72; ++i) {
            n0 += static_cast<double>(r0[i]) * r0[i];
            n1 += static_cast<double>(r[i]) * r[i];
        }
        CHECK(std::fabs(n0 - n1) < 1e-4 && !same_bits(r, r0, 72));
    }
    std::printf("kernels: %s\n", g_fail == before ? "ok" : "FAILED");
}

// ---- engine state: image spans ---------------------------------------------------------------------------

void state_tests() {
    const int before = g_fail;
    // the trunk's RoPE cache with three sections equals the text form when they coincide
    for (const int32_t pos : {0, 1, 17, 4095, 65535, 131071}) {
        kern::RopeCache a, b;
        kern::rope_cache_init(a, pos, cfg::ROPE_DIMS, cfg::ROPE_THETA);
        kern::rope_cache_init3(b, pos, pos, pos, cfg::ROPE_DIMS, cfg::ROPE_THETA);
        CHECK(std::memcmp(a.cs, b.cs, static_cast<size_t>(cfg::ROPE_DIMS) * sizeof(float)) == 0);
    }
    {
        kern::RopeCache a, b;
        kern::rope_cache_init(a, 40, cfg::ROPE_DIMS, cfg::ROPE_THETA);
        kern::rope_cache_init3(b, 40, 43, 57, cfg::ROPE_DIMS, cfg::ROPE_THETA);
        CHECK(a.cs[0] == b.cs[0] && a.cs[1] == b.cs[1] && a.cs[6] == b.cs[6]);  // pairs 0 and 3: temporal
        CHECK(a.cs[2] != b.cs[2] && a.cs[4] != b.cs[4]);                        // pair 1: height, pair 2: width
        CHECK(b.cs[0] == std::cos(40.0f) && b.cs[1] == std::sin(40.0f));
    }

    StateCache st(256);
    for (int i = 0; i < 256; ++i) st.tokens()[i] = 1000 + i;
    st.set_n_past(5);
    CHECK(!st.has_images() && st.pos_of(4).t == 4 && st.pos_of(4).w == 4);
    const ImageSpan a = st.begin_image(3, 2, 0xA11CEull);  // cells 5 .. 10 at position 5
    for (int i = 0; i < 6; ++i) st.tokens()[5 + i] = cfg::PLE_IMAGE_TOKEN;
    CHECK(a.cell0 == 5 && a.pos0 == 5 && a.n_cells() == 6 && a.n_pos() == 3 && st.has_images());
    CHECK(st.pos_of(5).t == 5 && st.pos_of(5).h == 5 && st.pos_of(5).w == 5);
    CHECK(st.pos_of(9).t == 5 && st.pos_of(9).h == 6 && st.pos_of(9).w == 6);    // cell 4 of the image: row 1, column 1
    CHECK(st.pos_of(10).t == 5 && st.pos_of(10).h == 6 && st.pos_of(10).w == 7);
    st.set_n_past(12);  // one text cell after the image
    CHECK(st.pos_of(11).t == 8 && st.pos_of(11).h == 8 && st.pos_of(4).t == 4);  // the image took max(3, 2) = 3 positions
    const ImageSpan b = st.begin_image(2, 4, 0xB0Bull);  // cells 12 .. 19 at position 9
    for (int i = 0; i < 8; ++i) st.tokens()[12 + i] = cfg::PLE_IMAGE_TOKEN;
    st.set_n_past(22);
    CHECK(b.cell0 == 12 && b.pos0 == 9 && st.pos_of(19).h == 9 + 3 && st.pos_of(19).w == 9 + 1 && st.pos_of(20).t == 13 && st.pos_of(21).t == 14);
    // llama.cpp's seq_pos_tok_le: the last cell at or before a position
    CHECK(st.token_at_pos(4, 5) == 1004 && st.token_at_pos(3, 5) == 1003 && st.token_at_pos(-1, 5) == -1);
    CHECK(st.token_at_pos(8, 12) == 1011 && st.token_at_pos(7, 12) == cfg::PLE_IMAGE_TOKEN && st.token_at_pos(5, 12) == cfg::PLE_IMAGE_TOKEN &&
          st.token_at_pos(4, 12) == 1004);

    std::vector<int32_t> keys;
    st.sequence_keys(keys);
    bool keys_ok = keys.size() == 22u;
    for (int i = 0; keys_ok && i < 22; ++i) {
        const int32_t want = i >= 5 && i < 11 ? StateCache::image_key(0xA11CEull, 3, 2, i - 5)
                             : i >= 12 && i < 20 ? StateCache::image_key(0xB0Bull, 2, 4, i - 12) : st.tokens()[i];
        keys_ok = keys[static_cast<size_t>(i)] == want;
    }
    CHECK(keys_ok);
    CHECK(StateCache::image_key(1, 3, 2, 0) >= (1 << 30) && StateCache::image_key(1, 3, 2, 0) != StateCache::image_key(1, 3, 2, 1) &&
          StateCache::image_key(1, 3, 2, 0) != StateCache::image_key(2, 3, 2, 0) && StateCache::image_key(1, 3, 2, 0) != StateCache::image_key(1, 2, 3, 0));

    // snapshot round trip keeps the spans; the digest tells an image sequence from the same tokens without spans
    const fs::path snap = fs::temp_directory_path() / "tritfabric_test_vision.tfss";
    const uint64_t d_img = st.digest();
    SnapshotMeta meta;
    meta.model_hash = 0x5EEDull;
    st.save_snapshot(snap, meta);
    StateCache st2(256);
    SnapshotMeta got;
    st2.load_snapshot(snap, 0x5EEDull, &got);
    CHECK(st2.n_past() == 22 && st2.images().size() == 2u && st2.images()[1].pos0 == 9 && st2.images()[0].id == 0xA11CEull && st2.digest() == d_img &&
          st2.pos_of(21).t == 14);

    // rewind: never into an image; dropping an image restores cell == position bookkeeping for what follows
    bool threw = false;
    try {
        st.rewind_to(14);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw && st.n_past() == 22 && st.images().size() == 2u);
    st.rewind_to(12);
    CHECK(st.images().size() == 1u && st.pos_of(12).t == 9);
    st.rewind_to(5);
    CHECK(!st.has_images() && st.pos_of(7).t == 7);
    // a text-only snapshot has no image section and still loads; the digest of a text state ignores the feature
    const uint64_t d_text = st.digest();
    st.save_snapshot(snap, meta);
    st2.load_snapshot(snap, 0x5EEDull, &got);
    CHECK(st2.n_past() == 5 && !st2.has_images() && st2.digest() == d_text && d_text != d_img);
    st.clear();
    CHECK(st.n_past() == 0 && !st.has_images());
    std::error_code ec;
    fs::remove(snap, ec);
    std::printf("engine state (image spans, RoPE sections): %s\n", g_fail == before ? "ok" : "FAILED");
}

// ---- oracle comparison -------------------------------------------------------------------------

struct HookCtx {
    fs::path dir;
    const json::Value* tensors = nullptr;
    bool verbose = false;
    int n_checked = 0, n_bad = 0;
    std::string first_bad;
};

void hook_fn(void* user, const char* name, const float* data, int64_t rows, int64_t cols) {
    auto& hc = *static_cast<HookCtx*>(user);
    const fs::path file = hc.dir / "vit" / (std::string(name) + ".bin");
    if (!fs::exists(file)) return;
    const std::vector<float> ref = read_floats(file);
    const size_t n = static_cast<size_t>(rows * cols);
    ++hc.n_checked;
    if (ref.size() != n) {
        std::printf("  %-22s SHAPE MISMATCH: ours %zu values, oracle %zu\n", name, n, ref.size());
        ++hc.n_bad;
        if (hc.first_bad.empty()) hc.first_bad = name;
        return;
    }
    const Diff d = compare(data, ref.data(), n);
    if (!d.same()) {
        ++hc.n_bad;
        if (hc.first_bad.empty()) hc.first_bad = name;
    }
    if (hc.verbose || !d.same())
        std::printf("  %-22s %s  %zu/%zu differ, max |diff| %.3g, rel L2 %.3g%s\n", name, d.same() ? "ok  " : "DIFF", d.n_diff, d.n, d.max_abs,
                    d.ref_l2 > 0 ? std::sqrt(d.err_l2 / d.ref_l2) : 0.0,
                    d.same() ? "" : (" (first at row " + std::to_string(d.first / static_cast<size_t>(cols)) + ", col " +
                                     std::to_string(d.first % static_cast<size_t>(cols)) + ")").c_str());
}

int run_oracle(const fs::path& dir, std::string mmproj, int threads, bool verbose, bool optional) {
    if (optional && !fs::exists(dir / "manifest.json")) {
        std::printf("[%s] no oracle dump in %s (optional: skipped)\n", dir.filename().string().c_str(), dir.string().c_str());
        return 0;
    }
    const json::Value m = json::parse_file(dir / "manifest.json");
    if (mmproj.empty()) mmproj = m.get("mmproj")->str();
    if (optional && !fs::exists(mmproj)) {
        std::printf("[%s] projector %s not found (optional: skipped)\n", dir.filename().string().c_str(), mmproj.c_str());
        return 0;
    }
    const std::string image = resolve(m.get("image")->str()).string();
    vision::Limits lim;
    if (const json::Value* v = m.get("image_min_tokens"); v && v->num() > 0) lim.min_tokens = static_cast<int>(v->num());
    if (const json::Value* v = m.get("image_max_tokens"); v && v->num() > 0) lim.max_tokens = static_cast<int>(v->num());
    const json::Value* seg = nullptr;
    for (const json::Value& s : m.get("segments")->arr())
        if (s.get("type")->str() == "image") seg = &s;
    if (!seg) throw std::runtime_error("the manifest has no image segment");

    ThreadPoolOptions po;
    po.n_threads = threads;
    ThreadPool pool(po);
    double t0 = now_ms();
    vision::VisionTower tower(mmproj);
    std::printf("[%s] %s (loaded in %.0f ms), image %s, %d threads\n", dir.filename().string().c_str(), tower.description().c_str(),
                now_ms() - t0, image.c_str(), threads);

    const std::vector<uint8_t> bytes = read_bytes(image);
    vision::ImageU8 img;
    std::string err;
    if (!vision::decode_image(bytes, img, &err)) throw std::runtime_error(image + ": " + err);

    HookCtx hc;
    hc.dir = dir;
    hc.verbose = verbose;
    vision::TowerHook hook{hook_fn, &hc};
    vision::Geometry geo;
    t0 = now_ms();
    const std::vector<float> emb = tower.encode(img, pool, lim, &geo, &hook);
    const double ms = now_ms() - t0;
    std::printf("  %d x %d -> %d x %d px, %d x %d = %d tokens, encoded in %.0f ms (hook on); %d intermediate tensors checked, %d differ\n",
                img.width, img.height, geo.width, geo.height, geo.nx, geo.ny, geo.n_tokens(), ms, hc.n_checked, hc.n_bad);
    bool ok = hc.n_bad == 0;
    if (!ok) std::printf("  first differing tensor: %s\n", hc.first_bad.c_str());
    if (geo.nx != static_cast<int>(seg->get("nx")->num()) || geo.ny != static_cast<int>(seg->get("ny")->num())) {
        std::printf("  GEOMETRY MISMATCH: oracle %d x %d tokens\n", static_cast<int>(seg->get("nx")->num()), static_cast<int>(seg->get("ny")->num()));
        return 1;
    }
    const std::vector<float> ref = read_floats(dir / seg->get("embd")->str());
    if (ref.size() != emb.size()) {
        std::printf("  EMBEDDING SIZE MISMATCH: ours %zu, oracle %zu\n", emb.size(), ref.size());
        return 1;
    }
    const Diff d = compare(emb.data(), ref.data(), emb.size());
    std::printf("  embeddings: %s (%zu/%zu values differ, max |diff| %.3g, rel L2 %.3g)\n", d.same() ? "bit-identical" : "DIFFERENT", d.n_diff, d.n,
                d.max_abs, d.ref_l2 > 0 ? std::sqrt(d.err_l2 / d.ref_l2) : 0.0);
    ok = ok && d.same();

    // the same image again without the hook: timing, and the result must not depend on the run
    t0 = now_ms();
    const std::vector<float> again = tower.encode(img, pool, lim);
    std::printf("  second encode: %.0f ms, %s\n", now_ms() - t0, again == emb ? "identical" : "DIFFERENT from the first");
    ok = ok && again == emb;
    std::printf("[%s] %s\n", dir.filename().string().c_str(), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run_bench(const std::string& image, const std::string& mmproj, int max_tokens, int threads, int reps) {
    ThreadPoolOptions po;
    po.n_threads = threads;
    ThreadPool pool(po);
    vision::VisionTower tower(mmproj);
    const std::vector<uint8_t> bytes = read_bytes(image);
    vision::ImageU8 img;
    std::string err;
    double t0 = now_ms();
    if (!vision::decode_image(bytes, img, &err)) throw std::runtime_error(image + ": " + err);
    const double decode_ms = now_ms() - t0;
    vision::Limits lim;
    if (max_tokens > 0) lim.max_tokens = max_tokens;
    vision::Geometry geo;
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        vision::EncodeStats st;
        t0 = now_ms();
        const std::vector<float> emb = tower.encode(img, pool, lim, &geo, nullptr, nullptr, &st);
        ms.push_back(now_ms() - t0);
        std::printf("  rep %d: %s\n", r, st.summary().c_str());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s: %d x %d -> %d x %d px, %d tokens (%d patches), decode %.1f ms, encode median %.0f ms (min %.0f, max %.0f, %d reps, %d threads)\n",
                tower.description().c_str(), img.width, img.height, geo.width, geo.height, geo.n_tokens(), geo.n_tokens() * 4, decode_ms,
                ms[ms.size() / 2], ms.front(), ms.back(), reps, threads);
    return 0;
}

// Single-thread kernel rates on cache-resident data (multiply-accumulates per TSC cycle), pinned to one CPU.
int run_kbench(int cpu) {
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
    {
        // core clock against the TSC: a serial crc32 chain is 3 core cycles per step
        uint64_t crc = 1;
        const uint64_t c0 = __rdtsc();
        for (uint64_t i = 0; i < 300'000'000ull; ++i) crc = _mm_crc32_u64(crc, i);
        const double ratio = 3.0 * 300e6 / static_cast<double>(__rdtsc() - c0);
        std::printf("  cpu %d: %.3f core cycles per TSC cycle (crc %llx)\n", cpu, ratio, static_cast<unsigned long long>(crc));
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    const auto time_it = [](const char* what, double macs, const std::function<void()>& fn) {
        fn();
        double best = 1e300;
        for (int rep = 0; rep < 5; ++rep) {
            const uint64_t c0 = __rdtsc();
            const double t0 = now_ms();
            fn();
            const double cyc = static_cast<double>(__rdtsc() - c0);
            const double ms = now_ms() - t0;
            if (cyc < best) {
                best = cyc;
                std::printf("  %-34s %6.2f MAC / TSC cycle, %6.1f GMAC/s (%.1f ms)%s", what, macs / cyc, macs / ms / 1e6, ms, rep == 4 ? "\n" : "\r");
            }
        }
        std::printf("\n");
    };
    for (int nb : {36, 144}) {
        const int R = 64, T = 76;
        std::vector<BlockQ8_0> w(static_cast<size_t>(R) * nb);
        vision::vk::AlignedBuf<int8_t> xq(static_cast<size_t>(T) * nb * QK8_0);
        vision::vk::AlignedBuf<float> xd(static_cast<size_t>(T) * nb), y(static_cast<size_t>(T) * R);
        for (BlockQ8_0& b : w) {
            b.d = kern::fp32_to_fp16(0.01f + 0.01f * std::fabs(uf(rng)));
            for (int8_t& q : b.qs) q = static_cast<int8_t>(std::lround(uf(rng) * 127.0f));
        }
        for (size_t i = 0; i < xq.size(); ++i) xq[i] = static_cast<int8_t>(std::lround(uf(rng) * 127.0f));
        for (size_t i = 0; i < xd.size(); ++i) xd[i] = 0.01f + 0.01f * std::fabs(uf(rng));
        const int reps = nb == 36 ? 200 : 50;
        time_it(nb == 36 ? "gemm_q8  k=1152 (64 x 76 rows)" : "gemm_q8  k=4608 (64 x 76 rows)", static_cast<double>(R) * T * nb * 32 * reps, [&] {
            for (int r = 0; r < reps; ++r) vision::vk::gemm_q8(w.data(), 0, R, xq.data(), xd.data(), T, nb, nullptr, nullptr, 0, y.data(), R);
        });
    }
    for (int k : {1152, 4304}) {
        const int R = 64, T = 64;
        std::vector<uint16_t> w(static_cast<size_t>(R) * k);
        vision::vk::AlignedBuf<float> x(static_cast<size_t>(T) * k), y(static_cast<size_t>(T) * R);
        for (uint16_t& v : w) v = kern::fp32_to_fp16(uf(rng));
        for (size_t i = 0; i < x.size(); ++i) x[i] = uf(rng);
        const int reps = k == 1152 ? 200 : 50;
        time_it(k == 1152 ? "gemm_f16 k=1152 (64 x 64 rows)" : "gemm_f16 k=4304 (64 x 64 rows)", static_cast<double>(R) * T * k * reps, [&] {
            for (int r = 0; r < reps; ++r) vision::vk::gemm_f16(w.data(), 0, R, x.data(), k, T, k, nullptr, nullptr, 0, y.data(), R);
        });
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string oracle_dir, mmproj, bench;
    int threads = 6, max_tokens = 0, reps = 3;
    bool verbose = false;
    bool high = false, optional = false;
    int kbench_cpu = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--oracle-dir" && (v = next())) oracle_dir = v;
        else if (a == "--mmproj" && (v = next())) mmproj = v;
        else if (a == "--bench" && (v = next())) bench = v;
        else if (a == "--threads" && (v = next())) threads = std::atoi(v);
        else if (a == "--max-tokens" && (v = next())) max_tokens = std::atoi(v);
        else if (a == "--reps" && (v = next())) reps = std::max(1, std::atoi(v));
        else if (a == "--verbose") verbose = true;
        else if (a == "--optional") optional = true;
        else if (a == "--priority" && (v = next())) high = std::string(v) == "high";
        else if (a == "--kbench" && (v = next())) kbench_cpu = std::atoi(v);
        else {
            std::fprintf(stderr, "usage: test_vision [--oracle-dir <dir> [--mmproj <gguf>]] [--bench <image> --mmproj <gguf> [--max-tokens N] [--reps N]]\n"
                                 "                   [--threads N] [--priority high|normal] [--verbose]\n");
            return 2;
        }
    }
    // the server encodes at HIGH priority (its --priority default): timings taken that way are the ones that count
    if (high) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    try {
        if (kbench_cpu >= 0) return run_kbench(kbench_cpu);
        if (!bench.empty()) return run_bench(bench, mmproj, max_tokens, threads, reps);
        if (!oracle_dir.empty()) return run_oracle(oracle_dir, mmproj, threads, verbose, optional);
        unit_tests();
        kernel_tests();
        state_tests();
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
