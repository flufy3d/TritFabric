// TritFabric — the Qwen4-35B-A3B vision tower (qwen3vl_merger mmproj). See tritfabric/vision.hpp.
//
// Graph (mirrors tools/mtmd/models/qwen3vl.cpp @ 104431274, flash attention enabled):
//   pixels -> two 16 x 16 patch convs (summed) + bias + interpolated position embedding
//   27 x { LN -> qkv -> 2-D RoPE(q, k) -> flash attention -> out -> +res ; LN -> up -> GELU -> down -> +res }
//   post LN -> 2 x 2 merge (4 x 1152 -> 4608) -> mm.0 -> GELU -> mm.2 (2048)
// Patches are kept in the merger's order from the start (token row, token column, dy, dx), which is
// the order the oracle's graph permutes them into before the first layer. The operators are in
// vision_kernels.cpp.
#include "../kernels/simd_avx2.hpp"  // must precede other code: sets fp contract(off)

#include "tritfabric/vision.hpp"

#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/vision_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace tritfabric::vision {

namespace {

using vk::kFaTile;
using vk::Linear;

inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t f32_to_f16(float f) { return _cvtss_sh(f, 0); }


// ---------------------------------------------------------------------------------------------
// Position embeddings: ggml_interpolate(BILINEAR | ALIGN_CORNERS) of the side x side table to the
// patch grid (ggml_compute_forward_upscale_f32), one value at a time.
// ---------------------------------------------------------------------------------------------

struct Lerp {
    int64_t i0 = 0, i1 = 0;
    float d = 0.0f;
};

std::vector<Lerp> lerp_axis(int n_dst, int n_src) {
    float sf = static_cast<float>(n_dst) / static_cast<float>(n_src);
    if (n_dst > 1 && n_src > 1) sf = static_cast<float>(n_dst - 1) / static_cast<float>(n_src - 1);
    std::vector<Lerp> v(static_cast<size_t>(n_dst));
    for (int i = 0; i < n_dst; ++i) {
        const float x = (static_cast<float>(i) + 0.0f) / sf - 0.0f;
        int64_t x0 = static_cast<int64_t>(std::floor(x));
        int64_t x1 = x0 + 1;
        x0 = std::max<int64_t>(0, std::min<int64_t>(x0, n_src - 1));
        x1 = std::max<int64_t>(0, std::min<int64_t>(x1, n_src - 1));
        float d = x - static_cast<float>(x0);
        d = std::max(0.0f, std::min(d, 1.0f));
        v[static_cast<size_t>(i)] = Lerp{x0, x1, d};
    }
    return v;
}

// Adds the time since the previous lap to one bucket of the stats (no-op without stats).
class Lap {
public:
    explicit Lap(EncodeStats* st) : st_(st), t_(now()) {}
    void to(double EncodeStats::* bucket) {
        if (!st_) return;
        const double t = now();
        st_->*bucket += t - t_;
        t_ = t;
    }

private:
    static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    EncodeStats* st_;
    double t_;
};

uint64_t meta_u32(const GgufFile& g, std::string_view key) {
    const auto v = g.get_u32(key);
    if (!v) throw std::runtime_error("mmproj: missing metadata " + std::string(key));
    return *v;
}

}  // namespace

std::string EncodeStats::summary() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%.0f ms: linear Q8_0 %.0f, F16 %.0f, attention %.0f, norm %.0f, gelu %.0f, embed %.0f, preprocess %.0f, other %.0f",
                  total, linear_q8, linear_f16, attention, norm, gelu, embed, preprocess, other);
    return buf;
}

// ---------------------------------------------------------------------------------------------
// VisionTower
// ---------------------------------------------------------------------------------------------

struct VisionTower::Impl {
    std::unique_ptr<GgufFile> gguf;
    std::string desc;
    uint64_t fp = 0;
    int patch = 0, merge = 0, n_embd = 0, n_ff = 0, n_head = 0, d_head = 0, n_layer = 0, n_proj = 0, pos_side = 0;
    float eps = 0.0f;
    float mean[3] = {}, stdv[3] = {};

    // patch conv kernels as f32 rows [n_embd][3 * patch * patch] (an F16 file's are widened once, exactly)
    const float* conv_w[2] = {nullptr, nullptr};
    std::vector<float> conv_store[2];
    const float* patch_bias = nullptr;
    const float* pos_embd = nullptr;  // [pos_side * pos_side][n_embd], x fastest

    struct Layer {
        const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;
        Linear qkv, out, up, down;
    };
    std::vector<Layer> layers;
    const float *post_w = nullptr, *post_b = nullptr;
    Linear mm0, mm2;
    std::vector<uint16_t> gelu;

    const TensorView& tensor(const std::string& name) const {
        const TensorView* t = gguf->find_tensor(name);
        if (!t) throw std::runtime_error("mmproj: missing tensor " + name);
        return *t;
    }
    const float* f32_vec(const std::string& name, int64_t n) const {
        const TensorView& t = tensor(name);
        if (t.type != GgmlType::F32 || t.nelements() != n) throw std::runtime_error("mmproj: " + name + " is not " + std::to_string(n) + " f32 values");
        return t.as<float>();
    }
    Linear linear_of(const std::string& base, int64_t n_in, int64_t n_out) const {
        const TensorView& w = tensor(base + ".weight");
        if (w.ne[0] != n_in || w.ne[1] != n_out || w.ne[2] != 1 || w.ne[3] != 1)
            throw std::runtime_error("mmproj: " + base + ".weight has an unexpected shape");
        if (w.type != GgmlType::Q8_0 && w.type != GgmlType::F16)
            throw std::runtime_error("mmproj: " + base + ".weight must be Q8_0 or F16");
        if (n_in % 8 != 0 || (w.type == GgmlType::Q8_0 && (n_in % QK8_0 != 0 || n_in / QK8_0 > vk::kMaxQ8Blocks)))
            throw std::runtime_error("mmproj: " + base + ".weight has an unsupported row length");
        Linear L;
        L.type = w.type;
        L.w = w.data;
        L.n_in = n_in;
        L.n_out = n_out;
        L.b = f32_vec(base + ".bias", n_out);
        return L;
    }
};

VisionTower::VisionTower(const std::filesystem::path& mmproj) : p_(std::make_unique<Impl>()) {
    Impl& m = *p_;
    m.gguf = std::make_unique<GgufFile>(mmproj);
    const GgufFile& g = *m.gguf;
    const auto arch = g.get_str("general.architecture");
    const auto proj = g.get_str("clip.projector_type");
    if (!arch || *arch != "clip" || !proj || *proj != "qwen3vl_merger" || !g.get_bool("clip.has_vision_encoder").value_or(false))
        throw std::runtime_error("mmproj: " + mmproj.string() + " is not a qwen3vl_merger vision projector");
    if (!g.get_bool("clip.use_gelu").value_or(false)) throw std::runtime_error("mmproj: only the GELU feed-forward is supported");

    m.patch = static_cast<int>(meta_u32(g, "clip.vision.patch_size"));
    m.merge = static_cast<int>(meta_u32(g, "clip.vision.spatial_merge_size"));
    m.n_embd = static_cast<int>(meta_u32(g, "clip.vision.embedding_length"));
    m.n_ff = static_cast<int>(meta_u32(g, "clip.vision.feed_forward_length"));
    m.n_head = static_cast<int>(meta_u32(g, "clip.vision.attention.head_count"));
    m.n_layer = static_cast<int>(meta_u32(g, "clip.vision.block_count"));
    m.n_proj = static_cast<int>(meta_u32(g, "clip.vision.projection_dim"));
    const auto eps = g.get_f32("clip.vision.attention.layer_norm_epsilon");
    if (!eps || !g.get_arr("clip.vision.image_mean", m.mean, 3) || !g.get_arr("clip.vision.image_std", m.stdv, 3))
        throw std::runtime_error("mmproj: missing layer_norm_epsilon / image_mean / image_std");
    m.eps = *eps;
    if (m.patch <= 0 || m.merge != 2 || m.n_head <= 0 || m.n_embd % m.n_head != 0 || m.n_layer <= 0 || m.n_layer > 64)
        throw std::runtime_error("mmproj: unsupported tower geometry");
    m.d_head = m.n_embd / m.n_head;
    if (m.d_head % 8 != 0 || m.n_embd % 8 != 0) throw std::runtime_error("mmproj: head size must be a multiple of 8");

    if (g.find_kv("clip.vision.is_deepstack_layers")) {
        std::vector<uint32_t> deep(static_cast<size_t>(m.n_layer), 0);
        if (!g.get_arr("clip.vision.is_deepstack_layers", deep.data(), static_cast<uint64_t>(m.n_layer)))
            throw std::runtime_error("mmproj: malformed is_deepstack_layers");
        for (uint32_t d : deep)
            if (d) throw std::runtime_error("mmproj: deepstack layers are not supported");
    }
    if (g.find_tensor("v.pre_ln.weight")) throw std::runtime_error("mmproj: a pre-layernorm is not supported");

    const int64_t kdim = 3LL * m.patch * m.patch;
    static const char* const kConv[2] = {"v.patch_embd.weight", "v.patch_embd.weight.1"};
    for (int c = 0; c < 2; ++c) {
        const TensorView& t = m.tensor(kConv[c]);
        if (t.ne[0] != m.patch || t.ne[1] != m.patch || t.ne[2] != 3 || t.ne[3] != m.n_embd)
            throw std::runtime_error(std::string("mmproj: ") + kConv[c] + " has an unexpected shape");
        if (t.type == GgmlType::F32) {
            m.conv_w[c] = t.as<float>();
        } else if (t.type == GgmlType::F16) {
            m.conv_store[c].resize(static_cast<size_t>(kdim * m.n_embd));
            const uint16_t* h = t.as<uint16_t>();
            for (size_t i = 0; i < m.conv_store[c].size(); ++i) m.conv_store[c][i] = f16_to_f32(h[i]);
            m.conv_w[c] = m.conv_store[c].data();
        } else {
            throw std::runtime_error(std::string("mmproj: ") + kConv[c] + " must be F32 or F16");
        }
    }
    m.patch_bias = m.f32_vec("v.patch_embd.bias", m.n_embd);
    {
        const TensorView& t = m.tensor("v.position_embd.weight");
        const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(t.ne[1]))));
        if (t.type != GgmlType::F32 || t.ne[0] != m.n_embd || static_cast<int64_t>(side) * side != t.ne[1] || side < 2)
            throw std::runtime_error("mmproj: v.position_embd.weight has an unexpected shape or type");
        m.pos_side = side;
        m.pos_embd = t.as<float>();
    }
    m.layers.resize(static_cast<size_t>(m.n_layer));
    for (int il = 0; il < m.n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        Impl::Layer& L = m.layers[static_cast<size_t>(il)];
        L.ln1_w = m.f32_vec(b + "ln1.weight", m.n_embd);
        L.ln1_b = m.f32_vec(b + "ln1.bias", m.n_embd);
        L.ln2_w = m.f32_vec(b + "ln2.weight", m.n_embd);
        L.ln2_b = m.f32_vec(b + "ln2.bias", m.n_embd);
        L.qkv = m.linear_of(b + "attn_qkv", m.n_embd, 3LL * m.n_embd);
        L.out = m.linear_of(b + "attn_out", m.n_embd, m.n_embd);
        L.up = m.linear_of(b + "ffn_up", m.n_embd, m.n_ff);
        L.down = m.linear_of(b + "ffn_down", m.n_ff, m.n_embd);
    }
    m.post_w = m.f32_vec("v.post_ln.weight", m.n_embd);
    m.post_b = m.f32_vec("v.post_ln.bias", m.n_embd);
    const int64_t n_merged = 4LL * m.n_embd;
    m.mm0 = m.linear_of("mm.0", n_merged, n_merged);
    m.mm2 = m.linear_of("mm.2", n_merged, m.n_proj);
    m.gelu = vk::make_gelu_table();
    m.fp = model_fingerprint(g);

    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: ViT %d x %d (%d heads, patch %d) + 2x2 merger -> %d, weights %s", mmproj.filename().string().c_str(),
                  m.n_layer, m.n_embd, m.n_head, m.patch, m.n_proj, m.layers[0].qkv.type == GgmlType::Q8_0 ? "Q8_0" : "F16");
    m.desc = buf;
}

VisionTower::~VisionTower() = default;

int VisionTower::n_embd() const { return p_->n_proj; }
uint64_t VisionTower::fingerprint() const { return p_->fp; }
const std::string& VisionTower::description() const { return p_->desc; }

// mtmd img_tool::calc_size_preserved_ratio (align = patch * merge, round half to even), the float
// expressions kept as written there.
Geometry VisionTower::geometry(int width, int height, const Limits& lim) const {
    const int align = p_->patch * p_->merge;
    if (width <= 0 || height <= 0) throw std::invalid_argument("vision: empty image");
    if (lim.min_tokens < kFaTile / (p_->merge * p_->merge) || lim.max_tokens < lim.min_tokens || lim.max_tokens > 16384)
        throw std::invalid_argument("vision: image token limits out of range (16 <= min <= max <= 16384)");
    const int min_pixels = lim.min_tokens * align * align;
    const int max_pixels = lim.max_tokens * align * align;

    const auto round_by_factor = [align](float x) {
        const float q = x / static_cast<float>(align);
        return static_cast<int>(std::nearbyint(q)) * align;
    };
    const auto ceil_by_factor = [align](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align; };
    const auto floor_by_factor = [align](float x) { return static_cast<int>(std::floor(x / static_cast<float>(align))) * align; };

    int w_bar = std::max(align, round_by_factor(static_cast<float>(width)));
    int h_bar = std::max(align, round_by_factor(static_cast<float>(height)));
    if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * static_cast<float>(width) / static_cast<float>(max_pixels));
        h_bar = std::max(align, floor_by_factor(static_cast<float>(height) / beta));
        w_bar = std::max(align, floor_by_factor(static_cast<float>(width) / beta));
    } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(height) * static_cast<float>(width)));
        h_bar = ceil_by_factor(static_cast<float>(height) * beta);
        w_bar = ceil_by_factor(static_cast<float>(width) * beta);
    }
    Geometry g;
    g.width = w_bar;
    g.height = h_bar;
    g.nx = w_bar / align;
    g.ny = h_bar / align;
    if (g.n_tokens() * p_->merge * p_->merge < kFaTile)
        throw std::invalid_argument("vision: the image resizes to fewer than " + std::to_string(kFaTile) + " patches");
    return g;
}

std::vector<float> VisionTower::encode(const ImageU8& img, ThreadPool& pool, const Limits& lim, Geometry* geo_out, const TowerHook* hook,
                                       const std::function<bool()>* keep_going, EncodeStats* stats) const {
    const Impl& m = *p_;
    const Geometry geo = geometry(img.width, img.height, lim);
    if (geo_out) *geo_out = geo;
    if (stats) *stats = EncodeStats{};
    Lap lap(stats);
    Lap whole(stats);
    const auto lin_bucket = [](const Linear& L) { return L.type == GgmlType::Q8_0 ? &EncodeStats::linear_q8 : &EncodeStats::linear_f16; };
    const bool hooked = hook && hook->fn;

    ImageU8 px;
    resize_bicubic(img, px, geo.width, geo.height);

    const int E = m.n_embd;
    const int P = m.patch;
    const int gx = geo.width / P, gy = geo.height / P;  // patch grid
    const int64_t N = static_cast<int64_t>(gx) * gy;
    const int64_t kdim = 3LL * P * P;

    const auto emit = [&](const char* name, int il, const float* data, int64_t rows, int64_t cols) {
        if (!hooked) return;
        char buf[48];
        if (il >= 0) std::snprintf(buf, sizeof(buf), "%s-%d", name, il);
        else std::snprintf(buf, sizeof(buf), "%s", name);
        hook->fn(hook->user, buf, data, rows, cols);
    };

    // ---- patches in merged order: token row ty, token column tx, then dy, dx
    std::vector<int32_t> pos_y(static_cast<size_t>(N)), pos_x(static_cast<size_t>(N));
    {
        size_t s = 0;
        for (int ty = 0; ty < gy / 2; ++ty)
            for (int tx = 0; tx < gx / 2; ++tx)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx, ++s) {
                        pos_y[s] = ty * 2 + dy;
                        pos_x[s] = tx * 2 + dx;
                    }
    }

    // ---- pixels: u8 / 255, (v - mean) / std, im2col to F16 (ggml_conv_2d), [channel][ky][kx] per patch
    uint16_t lut[3][256];
    for (int c = 0; c < 3; ++c)
        for (int v = 0; v < 256; ++v) {
            const float f = static_cast<float>(static_cast<uint8_t>(v)) / 255.0f;
            lut[c][v] = f32_to_f16((f - m.mean[c]) / m.stdv[c]);
        }
    std::vector<uint16_t> cols(static_cast<size_t>(N * kdim));
    pool.parallel_for(N, [&](int64_t s0, int64_t s1, int) {
        for (int64_t s = s0; s < s1; ++s) {
            uint16_t* d = cols.data() + s * kdim;
            const uint8_t* base = px.rgb.data() + (static_cast<size_t>(pos_y[static_cast<size_t>(s)]) * P * geo.width + static_cast<size_t>(pos_x[static_cast<size_t>(s)]) * P) * 3;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < P; ++ky) {
                    const uint8_t* row = base + static_cast<size_t>(ky) * geo.width * 3 + c;
                    for (int kx = 0; kx < P; ++kx) *d++ = lut[c][row[kx * 3]];
                }
        }
    });
    lap.to(&EncodeStats::preprocess);

    // ---- patch embedding: conv0 + conv1, + bias, + position embedding
    vk::AlignedBuf<float> h(static_cast<size_t>(N * E)), tmp(static_cast<size_t>(N * E));
    pool.parallel_for(N, [&](int64_t s0, int64_t s1, int) {
        vk::conv_patches(cols.data(), s0, s1, kdim, m.conv_w[0], E, h.data(), E);
        vk::conv_patches(cols.data(), s0, s1, kdim, m.conv_w[1], E, tmp.data(), E);
        for (int64_t s = s0; s < s1; ++s) {
            float* r = h.data() + s * E;
            const float* r1 = tmp.data() + s * E;
            for (int i = 0; i < E; ++i) r[i] = (r[i] + r1[i]) + m.patch_bias[i];
        }
    });
    std::vector<uint16_t>().swap(cols);
    emit("patch_bias", -1, h.data(), N, E);
    {
        const int side = m.pos_side;
        const bool direct = gx == side && gy == side;
        const std::vector<Lerp> lx = lerp_axis(gx, side), ly = lerp_axis(gy, side);
        pool.parallel_for(N, [&](int64_t s0, int64_t s1, int) {
            for (int64_t s = s0; s < s1; ++s) {
                float* r = h.data() + s * E;
                const int y = pos_y[static_cast<size_t>(s)], x = pos_x[static_cast<size_t>(s)];
                if (direct) {
                    const float* pe = m.pos_embd + (static_cast<int64_t>(y) * side + x) * E;
                    for (int i = 0; i < E; ++i) r[i] = r[i] + pe[i];
                    continue;
                }
                const Lerp& ax = lx[static_cast<size_t>(x)];
                const Lerp& ay = ly[static_cast<size_t>(y)];
                const float* a = m.pos_embd + (ay.i0 * side + ax.i0) * E;
                const float* b = m.pos_embd + (ay.i0 * side + ax.i1) * E;
                const float* c = m.pos_embd + (ay.i1 * side + ax.i0) * E;
                const float* d = m.pos_embd + (ay.i1 * side + ax.i1) * E;
                const float dx = ax.d, dy = ay.d;
                for (int i = 0; i < E; ++i) {
                    const float val = a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy;
                    r[i] = r[i] + val;
                }
            }
        });
    }
    emit("inp_pos_emb", -1, h.data(), N, E);
    lap.to(&EncodeStats::embed);

    // ---- transformer layers
    std::vector<float> rope_cs;
    vk::rope_tables(pos_y.data(), pos_x.data(), N, m.d_head, rope_cs);
    vk::AlignedBuf<float> qkv(static_cast<size_t>(N * 3 * E)), ff(static_cast<size_t>(N * m.n_ff));
    vk::AlignedBuf<float> att;  // hook runs only: the projections before their residual add
    if (hooked) att.resize(static_cast<size_t>(N * E));
    vk::LinearScratch ls;
    vk::FaScratch fs;
    std::vector<float> dbg;  // hook copies of the q / k / v slices
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(m.d_head));
    const auto emit_slice = [&](const char* name, int il, int64_t off) {
        if (!hooked) return;
        dbg.resize(static_cast<size_t>(N * E));
        for (int64_t s = 0; s < N; ++s) std::memcpy(dbg.data() + s * E, qkv.data() + s * 3 * E + off, static_cast<size_t>(E) * sizeof(float));
        emit(name, il, dbg.data(), N, E);
    };
    // h = (W x + b) + h; with a hook the projection is shown before the residual is added
    const auto project_add = [&](const Linear& L, const float* x, int64_t ldx, const char* name, int il) {
        if (!hooked) {
            vk::linear(L, x, ldx, N, h.data(), E, h.data(), E, pool, ls);
            return;
        }
        vk::linear(L, x, ldx, N, att.data(), E, nullptr, 0, pool, ls);
        emit(name, il, att.data(), N, E);
        pool.parallel_for(N * E, [&](int64_t i0, int64_t i1, int) {
            for (int64_t i = i0; i < i1; ++i) h[static_cast<size_t>(i)] = att[static_cast<size_t>(i)] + h[static_cast<size_t>(i)];
        });
    };

    for (int il = 0; il < m.n_layer; ++il) {
        if (keep_going && *keep_going && !(*keep_going)()) return {};
        const Impl::Layer& L = m.layers[static_cast<size_t>(il)];

        lap.to(&EncodeStats::other);
        vk::layer_norm(h.data(), L.ln1_w, L.ln1_b, tmp.data(), N, E, m.eps, pool);
        emit("ln1", il, tmp.data(), N, E);
        lap.to(&EncodeStats::norm);
        vk::linear(L.qkv, tmp.data(), E, N, qkv.data(), 3LL * E, nullptr, 0, pool, ls);
        lap.to(lin_bucket(L.qkv));
        emit_slice("Qcur", il, 0);
        emit_slice("Kcur", il, E);
        emit_slice("Vcur", il, 2LL * E);
        pool.parallel_for(N, [&](int64_t s0, int64_t s1, int) {
            for (int64_t s = s0; s < s1; ++s) {
                float* r = qkv.data() + s * 3 * E;
                const float* cs = rope_cs.data() + s * m.d_head;
                vk::rope_row(r, m.n_head, m.d_head, cs);
                vk::rope_row(r + E, m.n_head, m.d_head, cs);
                if (!hooked) vk::round_f16_row(r + E, 2LL * E);
            }
        });
        if (hooked) {
            emit_slice("Qcur_rope", il, 0);
            emit_slice("Kcur_rope", il, E);
            pool.parallel_for(N, [&](int64_t s0, int64_t s1, int) {
                for (int64_t s = s0; s < s1; ++s) vk::round_f16_row(qkv.data() + s * 3 * E + E, 2LL * E);
            });
        }
        vk::flash_attention(qkv.data(), qkv.data() + E, qkv.data() + 2 * E, 3LL * E, tmp.data(), E, N, m.n_head, m.d_head, kq_scale, pool, fs);
        emit("kqv_out", il, tmp.data(), N, E);
        lap.to(&EncodeStats::attention);
        project_add(L.out, tmp.data(), E, "attn_out", il);
        lap.to(lin_bucket(L.out));
        emit("ffn_inp", il, h.data(), N, E);

        vk::layer_norm(h.data(), L.ln2_w, L.ln2_b, tmp.data(), N, E, m.eps, pool);
        emit("ffn_inp_normed", il, tmp.data(), N, E);
        lap.to(&EncodeStats::norm);
        vk::linear(L.up, tmp.data(), E, N, ff.data(), m.n_ff, nullptr, 0, pool, ls);
        emit("ffn_up_b", il, ff.data(), N, m.n_ff);
        lap.to(lin_bucket(L.up));
        vk::gelu_rows(ff.data(), m.n_ff, N, m.n_ff, m.gelu.data(), pool);
        emit("ffn_gelu", il, ff.data(), N, m.n_ff);
        lap.to(&EncodeStats::gelu);
        project_add(L.down, ff.data(), m.n_ff, "ffn_out", il);
        lap.to(lin_bucket(L.down));
        emit("layer_out", il, h.data(), N, E);
    }

    // ---- post layer norm, 2 x 2 merge (four consecutive patches = one row of 4 E), projector
    lap.to(&EncodeStats::other);
    vk::layer_norm(h.data(), m.post_w, m.post_b, tmp.data(), N, E, m.eps, pool);
    lap.to(&EncodeStats::norm);
    const int64_t n_tok = N / 4;
    const int64_t EM = 4LL * E;
    vk::AlignedBuf<float> mid(static_cast<size_t>(n_tok * EM));
    vk::linear(m.mm0, tmp.data(), EM, n_tok, mid.data(), EM, nullptr, 0, pool, ls);
    lap.to(lin_bucket(m.mm0));
    vk::gelu_rows(mid.data(), EM, n_tok, EM, m.gelu.data(), pool);
    lap.to(&EncodeStats::gelu);
    std::vector<float> out(static_cast<size_t>(n_tok * m.n_proj));
    vk::linear(m.mm2, mid.data(), EM, n_tok, out.data(), m.n_proj, nullptr, 0, pool, ls);
    lap.to(lin_bucket(m.mm2));
    whole.to(&EncodeStats::total);
    return out;
}

}  // namespace tritfabric::vision
