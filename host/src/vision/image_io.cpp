// TritFabric — image decoding and resizing for the vision tower. See tritfabric/vision.hpp.
//
// decode_image    stb_image v2.34 (third_party/stb), the decoder the oracle's mtmd helper uses, with the
//                 same call (stbi_load_from_memory, 3 channels): identical pixels for every format.
// resize_bicubic  line-by-line port of mtmd img_tool::resize_pillow (RESIZE_ALGO_BICUBIC, itself adapted
//                 from Pillow's Resample.c): filter weights in double, rounded to 22-bit fixed point, then
//                 two integer passes (horizontal, vertical). No float touches a pixel.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include "tritfabric/vision.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#include "stb/stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace tritfabric::vision {

bool image_info(std::span<const uint8_t> file, int& width, int& height) {
    int nc = 0;
    if (file.empty() || file.size() > 0x7fffffffu) return false;
    return stbi_info_from_memory(file.data(), static_cast<int>(file.size()), &width, &height, &nc) != 0 && width > 0 && height > 0;
}

bool decode_image(std::span<const uint8_t> file, ImageU8& out, std::string* err) {
    int nx = 0, ny = 0, nc = 0;
    stbi_uc* data = file.empty() || file.size() > 0x7fffffffu
                        ? nullptr
                        : stbi_load_from_memory(file.data(), static_cast<int>(file.size()), &nx, &ny, &nc, 3);
    if (!data) {
        if (err) {
            const char* why = stbi_failure_reason();
            *err = std::string("not an image stb_image can decode") + (why ? std::string(" (") + why + ")" : std::string());
        }
        return false;
    }
    out.width = nx;
    out.height = ny;
    out.rgb.assign(data, data + static_cast<size_t>(nx) * static_cast<size_t>(ny) * 3);
    stbi_image_free(data);
    return true;
}

namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;  // int32 accumulator, 8-bit pixels, 2 bits of headroom

// Bicubic filter of Pillow (a = -0.5), zero outside [-2, 2].
double bicubic_filter(double x) {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

uint8_t clip8(int v) { return v < 0 ? uint8_t{0} : v > 255 ? uint8_t{255} : static_cast<uint8_t>(v); }

// Filter coefficients of one dimension: for output pixel xx, bounds[2 xx] is the first input pixel,
// bounds[2 xx + 1] their count, weights[xx * ksize + x] the fixed-point weight. Returns ksize.
int precompute_weights(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights) {
    constexpr double filter_support = 2.0;
    double scale = static_cast<double>(in_size) / out_size;
    double filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;  // upsampling keeps the filter sharp, downsampling widens it

    const double support = filter_support * filterscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

    std::vector<double> pre(static_cast<size_t>(out_size) * static_cast<size_t>(ksize));
    bounds.resize(static_cast<size_t>(out_size) * 2);

    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;

        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;

        double* k = &pre[static_cast<size_t>(xx) * static_cast<size_t>(ksize)];
        int x = 0;
        for (; x < xmax; x++) {
            const double w = bicubic_filter((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; x++) {
            if (ww != 0.0) k[x] /= ww;
        }
        for (; x < ksize; x++) k[x] = 0;

        bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
        bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    }

    weights.resize(pre.size());
    const double fxp_scale = std::ldexp(1.0, kPrecisionBits);
    for (size_t i = 0; i < pre.size(); i++) {
        // Pillow adds +/- 0.5 and truncates toward zero
        const double rounded = pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5);
        weights[i] = static_cast<int32_t>(rounded);
    }
    return ksize;
}

std::vector<uint8_t> resample_horizontal(const uint8_t* src, int in_nx, int in_ny, int out_nx, int ksize,
                                         const std::vector<int>& bounds, const std::vector<int32_t>& weights) {
    std::vector<uint8_t> out(static_cast<size_t>(out_nx) * static_cast<size_t>(in_ny) * 3);
    for (int yy = 0; yy < in_ny; yy++) {
        const uint8_t* src_row = src + static_cast<size_t>(yy) * static_cast<size_t>(in_nx) * 3;
        uint8_t* dst_row = out.data() + static_cast<size_t>(yy) * static_cast<size_t>(out_nx) * 3;
        for (int xx = 0; xx < out_nx; xx++) {
            const int xmin = bounds[static_cast<size_t>(xx) * 2 + 0];
            const int xcnt = bounds[static_cast<size_t>(xx) * 2 + 1];
            const int32_t* k = &weights[static_cast<size_t>(xx) * static_cast<size_t>(ksize)];
            const uint8_t* p = src_row + static_cast<size_t>(xmin) * 3;
            int32_t ss0 = 1 << (kPrecisionBits - 1);
            int32_t ss1 = 1 << (kPrecisionBits - 1);
            int32_t ss2 = 1 << (kPrecisionBits - 1);
            for (int x = 0; x < xcnt; x++) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[xx * 3 + 0] = clip8(ss0 >> kPrecisionBits);
            dst_row[xx * 3 + 1] = clip8(ss1 >> kPrecisionBits);
            dst_row[xx * 3 + 2] = clip8(ss2 >> kPrecisionBits);
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t* src, int in_nx, int out_ny, int ksize, const std::vector<int>& bounds,
                                       const std::vector<int32_t>& weights) {
    const size_t row_elems = static_cast<size_t>(in_nx) * 3;
    std::vector<uint8_t> out(row_elems * static_cast<size_t>(out_ny));
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; yy++) {
        const int ymin = bounds[static_cast<size_t>(yy) * 2 + 0];
        const int ycnt = bounds[static_cast<size_t>(yy) * 2 + 1];
        const int32_t* k = &weights[static_cast<size_t>(yy) * static_cast<size_t>(ksize)];
        for (size_t i = 0; i < row_elems; i++) acc[i] = 1 << (kPrecisionBits - 1);
        for (int y = 0; y < ycnt; y++) {
            const uint8_t* src_row = src + static_cast<size_t>(ymin + y) * row_elems;
            const int32_t w = k[y];
            for (size_t i = 0; i < row_elems; i++) acc[i] += src_row[i] * w;
        }
        uint8_t* dst_row = out.data() + static_cast<size_t>(yy) * row_elems;
        for (size_t i = 0; i < row_elems; i++) dst_row[i] = clip8(acc[i] >> kPrecisionBits);
    }
    return out;
}

}  // namespace

void resize_bicubic(const ImageU8& src, ImageU8& dst, int width, int height) {
    if (src.width <= 0 || src.height <= 0 || src.rgb.size() != static_cast<size_t>(src.width) * static_cast<size_t>(src.height) * 3)
        throw std::invalid_argument("resize_bicubic: malformed source image");
    if (width <= 0 || width > 65536 || height <= 0 || height > 65536)
        throw std::invalid_argument("resize_bicubic: target " + std::to_string(width) + "x" + std::to_string(height) + " is out of range");
    dst.width = width;
    dst.height = height;
    const bool need_h = width != src.width;
    const bool need_v = height != src.height;
    if (!need_h && !need_v) {
        dst.rgb = src.rgb;
        return;
    }
    std::vector<int> bounds_h, bounds_v;
    std::vector<int32_t> weights_h, weights_v;
    const int ksize_h = need_h ? precompute_weights(src.width, width, bounds_h, weights_h) : 0;
    const int ksize_v = need_v ? precompute_weights(src.height, height, bounds_v, weights_v) : 0;
    if (need_h && need_v) {
        const std::vector<uint8_t> tmp = resample_horizontal(src.rgb.data(), src.width, src.height, width, ksize_h, bounds_h, weights_h);
        dst.rgb = resample_vertical(tmp.data(), width, height, ksize_v, bounds_v, weights_v);
    } else if (need_h) {
        dst.rgb = resample_horizontal(src.rgb.data(), src.width, src.height, width, ksize_h, bounds_h, weights_h);
    } else {
        dst.rgb = resample_vertical(src.rgb.data(), src.width, height, ksize_v, bounds_v, weights_v);
    }
}

}  // namespace tritfabric::vision
