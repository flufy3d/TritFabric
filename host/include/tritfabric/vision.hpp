// TritFabric — image input for AitherZeal-35B-v2 (Qwen4-35B-A3B): the model's vision tower, host-only.
//
// The tower lives in its own GGUF (mmproj-Qwen4-35B-A3B-{Q8_0,F16}.gguf, clip.projector_type
// "qwen3vl_merger"): a 27-layer ViT (D = 1152, 16 heads, patch 16) with learned position embeddings
// and 2-D RoPE, then a 2 x 2 patch merger (4608 -> 2048). One image becomes nx * ny embedding rows in
// raster order (one per 32 x 32 pixels of the preprocessed picture) that the trunk reads in place of
// token embeddings (Qwen4Engine::forward_image).
//
// Numerical contract: bit-exact to the llama.cpp oracle's mtmd library on its CPU backend
// (flufy3d/llama.cpp @ 104431274, flash attention on), for the image decoder (stb_image, vendored),
// the preprocessing (smart resize, Pillow fixed-point bicubic, normalization) and every operator of
// the graph (tools/mtmd/models/qwen3vl.cpp):
//   patch conv        im2col to F16, llamafile tinyBLAS F16 x {F32, F16} element order
//   linear layers     Q8_0 weights: activations quantized to Q8_0, tinyBLAS_Q0_AVX element order;
//                     F16 weights: f32 activations, tinyBLAS F16 x F32 element order
//   layer norm        ggml_compute_forward_norm_f32 (double sums, 8-lane variance partials)
//   attention         2-D vision RoPE, K / V rounded to F16, tiled flash attention (64-row K/V tiles,
//                     one FMA chain per element, ggml_v_expf online softmax)
//   GELU              ggml's F16 lookup table
// tests/test_vision.cpp checks the kernels against scalar references; test_layer_oracle compares the
// embeddings and the tower's intermediate tensors with oracle dumps (tools/oracle_dumper --mmproj).
//
// Nothing here is touched by a text-only run: the tower is a separate library, constructed on demand,
// and it borrows the caller's thread pool for the duration of an encode.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tritfabric {
class ThreadPool;
class GgufFile;
}  // namespace tritfabric

namespace tritfabric::vision {

// ---- Image files -------------------------------------------------------------------------
struct ImageU8 {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;  // height rows of width interleaved R, G, B bytes
};

// Size of an encoded image (PNG, JPEG, BMP, GIF, ... whatever stb_image reads) from its header.
bool image_info(std::span<const uint8_t> file, int& width, int& height);
// Decodes to 8-bit RGB exactly as the oracle does (stbi_load_from_memory, 3 channels).
// Returns false and sets *err when the bytes are not an image stb_image can read.
bool decode_image(std::span<const uint8_t> file, ImageU8& out, std::string* err = nullptr);

// ---- Preprocessing -----------------------------------------------------------------------
// Bounds on the tokens one image may take (mtmd's --image-min-tokens / --image-max-tokens). The
// mmproj's own range is 8 .. 4096; the minimum here is 16 because an image of fewer than 64 patches
// takes the oracle's untiled attention path, which this tower does not implement.
struct Limits {
    int min_tokens = 16;
    int max_tokens = 4096;
};

struct Geometry {
    int width = 0, height = 0;  // preprocessed picture in pixels (multiples of patch * merge = 32)
    int nx = 0, ny = 0;         // image tokens per row / column
    int n_tokens() const { return nx * ny; }
    // sequence positions the image takes in the trunk's M-RoPE (mtmd: max(nx, ny))
    int n_pos() const { return nx > ny ? nx : ny; }
};

// Pillow-compatible separable bicubic resampling with 22-bit fixed-point weights (mtmd img_tool).
void resize_bicubic(const ImageU8& src, ImageU8& dst, int width, int height);

// ---- Debug hook: the oracle's named intermediates (cb() names of qwen3vl.cpp) ------------------
struct TowerHook {
    // data: rows x cols floats, row-major (row = patch in the tower's merged order, or image token)
    void (*fn)(void* user, const char* name, const float* data, int64_t rows, int64_t cols) = nullptr;
    void* user = nullptr;
};

// Wall time of one encode by operator class (milliseconds).
struct EncodeStats {
    double preprocess = 0;  // resize, normalization, im2col
    double embed = 0;       // patch conv, position embeddings
    double norm = 0;        // layer norms
    double linear_q8 = 0;   // Q8_0 projections (activation quantization included)
    double linear_f16 = 0;  // F16 projections
    double attention = 0;   // RoPE, F16 rounding, flash attention
    double gelu = 0;
    double other = 0;       // biases, residual adds
    double total = 0;
    std::string summary() const;
};

// ---- The tower ------------------------------------------------------------------------------
class VisionTower {
public:
    // Maps the mmproj (weights are paged in by the first encode). Throws std::runtime_error when the
    // file is not a qwen3vl_merger projector with the tensor types this tower runs (Q8_0 / F16 / F32).
    explicit VisionTower(const std::filesystem::path& mmproj);
    ~VisionTower();
    VisionTower(const VisionTower&) = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    int n_embd() const;            // width of an output row (the trunk's embedding size, 2048)
    uint64_t fingerprint() const;  // identity of the mmproj file (model_fingerprint of its header)
    const std::string& description() const;

    // The size an image of width x height pixels is resized to and the tokens it then takes.
    Geometry geometry(int width, int height, const Limits& lim = {}) const;

    // Embeddings of one image: geometry().n_tokens() rows of n_embd() floats, raster order.
    // keep_going (optional) is polled between layers; when it returns false the encode stops and an
    // empty vector is returned.
    std::vector<float> encode(const ImageU8& img, ThreadPool& pool, const Limits& lim = {}, Geometry* geo = nullptr,
                              const TowerHook* hook = nullptr, const std::function<bool()>* keep_going = nullptr,
                              EncodeStats* stats = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace tritfabric::vision
