// TritFabric — WP-3.1b pre-packed FPGA 1768 DDR4 weight images (fast startup cache).
//
// fpga_pack_weights --out-dir DIR writes the exact bytes the startup H2D load puts into DDR4:
//
//   DIR/ch0.bin, DIR/ch1.bin   channel images: words [0, used_words) of Ch0 / Ch1 (72 bytes per word,
//                              header + trunk / lm_head regions + hot-expert slots in address order,
//                              alignment gaps zero; the scratch region is not part of the image)
//   DIR/manifest.json          signature + integrity record (see below)
//   DIR/ddr4_map.json          the planned map (same writer as runs/fpga-golden/ddr4_map.json)
//
// Pieces: both images are cut into pieces of kImagePieceWords words (2,064,384 bytes). Piece k of Ch0
// and piece k of Ch1 form ONE OP_DMA_H2D_DDR descriptor ([Ch0 n words | Ch1 n words], 4,128,768 bytes,
// one 4 MiB pinned chunk), so the loader streams the files straight into the pinned staging chunks.
// The manifest records the XXH64 of every piece (file integrity on load, and the reference for the
// DDR4 read-back / residency checks) and a root hash (XXH64 over the piece hashes) per channel.
//
// Signature (the loader refuses an image unless every item matches the running configuration):
//   format version, ABI version, model file size + mtime + model_fingerprint (state_cache.hpp),
//   hotness file size + XXH64, split fractions, BF16 device format, and the DDR4 map hash re-planned
//   in-process from the model + hotness + split (covers every region address / word count / slot).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "tritfabric/fpga_packer.hpp"

namespace tritfabric {
class GgufFile;
class ThreadPool;
}

namespace tritfabric::fpga {

// /2: piece / root / hotness hashes are standard XXH64 (format /1 hashed with a mistyped PRIME64_4)
inline constexpr const char* kImageFormat = "tritfabric-fpga-image/2";
inline constexpr uint32_t kImagePieceWords = 28'672;  // 2,064,384 B / channel; a Ch0 + Ch1 pair fills <= 4 MiB
inline constexpr uint64_t kImagePieceBytes = uint64_t{kImagePieceWords} * kDdrWordBytes;
static_assert(2 * kImagePieceBytes <= kChunkBytes);
static_assert(kImagePieceBytes % 4096 == 0);

// XXH64 (Yann Collet's xxHash, 64-bit variant; implemented from the published algorithm).
uint64_t xxh64(const void* data, size_t n, uint64_t seed = 0);

// Identity of the inputs an image was packed from.
struct ImageSignature {
    std::string model_path;
    uint64_t model_bytes = 0;
    int64_t model_mtime = 0;          // std::filesystem::last_write_time ticks
    uint64_t model_fingerprint = 0;   // model_fingerprint(GgufFile)
    std::string hotness_path;
    uint64_t hotness_bytes = 0;
    uint64_t hotness_xxh64 = 0;
    SplitConfig split;
    PackFmt bf16_fmt = PackFmt::BF16_FOR32;
    uint64_t map_hash = 0;
    uint32_t abi_version = kAbiVersion;
};
ImageSignature make_image_signature(const GgufFile& g, const std::filesystem::path& model_path,
                                    const std::filesystem::path& hotness_path, const DdrMap& map);

struct ImageChannel {
    std::string file;                  // file name inside the image directory
    uint64_t words = 0, bytes = 0;
    uint64_t root = 0;                 // XXH64 over the little-endian piece hashes
    std::vector<uint64_t> pieces;      // XXH64 of every piece
};

struct ImageManifest {
    std::string format;
    ImageSignature sig;
    uint32_t piece_words = 0;
    uint32_t n_slots = 0;
    uint32_t used_words = 0;
    ImageChannel ch[2];
    double pack_seconds = 0, write_seconds = 0;
    std::string created;
    uint64_t n_pieces() const { return piece_words ? (ch[0].words + piece_words - 1) / piece_words : 0; }
    uint64_t piece_word_count(uint64_t k) const {  // words of piece k (the last one may be short)
        const uint64_t b = k * piece_words;
        return b >= ch[0].words ? 0 : std::min<uint64_t>(piece_words, ch[0].words - b);
    }
};

// Reads DIR/manifest.json (throws std::runtime_error when missing or malformed).
ImageManifest read_image_manifest(const std::filesystem::path& dir);
// "" when the manifest matches the running configuration, else the first mismatch (human readable).
// Also checks that DIR/ch*.bin exist with the recorded sizes.
std::string image_mismatch(const std::filesystem::path& dir, const ImageManifest& m, const ImageSignature& want);

struct ImageWriteReport {
    uint64_t words_per_ch = 0, bytes_total = 0, n_pieces = 0;
    double pack_seconds = 0, write_seconds = 0, total_seconds = 0;
    uint64_t root[2] = {0, 0};
};
// Packs every region and hot-expert slot of both channels (pool: parallel packing) and writes
// DIR/ch0.bin, DIR/ch1.bin, DIR/manifest.json (temporary names first; the manifest is renamed last,
// so an interrupted run never leaves a valid-looking image).
ImageWriteReport write_fpga_images(const Qwen4Weights& w, const DdrMap& m, const HotnessData& hot, const ImageSignature& sig,
                                   const std::filesystem::path& dir, ThreadPool* pool);

}  // namespace tritfabric::fpga
