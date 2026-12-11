// TritFabric server — image content parts: from a request's data: URL to the embedding rows the engine reads.
//
// Nothing here exists in a text-only server (no --mmproj), and with one nothing is loaded until the first
// image arrives: the vision tower (tritfabric/vision.hpp) is mapped by the first request that carries an image,
// its weights are paged in by the first encode, and it runs on the engine's thread pool. Between images it
// holds no thread and no memory beyond the mapping and a bounded cache of recent embeddings.
//
// A request's images are handled in two steps, so that a conversation whose prefix the server already holds
// never pays for its pictures again:
//   resolve()     while the prompt is rendered (any thread): base64 -> file bytes, the picture's size from its
//                 header, the token grid it will take and its identity (a hash of the bytes and of the
//                 preprocessing). No pixel is decoded.
//   embeddings()  only when the prefill really has to compute the image's cells (the engine's thread): decode,
//                 resize, run the tower — or a cached copy of an image seen recently.
#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "json.hpp"
#include "tritfabric/vision.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::srv {

// One image of a request, as the client sent it.
struct RequestImage {
    uint64_t id = 0;             // XXH64 of the file bytes, seeded with the projector and the token limits
    std::vector<uint8_t> bytes;  // the encoded file (PNG, JPEG, BMP, GIF, ...)
    int width = 0, height = 0;   // of the picture
    vision::Geometry geo;        // what it is resized to and the tokens it takes
};

struct VisionOptions {
    std::string mmproj;                    // empty: no vision (image parts are refused)
    vision::Limits limits{16, 1024};       // tokens per image (--image-min-tokens / --image-max-tokens)
    size_t cache_bytes = size_t{128} << 20;      // embeddings of recently encoded images (0 = keep none)
    size_t max_file_bytes = size_t{64} << 20;    // largest image file accepted
};

// Decodes standard or URL-safe base64 (whitespace and padding ignored). Returns false on any other character.
bool base64_decode(std::string_view in, std::vector<uint8_t>& out);

class VisionService {
public:
    // Checks that the projector file exists; it is opened by the first image. Throws std::runtime_error.
    explicit VisionService(VisionOptions o);
    ~VisionService();
    VisionService(const VisionService&) = delete;
    VisionService& operator=(const VisionService&) = delete;

    const VisionOptions& options() const { return o_; }

    // The image of an image / image_url content part (see the header comment). Throws BadRequest.
    RequestImage resolve(const js::Value& part);

    struct Encoded {
        const std::vector<float>* rows = nullptr;  // geo.n_tokens() rows of n_embd floats; nullptr: stopped by keep_going
        bool cached = false;
        double ms = 0;               // decode + resize + tower (0 for a cached copy)
        vision::EncodeStats stats;
    };
    // The embeddings of a resolved image. rows stays valid until the next call. One caller at a time.
    // Throws BadRequest when the bytes turn out not to decode.
    Encoded embeddings(const RequestImage& img, ThreadPool& pool, const std::function<bool()>* keep_going);

    struct Stats {
        bool loaded = false;  // the projector has been mapped
        uint64_t images = 0, encoded = 0, cache_hits = 0;
        double encode_ms = 0;
        size_t cache_bytes = 0;
    };
    Stats stats() const;
    std::string describe() const;

private:
    struct Cached {
        uint64_t id;
        std::vector<float> rows;
    };
    vision::VisionTower& tower();

    VisionOptions o_;
    mutable std::mutex mu_;  // tower_ creation, cache_, stats_
    std::unique_ptr<vision::VisionTower> tower_;
    std::list<Cached> cache_;  // most recently used first
    Stats stats_;
};

}  // namespace tritfabric::srv
