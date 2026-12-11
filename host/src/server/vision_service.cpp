// TritFabric server — image content parts. See vision_service.hpp.
#include "vision_service.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>

#include "tritfabric/fpga_image.hpp"  // xxh64
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::srv {

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        const char a = s[i], b = prefix[i];
        if ((a >= 'A' && a <= 'Z' ? static_cast<char>(a + 32) : a) != b) return false;
    }
    return true;
}

// The string an image part points at: {"type": "image_url", "image_url": {"url": S}} (OpenAI), "image_url": S,
// or {"type": "image", "image" | "url" | "image_url": S}.
const std::string* image_ref(const js::Value& part) {
    for (const char* key : {"image_url", "image", "url"}) {
        const js::Value* v = part.get(key);
        if (!v) continue;
        if (v->is_str()) return &v->str;
        if (v->is_obj())
            if (const js::Value* u = v->get("url"); u && u->is_str()) return &u->str;
    }
    return nullptr;
}

}  // namespace

bool base64_decode(std::string_view in, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(in.size() / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (const char ch : in) {
        const unsigned char c = static_cast<unsigned char>(ch);
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=' || c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        else return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

VisionService::VisionService(VisionOptions o) : o_(std::move(o)) {
    if (o_.mmproj.empty()) throw std::runtime_error("vision: no projector file");
    if (!std::filesystem::exists(o_.mmproj)) throw std::runtime_error("vision: projector file not found: " + o_.mmproj);
    if (o_.limits.min_tokens < 16 || o_.limits.max_tokens < o_.limits.min_tokens || o_.limits.max_tokens > 16384)
        throw std::runtime_error("vision: the image token limits must satisfy 16 <= min <= max <= 16384");
}

VisionService::~VisionService() = default;

vision::VisionTower& VisionService::tower() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!tower_) {
        tower_ = std::make_unique<vision::VisionTower>(o_.mmproj);
        stats_.loaded = true;
    }
    return *tower_;
}

RequestImage VisionService::resolve(const js::Value& part) {
    const std::string* ref = image_ref(part);
    if (!ref) throw BadRequest("an image content part needs \"image_url\": {\"url\": \"data:image/...;base64,...\"}");
    const std::string_view url = *ref;
    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://"))
        throw BadRequest("remote image URLs are not fetched: send the picture itself as a data: URL (data:image/png;base64,...)");
    std::string_view payload = url;
    if (starts_with_ci(url, "data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string_view::npos) throw BadRequest("malformed data: URL in an image content part");
        const std::string_view head = url.substr(5, comma - 5);
        if (head.size() < 7 || !starts_with_ci(head.substr(head.size() - 7), ";base64")) throw BadRequest("an image data: URL must be base64-encoded (data:image/png;base64,...)");
        payload = url.substr(comma + 1);
    }
    RequestImage img;
    if (payload.size() / 4 * 3 > o_.max_file_bytes) throw BadRequest("an image is larger than " + std::to_string(o_.max_file_bytes >> 20) + " MiB");
    if (!base64_decode(payload, img.bytes) || img.bytes.empty()) throw BadRequest("an image content part does not hold base64 data");
    if (!vision::image_info(img.bytes, img.width, img.height))
        throw BadRequest("an image content part is not a picture this server can read (PNG, JPEG, BMP, GIF, TGA, PSD, HDR, PNM)");
    if (img.width > 32768 || img.height > 32768 || static_cast<int64_t>(img.width) * img.height > (int64_t{1} << 27))
        throw BadRequest("a picture of " + std::to_string(img.width) + " x " + std::to_string(img.height) + " pixels is too large");
    vision::VisionTower& t = tower();
    try {
        img.geo = t.geometry(img.width, img.height, o_.limits);
    } catch (const std::exception& e) {
        throw BadRequest(std::string("an image cannot be used: ") + e.what());
    }
    const uint64_t seed = t.fingerprint() ^ (static_cast<uint64_t>(static_cast<uint32_t>(o_.limits.min_tokens)) << 32) ^
                          static_cast<uint64_t>(static_cast<uint32_t>(o_.limits.max_tokens));
    img.id = fpga::xxh64(img.bytes.data(), img.bytes.size(), seed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.images += 1;
    }
    return img;
}

VisionService::Encoded VisionService::embeddings(const RequestImage& img, ThreadPool& pool, const std::function<bool()>* keep_going) {
    Encoded r;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = cache_.begin(); it != cache_.end(); ++it)
            if (it->id == img.id) {
                cache_.splice(cache_.begin(), cache_, it);
                stats_.cache_hits += 1;
                r.rows = &cache_.front().rows;
                r.cached = true;
                return r;
            }
    }
    const double t0 = now_ms();
    vision::ImageU8 px;
    std::string err;
    if (!vision::decode_image(img.bytes, px, &err)) throw BadRequest("an image could not be decoded: " + err);
    vision::Geometry geo;
    std::vector<float> rows = tower().encode(px, pool, o_.limits, &geo, nullptr, keep_going, &r.stats);
    if (rows.empty()) return r;  // stopped
    if (geo.nx != img.geo.nx || geo.ny != img.geo.ny) throw std::logic_error("vision: an image decoded to another size than its header said");
    r.ms = now_ms() - t0;

    std::lock_guard<std::mutex> lk(mu_);
    stats_.encoded += 1;
    stats_.encode_ms += r.ms;
    cache_.push_front(Cached{img.id, std::move(rows)});
    // keep the newest entry, then as many older ones as the budget holds
    size_t total = 0;
    for (auto it = cache_.begin(); it != cache_.end();) {
        total += it->rows.size() * sizeof(float);
        if (it != cache_.begin() && total > o_.cache_bytes) {
            total -= it->rows.size() * sizeof(float);
            it = cache_.erase(it);
        } else {
            ++it;
        }
    }
    stats_.cache_bytes = total;
    r.rows = &cache_.front().rows;
    return r;
}

VisionService::Stats VisionService::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

std::string VisionService::describe() const {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s (opened by the first image), %d - %d tokens per image, %zu MiB of recent embeddings kept", o_.mmproj.c_str(),
                  o_.limits.min_tokens, o_.limits.max_tokens, o_.cache_bytes >> 20);
    return buf;
}

}  // namespace tritfabric::srv
