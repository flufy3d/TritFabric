// TritFabric — StateCache allocation, rewind, digest and the TFSS prefix snapshot. See state_cache.hpp.
#include "tritfabric/state_cache.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

#include "tritfabric/gguf_loader.hpp"

namespace tritfabric {

namespace {

constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// ---- hashing ---------------------------------------------------------------------------------
// Four independent multiply-xor lanes over 32-byte strides (several GB/s; not cryptographic).
constexpr uint64_t kP1 = 0x9e3779b97f4a7c15ull;
constexpr uint64_t kP2 = 0xc2b2ae3d27d4eb4full;

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

struct Hasher {
    uint64_t lane[4] = {kP1, kP2, kP1 ^ 0x1234567ull, kP2 ^ 0x89abcdefull};
    uint64_t total = 0;

    void add(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            uint64_t w[4];
            std::memcpy(w, p + i, 32);
            for (int k = 0; k < 4; ++k) lane[k] = rotl64((lane[k] ^ w[k]) * kP1, 29) * kP2;
        }
        uint8_t tail[32] = {};
        if (i < n) {
            std::memcpy(tail, p + i, n - i);
            uint64_t w[4];
            std::memcpy(w, tail, 32);
            for (int k = 0; k < 4; ++k) lane[k] = rotl64((lane[k] ^ w[k]) * kP1, 29) * kP2;
        }
        total += n;
    }
    template <class T>
    void pod(const T& v) {
        add(&v, sizeof(T));
    }
    uint64_t finish() const {
        uint64_t h = mix64(total ^ kP2);
        for (int k = 0; k < 4; ++k) h = mix64(h ^ rotl64(lane[k], 13 * k + 7));
        return h;
    }
};

// The image spans of a sequence that has any: a text-only digest is the one it always was.
void hash_images(Hasher& h, const std::vector<ImageSpan>& images) {
    if (!images.empty()) h.add(images.data(), images.size() * sizeof(ImageSpan));
}

// ---- TFSS on-disk format -------------------------------------------------------------------
constexpr uint32_t kTfssVersion = 1;
constexpr size_t kTfssAlign = 4096;
constexpr int kMaxSections = 16;

enum SectionId : uint32_t {
    kSecTokens = 1,
    kSecK = 2,
    kSecV = 3,
    kSecIdxRaw = 4,
    kSecIdxPooled = 5,
    kSecGdnState = 6,
    kSecGdnConv = 7,
    kSecPleHist = 8,
    kSecLogits = 9,
    kSecImages = 10,  // optional: ImageSpan[] of a sequence with image cells
};

const char* section_name(uint32_t id) {
    switch (id) {
        case kSecTokens: return "tokens";
        case kSecK: return "kv_k";
        case kSecV: return "kv_v";
        case kSecIdxRaw: return "idx_raw";
        case kSecIdxPooled: return "idx_pooled";
        case kSecGdnState: return "gdn_state";
        case kSecGdnConv: return "gdn_conv";
        case kSecPleHist: return "ple_hist";
        case kSecLogits: return "logits";
        default: return "?";
    }
}

// section_name plus the optional sections added after the PGO profile was trained (see state_cache.hpp)
const char* section_label(uint32_t id) { return id == kSecImages ? "images" : section_name(id); }

struct TfssSection {
    uint32_t id = 0;
    uint32_t reserved = 0;
    uint64_t offset = 0;  // absolute file offset (4 KiB aligned)
    uint64_t bytes = 0;   // payload bytes (excluding alignment padding)
};

struct TfssHeader {
    char magic[4] = {'T', 'F', 'S', 'S'};
    uint32_t version = kTfssVersion;
    uint32_t header_bytes = static_cast<uint32_t>(kTfssAlign);
    uint32_t n_sections = 0;
    uint64_t model_hash = 0;
    uint64_t file_bytes = 0;
    int32_t n_kv = 0;
    int32_t max_ctx_at_save = 0;
    int32_t next_token = -1;
    int32_t n_logits = 0;
    int32_t shape[16] = {};
    TfssSection sections[kMaxSections] = {};
    uint64_t checksum = 0;  // Hasher over the header with checksum = 0
};
static_assert(sizeof(TfssHeader) <= kTfssAlign);

void expected_shape(int32_t* s) {
    const int32_t v[16] = {cfg::N_QSA_LAYERS,
                           cfg::N_GDN_LAYERS,
                           StateCache::kKvBlocksPerCell,
                           StateCache::kIdxBlocks,
                           cfg::QSA_COMPRESS,
                           StateCache::kGdnStateFloats,
                           StateCache::kGdnConvFloats,
                           StateCache::kPleHistFloats,
                           static_cast<int32_t>(sizeof(BlockQ8_0)),
                           cfg::N_VOCAB,
                           cfg::HEAD_DIM,
                           cfg::QSA_IDX_DIM,
                           cfg::GDN_CONV_CH,
                           cfg::HC_DIM,
                           0,
                           0};
    std::memcpy(s, v, sizeof(v));
}

uint64_t header_checksum(TfssHeader h) {
    h.checksum = 0;
    Hasher hs;
    hs.add(&h, sizeof(h));
    return hs.finish();
}

// One contiguous memory piece of a section.
struct Piece {
    void* ptr;
    size_t bytes;
};

class Win32File {
public:
    Win32File(const std::filesystem::path& p, bool write) : path_(p) {
        h_ = CreateFileW(p.c_str(), write ? GENERIC_WRITE : GENERIC_READ, write ? 0 : FILE_SHARE_READ, nullptr,
                         write ? CREATE_ALWAYS : OPEN_EXISTING,
                         // sequential-scan hint only for reads: on writes it lets the cache manager drop
                         // the written pages, so a reload right after a save went back to the disk
                         FILE_ATTRIBUTE_NORMAL | (write ? 0u : static_cast<DWORD>(FILE_FLAG_SEQUENTIAL_SCAN)), nullptr);
        if (h_ == INVALID_HANDLE_VALUE)
            throw std::runtime_error("TFSS: cannot open " + p.string() + " (Win32 error " + std::to_string(GetLastError()) + ")");
    }
    ~Win32File() { close(); }
    Win32File(const Win32File&) = delete;
    Win32File& operator=(const Win32File&) = delete;

    void close() {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
    }
    uint64_t size() const {
        LARGE_INTEGER s;
        if (!GetFileSizeEx(h_, &s)) throw std::runtime_error("TFSS: GetFileSizeEx failed on " + path_.string());
        return static_cast<uint64_t>(s.QuadPart);
    }
    void seek(uint64_t off) {
        LARGE_INTEGER d;
        d.QuadPart = static_cast<LONGLONG>(off);
        if (!SetFilePointerEx(h_, d, nullptr, FILE_BEGIN)) throw std::runtime_error("TFSS: seek failed on " + path_.string());
    }
    void write(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        while (n > 0) {
            const DWORD k = static_cast<DWORD>(std::min<size_t>(n, 1u << 30));
            DWORD done = 0;
            if (!WriteFile(h_, b, k, &done, nullptr) || done != k)
                throw std::runtime_error("TFSS: write failed on " + path_.string() + " (Win32 error " +
                                         std::to_string(GetLastError()) + ")");
            b += k;
            n -= k;
        }
    }
    void read(void* p, size_t n) {
        auto* b = static_cast<uint8_t*>(p);
        while (n > 0) {
            const DWORD k = static_cast<DWORD>(std::min<size_t>(n, 1u << 30));
            DWORD done = 0;
            if (!ReadFile(h_, b, k, &done, nullptr) || done != k)
                throw std::runtime_error("TFSS: truncated or unreadable file " + path_.string());
            b += k;
            n -= k;
        }
    }

private:
    std::filesystem::path path_;
    HANDLE h_ = INVALID_HANDLE_VALUE;
};

}  // namespace

// ---------------------------------------------------------------------------------------------
// Model identity
// ---------------------------------------------------------------------------------------------

uint64_t model_fingerprint(const GgufFile& g) {
    Hasher h;
    h.pod(g.file_size());
    h.pod(g.version());
    h.pod(g.n_kv_raw());
    h.pod(g.data_offset());
    for (const GgufKV& kv : g.kvs()) {
        h.add(kv.key.data(), kv.key.size());
        h.pod(static_cast<uint32_t>(kv.type));
        h.pod(static_cast<uint32_t>(kv.arr_type));
        h.pod(kv.arr_n);
    }
    for (const TensorView& t : g.tensors()) {
        h.add(t.name.data(), t.name.size());
        h.pod(static_cast<uint32_t>(t.type));
        h.add(t.ne, sizeof(t.ne));
        h.pod(t.file_offset);
        h.pod(t.nbytes);
    }
    return h.finish();
}

// ---------------------------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------------------------

StateCache::StateCache(int max_ctx) : max_ctx_(max_ctx) {
    if (max_ctx <= 0 || max_ctx % cfg::QSA_COMPRESS != 0)
        throw std::invalid_argument("StateCache: max_ctx must be a positive multiple of 4, got " + std::to_string(max_ctx));

    const size_t n_cells = static_cast<size_t>(max_ctx);
    const size_t kv_blocks = static_cast<size_t>(cfg::N_QSA_LAYERS) * n_cells * kKvBlocksPerCell;
    const size_t idx_raw_blocks = static_cast<size_t>(cfg::N_QSA_LAYERS) * n_cells * kIdxBlocks;
    const size_t idx_pool_blocks = static_cast<size_t>(cfg::N_QSA_LAYERS) * (n_cells / cfg::QSA_COMPRESS) * kIdxBlocks;

    size_t total = 0;
    auto add = [&total](size_t bytes) { total = align_up(total, kCacheLine) + bytes; };
    add(kv_blocks * sizeof(BlockQ8_0));
    add(kv_blocks * sizeof(BlockQ8_0));
    add(idx_raw_blocks * sizeof(BlockQ8_0));
    add(idx_pool_blocks * sizeof(BlockQ8_0));
    add(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats * sizeof(float));
    add(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats * sizeof(float));
    add(static_cast<size_t>(kPleHistFloats) * sizeof(float));
    add(n_cells * sizeof(int32_t));

    arena_ = Workspace(total + 16 * kCacheLine);
    k_ = arena_.alloc<BlockQ8_0>(kv_blocks);
    v_ = arena_.alloc<BlockQ8_0>(kv_blocks);
    idx_raw_ = arena_.alloc<BlockQ8_0>(idx_raw_blocks);
    idx_pooled_ = arena_.alloc<BlockQ8_0>(idx_pool_blocks);
    gdn_bank_[0] = arena_.alloc<float>(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats);
    gdn_conv_ = arena_.alloc<float>(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats);
    ple_hist_ = arena_.alloc<float>(static_cast<size_t>(kPleHistFloats));
    tokens_ = arena_.alloc<int32_t>(n_cells);
    kv_bytes_ = 2 * kv_blocks * sizeof(BlockQ8_0);

    // VirtualAlloc returns zeroed pages: every state starts cleared.
    n_past_ = 0;
}

void StateCache::enable_gdn_shadow() {
    if (gdn_bank_[1]) return;
    const size_t n = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats;
    shadow_ = Workspace(n * sizeof(float) + kCacheLine);
    shadow_.prefault();
    float* p = shadow_.alloc<float>(n);
    // keep bank 0 / 1 addresses fixed; the shadow is whichever is inactive
    gdn_bank_[1] = p;
}

void StateCache::rewind_to(int32_t target_pos) {
    if (target_pos < 0 || target_pos > n_past_)
        throw std::invalid_argument("StateCache::rewind_to: target " + std::to_string(target_pos) + " outside [0, n_past " +
                                    std::to_string(n_past_) + "]");
    drop_images_from(target_pos);
    n_past_ = target_pos;
}

void StateCache::drop_images_from(int32_t target_pos) {
    size_t keep = images_.size();
    while (keep > 0 && images_[keep - 1].cell0 >= target_pos) --keep;
    if (keep > 0 && images_[keep - 1].end() > target_pos)
        throw std::invalid_argument("StateCache::rewind_to: target " + std::to_string(target_pos) + " is inside the image at cells [" +
                                    std::to_string(images_[keep - 1].cell0) + ", " + std::to_string(images_[keep - 1].end()) + ")");
    images_.resize(keep);
}

void StateCache::adopt_images(std::vector<ImageSpan>&& images, int32_t n_kv, const std::string& where) {
    int32_t prev_end = 0;
    for (const ImageSpan& s : images) {
        if (s.nx <= 0 || s.ny <= 0 || s.cell0 < prev_end || static_cast<int64_t>(s.cell0) + static_cast<int64_t>(s.nx) * s.ny > n_kv) {
            n_past_ = 0;
            images_.clear();
            throw std::runtime_error("TFSS: malformed image spans" + where);
        }
        prev_end = s.end();
    }
    images_ = std::move(images);
}

// ---------------------------------------------------------------------------------------------
// Image cells
// ---------------------------------------------------------------------------------------------

const ImageSpan& StateCache::begin_image(int32_t nx, int32_t ny, uint64_t id) {
    if (nx <= 0 || ny <= 0 || static_cast<int64_t>(nx) * ny > max_ctx_ - n_past_)
        throw std::length_error("StateCache::begin_image: " + std::to_string(nx) + " x " + std::to_string(ny) + " cells do not fit after " +
                                std::to_string(n_past_) + " of " + std::to_string(max_ctx_));
    if (!images_.empty() && images_.back().end() > n_past_) throw std::logic_error("StateCache::begin_image: the previous image is not complete");
    ImageSpan s;
    s.cell0 = n_past_;
    s.nx = nx;
    s.ny = ny;
    s.pos0 = pos_of(n_past_).t;
    s.id = id;
    images_.push_back(s);
    return images_.back();
}

CellPos StateCache::pos_of(int32_t cell) const {
    // the last image starting at or before the cell decides (there are few, and none in a text run)
    for (size_t k = images_.size(); k-- > 0;) {
        const ImageSpan& s = images_[k];
        if (s.cell0 > cell) continue;
        const int32_t i = cell - s.cell0;
        if (i < s.n_cells()) return CellPos{s.pos0, s.pos0 + i / s.nx, s.pos0 + i % s.nx};
        const int32_t p = s.pos0 + s.n_pos() + (i - s.n_cells());
        return CellPos{p, p, p};
    }
    return CellPos{cell, cell, cell};
}

int32_t StateCache::token_at_pos(int32_t pos, int32_t before) const {
    for (int32_t c = before - 1; c >= 0; --c)
        if (pos_of(c).t <= pos) return tokens_[c];
    return -1;
}

int32_t StateCache::image_key(uint64_t id, int32_t nx, int32_t ny, int32_t i) {
    uint64_t z = id + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(static_cast<uint32_t>(i)) + 1) +
                 ((static_cast<uint64_t>(static_cast<uint32_t>(nx)) << 32) | static_cast<uint32_t>(ny)) * 0xD6E8FEB86659FD93ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<int32_t>(0x40000000u | static_cast<uint32_t>(z & 0x3FFFFFFFu));
}

void StateCache::sequence_keys(std::vector<int32_t>& out) const {
    out.assign(tokens_, tokens_ + n_past_);
    for (const ImageSpan& s : images_)
        for (int32_t i = 0; i < s.n_cells() && s.cell0 + i < n_past_; ++i) out[static_cast<size_t>(s.cell0 + i)] = image_key(s.id, s.nx, s.ny, i);
}

void StateCache::save_recurrent(float* dst) const {
    const size_t ns = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats;
    const size_t nc = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats;
    std::memcpy(dst, gdn_active(), ns * sizeof(float));
    std::memcpy(dst + ns, gdn_conv_, nc * sizeof(float));
    std::memcpy(dst + ns + nc, ple_hist_, static_cast<size_t>(kPleHistFloats) * sizeof(float));
}

void StateCache::load_recurrent(const float* src) {
    const size_t ns = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats;
    const size_t nc = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats;
    std::memcpy(gdn_bank_[active_], src, ns * sizeof(float));
    std::memcpy(gdn_conv_, src + ns, nc * sizeof(float));
    std::memcpy(ple_hist_, src + ns + nc, static_cast<size_t>(kPleHistFloats) * sizeof(float));
}

void StateCache::clear() {
    std::memset(gdn_bank_[active_], 0, static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats * sizeof(float));
    std::memset(gdn_conv_, 0, static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats * sizeof(float));
    std::memset(ple_hist_, 0, static_cast<size_t>(kPleHistFloats) * sizeof(float));
    // KV / indexer cells at or beyond n_past are never read, so they need no wipe.
    n_past_ = 0;
    images_.clear();
}

// ---------------------------------------------------------------------------------------------
// Digest
// ---------------------------------------------------------------------------------------------

uint64_t StateCache::digest() const {
    Hasher h;
    const int n = n_past_;
    h.pod(n);
    h.add(tokens_, static_cast<size_t>(n) * sizeof(int32_t));
    for (int L = 0; L < cfg::N_QSA_LAYERS; ++L) {
        h.add(k_cell(L, 0), static_cast<size_t>(n) * kKvBlocksPerCell * sizeof(BlockQ8_0));
        h.add(v_cell(L, 0), static_cast<size_t>(n) * kKvBlocksPerCell * sizeof(BlockQ8_0));
        h.add(idx_raw_c(L, 0), static_cast<size_t>(n) * kIdxBlocks * sizeof(BlockQ8_0));
        h.add(idx_pooled_c(L, 0), static_cast<size_t>(n / cfg::QSA_COMPRESS) * kIdxBlocks * sizeof(BlockQ8_0));
    }
    h.add(gdn_active(), static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats * sizeof(float));
    h.add(gdn_conv_, static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats * sizeof(float));
    h.add(ple_hist_, static_cast<size_t>(kPleHistFloats) * sizeof(float));
    hash_images(h, images_);
    return h.finish();
}

// ---------------------------------------------------------------------------------------------
// TFSS snapshot
// ---------------------------------------------------------------------------------------------

namespace {

// The sections of a state with n_kv cells, as memory pieces of `sc` (const_cast-free via lambdas).
template <class Cache>
void build_sections(Cache& sc, int n_kv, const float* logits, int n_logits, uint32_t* ids, std::vector<Piece>* pieces,
                    int& n_sec) {
    using B = BlockQ8_0;
    const size_t n = static_cast<size_t>(n_kv);
    n_sec = 0;
    auto sec = [&](uint32_t id) {
        ids[n_sec] = id;
        return &pieces[n_sec++];
    };
    sec(kSecTokens)->push_back({sc.tokens_ptr(), n * sizeof(int32_t)});
    std::vector<Piece>* pk = sec(kSecK);
    for (int L = 0; L < cfg::N_QSA_LAYERS; ++L) pk->push_back({sc.k_ptr(L), n * StateCache::kKvBlocksPerCell * sizeof(B)});
    std::vector<Piece>* pv = sec(kSecV);
    for (int L = 0; L < cfg::N_QSA_LAYERS; ++L) pv->push_back({sc.v_ptr(L), n * StateCache::kKvBlocksPerCell * sizeof(B)});
    std::vector<Piece>* pr = sec(kSecIdxRaw);
    for (int L = 0; L < cfg::N_QSA_LAYERS; ++L) pr->push_back({sc.raw_ptr(L), n * StateCache::kIdxBlocks * sizeof(B)});
    std::vector<Piece>* pp = sec(kSecIdxPooled);
    for (int L = 0; L < cfg::N_QSA_LAYERS; ++L)
        pp->push_back({sc.pooled_ptr(L), (n / cfg::QSA_COMPRESS) * StateCache::kIdxBlocks * sizeof(B)});
    sec(kSecGdnState)->push_back({sc.gdn_ptr(), static_cast<size_t>(cfg::N_GDN_LAYERS) * StateCache::kGdnStateFloats * sizeof(float)});
    sec(kSecGdnConv)->push_back({sc.conv_ptr(), static_cast<size_t>(cfg::N_GDN_LAYERS) * StateCache::kGdnConvFloats * sizeof(float)});
    sec(kSecPleHist)->push_back({sc.ple_ptr(), static_cast<size_t>(StateCache::kPleHistFloats) * sizeof(float)});
    if (n_logits > 0)
        sec(kSecLogits)->push_back({const_cast<float*>(logits), static_cast<size_t>(n_logits) * sizeof(float)});
}

// The optional last section: the image spans of a sequence that has any.
void add_image_section(ImageSpan* images, size_t n_images, uint32_t* ids, std::vector<Piece>* pieces, int& n_sec) {
    if (n_images == 0) return;
    ids[n_sec] = kSecImages;
    pieces[n_sec++].push_back({images, n_images * sizeof(ImageSpan)});
}

// Room for the spans a snapshot's header announces (empty for a text-only snapshot).
std::vector<ImageSpan> image_section_spans(const TfssHeader& h, const std::string& where) {
    std::vector<ImageSpan> images;
    if (h.n_sections == 0 || h.n_sections > static_cast<uint32_t>(kMaxSections) || h.sections[h.n_sections - 1].id != kSecImages) return images;
    const uint64_t bytes = h.sections[h.n_sections - 1].bytes;
    if (bytes == 0 || bytes % sizeof(ImageSpan) != 0 || bytes / sizeof(ImageSpan) > static_cast<uint64_t>(h.n_kv))
        throw std::runtime_error("TFSS: bad image section" + where);
    images.resize(static_cast<size_t>(bytes / sizeof(ImageSpan)));
    return images;
}

// Raw-pointer view of a StateCache for build_sections (keeps the class interface free of
// snapshot plumbing).
struct CacheView {
    StateCache* sc;
    void* tokens_ptr() { return sc->tokens(); }
    void* k_ptr(int L) { return sc->k_cell(L, 0); }
    void* v_ptr(int L) { return sc->v_cell(L, 0); }
    void* raw_ptr(int L) { return sc->idx_raw(L, 0); }
    void* pooled_ptr(int L) { return sc->idx_pooled(L, 0); }
    void* gdn_ptr() { return sc->gdn_state(0); }
    void* conv_ptr() { return sc->gdn_conv(0); }
    void* ple_ptr() { return sc->ple_hist(); }
};

size_t pieces_bytes(const std::vector<Piece>& v) {
    size_t s = 0;
    for (const Piece& p : v) s += p.bytes;
    return s;
}

}  // namespace

SnapshotIoStats StateCache::save_snapshot(const std::filesystem::path& path, const SnapshotMeta& meta) const {
    const double t0 = now_ms();
    if (!meta.logits.empty() && meta.logits.size() != static_cast<size_t>(cfg::N_VOCAB))
        throw std::invalid_argument("StateCache::save_snapshot: logits must hold N_VOCAB floats or be empty");
    const int n_logits = meta.logits.empty() ? 0 : cfg::N_VOCAB;

    // the cache is only read here; CacheView needs mutable pointers for the shared piece builder
    CacheView view{const_cast<StateCache*>(this)};
    uint32_t ids[kMaxSections];
    std::vector<Piece> pieces[kMaxSections];
    int n_sec = 0;
    build_sections(view, n_past_, meta.logits.data(), n_logits, ids, pieces, n_sec);
    add_image_section(const_cast<ImageSpan*>(images_.data()), images_.size(), ids, pieces, n_sec);

    TfssHeader h;
    h.n_sections = static_cast<uint32_t>(n_sec);
    h.model_hash = meta.model_hash;
    h.n_kv = n_past_;
    h.max_ctx_at_save = max_ctx_;
    h.next_token = meta.next_token;
    h.n_logits = n_logits;
    expected_shape(h.shape);
    uint64_t off = kTfssAlign;
    for (int s = 0; s < n_sec; ++s) {
        h.sections[s].id = ids[s];
        h.sections[s].offset = off;
        h.sections[s].bytes = pieces_bytes(pieces[s]);
        off = align_up(off + h.sections[s].bytes, kTfssAlign);
    }
    h.file_bytes = off;
    h.checksum = header_checksum(h);

    std::filesystem::path tmp = path;
    tmp += ".tmp";
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    {
        Win32File f(tmp, true);
        alignas(64) static const uint8_t zeros[kTfssAlign] = {};
        uint8_t hb[kTfssAlign] = {};
        std::memcpy(hb, &h, sizeof(h));
        f.write(hb, kTfssAlign);
        uint64_t pos = kTfssAlign;
        for (int s = 0; s < n_sec; ++s) {
            for (const Piece& p : pieces[s]) f.write(p.ptr, p.bytes);
            pos += h.sections[s].bytes;
            const uint64_t pad = align_up(pos, kTfssAlign) - pos;
            if (pad) f.write(zeros, static_cast<size_t>(pad));
            pos += pad;
        }
    }
    if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
        throw std::runtime_error("TFSS: cannot move " + tmp.string() + " to " + path.string() + " (Win32 error " +
                                 std::to_string(GetLastError()) + ")");
    SnapshotIoStats st;
    st.file_bytes = h.file_bytes;
    st.ms = now_ms() - t0;
    return st;
}

SnapshotIoStats StateCache::load_snapshot(const std::filesystem::path& path, uint64_t expected_model_hash,
                                          SnapshotMeta* meta) {
    const double t0 = now_ms();
    Win32File f(path, false);
    const uint64_t fsize = f.size();
    if (fsize < kTfssAlign) throw std::runtime_error("TFSS: " + path.string() + " is too small to be a snapshot");
    TfssHeader h;
    {
        uint8_t hb[kTfssAlign];
        f.read(hb, kTfssAlign);
        std::memcpy(&h, hb, sizeof(h));
    }
    const std::string where = " in " + path.string();
    if (std::memcmp(h.magic, "TFSS", 4) != 0) throw std::runtime_error("TFSS: bad magic" + where);
    if (h.version != kTfssVersion)
        throw std::runtime_error("TFSS: unsupported version " + std::to_string(h.version) + where);
    if (h.checksum != header_checksum(h)) throw std::runtime_error("TFSS: header checksum mismatch" + where);
    if (h.model_hash != expected_model_hash) throw std::runtime_error("TFSS: snapshot belongs to a different model" + where);
    int32_t shape[16];
    expected_shape(shape);
    if (std::memcmp(shape, h.shape, sizeof(shape)) != 0) throw std::runtime_error("TFSS: shape constants differ" + where);
    if (h.file_bytes != fsize)
        throw std::runtime_error("TFSS: file is " + std::to_string(fsize) + " bytes, header says " +
                                 std::to_string(h.file_bytes) + where);
    if (h.n_kv < 0 || h.n_kv > max_ctx_)
        throw std::runtime_error("TFSS: snapshot holds " + std::to_string(h.n_kv) + " tokens, cache max_ctx is " +
                                 std::to_string(max_ctx_) + where);
    if (h.n_logits != 0 && h.n_logits != cfg::N_VOCAB) throw std::runtime_error("TFSS: bad logits row" + where);
    if (h.n_sections > static_cast<uint32_t>(kMaxSections)) throw std::runtime_error("TFSS: bad section count" + where);

    std::vector<float> logits(static_cast<size_t>(h.n_logits));
    std::vector<ImageSpan> images = image_section_spans(h, where);  // image spans, when the snapshot has them
    uint32_t ids[kMaxSections];
    std::vector<Piece> pieces[kMaxSections];
    int n_sec = 0;
    CacheView view{this};
    build_sections(view, h.n_kv, logits.data(), h.n_logits, ids, pieces, n_sec);
    add_image_section(images.data(), images.size(), ids, pieces, n_sec);
    if (static_cast<uint32_t>(n_sec) != h.n_sections) throw std::runtime_error("TFSS: section count mismatch" + where);
    for (int s = 0; s < n_sec; ++s) {
        const TfssSection& sh = h.sections[s];
        if (sh.id != ids[s] || sh.bytes != pieces_bytes(pieces[s]) || sh.offset % kTfssAlign != 0 ||
            sh.offset + sh.bytes > fsize)
            throw std::runtime_error(std::string("TFSS: section ") + section_label(ids[s]) + " does not match this layout" + where);
    }
    // all checks passed: overwrite the state section by section, straight into its memory
    for (int s = 0; s < n_sec; ++s) {
        f.seek(h.sections[s].offset);
        for (const Piece& p : pieces[s]) f.read(p.ptr, p.bytes);
    }
    n_past_ = h.n_kv;
    adopt_images(std::move(images), h.n_kv, where);
    if (meta) {
        meta->model_hash = h.model_hash;
        meta->next_token = h.next_token;
        meta->logits = std::move(logits);
    }
    SnapshotIoStats st;
    st.file_bytes = fsize;
    st.ms = now_ms() - t0;
    return st;
}

}  // namespace tritfabric
