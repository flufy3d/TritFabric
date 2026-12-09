// TritFabric — WP-3.1b pre-packed FPGA 1768 DDR4 weight images. See tritfabric/fpga_image.hpp.
#include "tritfabric/fpga_image.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>

#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/json_lite.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::fpga {

namespace fs = std::filesystem;

// ---- XXH64 ----------------------------------------------------------------------------------------
namespace {
constexpr uint64_t kP1 = 0x9E3779B185EBCA87ull, kP2 = 0xC2B2AE3D27D4EB4Full, kP3 = 0x165667B19E3779F9ull,
                   kP4 = 0x85EBCA77C2B2AE63ull, kP5 = 0x27D4EB2F165667C5ull;
inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t rd64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t xround(uint64_t acc, uint64_t in) {
    acc += in * kP2;
    acc = rotl64(acc, 31);
    return acc * kP1;
}
inline uint64_t xmerge(uint64_t acc, uint64_t v) {
    acc ^= xround(0, v);
    return acc * kP1 + kP4;
}
}  // namespace

uint64_t xxh64(const void* data, size_t len, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + len;
    uint64_t h;
    if (len >= 32) {
        const uint8_t* const limit = end - 32;
        uint64_t v1 = seed + kP1 + kP2, v2 = seed + kP2, v3 = seed, v4 = seed - kP1;
        do {
            v1 = xround(v1, rd64(p));
            v2 = xround(v2, rd64(p + 8));
            v3 = xround(v3, rd64(p + 16));
            v4 = xround(v4, rd64(p + 24));
            p += 32;
        } while (p <= limit);
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = xmerge(h, v1);
        h = xmerge(h, v2);
        h = xmerge(h, v3);
        h = xmerge(h, v4);
    } else {
        h = seed + kP5;
    }
    h += static_cast<uint64_t>(len);
    while (p + 8 <= end) {
        h ^= xround(0, rd64(p));
        h = rotl64(h, 27) * kP1 + kP4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= static_cast<uint64_t>(rd32(p)) * kP1;
        h = rotl64(h, 23) * kP2 + kP3;
        p += 4;
    }
    while (p < end) {
        h ^= static_cast<uint64_t>(*p) * kP5;
        h = rotl64(h, 11) * kP1;
        ++p;
    }
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
}

// ---- signature ----------------------------------------------------------------------------------
namespace {

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("fpga_image: " + s); }

std::string hex64(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "0x%016llX", static_cast<unsigned long long>(v));
    return b;
}

uint64_t parse_hex64(const json::Value* v, const char* what) {
    if (!v || !v->is_str()) fail(std::string("manifest: missing ") + what);
    return std::strtoull(v->str().c_str(), nullptr, 16);
}

double num_of(const json::Value* v, const char* what) {
    if (!v || !v->is_num()) fail(std::string("manifest: missing ") + what);
    return v->num();
}

std::string str_of(const json::Value* v, const char* what) {
    if (!v || !v->is_str()) fail(std::string("manifest: missing ") + what);
    return v->str();
}

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o + "\"";
}

PackFmt fmt_by_name(const std::string& n) {
    for (int i = 0; i < kNumPackFmts; ++i)
        if (n == pack_fmt_name(static_cast<PackFmt>(i))) return static_cast<PackFmt>(i);
    fail("manifest: unknown bf16_fmt " + n);
}

int64_t file_mtime(const fs::path& p) { return static_cast<int64_t>(fs::last_write_time(p).time_since_epoch().count()); }

uint64_t file_xxh64(const fs::path& p, uint64_t* bytes) {
    const std::string s = json::read_file(p);
    if (bytes) *bytes = s.size();
    return xxh64(s.data(), s.size());
}

}  // namespace

ImageSignature make_image_signature(const GgufFile& g, const fs::path& model_path, const fs::path& hotness_path, const DdrMap& map) {
    ImageSignature s;
    s.model_path = fs::absolute(model_path).string();
    s.model_bytes = fs::file_size(model_path);
    s.model_mtime = file_mtime(model_path);
    s.model_fingerprint = model_fingerprint(g);
    s.hotness_path = fs::absolute(hotness_path).string();
    s.hotness_xxh64 = file_xxh64(hotness_path, &s.hotness_bytes);
    s.split = map.split;
    s.bf16_fmt = map.bf16_fmt;
    s.map_hash = map.hash;
    s.abi_version = kAbiVersion;
    return s;
}

// ---- manifest -------------------------------------------------------------------------------------

ImageManifest read_image_manifest(const fs::path& dir) {
    const fs::path mp = dir / "manifest.json";
    if (!fs::exists(mp)) fail("no " + mp.string());
    const json::Value j = json::parse_file(mp);
    ImageManifest m;
    m.format = str_of(j.get("format"), "format");
    if (m.format != kImageFormat)
        fail("manifest format " + m.format + " != " + kImageFormat + " (packed by an older fpga_pack_weights: re-pack the image)");
    m.sig.abi_version = static_cast<uint32_t>(parse_hex64(j.get("abi_version"), "abi_version"));
    m.sig.map_hash = parse_hex64(j.get("map_hash"), "map_hash");
    if (const json::Value* c = j.get("created")) m.created = c->is_str() ? c->str() : "";
    const json::Value* mo = j.get("model");
    if (!mo) fail("manifest: missing model");
    m.sig.model_path = str_of(mo->get("path"), "model.path");
    m.sig.model_bytes = static_cast<uint64_t>(num_of(mo->get("bytes"), "model.bytes"));
    m.sig.model_mtime = std::strtoll(str_of(mo->get("mtime"), "model.mtime").c_str(), nullptr, 10);
    m.sig.model_fingerprint = parse_hex64(mo->get("fingerprint"), "model.fingerprint");
    const json::Value* ho = j.get("hotness");
    if (!ho) fail("manifest: missing hotness");
    m.sig.hotness_path = str_of(ho->get("path"), "hotness.path");
    m.sig.hotness_bytes = static_cast<uint64_t>(num_of(ho->get("bytes"), "hotness.bytes"));
    m.sig.hotness_xxh64 = parse_hex64(ho->get("xxh64"), "hotness.xxh64");
    const json::Value* sp = j.get("split");
    if (!sp) fail("manifest: missing split");
    for (int i = 0; i < kNumSplitClasses; ++i) {
        const json::Value* f = sp->get(split_class_name(static_cast<SplitClass>(i)));
        m.sig.split.frac[i] = f && f->is_num() ? f->num() : 0.5;  // a class newer than the image = its frozen 0.5 share
    }
    m.sig.bf16_fmt = fmt_by_name(str_of(j.get("bf16_fmt"), "bf16_fmt"));
    m.piece_words = static_cast<uint32_t>(num_of(j.get("piece_words"), "piece_words"));
    if (const json::Value* mp2 = j.get("map")) {
        if (const json::Value* x = mp2->get("n_slots")) m.n_slots = static_cast<uint32_t>(x->num());
        if (const json::Value* x = mp2->get("used_words")) m.used_words = static_cast<uint32_t>(x->num());
        if (const json::Value* x = mp2->get("expert_base")) m.expert_base = static_cast<uint32_t>(x->num());
    }
    if (const json::Value* x = j.get("pack_seconds"); x && x->is_num()) m.pack_seconds = x->num();
    if (const json::Value* x = j.get("write_seconds"); x && x->is_num()) m.write_seconds = x->num();
    // channel records (decode image and, WP-3.2, the prefill phase image share the format)
    const auto read_channels = [&](const json::Value* chs, ImageChannel* out, const char* what) {
        if (!chs || !chs->is_arr() || chs->arr().size() != 2) fail(std::string("manifest: ") + what + " must be a 2-element array");
        for (int c = 0; c < 2; ++c) {
            const json::Value& cv = chs->arr()[static_cast<size_t>(c)];
            ImageChannel& ch = out[c];
            ch.file = str_of(cv.get("file"), "channels[].file");
            ch.words = static_cast<uint64_t>(num_of(cv.get("words"), "channels[].words"));
            ch.bytes = static_cast<uint64_t>(num_of(cv.get("bytes"), "channels[].bytes"));
            ch.root = parse_hex64(cv.get("root_xxh64"), "channels[].root_xxh64");
            const json::Value* ps = cv.get("pieces");
            if (!ps || !ps->is_arr()) fail("manifest: channels[].pieces");
            ch.pieces.reserve(ps->arr().size());
            for (const json::Value& p : ps->arr()) ch.pieces.push_back(parse_hex64(&p, "piece hash"));
        }
        if (out[0].words != out[1].words) fail(std::string("manifest: ") + what + " word counts differ");
        const uint64_t np = (out[0].words + kImagePieceWords - 1) / kImagePieceWords;
        for (int c = 0; c < 2; ++c) {
            if (out[c].bytes != out[c].words * kDdrWordBytes) fail(std::string("manifest: ") + what + " bytes != words * 72");
            if (out[c].pieces.size() != np) fail(std::string("manifest: ") + what + " piece count does not match the word count");
            const uint64_t r = xxh64(out[c].pieces.data(), out[c].pieces.size() * sizeof(uint64_t));
            if (r != out[c].root) fail(std::string("manifest: ") + what + " channel " + std::to_string(c) + " root hash does not match its piece list");
        }
    };
    if (m.piece_words != kImagePieceWords) fail("manifest: piece_words " + std::to_string(m.piece_words) + " != " + std::to_string(kImagePieceWords));
    read_channels(j.get("channels"), m.ch, "channels");
    if (const json::Value* pf = j.get("prefill"); pf && pf->is_obj()) {
        ImagePrefill& p = m.prefill;
        p.present = true;
        p.map_hash = parse_hex64(pf->get("map_hash"), "prefill.map_hash");
        p.expert_base = static_cast<uint32_t>(num_of(pf->get("expert_base"), "prefill.expert_base"));
        p.trunk_end = static_cast<uint32_t>(num_of(pf->get("trunk_end"), "prefill.trunk_end"));
        const json::Value* sp2 = pf->get("split");
        if (!sp2) fail("manifest: missing prefill.split");
        for (int i = 0; i < kNumSplitClasses; ++i) {
            const json::Value* f = sp2->get(split_class_name(static_cast<SplitClass>(i)));
            p.split.frac[i] = f && f->is_num() ? f->num() : 0.0;
        }
        const json::Value* fo = sp2->get("out");  // WP-3.3 per-role share (absent: class shares)
        p.split.out_frac = fo && fo->is_num() ? fo->num() : -1.0;
        read_channels(pf->get("channels"), p.ch, "prefill.channels");
        if (p.ch[0].words != p.expert_base) fail("manifest: prefill image words != prefill.expert_base");
    }
    return m;
}

std::string prefill_image_mismatch(const fs::path& dir, const ImageManifest& m, const DdrMap& prefill) {
    if (!m.prefill.present) return "the image has no prefill record (packed without fpga_pack_weights --prefill)";
    if (m.prefill.map_hash != prefill.hash) return "prefill map hash " + hex64(m.prefill.map_hash) + " != planned " + hex64(prefill.hash);
    if (m.prefill.expert_base != prefill.expert_base || m.prefill.ch[0].words != prefill.expert_base)
        return "prefill image covers " + std::to_string(m.prefill.ch[0].words) + " words, the planned switch range is " +
               std::to_string(prefill.expert_base);
    for (int c = 0; c < 2; ++c) {
        const fs::path p = dir / m.prefill.ch[c].file;
        std::error_code ec;
        const uint64_t sz = fs::file_size(p, ec);
        if (ec) return "missing " + p.string();
        if (sz != m.prefill.ch[c].bytes) return p.string() + " has the wrong size";
    }
    return "";
}

std::string image_mismatch(const fs::path& dir, const ImageManifest& m, const ImageSignature& want) {
    char b[256];
    if (m.format != kImageFormat) return "format " + m.format + " != " + kImageFormat;
    if (m.sig.abi_version != want.abi_version) return "ABI version " + hex64(m.sig.abi_version) + " != " + hex64(want.abi_version);
    if (m.sig.model_bytes != want.model_bytes) {
        std::snprintf(b, sizeof(b), "model size %llu != %llu (%s)", static_cast<unsigned long long>(m.sig.model_bytes),
                      static_cast<unsigned long long>(want.model_bytes), want.model_path.c_str());
        return b;
    }
    if (m.sig.model_fingerprint != want.model_fingerprint) return "model fingerprint " + hex64(m.sig.model_fingerprint) + " != " + hex64(want.model_fingerprint);
    if (m.sig.model_mtime != want.model_mtime) return "model mtime changed since the image was packed";
    if (m.sig.hotness_bytes != want.hotness_bytes || m.sig.hotness_xxh64 != want.hotness_xxh64)
        return "hotness file differs (" + want.hotness_path + ": xxh64 " + hex64(want.hotness_xxh64) + ", image " + hex64(m.sig.hotness_xxh64) + ")";
    for (int i = 0; i < kNumSplitClasses; ++i)
        if (std::fabs(m.sig.split.frac[i] - want.split.frac[i]) > 1e-9)
            return "split differs: image {" + m.sig.split.describe() + "} vs requested {" + want.split.describe() + "}";
    if (m.sig.bf16_fmt != want.bf16_fmt)
        return std::string("BF16 device format ") + pack_fmt_name(m.sig.bf16_fmt) + " != " + pack_fmt_name(want.bf16_fmt);
    if (m.sig.map_hash != want.map_hash) return "DDR4 map hash " + hex64(m.sig.map_hash) + " != planned " + hex64(want.map_hash);
    for (int c = 0; c < 2; ++c) {
        const fs::path p = dir / m.ch[c].file;
        std::error_code ec;
        const uint64_t sz = fs::file_size(p, ec);
        if (ec) return "missing " + p.string();
        if (sz != m.ch[c].bytes) {
            std::snprintf(b, sizeof(b), "%s is %llu bytes, manifest says %llu", p.string().c_str(), static_cast<unsigned long long>(sz),
                          static_cast<unsigned long long>(m.ch[c].bytes));
            return b;
        }
    }
    return "";
}

// ---- writer -------------------------------------------------------------------------------------
namespace {

struct ChanWriter {
    std::FILE* f = nullptr;
    fs::path path;
    std::vector<uint8_t> buf;
    size_t fill = 0;
    uint64_t pos_words = 0;
    std::vector<uint64_t> pieces;
    double write_s = 0;

    void open(const fs::path& p) {
        path = p;
        f = _wfopen(p.c_str(), L"wb");
        if (!f) fail("cannot write " + p.string());
        buf.assign(static_cast<size_t>(kImagePieceBytes), 0);
    }
    void flush() {
        if (!fill) return;
        pieces.push_back(xxh64(buf.data(), fill));
        const auto t0 = std::chrono::steady_clock::now();
        if (std::fwrite(buf.data(), 1, fill, f) != fill) fail("write failed: " + path.string());
        write_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fill = 0;
    }
    void put(const uint8_t* p, size_t n) {
        pos_words += n / kDdrWordBytes;
        while (n) {
            const size_t k = std::min(n, buf.size() - fill);
            std::memcpy(buf.data() + fill, p, k);
            fill += k;
            p += k;
            n -= k;
            if (fill == buf.size()) flush();
        }
    }
    void zero_to(uint64_t word) {
        if (word < pos_words) fail("segment overlap at word " + std::to_string(word));
        size_t n = static_cast<size_t>((word - pos_words) * kDdrWordBytes);
        pos_words = word;
        while (n) {
            const size_t k = std::min(n, buf.size() - fill);
            std::memset(buf.data() + fill, 0, k);
            fill += k;
            n -= k;
            if (fill == buf.size()) flush();
        }
    }
    void close() {
        flush();
        if (f && std::fclose(f) != 0) fail("close failed: " + path.string());
        f = nullptr;
    }
    ~ChanWriter() {
        if (f) std::fclose(f);
    }
};

void write_manifest(const fs::path& dir, const ImageSignature& sig, const DdrMap& m, const HotnessData& hot, const ImageChannel* ch,
                    double pack_seconds, double write_seconds, const DdrMap* prefill, const ImageChannel* pch);

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_s(&tm, &t);
    char b[32];
    std::strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return b;
}

}  // namespace

ImageWriteReport write_fpga_images(const Qwen4Weights& w, const DdrMap& m, const HotnessData& hot, const ImageSignature& sig,
                                   const fs::path& dir, ThreadPool* pool, const DdrMap* prefill) {
    const std::string err = verify_ddr_map(m);
    if (!err.empty()) fail("map invariant: " + err);
    if (sig.map_hash != m.hash) fail("signature map hash != map");
    if (prefill) {
        const std::string perr = verify_ddr_map(*prefill);
        if (!perr.empty()) fail("prefill map invariant: " + perr);
        if (!same_expert_region(m, *prefill)) fail("the prefill map does not share the decode map's expert region (plan_phase_maps)");
        if (prefill->trunk_end > prefill->expert_base) fail("prefill trunk overlaps the expert region");
    }
    fs::create_directories(dir);
    const auto t_start = std::chrono::steady_clock::now();
    ImageWriteReport rep;
    // a stale manifest must never describe half-written images
    std::error_code ec;
    fs::remove(dir / "manifest.json", ec);
    if (!prefill)
        for (const char* stale : {"prefill_ch0.bin", "prefill_ch1.bin", "ddr4_map_prefill.json"}) fs::remove(dir / stale, ec);

    struct Seg {
        uint32_t addr = 0;
        const Region* r = nullptr;
        int32_t slot = -1;
    };
    std::vector<Seg> segs;
    for (const Region& r : m.regions)
        if (r.kind == RegionKind::Header || r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) segs.push_back(Seg{r.word_addr, &r, -1});
    for (uint32_t s = 0; s < m.n_slots; ++s) segs.push_back(Seg{m.expert_base + s * kExpSlotWordsPerCh, nullptr, static_cast<int32_t>(s)});
    std::sort(segs.begin(), segs.end(), [](const Seg& a, const Seg& b) { return a.addr < b.addr; });

    ChanWriter wr[2];
    const char* names[2] = {"ch0.bin", "ch1.bin"};
    for (int c = 0; c < 2; ++c) wr[c].open(dir / (std::string(names[c]) + ".tmp"));
    constexpr size_t kBatch = 48;
    std::vector<std::vector<uint8_t>> packed(kBatch * 2);
    double pack_s = 0;
    for (size_t s0 = 0; s0 < segs.size(); s0 += kBatch) {
        const size_t s1 = std::min(segs.size(), s0 + kBatch);
        const auto tp = std::chrono::steady_clock::now();
        auto pack_one = [&](int64_t i) {
            const Seg& sg = segs[s0 + static_cast<size_t>(i / 2)];
            const int ch = static_cast<int>(i % 2);
            std::vector<uint8_t>& out = packed[static_cast<size_t>(i)];
            out.clear();
            if (sg.r)
                pack_region(*sg.r, ch, out);
            else
                pack_slot(w, m, static_cast<uint32_t>(sg.slot), ch, out);
        };
        const int64_t n_jobs = static_cast<int64_t>(s1 - s0) * 2;
        if (pool)
            pool->parallel_for(n_jobs, [&](int64_t b, int64_t e, int) {
                for (int64_t i = b; i < e; ++i) pack_one(i);
            });
        else
            for (int64_t i = 0; i < n_jobs; ++i) pack_one(i);
        pack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        for (size_t s = s0; s < s1; ++s)
            for (int c = 0; c < 2; ++c) {
                const std::vector<uint8_t>& d = packed[2 * (s - s0) + static_cast<size_t>(c)];
                if (d.size() % kDdrWordBytes) fail("packed segment is not whole words");
                wr[c].zero_to(segs[s].addr);
                wr[c].put(d.data(), d.size());
            }
    }
    for (int c = 0; c < 2; ++c) {
        if (wr[c].pos_words != m.used_words[c]) fail("channel " + std::to_string(c) + " image ends at word " + std::to_string(wr[c].pos_words) +
                                                  ", map used_words " + std::to_string(m.used_words[c]));
        wr[c].close();
    }
    if (wr[0].pos_words != wr[1].pos_words) fail("channel images differ in length");
    rep.words_per_ch = wr[0].pos_words;
    rep.bytes_total = 2 * rep.words_per_ch * kDdrWordBytes;
    rep.n_pieces = wr[0].pieces.size();
    rep.pack_seconds = pack_s;
    rep.write_seconds = wr[0].write_s + wr[1].write_s;
    for (int c = 0; c < 2; ++c) rep.root[c] = xxh64(wr[c].pieces.data(), wr[c].pieces.size() * sizeof(uint64_t));
    for (int c = 0; c < 2; ++c) {
        const fs::path fin = dir / names[c];
        fs::remove(fin, ec);
        fs::rename(wr[c].path, fin);
    }
    write_ddr_map_json(m, hot, dir / "ddr4_map.json", sig.model_path, sig.hotness_path);

    // WP-3.2: the prefill phase image = words [0, expert_base) of the prefill map (no expert slot)
    ChanWriter pw[2];
    const char* pnames[2] = {"prefill_ch0.bin", "prefill_ch1.bin"};
    uint64_t proot[2] = {0, 0};
    if (prefill) {
        std::vector<const Region*> regs;
        for (const Region& r : prefill->regions)
            if (r.kind == RegionKind::Header || r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) regs.push_back(&r);
        std::sort(regs.begin(), regs.end(), [](const Region* a, const Region* b) { return a->word_addr < b->word_addr; });
        for (int c = 0; c < 2; ++c) pw[c].open(dir / (std::string(pnames[c]) + ".tmp"));
        for (size_t s0 = 0; s0 < regs.size(); s0 += kBatch) {
            const size_t s1 = std::min(regs.size(), s0 + kBatch);
            const auto tp = std::chrono::steady_clock::now();
            const int64_t n_jobs = static_cast<int64_t>(s1 - s0) * 2;
            auto pack_one = [&](int64_t i) {
                std::vector<uint8_t>& out = packed[static_cast<size_t>(i)];
                out.clear();
                pack_region(*regs[s0 + static_cast<size_t>(i / 2)], static_cast<int>(i % 2), out);
            };
            if (pool)
                pool->parallel_for(n_jobs, [&](int64_t b, int64_t e, int) {
                    for (int64_t i = b; i < e; ++i) pack_one(i);
                });
            else
                for (int64_t i = 0; i < n_jobs; ++i) pack_one(i);
            pack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
            for (size_t s = s0; s < s1; ++s)
                for (int c = 0; c < 2; ++c) {
                    const std::vector<uint8_t>& d = packed[2 * (s - s0) + static_cast<size_t>(c)];
                    pw[c].zero_to(regs[s]->word_addr);
                    pw[c].put(d.data(), d.size());
                }
        }
        for (int c = 0; c < 2; ++c) {
            pw[c].zero_to(prefill->expert_base);
            pw[c].close();
            proot[c] = xxh64(pw[c].pieces.data(), pw[c].pieces.size() * sizeof(uint64_t));
            const fs::path fin = dir / pnames[c];
            fs::remove(fin, ec);
            fs::rename(pw[c].path, fin);
        }
        rep.pack_seconds = pack_s;
        rep.write_seconds += pw[0].write_s + pw[1].write_s;
        write_ddr_map_json(*prefill, hot, dir / "ddr4_map_prefill.json", sig.model_path, sig.hotness_path);
    }
    rep.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // manifest last (temporary name, then rename)
    ImageChannel dch[2], pch[2];
    for (int c = 0; c < 2; ++c) {
        dch[c] = ImageChannel{names[c], wr[c].pos_words, wr[c].pos_words * kDdrWordBytes, rep.root[c], wr[c].pieces};
        if (prefill) pch[c] = ImageChannel{pnames[c], pw[c].pos_words, pw[c].pos_words * kDdrWordBytes, proot[c], pw[c].pieces};
    }
    write_manifest(dir, sig, m, hot, dch, rep.pack_seconds, rep.write_seconds, prefill, prefill ? pch : nullptr);
    return rep;
}

namespace {

void write_manifest(const fs::path& dir, const ImageSignature& sig, const DdrMap& m, const HotnessData& hot, const ImageChannel* ch,
                    double pack_seconds, double write_seconds, const DdrMap* prefill, const ImageChannel* pch) {
    const fs::path tmp = dir / "manifest.json.tmp";
    std::FILE* f = _wfopen(tmp.c_str(), L"wb");
    if (!f) fail("cannot write " + tmp.string());
    std::fprintf(f, "{\n\"format\":\"%s\",\"tool\":\"fpga_pack_weights\",\"created\":\"%s\",\n", kImageFormat, utc_now().c_str());
    std::fprintf(f, "\"abi_version\":\"%s\",\"map_hash\":\"%s\",\n", hex64(sig.abi_version).c_str(), hex64(m.hash).c_str());
    std::fprintf(f, "\"model\":{\"path\":%s,\"bytes\":%llu,\"mtime\":\"%lld\",\"fingerprint\":\"%s\"},\n", jstr(sig.model_path).c_str(),
                 static_cast<unsigned long long>(sig.model_bytes), static_cast<long long>(sig.model_mtime), hex64(sig.model_fingerprint).c_str());
    std::fprintf(f, "\"hotness\":{\"path\":%s,\"bytes\":%llu,\"xxh64\":\"%s\"},\n", jstr(sig.hotness_path).c_str(),
                 static_cast<unsigned long long>(sig.hotness_bytes), hex64(sig.hotness_xxh64).c_str());
    std::fprintf(f, "\"split\":{\"default_50_50\":%s", m.split.is_default() ? "true" : "false");
    for (int i = 0; i < kNumSplitClasses; ++i) std::fprintf(f, ",\"%s\":%.17g", split_class_name(static_cast<SplitClass>(i)), m.split.frac[i]);
    std::fprintf(f, "},\n\"bf16_fmt\":\"%s\",\n", pack_fmt_name(m.bf16_fmt));
    std::fprintf(f,
                 "\"map\":{\"n_slots\":%u,\"expert_base\":%u,\"trunk_end\":%u,\"used_words\":%u,\"regions\":%zu,\"host_only\":%zu,"
                 "\"trunk_packed_bytes\":%llu,\"lm_head_packed_bytes\":%llu,\"expert_packed_bytes\":%llu},\n",
                 m.n_slots, m.expert_base, m.trunk_end, m.used_words[0], m.regions.size(), m.host_only.size(),
                 static_cast<unsigned long long>(m.trunk_packed_bytes), static_cast<unsigned long long>(m.lm_packed_bytes),
                 static_cast<unsigned long long>(m.expert_packed_bytes));
    if (prefill) {
        std::fprintf(f, "\"prefill\":{\"map_hash\":\"%s\",\"expert_base\":%u,\"trunk_end\":%u,\"trunk_packed_bytes\":%llu,\"split\":{",
                     hex64(prefill->hash).c_str(), prefill->expert_base, prefill->trunk_end,
                     static_cast<unsigned long long>(prefill->trunk_packed_bytes));
        for (int i = 0; i < kNumSplitClasses; ++i)
            std::fprintf(f, "%s\"%s\":%.17g", i ? "," : "", split_class_name(static_cast<SplitClass>(i)), prefill->split.frac[i]);
        if (prefill->split.out_frac >= 0.0) std::fprintf(f, ",\"out\":%.17g", prefill->split.out_frac);
        std::fprintf(f, "},\"channels\":[\n");
        for (int c = 0; c < 2; ++c) {
            std::fprintf(f, " {\"ch\":%d,\"file\":\"%s\",\"words\":%llu,\"bytes\":%llu,\"root_xxh64\":\"%s\",\"pieces\":[", c,
                         pch[c].file.c_str(), static_cast<unsigned long long>(pch[c].words), static_cast<unsigned long long>(pch[c].bytes),
                         hex64(pch[c].root).c_str());
            for (size_t k = 0; k < pch[c].pieces.size(); ++k) std::fprintf(f, "%s\"%s\"", k ? "," : "", hex64(pch[c].pieces[k]).c_str());
            std::fprintf(f, "]}%s\n", c ? "" : ",");
        }
        std::fprintf(f, "]},\n");
    }
    std::fprintf(f, "\"hit_rate\":{\"prefill\":%.9f,\"decode\":%.9f,\"total\":%.9f},\n", hit_rate(m.resident, hot.prefill),
                 hit_rate(m.resident, hot.decode), hit_rate(m.resident, hot.total));
    std::fprintf(f, "\"word_bytes\":%u,\"piece_words\":%u,\"pack_seconds\":%.3f,\"write_seconds\":%.3f,\n", kDdrWordBytes, kImagePieceWords,
                 pack_seconds, write_seconds);
    std::fprintf(f, "\"channels\":[\n");
    for (int c = 0; c < 2; ++c) {
        std::fprintf(f, " {\"ch\":%d,\"file\":\"%s\",\"words\":%llu,\"bytes\":%llu,\"root_xxh64\":\"%s\",\"pieces\":[", c, ch[c].file.c_str(),
                     static_cast<unsigned long long>(ch[c].words), static_cast<unsigned long long>(ch[c].bytes), hex64(ch[c].root).c_str());
        for (size_t k = 0; k < ch[c].pieces.size(); ++k) std::fprintf(f, "%s\"%s\"", k ? "," : "", hex64(ch[c].pieces[k]).c_str());
        std::fprintf(f, "]}%s\n", c ? "" : ",");
    }
    std::fprintf(f, "]\n}\n");
    if (std::fclose(f) != 0) fail("close failed: " + tmp.string());
    fs::rename(tmp, dir / "manifest.json");
}

}  // namespace

ImageWriteReport add_prefill_image(const Qwen4Weights& w, const DdrMap& m, const DdrMap& prefill, const HotnessData& hot,
                                   const ImageSignature& sig, const fs::path& dir, ThreadPool* pool) {
    const ImageManifest man = read_image_manifest(dir);
    const std::string why = image_mismatch(dir, man, sig);
    if (!why.empty()) fail("add_prefill_image: the decode image in " + dir.string() + " does not match: " + why);
    if (!same_expert_region(m, prefill)) fail("add_prefill_image: the prefill map does not share the decode map's expert region");
    const std::string perr = verify_ddr_map(prefill);
    if (!perr.empty()) fail("add_prefill_image: prefill map invariant: " + perr);
    const auto t_start = std::chrono::steady_clock::now();
    ImageWriteReport rep;
    std::error_code ec;
    fs::remove(dir / "manifest.json", ec);  // never a valid-looking manifest over half-written prefill files
    std::vector<const Region*> regs;
    for (const Region& r : prefill.regions)
        if (r.kind == RegionKind::Header || r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) regs.push_back(&r);
    std::sort(regs.begin(), regs.end(), [](const Region* a, const Region* b) { return a->word_addr < b->word_addr; });
    const char* pnames[2] = {"prefill_ch0.bin", "prefill_ch1.bin"};
    ChanWriter pw[2];
    for (int c = 0; c < 2; ++c) pw[c].open(dir / (std::string(pnames[c]) + ".tmp"));
    std::vector<std::vector<uint8_t>> packed(regs.size() * 2);
    const auto tp = std::chrono::steady_clock::now();
    auto pack_one = [&](int64_t i) { pack_region(*regs[static_cast<size_t>(i / 2)], static_cast<int>(i % 2), packed[static_cast<size_t>(i)]); };
    const int64_t nj = static_cast<int64_t>(packed.size());
    if (pool)
        pool->parallel_for(nj, [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) pack_one(i);
        });
    else
        for (int64_t i = 0; i < nj; ++i) pack_one(i);
    rep.pack_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
    for (size_t s = 0; s < regs.size(); ++s)
        for (int c = 0; c < 2; ++c) {
            pw[c].zero_to(regs[s]->word_addr);
            pw[c].put(packed[2 * s + static_cast<size_t>(c)].data(), packed[2 * s + static_cast<size_t>(c)].size());
        }
    ImageChannel pch[2];
    for (int c = 0; c < 2; ++c) {
        pw[c].zero_to(prefill.expert_base);
        pw[c].close();
        const fs::path fin = dir / pnames[c];
        fs::remove(fin, ec);
        fs::rename(pw[c].path, fin);
        pch[c] = ImageChannel{pnames[c], pw[c].pos_words, pw[c].pos_words * kDdrWordBytes,
                              xxh64(pw[c].pieces.data(), pw[c].pieces.size() * sizeof(uint64_t)), pw[c].pieces};
    }
    rep.write_seconds = pw[0].write_s + pw[1].write_s;
    write_ddr_map_json(prefill, hot, dir / "ddr4_map_prefill.json", sig.model_path, sig.hotness_path);
    write_manifest(dir, sig, m, hot, man.ch, man.pack_seconds, man.write_seconds, &prefill, pch);
    rep.words_per_ch = pw[0].pos_words;
    rep.bytes_total = 2 * rep.words_per_ch * kDdrWordBytes;
    rep.n_pieces = pw[0].pieces.size();
    rep.root[0] = pch[0].root;
    rep.root[1] = pch[1].root;
    rep.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return rep;
}

// ---- WP-3.2 RAM-resident trunk images --------------------------------------------------------------

namespace {

void hash_pieces(TrunkImage& img, ThreadPool* pool) {
    const uint64_t np = img.n_pieces();
    for (int c = 0; c < 2; ++c) img.pieces[c].assign(static_cast<size_t>(np), 0);
    auto one = [&](int64_t j) {
        const int c = static_cast<int>(j % 2);
        const uint64_t k = static_cast<uint64_t>(j / 2);
        img.pieces[c][static_cast<size_t>(k)] =
            xxh64(img.ch[c].data() + k * kImagePieceBytes, static_cast<size_t>(img.piece_word_count(k) * kDdrWordBytes));
    };
    const int64_t nj = static_cast<int64_t>(2 * np);
    if (pool)
        pool->parallel_for(nj, [&](int64_t b, int64_t e, int) {
            for (int64_t j = b; j < e; ++j) one(j);
        });
    else
        for (int64_t j = 0; j < nj; ++j) one(j);
}

}  // namespace

TrunkImage read_trunk_image(const fs::path& f0, const fs::path& f1, uint64_t min_words, uint64_t file_words, const std::vector<uint64_t>& hash0,
                            const std::vector<uint64_t>& hash1, uint64_t map_hash, ThreadPool* pool) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<uint64_t>* piece_hashes[2] = {&hash0, &hash1};
    TrunkImage img;
    img.map_hash = map_hash;
    img.source = "file";
    // whole pieces, so every byte read is covered by a manifest piece hash
    img.n_words = std::min<uint64_t>(file_words, (min_words + kImagePieceWords - 1) / kImagePieceWords * kImagePieceWords);
    if (img.n_words < min_words) fail("trunk image file holds " + std::to_string(file_words) + " words, need " + std::to_string(min_words));
    const fs::path* files[2] = {&f0, &f1};
    for (int c = 0; c < 2; ++c) {
        img.ch[c].resize(static_cast<size_t>(img.n_words * kDdrWordBytes));
        // normal caching (no sequential-scan hint): the same trunk words are read by every process start
        HANDLE h = CreateFileW(files[c]->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) fail("cannot open " + files[c]->string());
        uint8_t* d = img.ch[c].data();
        size_t n = img.ch[c].size();
        bool ok = true;
        while (n && ok) {
            DWORD got = 0;
            const DWORD want = static_cast<DWORD>(std::min<size_t>(n, size_t{64} << 20));
            ok = ReadFile(h, d, want, &got, nullptr) && got > 0;
            d += got;
            n -= got;
        }
        CloseHandle(h);
        if (!ok) fail("short read from " + files[c]->string());
    }
    hash_pieces(img, pool);
    for (int c = 0; c < 2; ++c)
        for (uint64_t k = 0; k < img.n_pieces(); ++k)
            if (k >= piece_hashes[c]->size() || img.pieces[c][static_cast<size_t>(k)] != (*piece_hashes[c])[static_cast<size_t>(k)])
                fail("piece " + std::to_string(k) + " of " + files[c]->string() +
                     " does not match its manifest XXH64 (corrupt image: re-run fpga_pack_weights --out-dir)");
    img.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return img;
}

TrunkImage pack_trunk_image(const Qwen4Weights& w, const DdrMap& m, uint64_t n_words, ThreadPool* pool) {
    const auto t0 = std::chrono::steady_clock::now();
    TrunkImage img;
    img.map_hash = m.hash;
    img.source = "pack";
    img.n_words = n_words;
    std::vector<const Region*> regs;
    for (const Region& r : m.regions)
        if (r.kind == RegionKind::Header || r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) {
            if (uint64_t{r.word_addr} + std::max(r.words[0], r.words[1]) > n_words)
                fail("pack_trunk_image: region " + r.name + " ends above word " + std::to_string(n_words));
            regs.push_back(&r);
        }
    for (int c = 0; c < 2; ++c) img.ch[c].assign(static_cast<size_t>(n_words * kDdrWordBytes), 0);
    auto one = [&](int64_t j) {
        const Region& r = *regs[static_cast<size_t>(j / 2)];
        const int c = static_cast<int>(j % 2);
        std::vector<uint8_t> out;
        out.reserve(static_cast<size_t>(r.words[c]) * kDdrWordBytes);
        pack_region(r, c, out);
        if (out.size() != size_t{r.words[c]} * kDdrWordBytes) fail("pack_trunk_image: " + r.name + " packed to an unexpected size");
        std::memcpy(img.ch[c].data() + size_t{r.word_addr} * kDdrWordBytes, out.data(), out.size());
    };
    const int64_t nj = static_cast<int64_t>(regs.size()) * 2;
    if (pool)
        pool->parallel_for(nj, [&](int64_t b, int64_t e, int) {
            for (int64_t j = b; j < e; ++j) one(j);
        });
    else
        for (int64_t j = 0; j < nj; ++j) one(j);
    hash_pieces(img, pool);
    img.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return img;
}

}  // namespace tritfabric::fpga
