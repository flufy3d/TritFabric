// TritFabric — WP-3.1a/b FPGA 1768 accelerator backend. See tritfabric/fpga1768_backend.hpp.
#include "tritfabric/fpga1768_backend.hpp"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "tritfabric/config.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::fpga {

namespace {

constexpr int kE = cfg::N_EMBD;
constexpr int kTopK = cfg::N_EXPERTS_USED;
constexpr size_t kPairWordBytes = 2 * size_t{kDdrWordBytes};  // one word on each channel

std::string err_text(const RingResult& r) {
    char b[160];
    std::snprintf(b, sizeof(b), "err_flags 0x%08X (first failing seq %u)", r.err_flags, r.first_err_seq);
    return b;
}

uint64_t desc_ddr_words(const TfFpgaDesc& d) { return core_stream_words(d, 0) + core_stream_words(d, 1); }

// Positioned reader of one image file (buffered: a second run hits the OS page cache). One reader per
// pool thread: the I/O manager serializes requests on one synchronous handle, not across handles.
class FileReader {
public:
    explicit FileReader(const std::filesystem::path& p) : path_(p.string()) {
        h_ = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) throw std::runtime_error("Fpga1768Backend: cannot open image " + path_);
    }
    ~FileReader() {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
    }
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;
    // n bytes at file offset `off` (never throws: callers run on pool threads)
    bool read_at(void* dst, size_t n, uint64_t off) noexcept {
        auto* d = static_cast<uint8_t*>(dst);
        while (n) {
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            const DWORD want = static_cast<DWORD>(std::min<size_t>(n, size_t{1} << 30));
            if (!ReadFile(h_, d, want, &got, &ov) || got == 0) return false;
            d += got;
            n -= got;
            off += got;
        }
        return true;
    }
    const std::string& path() const { return path_; }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    std::string path_;
};

}  // namespace

const char* dev_class_name(int c) {
    if (c == kDevClassMoe) return "moe";
    if (c >= 0 && c < kNumSplitClasses) return split_class_name(static_cast<SplitClass>(c));
    return "?";
}

Fpga1768Backend::Fpga1768Backend(FpgaTransport& t, const Fpga1768Options& opt) : t_(t), opt_(opt) {}

Fpga1768Backend::~Fpga1768Backend() { close(); }

void Fpga1768Backend::open() {
    if (!t_.is_open()) t_.open();
    if (opt_.validate_contract) {
        const Bar0Check c = check_bar0_contract(t_);
        if (!c.ok) throw std::runtime_error("Fpga1768Backend: BAR0 contract: " + c.error);
        tel_.last_temp_c = c.temp_c;
    }
    ring_.open(t_, opt_.ring);
    tp_.copies.reserve(256);
    moe_.copies.reserve(1024);
    tp_.cls.reserve(256);
    moe_.cls.reserve(256);
}

void Fpga1768Backend::close() noexcept {
    pool_ = nullptr;  // the engine (and its pool) may already be gone
    try {
        drain_inflight();
        if (tp_.active) wait();
        if (moe_.active) wait_moe_hot_experts();
    } catch (...) {
    }
    ring_.close();
}

namespace {
// WP-3.2: below this many staged / copied bytes per batch the work stays on the dispatching thread
// (every decode step); prefill chunks spread it over the engine's pool
constexpr size_t kParallelLinkBytes = size_t{1} << 20;
}  // namespace

void Fpga1768Backend::run_staging() {
    if (stage_jobs_.empty()) return;
    auto one = [](const StageJob& j) {
        if (j.raw) {
            for (int t = 0; t < j.nt; ++t) std::memcpy(j.dst + static_cast<size_t>(t) * j.act_row, j.x + t * j.ld, j.act_row);
            return;
        }
        // device wire format == the host kernels' own quantization (bit-identical products)
        kern::quantize_acts(j.type, j.x, j.ld, j.K, j.nt, j.dst, nullptr);
    };
    if (pool_ && stage_bytes_ >= kParallelLinkBytes && stage_jobs_.size() > 1) {
        pool_->parallel_for(static_cast<int64_t>(stage_jobs_.size()), [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) one(stage_jobs_[static_cast<size_t>(i)]);
        });
    } else {
        for (const StageJob& j : stage_jobs_) one(j);
    }
    stage_jobs_.clear();
    stage_bytes_ = 0;
}

double Fpga1768Backend::sample_temp_c() {
    tel_.last_temp_c = t_.read_temp_c();
    return tel_.last_temp_c;
}

void Fpga1768Backend::bind_map(const DdrMap& map) {
    const std::string err = verify_ddr_map(map);
    if (!err.empty()) throw std::invalid_argument("Fpga1768Backend::bind_map: " + err);
    map_ = &map;
    by_name_.clear();
    for (const Region& r : map.regions)
        if (r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) by_name_[r.name] = &r;
}

int Fpga1768Backend::device_matrices() const {
    int n = 0;
    for (const Region* r : by_id_) n += r != nullptr;
    return n;
}

// ---------------------------------------------------------------------------------------------
// Startup weight upload (live packing)
// ---------------------------------------------------------------------------------------------

UploadReport Fpga1768Backend::upload_model_weights(const Qwen4Weights& w, const DdrMap& map, ThreadPool* pool) {
    drain_inflight();  // WP-3.3: the staging chunks overlap the arena of outstanding tickets
    bind_map(map);
    if (!ring_.is_open()) throw std::logic_error("Fpga1768Backend::upload_model_weights: open() first");
    if (ring_.n_chunks() < 3) throw std::invalid_argument("Fpga1768Backend: the upload needs >= 3 pinned chunks");
    UploadReport rep;
    rep.source = "pack";
    rep.map_hash = map.hash;
    rep.temp_c_before = sample_temp_c();
    // the DDR4 contents stop matching any map until this load is verified
    t_.write32(reg::kMapHashLo, 0);
    t_.write32(reg::kMapHashHi, 0);
    const int64_t t_start = qpc_now();

    // ---- segments: header + trunk / lm_head regions + expert slots (ascending word address)
    struct Seg {
        uint32_t addr = 0, words = 0;
        const Region* r = nullptr;  // region, or
        int32_t slot = -1;          // expert slot
    };
    std::vector<Seg> segs;
    for (const Region& r : map.regions) {
        if (r.kind != RegionKind::Header && r.kind != RegionKind::Trunk && r.kind != RegionKind::LmHead) continue;
        segs.push_back(Seg{r.word_addr, std::max(r.words[0], r.words[1]), &r, -1});
        rep.payload_bytes += (uint64_t{r.words[0]} + r.words[1]) * kDdrWordBytes;
    }
    for (uint32_t s = 0; s < map.n_slots; ++s) {
        segs.push_back(Seg{map.expert_base + s * kExpSlotWordsPerCh, kExpSlotWordsPerCh, nullptr, static_cast<int32_t>(s)});
        rep.payload_bytes += 2ull * kExpSlotWordsPerCh * kDdrWordBytes;
    }
    std::sort(segs.begin(), segs.end(), [](const Seg& a, const Seg& b) { return a.addr < b.addr; });

    // ---- staging: two banks of whole chunks; one bank streams while the host fills the other
    const uint32_t h = (ring_.n_chunks() - 1) / 2;
    const uint32_t bank_first[2] = {1, 1 + h};
    RingTicket bank_tk[2];
    bool bank_busy[2] = {false, false};
    int bank = 0;
    uint32_t ci = 0;   // chunk index within the bank
    size_t off = 0;    // byte cursor within the chunk
    struct Sample {
        uint32_t addr, n;
        uint64_t h0, h1;
    };
    std::vector<Sample> samples;
    uint64_t piece = 0;
    const uint64_t db0 = ring_.total_doorbells();

    auto finish_bank = [&](int b) {
        if (!bank_busy[b]) return;
        const RingResult r = ring_.wait(bank_tk[b]);
        bank_busy[b] = false;
        tel_.total_fpga_cycles += r.cycles;
        if (r.err_flags) throw std::runtime_error("Fpga1768Backend: weight upload H2D failed: " + err_text(r));
    };
    auto switch_bank = [&] {
        if (ring_.pending()) {
            bank_tk[bank] = ring_.doorbell();
            bank_busy[bank] = true;
        }
        bank ^= 1;
        finish_bank(bank);
        ci = 0;
        off = 0;
    };
    auto stream = [&](uint32_t addr, uint32_t W, const std::vector<uint8_t>& d0, const std::vector<uint8_t>& d1, bool force_sample) {
        const uint64_t n0 = d0.size() / kDdrWordBytes, n1 = d1.size() / kDdrWordBytes;
        uint32_t done = 0;
        while (done < W) {
            const uint32_t want_min = std::min<uint32_t>(W - done, 64);
            if (ring_.free_entries() == 0) switch_bank();
            if (kChunkBytes - off < want_min * kPairWordBytes) {
                ++ci;
                off = 0;
                if (ci >= h) switch_bank();
            }
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(W - done, (kChunkBytes - off) / kPairWordBytes));
            const FpgaRing::Buf c = ring_.chunk(bank_first[bank] + ci);
            uint8_t* p0 = c.va + off;
            uint8_t* p1 = p0 + size_t{n} * kDdrWordBytes;
            auto put = [&](uint8_t* dst, const std::vector<uint8_t>& src, uint64_t avail) {
                const uint64_t have = done < avail ? std::min<uint64_t>(n, avail - done) : 0;
                if (have) std::memcpy(dst, src.data() + size_t{done} * kDdrWordBytes, static_cast<size_t>(have) * kDdrWordBytes);
                if (have < n) std::memset(dst + have * kDdrWordBytes, 0, static_cast<size_t>(n - have) * kDdrWordBytes);
            };
            put(p0, d0, n0);
            put(p1, d1, n1);
            TfFpgaDesc d{};
            d.op = kOpDmaH2dDdr;
            d.ch0_word_addr = d.ch1_word_addr = addr + done;
            d.ch0_word_count = d.ch1_word_count = n;
            d.host_act_bus_addr = c.bus + off;
            ring_.enqueue(d);
            ++rep.descriptors;
            rep.ddr_bytes += size_t{n} * kPairWordBytes;
            if (force_sample || (opt_.verify_every && piece % opt_.verify_every == 0))
                samples.push_back(Sample{addr + done, n, fnv1a64(p0, size_t{n} * kDdrWordBytes), fnv1a64(p1, size_t{n} * kDdrWordBytes)});
            ++piece;
            off += size_t{n} * kPairWordBytes;
            off = (off + 63) & ~size_t{63};
            done += n;
        }
    };

    // ---- pack (parallel, batches of segments) and stream
    constexpr size_t kBatchSegs = 48;
    std::vector<std::vector<uint8_t>> packed(kBatchSegs * 2);
    for (size_t s0 = 0; s0 < segs.size(); s0 += kBatchSegs) {
        const size_t s1 = std::min(segs.size(), s0 + kBatchSegs);
        const int64_t tp0 = qpc_now();
        auto pack_one = [&](int64_t i) {
            const Seg& sg = segs[s0 + static_cast<size_t>(i / 2)];
            const int ch = static_cast<int>(i % 2);
            std::vector<uint8_t>& out = packed[static_cast<size_t>(i)];
            out.clear();
            if (sg.r)
                pack_region(*sg.r, ch, out);
            else
                pack_slot(w, map, static_cast<uint32_t>(sg.slot), ch, out);
        };
        const int64_t n_jobs = static_cast<int64_t>(s1 - s0) * 2;
        if (pool)
            pool->parallel_for(n_jobs, [&](int64_t b, int64_t e, int) {
                for (int64_t i = b; i < e; ++i) pack_one(i);
            });
        else
            for (int64_t i = 0; i < n_jobs; ++i) pack_one(i);
        rep.pack_seconds += qpc_us(qpc_now() - tp0) * 1e-6;
        for (size_t s = s0; s < s1; ++s) {
            const Seg& sg = segs[s];
            const bool hdr = sg.r && sg.r->kind == RegionKind::Header;
            stream(sg.addr, sg.words, packed[2 * (s - s0)], packed[2 * (s - s0) + 1], hdr || s + 1 == segs.size());
        }
    }
    if (ring_.pending()) {
        bank_tk[bank] = ring_.doorbell();
        bank_busy[bank] = true;
    }
    finish_bank(0);
    finish_bank(1);
    rep.seconds = qpc_us(qpc_now() - t_start) * 1e-6;
    rep.gbps = static_cast<double>(rep.ddr_bytes) / std::max(rep.seconds, 1e-9) / 1e9;

    // ---- read-back verification (OP_DMA_D2H_DDR into staging chunk 1)
    const int64_t tv = qpc_now();
    const FpgaRing::Buf rb = ring_.chunk(1);
    for (const Sample& s : samples) {
        TfFpgaDesc d{};
        d.op = kOpDmaD2hDdr;
        d.ch0_word_addr = d.ch1_word_addr = s.addr;
        d.ch0_word_count = d.ch1_word_count = s.n;
        d.host_out_bus_addr = rb.bus;
        const RingResult r = ring_.run1(d);
        if (r.err_flags) throw std::runtime_error("Fpga1768Backend: upload read-back D2H failed: " + err_text(r));
        const uint64_t h0 = fnv1a64(rb.va, size_t{s.n} * kDdrWordBytes);
        const uint64_t h1 = fnv1a64(rb.va + size_t{s.n} * kDdrWordBytes, size_t{s.n} * kDdrWordBytes);
        rep.mismatches += (h0 != s.h0) + (h1 != s.h1);
        ++rep.verified_pieces;
        rep.verified_bytes += size_t{s.n} * kPairWordBytes;
    }
    rep.verify_seconds = qpc_us(qpc_now() - tv) * 1e-6;
    rep.doorbells = ring_.total_doorbells() - db0;
    tel_.total_doorbells += rep.doorbells;
    rep.temp_c_after = sample_temp_c();
    if (rep.mismatches) throw std::runtime_error("Fpga1768Backend: upload read-back mismatch in " + std::to_string(rep.mismatches) + " channel pieces");
    t_.write32(reg::kMapHashLo, static_cast<uint32_t>(map.hash));
    t_.write32(reg::kMapHashHi, static_cast<uint32_t>(map.hash >> 32));
    return rep;
}

// ---------------------------------------------------------------------------------------------
// WP-3.1b pre-packed images
// ---------------------------------------------------------------------------------------------

uint64_t Fpga1768Backend::verify_pieces(const std::vector<uint64_t>& hash0, const std::vector<uint64_t>& hash1, uint64_t total_words,
                                        const std::vector<uint64_t>& pieces, ThreadPool* pool, UploadReport* rep) {
    if (ring_.n_chunks() < 2) throw std::invalid_argument("Fpga1768Backend: the read-back needs >= 2 pinned chunks");
    const uint32_t per = ring_.n_chunks() - 1;  // staging chunks 1 .. n-1
    const std::vector<uint64_t>* hashes[2] = {&hash0, &hash1};
    auto piece_words = [&](uint64_t k) -> uint64_t {
        const uint64_t b = k * kImagePieceWords;
        return b >= total_words ? 0 : std::min<uint64_t>(kImagePieceWords, total_words - b);
    };
    std::vector<uint8_t> bad(2 * size_t{per});
    uint64_t mism = 0;
    for (size_t p0 = 0; p0 < pieces.size(); p0 += per) {
        const uint32_t nb = static_cast<uint32_t>(std::min<size_t>(per, pieces.size() - p0));
        for (uint32_t i = 0; i < nb; ++i) {
            const uint64_t k = pieces[p0 + i];
            const uint64_t n = piece_words(k);
            TfFpgaDesc d{};
            d.op = kOpDmaD2hDdr;
            d.ch0_word_addr = d.ch1_word_addr = static_cast<uint32_t>(k * kImagePieceWords);
            d.ch0_word_count = d.ch1_word_count = static_cast<uint32_t>(n);
            d.host_out_bus_addr = ring_.chunk(1 + i).bus;
            ring_.enqueue(d);
        }
        const RingResult r = ring_.wait(ring_.doorbell());
        if (r.err_flags) throw std::runtime_error("Fpga1768Backend: DDR4 read-back D2H failed: " + err_text(r));
        const int64_t th = qpc_now();
        auto check = [&](int64_t j) {
            const uint32_t i = static_cast<uint32_t>(j / 2);
            const int c = static_cast<int>(j % 2);
            const uint64_t k = pieces[p0 + i];
            const uint64_t n = piece_words(k);
            const uint8_t* src = ring_.chunk(1 + i).va + (c ? n * kDdrWordBytes : 0);
            bad[static_cast<size_t>(j)] = k >= hashes[c]->size() || xxh64(src, static_cast<size_t>(n * kDdrWordBytes)) != (*hashes[c])[k];
        };
        const int64_t nj = 2 * int64_t{nb};
        if (pool)
            pool->parallel_for(nj, [&](int64_t b, int64_t e, int) {
                for (int64_t j = b; j < e; ++j) check(j);
            });
        else
            for (int64_t j = 0; j < nj; ++j) check(j);
        if (rep) rep->hash_seconds += qpc_us(qpc_now() - th) * 1e-6;
        for (int64_t j = 0; j < nj; ++j) mism += bad[static_cast<size_t>(j)];
        if (rep) {
            rep->verified_pieces += nb;
            for (uint32_t i = 0; i < nb; ++i) rep->verified_bytes += piece_words(pieces[p0 + i]) * kPairWordBytes;
        }
    }
    return mism;
}

static std::vector<uint64_t> sample_pieces(uint64_t np, uint32_t every) {
    std::vector<uint64_t> s;
    for (uint64_t k = 0; k < np; ++k)
        if (k == 0 || k + 1 == np || (every && k % every == 0)) s.push_back(k);
    return s;
}

UploadReport Fpga1768Backend::upload_images(const std::filesystem::path& dir, const ImageManifest& man, const DdrMap& map, ThreadPool* pool) {
    drain_inflight();  // WP-3.3: the staging chunks overlap the arena of outstanding tickets
    if (man.sig.map_hash != map.hash) throw std::invalid_argument("Fpga1768Backend::upload_images: manifest map hash != map");
    if (man.ch[0].words != map.used_words[0] || man.ch[1].words != map.used_words[1])
        throw std::invalid_argument("Fpga1768Backend::upload_images: image length != map used_words");
    bind_map(map);
    if (!ring_.is_open()) throw std::logic_error("Fpga1768Backend::upload_images: open() first");
    if (ring_.n_chunks() < 3) throw std::invalid_argument("Fpga1768Backend: the upload needs >= 3 pinned chunks");
    UploadReport rep;
    rep.source = "images";
    rep.map_hash = map.hash;
    rep.payload_bytes = (map.payload_words[0] + map.payload_words[1]) * kDdrWordBytes;
    rep.temp_c_before = sample_temp_c();
    t_.write32(reg::kMapHashLo, 0);
    t_.write32(reg::kMapHashHi, 0);
    const int64_t t_start = qpc_now();
    // per-thread readers: every staging bank reads (and XXH64-checks) its pieces in parallel
    const int nth = pool ? pool->n_threads() : 1;
    std::vector<std::unique_ptr<FileReader>> rd(static_cast<size_t>(2 * nth));
    for (int t = 0; t < nth; ++t)
        for (int c = 0; c < 2; ++c) rd[static_cast<size_t>(2 * t + c)] = std::make_unique<FileReader>(dir / man.ch[c].file);
    const uint64_t np = man.n_pieces();
    const uint32_t h = (ring_.n_chunks() - 1) / 2;
    const uint32_t bank_first[2] = {1, 1 + h};
    RingTicket bank_tk[2];
    bool bank_busy[2] = {false, false};
    auto finish_bank = [&](int b) {
        if (!bank_busy[b]) return;
        const RingResult r = ring_.wait(bank_tk[b]);
        bank_busy[b] = false;
        tel_.total_fpga_cycles += r.cycles;
        if (r.err_flags) throw std::runtime_error("Fpga1768Backend: image upload H2D failed: " + err_text(r));
    };
    const uint64_t db0 = ring_.total_doorbells();
    std::vector<uint8_t> bad(2 * size_t{h}), short_read(2 * size_t{h});
    // parallel reads while the OS file cache serves them; a disk-bound first bank (< 1.5 GB/s, e.g. a
    // cold image on a hard disk, where 2 x nth concurrent offsets thrash the heads) switches to large
    // sequential reads per file (all Ch0 halves of a bank, then all Ch1 halves) + parallel hashing
    bool parallel = pool != nullptr;
    int bank = 0;
    for (uint64_t k0 = 0; k0 < np; k0 += h) {
        finish_bank(bank);  // its previous DMA must be done before the chunks are refilled
        const uint32_t nk = static_cast<uint32_t>(std::min<uint64_t>(h, np - k0));
        const int64_t tr = qpc_now();
        auto half = [&](int64_t j, uint8_t*& dst, uint64_t& off) {
            const uint32_t i = static_cast<uint32_t>(j / 2);
            const uint64_t n = man.piece_word_count(k0 + i);
            dst = ring_.chunk(bank_first[bank] + i).va + (j % 2 ? n * kDdrWordBytes : 0);
            off = (k0 + i) * uint64_t{man.piece_words} * kDdrWordBytes;
            return static_cast<size_t>(n * kDdrWordBytes);
        };
        auto check = [&](int64_t j) {
            uint8_t* dst = nullptr;
            uint64_t off = 0;
            const size_t len = half(j, dst, off);
            bad[static_cast<size_t>(j)] = short_read[static_cast<size_t>(j)] || xxh64(dst, len) != man.ch[j % 2].pieces[k0 + static_cast<uint64_t>(j / 2)];
        };
        const int64_t nj = 2 * int64_t{nk};
        uint64_t bank_bytes = 0;
        for (int64_t j = 0; j < nj; ++j) {
            uint8_t* dst = nullptr;
            uint64_t off = 0;
            bank_bytes += half(j, dst, off);
        }
        if (parallel) {  // read + XXH64 of every half on the pool (the hash runs on the bytes just read)
            pool->parallel_for(nj, [&](int64_t b, int64_t e, int tid) {
                for (int64_t j = b; j < e; ++j) {
                    uint8_t* dst = nullptr;
                    uint64_t off = 0;
                    const size_t len = half(j, dst, off);
                    short_read[static_cast<size_t>(j)] = !rd[static_cast<size_t>(2 * tid + j % 2)]->read_at(dst, len, off);
                    check(j);
                }
            });
            const double s = qpc_us(qpc_now() - tr) * 1e-6;
            rep.read_seconds += s;  // reads incl. the fused XXH64 checks
            if (k0 == 0 && static_cast<double>(bank_bytes) / std::max(s, 1e-9) < 1.5e9) parallel = false;
        } else {
            for (int c = 0; c < 2; ++c)
                for (int64_t j = c; j < nj; j += 2) {
                    uint8_t* dst = nullptr;
                    uint64_t off = 0;
                    const size_t len = half(j, dst, off);
                    short_read[static_cast<size_t>(j)] = !rd[static_cast<size_t>(c)]->read_at(dst, len, off);
                }
            const int64_t th = qpc_now();
            rep.read_seconds += qpc_us(th - tr) * 1e-6;
            if (pool)
                pool->parallel_for(nj, [&](int64_t b, int64_t e, int) {
                    for (int64_t j = b; j < e; ++j) check(j);
                });
            else
                for (int64_t j = 0; j < nj; ++j) check(j);
            rep.hash_seconds += qpc_us(qpc_now() - th) * 1e-6;
        }
        for (int64_t j = 0; j < nj; ++j)
            if (short_read[static_cast<size_t>(j)])
                throw std::runtime_error("Fpga1768Backend: short read from image " + rd[static_cast<size_t>(j % 2)]->path() + " (GetLastError " +
                                         std::to_string(GetLastError()) + ")");
        for (int64_t j = 0; j < nj; ++j)
            if (bad[static_cast<size_t>(j)])
                throw std::runtime_error("Fpga1768Backend: image piece " + std::to_string(k0 + static_cast<uint64_t>(j / 2)) + " of " +
                                         man.ch[j % 2].file + " does not match its manifest XXH64 (corrupt image: re-run fpga_pack_weights --out-dir)");
        for (uint32_t i = 0; i < nk; ++i) {
            const uint64_t n = man.piece_word_count(k0 + i);
            const FpgaRing::Buf c = ring_.chunk(bank_first[bank] + i);
            TfFpgaDesc d{};
            d.op = kOpDmaH2dDdr;
            d.ch0_word_addr = d.ch1_word_addr = static_cast<uint32_t>((k0 + i) * man.piece_words);
            d.ch0_word_count = d.ch1_word_count = static_cast<uint32_t>(n);
            d.host_act_bus_addr = c.bus;
            ring_.enqueue(d);
            ++rep.descriptors;
            rep.ddr_bytes += n * kPairWordBytes;
        }
        bank_tk[bank] = ring_.doorbell();
        bank_busy[bank] = true;
        bank ^= 1;
    }
    finish_bank(0);
    finish_bank(1);
    rep.seconds = qpc_us(qpc_now() - t_start) * 1e-6;
    rep.gbps = static_cast<double>(rep.ddr_bytes) / std::max(rep.seconds, 1e-9) / 1e9;
    const int64_t tv = qpc_now();
    rep.mismatches = verify_pieces(man, sample_pieces(np, opt_.verify_every), pool, &rep);
    rep.verify_seconds = qpc_us(qpc_now() - tv) * 1e-6;
    rep.doorbells = ring_.total_doorbells() - db0;
    tel_.total_doorbells += rep.doorbells;
    rep.temp_c_after = sample_temp_c();
    if (rep.mismatches) throw std::runtime_error("Fpga1768Backend: image upload read-back mismatch in " + std::to_string(rep.mismatches) + " channel pieces");
    t_.write32(reg::kMapHashLo, static_cast<uint32_t>(map.hash));
    t_.write32(reg::kMapHashHi, static_cast<uint32_t>(map.hash >> 32));
    return rep;
}

bool Fpga1768Backend::resident_matches(const ImageManifest& man, const DdrMap& map, uint32_t every, UploadReport* rep, ThreadPool* pool) {
    drain_inflight();  // WP-3.3: the staging chunks overlap the arena of outstanding tickets
    if (!ring_.is_open()) throw std::logic_error("Fpga1768Backend::resident_matches: open() first");
    const uint64_t cur = (uint64_t{t_.read32(reg::kMapHashHi)} << 32) | t_.read32(reg::kMapHashLo);
    if (cur != map.hash || man.sig.map_hash != map.hash) return false;
    UploadReport r;
    r.source = "resident";
    r.map_hash = map.hash;
    r.payload_bytes = (map.payload_words[0] + map.payload_words[1]) * kDdrWordBytes;
    r.temp_c_before = sample_temp_c();
    const int64_t t0 = qpc_now();
    r.mismatches = verify_pieces(man, sample_pieces(man.n_pieces(), every), pool, &r);
    r.verify_seconds = r.seconds = qpc_us(qpc_now() - t0) * 1e-6;
    r.temp_c_after = sample_temp_c();
    if (rep) *rep = r;
    if (r.mismatches) return false;
    bind_map(map);
    return true;
}

// ---------------------------------------------------------------------------------------------
// WP-3.2 (ADR 0007) phase-level DDR4 residency switch
// ---------------------------------------------------------------------------------------------

bool Fpga1768Backend::resident_trunk_matches(const DdrMap& map, const TrunkImage& img, uint32_t every, ThreadPool* pool) {
    drain_inflight();  // WP-3.3: the staging chunks overlap the arena of outstanding tickets
    if (!ring_.is_open()) throw std::logic_error("Fpga1768Backend::resident_trunk_matches: open() first");
    const uint64_t cur = (uint64_t{t_.read32(reg::kMapHashHi)} << 32) | t_.read32(reg::kMapHashLo);
    if (cur != map.hash || img.map_hash != map.hash || img.empty()) return false;
    UploadReport r;
    if (verify_pieces(img.pieces[0], img.pieces[1], img.n_words, sample_pieces(img.n_pieces(), every), pool, &r)) return false;
    bind_map(map);
    return true;
}

SwitchReport Fpga1768Backend::switch_map(const DdrMap& to, const TrunkImage& img, ThreadPool* pool) {
    if (!ring_.is_open()) throw std::logic_error("Fpga1768Backend::switch_map: open() first");
    if (ring_.n_chunks() < 3) throw std::invalid_argument("Fpga1768Backend: a phase switch needs >= 3 pinned chunks");
    drain_inflight();
    if (tp_.active) wait();
    if (moe_.active) wait_moe_hot_experts();
    if (!map_) throw std::logic_error("Fpga1768Backend::switch_map: no bound map");
    if (!same_expert_region(*map_, to))
        throw std::invalid_argument("Fpga1768Backend::switch_map: the target map does not share the bound map's expert region (plan_phase_maps)");
    if (img.map_hash != to.hash) throw std::invalid_argument("Fpga1768Backend::switch_map: trunk image of another map");
    if (img.n_words < to.trunk_end || img.n_words > to.used_words[0] || img.ch[0].size() != img.n_words * kDdrWordBytes ||
        img.ch[1].size() != img.n_words * kDdrWordBytes || img.pieces[0].size() != img.n_pieces() || img.pieces[1].size() != img.n_pieces())
        throw std::invalid_argument("Fpga1768Backend::switch_map: the trunk image does not cover the target map's trunk words");
    // words past the expert base may only be the shared expert slots' own bytes (whole decode-image pieces)
    if (img.n_words > to.expert_base && img.n_words - to.expert_base >= kImagePieceWords)
        throw std::invalid_argument("Fpga1768Backend::switch_map: the trunk image reaches more than one piece into the expert region");
    const std::string err = verify_ddr_map(to);
    if (!err.empty()) throw std::invalid_argument("Fpga1768Backend::switch_map: " + err);
    SwitchReport rep;
    rep.from_hash = map_->hash;
    rep.to_hash = to.hash;
    const int64_t t_start = qpc_now();
    // from here until the verified MAP_HASH write the DDR4 contents match no map; no stale device region survives
    t_.write32(reg::kMapHashLo, 0);
    t_.write32(reg::kMapHashHi, 0);
    std::fill(by_id_.begin(), by_id_.end(), nullptr);
    map_ = nullptr;
    by_name_.clear();

    const uint64_t np = img.n_pieces();
    const uint32_t h = (ring_.n_chunks() - 1) / 2;
    const uint32_t bank_first[2] = {1, 1 + h};
    RingTicket bank_tk[2];
    bool bank_busy[2] = {false, false};
    auto finish_bank = [&](int b) {
        if (!bank_busy[b]) return;
        const RingResult r = ring_.wait(bank_tk[b]);
        bank_busy[b] = false;
        tel_.total_fpga_cycles += r.cycles;
        if (r.err_flags) throw std::runtime_error("Fpga1768Backend: phase switch H2D failed: " + err_text(r));
    };
    const uint64_t db0 = ring_.total_doorbells();
    int bank = 0;
    for (uint64_t k0 = 0; k0 < np; k0 += h) {
        finish_bank(bank);  // its previous DMA must be done before its chunks are refilled
        const uint32_t nk = static_cast<uint32_t>(std::min<uint64_t>(h, np - k0));
        auto fill = [&](int64_t j) {  // half j: channel j % 2 of piece k0 + j / 2
            const uint32_t i = static_cast<uint32_t>(j / 2);
            const int c = static_cast<int>(j % 2);
            const uint64_t k = k0 + i;
            const uint64_t n = img.piece_word_count(k);
            uint8_t* dst = ring_.chunk(bank_first[bank] + i).va + (c ? n * kDdrWordBytes : 0);
            std::memcpy(dst, img.ch[c].data() + k * kImagePieceBytes, static_cast<size_t>(n * kDdrWordBytes));
        };
        const int64_t nj = 2 * int64_t{nk};
        if (pool)
            pool->parallel_for(nj, [&](int64_t b, int64_t e, int) {
                for (int64_t j = b; j < e; ++j) fill(j);
            });
        else
            for (int64_t j = 0; j < nj; ++j) fill(j);
        for (uint32_t i = 0; i < nk; ++i) {
            const uint64_t n = img.piece_word_count(k0 + i);
            TfFpgaDesc d{};
            d.op = kOpDmaH2dDdr;
            d.ch0_word_addr = d.ch1_word_addr = static_cast<uint32_t>((k0 + i) * kImagePieceWords);
            d.ch0_word_count = d.ch1_word_count = static_cast<uint32_t>(n);
            d.host_act_bus_addr = ring_.chunk(bank_first[bank] + i).bus;
            ring_.enqueue(d);
            ++rep.descriptors;
            rep.bytes += n * kPairWordBytes;
        }
        bank_tk[bank] = ring_.doorbell();
        bank_busy[bank] = true;
        bank ^= 1;
    }
    finish_bank(0);
    finish_bank(1);
    const int64_t t_dma = qpc_now();
    rep.dma_seconds = qpc_us(t_dma - t_start) * 1e-6;
    rep.gbps = static_cast<double>(rep.bytes) / std::max(rep.dma_seconds, 1e-9) / 1e9;
    UploadReport vr;
    rep.mismatches = verify_pieces(img.pieces[0], img.pieces[1], img.n_words, sample_pieces(np, opt_.verify_every), pool, &vr);
    rep.verified_pieces = vr.verified_pieces;
    rep.verified_bytes = vr.verified_bytes;
    rep.verify_seconds = qpc_us(qpc_now() - t_dma) * 1e-6;
    rep.doorbells = ring_.total_doorbells() - db0;
    tel_.total_doorbells += rep.doorbells;
    if (rep.mismatches)
        throw std::runtime_error("Fpga1768Backend: phase switch read-back mismatch in " + std::to_string(rep.mismatches) +
                                 " channel pieces (MAP_HASH left 0)");
    t_.write32(reg::kMapHashLo, static_cast<uint32_t>(to.hash));
    t_.write32(reg::kMapHashHi, static_cast<uint32_t>(to.hash >> 32));
    bind_map(to);
    rep.seconds = qpc_us(qpc_now() - t_start) * 1e-6;
    rep.temp_c = sample_temp_c();
    return rep;
}

// ---------------------------------------------------------------------------------------------
// Row planning (engine construction)
// ---------------------------------------------------------------------------------------------

accel::RowSplit Fpga1768Backend::plan_rows(const char* nm, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) {
    if (matrix_id < 0) throw std::invalid_argument("Fpga1768Backend::plan_rows: bad matrix id");
    if (by_id_.size() <= static_cast<size_t>(matrix_id)) {
        by_id_.resize(static_cast<size_t>(matrix_id) + 1, nullptr);
        cls_by_id_.resize(static_cast<size_t>(matrix_id) + 1, 0);
    }
    const accel::RowSplit host_all{0, n_rows, n_rows, n_rows};
    if (!map_ || !opt_.trunk_tp) return host_all;
    const auto it = by_name_.find(nm);
    if (it == by_name_.end()) return host_all;  // shared expert (and anything else the map keeps on the host)
    const Region& r = *it->second;
    if (r.M != n_rows || r.K != n_in || r.type != type)
        throw std::invalid_argument(std::string("Fpga1768Backend::plan_rows: ") + nm + " does not match the DDR4 map region");
    if (r.split.ch_rows[0] != r.split.ch_rows[1] || r.split.dev_end != n_rows)
        throw std::invalid_argument(std::string("Fpga1768Backend::plan_rows: ") + nm + " channel stripes are not lockstep");
    const ActFmt af = pack_fmt_act(r.fmt);
    if (act_row_bytes(af, n_in) != kern::act_row_bytes(type, n_in))
        throw std::invalid_argument(std::string("Fpga1768Backend::plan_rows: ") + nm + " host activation format != device wire format");
    by_id_[static_cast<size_t>(matrix_id)] = &r;
    cls_by_id_[static_cast<size_t>(matrix_id)] = static_cast<uint8_t>(split_class_of(r.name, r.type, r.kind == RegionKind::LmHead));
    return accel::RowSplit{r.split.host_begin, r.split.host_end, r.split.dev_begin, r.split.dev_end};
}

// ---------------------------------------------------------------------------------------------
// Batches
// ---------------------------------------------------------------------------------------------

void Fpga1768Backend::attribute_link(int64_t ticks) {
    if (prof_) prof_->acc_link_ticks[static_cast<int>(prof_->cur)] += ticks;
}

void Fpga1768Backend::enqueue(const TfFpgaDesc& d, int cls, size_t act_bytes, const RefHint* hint) {
    ring_.enqueue(d, hint);
    cur_->cls.push_back(static_cast<uint8_t>(cls));
    const uint64_t dw = desc_ddr_words(d);
    tel_.ddr_words += dw;
    tel_.cls[cls].descriptors += 1;
    tel_.cls[cls].ddr_words += dw;
    tel_.act_bytes += act_bytes;
    tel_.ctrl_bytes += kDescBytes + sizeof(TfFpgaStatus);
    if (prof_) {
        const int b = static_cast<int>(prof_->cur);
        prof_->acc_descs[b] += 1;
        prof_->acc_ddr_bytes[b] += dw * kDdrWordBytes;
        prof_->acc_pcie_bytes[b] += act_bytes;
    }
}

RingTicket Fpga1768Backend::doorbell_timed(bool overlapped) {
    const int64_t t0 = qpc_now();
    const RingTicket tk = ring_.doorbell();
    const int64_t dt = qpc_now() - t0;
    if (overlapped) {
        tel_.doorbell_overlap_us += qpc_us(dt);  // the other host threads compute meanwhile
    } else {
        tel_.doorbell_us += qpc_us(dt);
        attribute_link(dt);
    }
    if (prof_ && tk.count) prof_->acc_doorbells[static_cast<int>(prof_->cur)] += 1;
    return tk;
}

bool Fpga1768Backend::reserve(size_t act_bytes, size_t out_bytes, FpgaRing::Buf& a, FpgaRing::Buf& o) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (ring_.free_entries() > 0) {
            a = act_bytes ? ring_.arena_alloc(act_bytes + 64) : FpgaRing::Buf{};  // act_bytes 0: output only
            o = (a || !act_bytes) ? ring_.arena_alloc(out_bytes) : FpgaRing::Buf{};
            if ((a || !act_bytes) && o) return true;
        }
        if (attempt == 0) {  // arena or ring exhausted: finish what is queued, then retry from an empty arena
            run_staging();   // the queued descriptors' activations must be in pinned memory first
            flush(*cur_);    // (completes every older ticket too)
            ++tel_.flushes;
            staged_.clear();  // the arena was reset
            begin_batch(*cur_);
        }
    }
    return false;
}

void Fpga1768Backend::flush(Pending& p) {
    const RingTicket tk = doorbell_timed();
    finish(p, tk);
}

void Fpga1768Backend::finish(Pending& p, const RingTicket& tk) {
    drain_inflight();  // WP-3.3: older detached batches first (the device completes in submission order)
    complete(p, tk);
    ring_.arena_reset();  // nothing is live any more
}

void Fpga1768Backend::begin_batch(Pending& p) {
    p.arena_start = ring_.arena_mark();
    if (inflight_.empty()) ring_.arena_fence(p.arena_start);  // else the oldest ticket keeps the fence
}

void Fpga1768Backend::drain_inflight() {
    while (!inflight_.empty()) {
        Pending& p = inflight_.front();
        complete(p, p.tk);
        inflight_.pop_front();
        // the fence follows the oldest live batch: the next ticket, else the batch being built, else none
        if (!inflight_.empty())
            ring_.arena_fence(inflight_.front().arena_start);
        else if (tp_.active)
            ring_.arena_fence(tp_.arena_start);
        else if (moe_.active)
            ring_.arena_fence(moe_.arena_start);
        else
            ring_.arena_reset();
    }
}

uint64_t Fpga1768Backend::take_ticket() {
    Pending* p = tp_.active ? &tp_ : moe_.active ? &moe_ : nullptr;
    if (!p) return 0;
    if (p->deferred) {  // nothing kicked it (no host rows to dispatch): ring now
        p->deferred = false;
        p->tk = doorbell_timed();
        p->t_ready = qpc_now();
    }
    p->id = ++ticket_seq_;
    inflight_.push_back(std::move(*p));
    ++tel_.tickets;
    tel_.max_inflight = std::max<uint64_t>(tel_.max_inflight, inflight_.size());
    inflight_.back().active = false;
    p->active = false;
    p->deferred = false;
    p->t_ready = 0;
    p->tk = RingTicket{};
    p->copies.clear();
    p->cls.clear();
    return inflight_.back().id;
}

void Fpga1768Backend::wait_ticket(uint64_t ticket) {
    while (!inflight_.empty() && inflight_.front().id <= ticket) {
        Pending& p = inflight_.front();
        complete(p, p.tk);
        inflight_.pop_front();
        if (!inflight_.empty())
            ring_.arena_fence(inflight_.front().arena_start);
        else if (tp_.active)
            ring_.arena_fence(tp_.arena_start);
        else if (moe_.active)
            ring_.arena_fence(moe_.arena_start);
        else
            ring_.arena_reset();
    }
}

void Fpga1768Backend::complete(Pending& p, const RingTicket& tk) {
    const int64_t t0 = qpc_now();
    const double host_half_us = p.t_ready ? qpc_us(t0 - p.t_ready) : 0.0;
    const RingResult r = ring_.wait(tk);
    const int64_t t1 = qpc_now();
    tel_.total_wait_us += r.wait_us;
    tel_.total_fpga_cycles += r.cycles;
    tel_.total_descriptors += tk.count;
    if (tk.count) {
        ++tel_.total_doorbells;
        // per-class device cycles; the ticket's host half and blocked wait go to its largest class
        uint64_t grp[kDevClasses] = {};
        const bool per_desc = ring_.config().status_per_desc;
        for (uint32_t i = 0; i < tk.count; ++i) {
            const int c = i < p.cls.size() ? p.cls[i] : kDevClassMoe;
            const uint64_t cyc = per_desc ? ring_.record_cycles(tk.first + i) : (i + 1 == tk.count ? r.cycles : 0);
            grp[c] += cyc;
            tel_.cls[c].cycles += cyc;
        }
        int dom = p.cls.empty() ? kDevClassMoe : p.cls.front();
        for (int c = 0; c < kDevClasses; ++c)
            if (grp[c] > grp[dom]) dom = c;
        tel_.cls[dom].groups += 1;
        tel_.cls[dom].host_us += host_half_us;
        tel_.cls[dom].wait_us += r.wait_us;
    }
    int bucket = -1;
    if (prof_) {
        bucket = static_cast<int>(prof_->cur);
        prof_->acc_wait_ticks[bucket] += t1 - t0;
        prof_->acc_cycles[bucket] += r.cycles;
    }
    p.cls.clear();
    p.t_ready = 0;
    if (r.err_flags) {
        p.copies.clear();
        throw std::runtime_error("Fpga1768Backend: device op failed: " + err_text(r));
    }
    uint64_t out_bytes = 0;
    for (const Copy& c : p.copies) out_bytes += static_cast<uint64_t>(c.n) * static_cast<uint64_t>(c.nt) * sizeof(float);
    auto copy_one = [](const Copy& c) {
        const int64_t sl = c.src_ld ? c.src_ld : c.n;
        if (c.nt == 1 || (c.ld == c.n && sl == c.n)) {
            std::memcpy(c.dst, c.src, static_cast<size_t>(c.n) * static_cast<size_t>(c.nt) * sizeof(float));
        } else {
            for (int t = 0; t < c.nt; ++t)
                std::memcpy(c.dst + t * c.ld, c.src + t * sl, static_cast<size_t>(c.n) * sizeof(float));
        }
    };
    if (pool_ && out_bytes >= kParallelLinkBytes && p.copies.size() > 1) {  // WP-3.2: prefill copy-out on the pool
        pool_->parallel_for(static_cast<int64_t>(p.copies.size()), [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) copy_one(p.copies[static_cast<size_t>(i)]);
        });
    } else {
        for (const Copy& c : p.copies) copy_one(c);
    }
    tel_.out_bytes += out_bytes;
    p.copies.clear();
    const int64_t t2 = qpc_now();
    tel_.copy_us += qpc_us(t2 - t1);
    if (bucket >= 0) {
        prof_->acc_link_ticks[bucket] += t2 - t1;
        prof_->acc_pcie_bytes[bucket] += out_bytes;
    }
    tel_.total_pcie_sync_us += qpc_us(t2 - t0);
}

// ---------------------------------------------------------------------------------------------
// Trunk / lm_head tensor parallelism
// ---------------------------------------------------------------------------------------------

void Fpga1768Backend::submit(const accel::MatmulDescriptor* descs, int n) {
    if (tp_.active) wait();
    if (moe_.active) wait_moe_hot_experts();
    const int64_t t0 = qpc_now();
    cur_ = &tp_;
    begin_batch(tp_);
    staged_.clear();
    stage_jobs_.clear();  // (only non-empty after an exception inside an earlier submit)
    stage_bytes_ = 0;
    for (int i = 0; i < n; ++i) {
        const accel::MatmulDescriptor& m = descs[i];
        const Region* rp = m.matrix_id >= 0 && static_cast<size_t>(m.matrix_id) < by_id_.size() ? by_id_[static_cast<size_t>(m.matrix_id)] : nullptr;
        if (!rp) throw std::logic_error("Fpga1768Backend::submit: matrix without a device region");
        const Region& r = *rp;
        const int cls = cls_by_id_[static_cast<size_t>(m.matrix_id)];
        if (m.row_begin != r.split.dev_begin || m.row_end != r.split.dev_end || m.k != r.K)
            throw std::logic_error("Fpga1768Backend::submit: descriptor slice != planned device rows of " + r.name);
        const ActFmt af = pack_fmt_act(r.fmt);
        const size_t act_row = act_row_bytes(af, r.K);
        const int64_t R = r.split.ch_rows[0];
        const uint16_t flags = r.fmt == PackFmt::BF16_FOR32 ? static_cast<uint16_t>(kFlFor32Dir) : uint16_t{0};
        // Full-logit lm_head (no FL_TOPK) above OUT_WORDS_CH rows / ch -> Q6_K row slices below.
        const bool row_split = r.op == kOpLmHeadQ6k && R > static_cast<int64_t>(kCoreOutWordsCh);
        if (row_split && (r.fmt != PackFmt::Q6_K || r.words[0] != r.words[1] || packed_words(r.fmt, r.K, R) != r.words[0]))
            throw std::logic_error("Fpga1768Backend::submit: " + r.name + " is not a lockstep Q6_K stripe (row slices)");
        uint32_t b_hw = core_max_batch(r.op, flags, row_split ? 0u : static_cast<uint32_t>(R), static_cast<uint32_t>(r.K));
        if (b_hw < 1) throw std::logic_error("Fpga1768Backend::submit: " + r.name + " exceeds the core's shape limits at B = 1");
        // WP-3.2: the K-quant engines take 4 tokens per weight pass (G4: cycles ~ ceil(B / 4)), so a batch of
        // 5..7 tokens would pay two passes; prefill batches stay at multiples of 4 (same per-token results)
        if ((r.op == kOpGemmQ4k || r.op == kOpGemmQ6k) && b_hw > 4) b_hw &= ~3u;
        // pinned output per descriptor: 2R floats / token, or one row slice (<= 2 x 32,768 floats in total)
        const size_t out_row = row_split ? 0 : static_cast<size_t>(2 * R) * sizeof(float);
        const size_t cap = ring_.arena_max_alloc() - 64;
        const int tpd = static_cast<int>(std::min<size_t>(b_hw, cap / std::max(act_row + 64, out_row)));
        if (tpd < 1) throw std::runtime_error("Fpga1768Backend::submit: one token of " + r.name + " exceeds a 4 MiB chunk");
        const int T = static_cast<int>(m.n);
        for (int t0 = 0; t0 < T; t0 += tpd) {
            const int nt = std::min(tpd, T - t0);
            // rows per channel per descriptor: all R, or a multiple of the 3-row Q6_K bundle with
            // nt * rows <= OUT_WORDS_CH (only the last slice may end inside a bundle)
            const int64_t rows_cap = row_split ? static_cast<int64_t>(kCoreOutWordsCh / static_cast<uint32_t>(nt) / kQ6kBundleRows * kQ6kBundleRows) : R;
            const bool sliced = rows_cap < R;
            const float* x = m.act + t0 * m.ld_act;
            // device wire format == the host kernels' own quantization (bit-identical products); the pinned
            // copy is deferred to run_staging() (one pass before the doorbell, on the pool for prefill chunks)
            auto stage = [&](uint8_t* dst) { kern::quantize_acts(m.type, x, m.ld_act, r.K, nt, dst, nullptr); };
            if (sliced) {
                act_scratch_.resize(act_row * static_cast<size_t>(nt) + 64);
                stage(act_scratch_.data());
            }
            const uint32_t bundle_words = sliced ? static_cast<uint32_t>(packed_words(r.fmt, r.K, kQ6kBundleRows)) : 0u;
            for (int64_t r0 = 0; r0 < R; r0 += rows_cap) {
                const int64_t rs = std::min(rows_cap, R - r0);
                const size_t out_bytes = static_cast<size_t>(2 * rs) * sizeof(float) * static_cast<size_t>(nt);
                // an activation of this group already staged in the same wire format is read again by the device
                uint64_t act_bus = 0;
                if (!sliced)
                    for (const Staged& sg : staged_)
                        if (sg.act == x && sg.ld == m.ld_act && sg.fmt == af && sg.K == r.K && sg.nt == nt) act_bus = sg.bus;
                FpgaRing::Buf a, o;
                if (act_bus) {
                    const uint64_t fl = tel_.flushes;
                    if (!reserve(0, out_bytes, a, o)) throw std::runtime_error("Fpga1768Backend::submit: pinned arena too small");
                    if (tel_.flushes != fl) act_bus = 0;  // a flush reset the arena: stage again
                }
                if (!act_bus) {
                    if (!reserve(act_row * static_cast<size_t>(nt), out_bytes, a, o))
                        throw std::runtime_error("Fpga1768Backend::submit: pinned arena too small");
                    if (sliced) {
                        std::memcpy(a.va, act_scratch_.data(), act_row * static_cast<size_t>(nt));
                    } else {
                        stage_jobs_.push_back(StageJob{a.va, x, m.ld_act, r.K, nt, m.type, false, act_row});
                        stage_bytes_ += act_row * static_cast<size_t>(nt);
                        staged_.push_back(Staged{x, m.ld_act, static_cast<uint8_t>(af), r.K, nt, a.bus});
                    }
                    act_bus = a.bus;
                } else {
                    ++tel_.act_reused;
                }
                TfFpgaDesc d{};
                d.op = r.op;
                d.act_fmt = af;
                d.flags = flags;
                d.batch_B = static_cast<uint16_t>(nt);
                d.rows_per_ch = static_cast<uint32_t>(rs);
                d.cols_K = static_cast<uint32_t>(r.K);
                if (sliced) {
                    const uint32_t woff = static_cast<uint32_t>(r0 / kQ6kBundleRows) * bundle_words;
                    d.ch0_word_addr = d.ch1_word_addr = r.word_addr + woff;
                    d.ch0_word_count = d.ch1_word_count = static_cast<uint32_t>(packed_words(r.fmt, r.K, rs));
                } else {
                    d.ch0_word_addr = d.ch1_word_addr = r.word_addr;
                    d.ch0_word_count = r.words[0];
                    d.ch1_word_count = r.words[1];
                }
                // LM_HEAD: vocab index of the slice's Ch0 row 0 (Top-K indices only; no output stride)
                d.aux32 = r.kind == RegionKind::LmHead ? static_cast<uint32_t>(r.split.dev_begin + r0) : 0u;
                d.host_act_bus_addr = act_bus;
                d.host_out_bus_addr = o.bus;
                RefHint hint;
                hint.n_total = m.n_total;
                hint.t_off = m.t_off + t0;
                hint.n_out_full = m.n_out_full;
                enqueue(d, cls, act_row * static_cast<size_t>(nt), &hint);
                // pinned token t = [Ch0 rows r0..r0+rs | Ch1 rows R+r0..R+r0+rs) of the device stripe
                float* dst = m.out + t0 * m.ld_out + m.row_begin;
                const float* src = reinterpret_cast<const float*>(o.va);
                if (sliced) {
                    tp_.copies.push_back(Copy{src, dst + r0, m.ld_out, rs, nt, 2 * rs});
                    tp_.copies.push_back(Copy{src + rs, dst + R + r0, m.ld_out, rs, nt, 2 * rs});
                } else {
                    tp_.copies.push_back(Copy{src, dst, m.ld_out, 2 * R, nt});
                }
                ++tel_.tp_descriptors;
            }
        }
    }
    run_staging();
    const int64_t t1 = qpc_now();
    tel_.stage_us += qpc_us(t1 - t0);
    attribute_link(t1 - t0);
    tp_.active = true;
    ++tel_.tp_groups;
    tel_.total_pcie_sync_us += qpc_us(t1 - t0);
    if (opt_.defer_doorbell) {  // ONE doorbell for the whole group: kick() from the host dispatch
        tp_.deferred = true;
        return;
    }
    tp_.tk = doorbell_timed();  // ONE doorbell for the whole group, before the host starts its half
    tp_.t_ready = qpc_now();
    tel_.total_pcie_sync_us += qpc_us(tp_.t_ready - t1);
}

void Fpga1768Backend::kick() {
    if (!tp_.active || !tp_.deferred) return;
    tp_.deferred = false;
    tp_.tk = doorbell_timed(true);
    tp_.t_ready = qpc_now();
}

void Fpga1768Backend::wait() {
    if (!tp_.active) return;
    if (tp_.deferred) {  // nothing kicked it (no host rows to dispatch): ring now, on the critical path
        tp_.deferred = false;
        tp_.tk = doorbell_timed();
        tp_.t_ready = qpc_now();
    }
    tp_.active = false;
    finish(tp_, tp_.tk);
}

// ---------------------------------------------------------------------------------------------
// Hit/Miss MoE co-execution
// ---------------------------------------------------------------------------------------------

int Fpga1768Backend::submit_moe_hot_experts(int layer, int T, const float* x, int64_t ldx, const int32_t* sel,
                                            uint8_t* on_dev, float* slot_out) {
    if (moe_.active) wait_moe_hot_experts();
    if (tp_.active) wait();
    if (!map_ || layer < 0 || layer >= cfg::N_LAYERS) throw std::logic_error("Fpga1768Backend::submit_moe_hot_experts: no map / bad layer");
    const int64_t t0 = qpc_now();
    cur_ = &moe_;
    begin_batch(moe_);
    stage_jobs_.clear();
    stage_bytes_ = 0;
    const auto& res = map_->resident[static_cast<size_t>(layer)];
    const int S = T * kTopK;
    // residency, then the WP-3.1b host share decided PER TOKEN from that token's own top-8 only: the
    // host takes the token's lowest-ranked resident experts while it holds fewer than K of its experts
    // (cold misses included), and the device keeps at least one. A token's host / device assignment is
    // therefore the same in a B = 1 step, a verify batch or a prefill chunk, so verify rows stay
    // bit-identical to B = 1 rows (host M3 numerics vs device DSP numerics never trade places).
    int n_dev = 0, n_res = 0;
    for (int t = 0; t < T; ++t) {
        uint8_t* od = on_dev + t * kTopK;
        const int32_t* st = sel + t * kTopK;
        int n_hot = 0, n_miss = 0;
        for (int k = 0; k < kTopK; ++k) {
            const int e = st[k];
            const bool valid = e >= 0 && e < cfg::N_EXPERTS;
            od[k] = static_cast<uint8_t>(valid && res[static_cast<size_t>(e)] >= 0);
            n_hot += od[k];
            n_miss += valid && !od[k];
        }
        n_res += n_hot;
        if (opt_.moe_host_share > 0) {
            int take = std::min(opt_.moe_host_share - n_miss, n_hot - 1);
            for (int k = kTopK - 1; k >= 0 && take > 0; --k)
                if (od[k]) {
                    od[k] = 0;
                    --take;
                }
        }
        for (int k = 0; k < kTopK; ++k) n_dev += od[k];
    }
    // device slots grouped by expert, token order inside an expert
    int32_t count[cfg::N_EXPERTS] = {};
    for (int s = 0; s < S; ++s)
        if (on_dev[s]) ++count[sel[s]];
    tel_.hot_expert_hits += static_cast<uint64_t>(n_dev);
    tel_.hot_expert_shared += static_cast<uint64_t>(n_res - n_dev);
    tel_.hot_expert_misses += static_cast<uint64_t>(S - n_res);
    ++tel_.moe_layers;
    if (n_dev == 0) {
        const int64_t dt = qpc_now() - t0;
        tel_.stage_us += qpc_us(dt);
        tel_.total_pcie_sync_us += qpc_us(dt);
        attribute_link(dt);
        return 0;
    }
    int32_t start[cfg::N_EXPERTS + 1];
    start[0] = 0;
    for (int e = 0; e < cfg::N_EXPERTS; ++e) start[e + 1] = start[e] + count[e];
    slot_list_.resize(static_cast<size_t>(n_dev));
    {
        int32_t fill[cfg::N_EXPERTS];
        std::memcpy(fill, start, sizeof(fill));
        for (int s = 0; s < S; ++s)
            if (on_dev[s]) slot_list_[static_cast<size_t>(fill[sel[s]]++)] = s;
    }
    const size_t row = size_t{kE} * sizeof(float);
    constexpr uint16_t kMoeFlags = static_cast<uint16_t>(kFlFwhtIn | kFlFusedFfn | kFlSlotLayout);
    // fused FFN: B * 1024 result words <= OUT_WORDS_CH and NT * 16 lines <= 256 -> B <= 32
    constexpr uint32_t kMoeMaxB = core_max_batch(kOpGemmPtq1, kMoeFlags, kE / 2, kE);
    static_assert(kMoeMaxB >= 1);
    auto make_desc = [&](int e, int nt, uint64_t act_bus, uint64_t out_bus) {
        const uint32_t slot = static_cast<uint32_t>(res[static_cast<size_t>(e)]);
        TfFpgaDesc d{};
        d.op = kOpGemmPtq1;
        d.act_fmt = kActF32;
        d.flags = kMoeFlags;
        d.batch_B = static_cast<uint16_t>(nt);
        d.aux16 = static_cast<uint16_t>((layer << 8) | e);
        d.rows_per_ch = kE / 2;
        d.cols_K = kE;
        d.ch0_word_addr = d.ch1_word_addr = map_->expert_base + slot * kExpSlotWordsPerCh;
        d.ch0_word_count = d.ch1_word_count = kExpSlotWordsPerCh;
        d.host_act_bus_addr = act_bus;
        d.host_out_bus_addr = out_bus;
        return d;
    };
    if (T == 1) {
        // one staged input row; every expert descriptor of the layer reads it (outputs back to back)
        FpgaRing::Buf a, o;
        if (!reserve(row, row * static_cast<size_t>(n_dev), a, o))
            throw std::runtime_error("Fpga1768Backend::submit_moe_hot_experts: pinned arena too small");
        std::memcpy(a.va, x, row);
        int j = 0;
        for (int e = 0; e < cfg::N_EXPERTS; ++e) {
            if (!count[e]) continue;
            const int s = slot_list_[static_cast<size_t>(start[e])];
            moe_.copies.push_back(Copy{reinterpret_cast<const float*>(o.va + static_cast<size_t>(j) * row), slot_out + static_cast<size_t>(s) * kE, kE, kE, 1});
            enqueue(make_desc(e, 1, a.bus, o.bus + static_cast<uint64_t>(j) * row), kDevClassMoe, row);
            ++tel_.moe_descriptors;
            ++j;
        }
    } else {
        const int tpd = static_cast<int>(std::min<size_t>(kMoeMaxB, (ring_.arena_max_alloc() - 64) / row));
        for (int e = 0; e < cfg::N_EXPERTS; ++e) {
            if (!count[e]) continue;
            for (int j0 = 0; j0 < count[e]; j0 += tpd) {
                const int nt = std::min(tpd, count[e] - j0);
                FpgaRing::Buf a, o;
                if (!reserve(row * static_cast<size_t>(nt), row * static_cast<size_t>(nt), a, o))
                    throw std::runtime_error("Fpga1768Backend::submit_moe_hot_experts: pinned arena too small");
                for (int j = 0; j < nt; ++j) {
                    const int s = slot_list_[static_cast<size_t>(start[e] + j0 + j)];
                    // the token's expert input row, gathered in run_staging() (pool-parallel for prefill chunks)
                    stage_jobs_.push_back(StageJob{a.va + static_cast<size_t>(j) * row, x + static_cast<int64_t>(s / kTopK) * ldx, ldx, kE, 1,
                                                   GgmlType::F32, true, row});
                    stage_bytes_ += row;
                    moe_.copies.push_back(Copy{reinterpret_cast<const float*>(o.va + static_cast<size_t>(j) * row),
                                               slot_out + static_cast<size_t>(s) * kE, kE, kE, 1});
                }
                enqueue(make_desc(e, nt, a.bus, o.bus), kDevClassMoe, row * static_cast<size_t>(nt));
                ++tel_.moe_descriptors;
            }
        }
        run_staging();
    }
    const int64_t t1 = qpc_now();
    tel_.stage_us += qpc_us(t1 - t0);
    attribute_link(t1 - t0);
    moe_.tk = doorbell_timed();  // ONE doorbell: every hot expert of the layer runs while the host does the misses
    moe_.t_ready = qpc_now();
    moe_.active = true;
    tel_.total_pcie_sync_us += qpc_us(moe_.t_ready - t0);
    return n_dev;
}

void Fpga1768Backend::wait_moe_hot_experts() {
    if (!moe_.active) return;
    moe_.active = false;
    finish(moe_, moe_.tk);
}

}  // namespace tritfabric::fpga
