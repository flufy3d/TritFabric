// TritFabric — WP-3.1a FPGA 1768 accelerator backend. See tritfabric/fpga1768_backend.hpp.
#include "tritfabric/fpga1768_backend.hpp"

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

}  // namespace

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
}

void Fpga1768Backend::close() noexcept {
    try {
        if (tp_.active) wait();
        if (moe_.active) wait_moe_hot_experts();
    } catch (...) {
    }
    ring_.close();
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
// Startup weight upload
// ---------------------------------------------------------------------------------------------

UploadReport Fpga1768Backend::upload_model_weights(const Qwen4Weights& w, const DdrMap& map, ThreadPool* pool) {
    bind_map(map);
    if (!ring_.is_open()) throw std::logic_error("Fpga1768Backend::upload_model_weights: open() first");
    if (ring_.n_chunks() < 3) throw std::invalid_argument("Fpga1768Backend: the upload needs >= 3 pinned chunks");
    UploadReport rep;
    rep.map_hash = map.hash;
    rep.temp_c_before = sample_temp_c();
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
    rep.doorbells = ring_.total_doorbells() - db0;
    tel_.total_doorbells += rep.doorbells;
    t_.write32(reg::kMapHashLo, static_cast<uint32_t>(map.hash));
    t_.write32(reg::kMapHashHi, static_cast<uint32_t>(map.hash >> 32));
    rep.temp_c_after = sample_temp_c();
    if (rep.mismatches) throw std::runtime_error("Fpga1768Backend: upload read-back mismatch in " + std::to_string(rep.mismatches) + " channel pieces");
    return rep;
}

// ---------------------------------------------------------------------------------------------
// Row planning (engine construction)
// ---------------------------------------------------------------------------------------------

accel::RowSplit Fpga1768Backend::plan_rows(const char* nm, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) {
    if (matrix_id < 0) throw std::invalid_argument("Fpga1768Backend::plan_rows: bad matrix id");
    if (by_id_.size() <= static_cast<size_t>(matrix_id)) by_id_.resize(static_cast<size_t>(matrix_id) + 1, nullptr);
    const accel::RowSplit host_all{0, n_rows, n_rows, n_rows};
    if (!map_ || !opt_.trunk_tp) return host_all;
    const auto it = by_name_.find(nm);
    if (it == by_name_.end()) return host_all;  // shared expert (and anything else the map keeps on the host)
    const Region& r = *it->second;
    if (r.M != n_rows || r.K != n_in || r.type != type)
        throw std::invalid_argument(std::string("Fpga1768Backend::plan_rows: ") + nm + " does not match the frozen DDR4 map region");
    if (r.split.ch_rows[0] != r.split.ch_rows[1] || r.split.dev_end != n_rows)
        throw std::invalid_argument(std::string("Fpga1768Backend::plan_rows: ") + nm + " channel stripes are not lockstep");
    const ActFmt af = pack_fmt_act(r.fmt);
    if (act_row_bytes(af, n_in) != kern::act_row_bytes(type, n_in))
        throw std::invalid_argument(std::string("Fpga1768Backend::plan_rows: ") + nm + " host activation format != device wire format");
    by_id_[static_cast<size_t>(matrix_id)] = &r;
    return accel::RowSplit{r.split.host_begin, r.split.host_end, r.split.dev_begin, r.split.dev_end};
}

// ---------------------------------------------------------------------------------------------
// Batches
// ---------------------------------------------------------------------------------------------

bool Fpga1768Backend::reserve(size_t act_bytes, size_t out_bytes, FpgaRing::Buf& a, FpgaRing::Buf& o) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (ring_.free_entries() > 0) {
            a = ring_.arena_alloc(act_bytes + 64);
            o = a ? ring_.arena_alloc(out_bytes) : FpgaRing::Buf{};
            if (a && o) return true;
        }
        if (attempt == 0) {  // arena or ring exhausted: finish what is queued, then retry from an empty arena
            flush(*cur_);
            ++tel_.flushes;
        }
    }
    return false;
}

void Fpga1768Backend::flush(Pending& p) {
    const RingTicket tk = ring_.doorbell();
    finish(p, tk);
}

void Fpga1768Backend::finish(Pending& p, const RingTicket& tk) {
    const int64_t t0 = qpc_now();
    const RingResult r = ring_.wait(tk);
    tel_.total_wait_us += r.wait_us;
    tel_.total_fpga_cycles += r.cycles;
    tel_.total_descriptors += tk.count;
    if (tk.count) ++tel_.total_doorbells;
    if (r.err_flags) {
        p.copies.clear();
        ring_.arena_reset();
        throw std::runtime_error("Fpga1768Backend: device op failed: " + err_text(r));
    }
    for (const Copy& c : p.copies) {
        const int64_t sl = c.src_ld ? c.src_ld : c.n;
        if (c.nt == 1 || (c.ld == c.n && sl == c.n)) {
            std::memcpy(c.dst, c.src, static_cast<size_t>(c.n) * static_cast<size_t>(c.nt) * sizeof(float));
        } else {
            for (int t = 0; t < c.nt; ++t)
                std::memcpy(c.dst + t * c.ld, c.src + t * sl, static_cast<size_t>(c.n) * sizeof(float));
        }
        tel_.out_bytes += static_cast<uint64_t>(c.n) * static_cast<uint64_t>(c.nt) * sizeof(float);
    }
    p.copies.clear();
    ring_.arena_reset();
    tel_.total_pcie_sync_us += qpc_us(qpc_now() - t0);
}

// ---------------------------------------------------------------------------------------------
// 50/50 trunk / lm_head tensor parallelism
// ---------------------------------------------------------------------------------------------

void Fpga1768Backend::submit(const accel::MatmulDescriptor* descs, int n) {
    if (tp_.active) wait();
    if (moe_.active) wait_moe_hot_experts();
    const int64_t t0 = qpc_now();
    cur_ = &tp_;
    for (int i = 0; i < n; ++i) {
        const accel::MatmulDescriptor& m = descs[i];
        const Region* rp = m.matrix_id >= 0 && static_cast<size_t>(m.matrix_id) < by_id_.size() ? by_id_[static_cast<size_t>(m.matrix_id)] : nullptr;
        if (!rp) throw std::logic_error("Fpga1768Backend::submit: matrix without a device region");
        const Region& r = *rp;
        if (m.row_begin != r.split.dev_begin || m.row_end != r.split.dev_end || m.k != r.K)
            throw std::logic_error("Fpga1768Backend::submit: descriptor slice != planned device rows of " + r.name);
        const ActFmt af = pack_fmt_act(r.fmt);
        const size_t act_row = act_row_bytes(af, r.K);
        const int64_t R = r.split.ch_rows[0];
        const uint16_t flags = r.fmt == PackFmt::BF16_FOR32 ? static_cast<uint16_t>(kFlFor32Dir) : uint16_t{0};
        // Full-logit lm_head (no FL_TOPK): R = 62,080 rows / ch > OUT_WORDS_CH -> Q6_K row slices below.
        const bool row_split = r.op == kOpLmHeadQ6k && R > static_cast<int64_t>(kCoreOutWordsCh);
        if (row_split && (r.fmt != PackFmt::Q6_K || r.words[0] != r.words[1] || packed_words(r.fmt, r.K, R) != r.words[0]))
            throw std::logic_error("Fpga1768Backend::submit: " + r.name + " is not a lockstep Q6_K stripe (row slices)");
        const uint32_t b_hw = core_max_batch(r.op, flags, row_split ? 0u : static_cast<uint32_t>(R), static_cast<uint32_t>(r.K));
        if (b_hw < 1) throw std::logic_error("Fpga1768Backend::submit: " + r.name + " exceeds the core's shape limits at B = 1");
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
            // device wire format == the host kernels' own quantization (bit-identical products)
            auto stage = [&](uint8_t* dst) {
                const void* q = kern::quantize_acts(m.type, x, m.ld_act, r.K, nt, dst, nullptr);
                if (q != dst)
                    for (int t = 0; t < nt; ++t) std::memcpy(dst + static_cast<size_t>(t) * act_row, x + t * m.ld_act, act_row);
            };
            if (sliced) {
                act_scratch_.resize(act_row * static_cast<size_t>(nt) + 64);
                stage(act_scratch_.data());
            }
            const uint32_t bundle_words = sliced ? static_cast<uint32_t>(packed_words(r.fmt, r.K, kQ6kBundleRows)) : 0u;
            for (int64_t r0 = 0; r0 < R; r0 += rows_cap) {
                const int64_t rs = std::min(rows_cap, R - r0);
                FpgaRing::Buf a, o;
                if (!reserve(act_row * static_cast<size_t>(nt), static_cast<size_t>(2 * rs) * sizeof(float) * static_cast<size_t>(nt), a, o))
                    throw std::runtime_error("Fpga1768Backend::submit: pinned arena too small");
                if (sliced)
                    std::memcpy(a.va, act_scratch_.data(), act_row * static_cast<size_t>(nt));
                else
                    stage(a.va);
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
                d.host_act_bus_addr = a.bus;
                d.host_out_bus_addr = o.bus;
                RefHint hint;
                hint.n_total = m.n_total;
                hint.t_off = m.t_off + t0;
                hint.n_out_full = m.n_out_full;
                ring_.enqueue(d, &hint);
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
                tel_.act_bytes += act_row * static_cast<size_t>(nt);
            }
        }
    }
    tp_.tk = ring_.doorbell();  // ONE doorbell for the whole group, before the host starts its half
    tp_.active = true;
    ++tel_.tp_groups;
    tel_.total_pcie_sync_us += qpc_us(qpc_now() - t0);
}

void Fpga1768Backend::wait() {
    if (!tp_.active) return;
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
    const auto& res = map_->resident[static_cast<size_t>(layer)];
    const int S = T * kTopK;
    // device slots grouped by expert, token order inside an expert
    int32_t count[cfg::N_EXPERTS] = {};
    int n_dev = 0;
    for (int s = 0; s < S; ++s) {
        const int e = sel[s];
        on_dev[s] = static_cast<uint8_t>(e >= 0 && e < cfg::N_EXPERTS && res[static_cast<size_t>(e)] >= 0);
        if (on_dev[s]) {
            ++count[e];
            ++n_dev;
        }
    }
    tel_.hot_expert_hits += static_cast<uint64_t>(n_dev);
    tel_.hot_expert_misses += static_cast<uint64_t>(S - n_dev);
    ++tel_.moe_layers;
    if (n_dev == 0) {
        tel_.total_pcie_sync_us += qpc_us(qpc_now() - t0);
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
    const int tpd = static_cast<int>(std::min<size_t>(kMoeMaxB, (ring_.arena_max_alloc() - 64) / row));
    for (int e = 0; e < cfg::N_EXPERTS; ++e) {
        if (!count[e]) continue;
        const uint32_t slot = static_cast<uint32_t>(res[static_cast<size_t>(e)]);
        const uint32_t base = map_->expert_base + slot * kExpSlotWordsPerCh;
        for (int j0 = 0; j0 < count[e]; j0 += tpd) {
            const int nt = std::min(tpd, count[e] - j0);
            FpgaRing::Buf a, o;
            if (!reserve(row * static_cast<size_t>(nt), row * static_cast<size_t>(nt), a, o))
                throw std::runtime_error("Fpga1768Backend::submit_moe_hot_experts: pinned arena too small");
            for (int j = 0; j < nt; ++j) {
                const int s = slot_list_[static_cast<size_t>(start[e] + j0 + j)];
                std::memcpy(a.va + static_cast<size_t>(j) * row, x + static_cast<int64_t>(s / kTopK) * ldx, row);
                moe_.copies.push_back(Copy{reinterpret_cast<const float*>(o.va + static_cast<size_t>(j) * row),
                                           slot_out + static_cast<size_t>(s) * kE, kE, kE, 1});
            }
            TfFpgaDesc d{};
            d.op = kOpGemmPtq1;
            d.act_fmt = kActF32;
            d.flags = kMoeFlags;
            d.batch_B = static_cast<uint16_t>(nt);
            d.aux16 = static_cast<uint16_t>((layer << 8) | e);
            d.rows_per_ch = kE / 2;
            d.cols_K = kE;
            d.ch0_word_addr = d.ch1_word_addr = base;
            d.ch0_word_count = d.ch1_word_count = kExpSlotWordsPerCh;
            d.host_act_bus_addr = a.bus;
            d.host_out_bus_addr = o.bus;
            ring_.enqueue(d);
            ++tel_.moe_descriptors;
            tel_.act_bytes += row * static_cast<size_t>(nt);
        }
    }
    moe_.tk = ring_.doorbell();  // ONE doorbell: every hot expert of the layer runs while the host does the misses
    moe_.active = true;
    tel_.total_pcie_sync_us += qpc_us(qpc_now() - t0);
    return n_dev;
}

void Fpga1768Backend::wait_moe_hot_experts() {
    if (!moe_.active) return;
    moe_.active = false;
    finish(moe_, moe_.tk);
}

}  // namespace tritfabric::fpga
