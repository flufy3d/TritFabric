// TritFabric — WP-3.1a transport-independent host side of the FPGA 1768 ring protocol.
// See tritfabric/fpga_transport.hpp and fpga/spec/ddr4_map_and_abi.md section 3.
#include "tritfabric/fpga_transport.hpp"

#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tritfabric::fpga {

namespace {
constexpr size_t kRingOff = 0;
constexpr size_t kStatusOff = 64 * 1024;
constexpr size_t kHeadWbOff = 80 * 1024;
constexpr size_t kArena0Off = 128 * 1024;
constexpr uint32_t kSeqIdle = 0xFFFF'FFFFu;

std::string hex32(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof(b), "0x%08X", v);
    return b;
}
}  // namespace

int64_t qpc_now() {
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

double qpc_us(int64_t ticks) {
    static const double inv = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return 1e6 / static_cast<double>(f.QuadPart);
    }();
    return static_cast<double>(ticks) * inv;
}

double decode_temp_c(uint32_t temp_reg) {
    return static_cast<double>(temp_reg & 0x3FFu) * 693.0 / 1024.0 - 265.0;
}

double FpgaTransport::read_temp_c() { return decode_temp_c(read32(reg::kTemp)); }
uint32_t FpgaTransport::read_ddr_status() { return read32(reg::kDdrStatus); }

Bar0Check check_bar0_contract(FpgaTransport& t) {
    Bar0Check c;
    c.id = t.read32(reg::kId);
    c.shell_id = t.read32(reg::kShellId);
    c.caps = t.read32(reg::kCaps);
    c.caps2 = t.read32(reg::kCaps2);
    c.version = t.read32(reg::kVersion);
    c.ddr_status = t.read32(reg::kDdrStatus);
    c.temp_raw = t.read32(reg::kTemp);
    c.temp_c = decode_temp_c(c.temp_raw);
    c.clk_hz = t.read32(reg::kClkHz);
    c.chunk_shift = t.read32(reg::kChunkShift);
    c.chunk_count = t.read32(reg::kChunkCount);
    c.ddr_words_ch = t.read32(reg::kDdrWordsCh);
    c.ddr_word_bytes = t.read32(reg::kDdrWordBytes);
    c.ddr_info = t.read32(reg::kDdrInfo);
    c.status = t.read32(reg::kStatus);
    auto fail = [&](const std::string& e) {
        if (c.error.empty()) c.error = e;
    };
    if (c.id != kPcieId) fail("ID " + hex32(c.id) + " != " + hex32(kPcieId) + " (not a Lab driver 1.1 design)");
    if (c.shell_id != kShellId) fail("SHELL_ID " + hex32(c.shell_id) + " != " + hex32(kShellId) + " (tf_shell.sof not loaded)");
    if ((c.caps & (kCapDdr4 | kCapDma)) != (kCapDdr4 | kCapDma)) fail("CAPS " + hex32(c.caps) + " lacks DDR4 | DMA");
    if (c.version != kAbiVersion) fail("VERSION " + hex32(c.version) + " != ABI " + hex32(kAbiVersion));
    if (!(c.ddr_status & kDdrCh0CalPass) || (c.ddr_status & kDdrCh0CalFail))
        fail("DDR_STATUS " + hex32(c.ddr_status) + ": Ch0 not calibrated");
    if (!(c.ddr_status & kDdrCh1CalPass) || (c.ddr_status & kDdrCh1CalFail))
        fail("DDR_STATUS " + hex32(c.ddr_status) + ": Ch1 not calibrated");
    if (c.chunk_shift != kChunkShiftBits) fail("CHUNK_SHIFT " + std::to_string(c.chunk_shift) + " != 22");
    if (c.chunk_count < 1 || c.chunk_count > kChunkCountMax) fail("CHUNK_COUNT " + std::to_string(c.chunk_count));
    if (c.ddr_words_ch != kDdrWordsPerCh) fail("DDR_WORDS_CH " + std::to_string(c.ddr_words_ch) + " != 2^25");
    if (c.ddr_word_bytes != kDdrWordBytes) fail("DDR_WORD_BYTES " + std::to_string(c.ddr_word_bytes) + " != 72");
    c.ok = c.error.empty();
    return c;
}

// ---------------------------------------------------------------------------------------------
// FpgaRing
// ---------------------------------------------------------------------------------------------

FpgaRing::~FpgaRing() { close(); }

void FpgaRing::open(FpgaTransport& t, const RingConfig& cfg) {
    close();
    if (cfg.n_chunks < 1 || cfg.n_chunks > kChunkCountMax) throw std::invalid_argument("FpgaRing: n_chunks must be 1..64");
    if (cfg.ring_log2 < kRingSizeLog2Min || cfg.ring_log2 > 10)
        throw std::invalid_argument("FpgaRing: ring_log2 must be 4..10 (ring + status slots live in chunk 0)");
    if (!t.is_open()) t.open();
    const uint32_t shift = t.read32(reg::kChunkShift), count = t.read32(reg::kChunkCount);
    if (shift != kChunkShiftBits || count < cfg.n_chunks)
        throw std::runtime_error("FpgaRing: device chunk table (shift " + std::to_string(shift) + ", " + std::to_string(count) +
                                 " entries) cannot map " + std::to_string(cfg.n_chunks) + " x 4 MiB");
    const std::span<const DmaChunk> ch = t.dma_alloc(cfg.n_chunks);
    if (ch.size() != cfg.n_chunks) throw std::runtime_error("FpgaRing: DMA_ALLOC returned the wrong chunk count");
    chunks_.assign(ch.begin(), ch.end());
    for (const DmaChunk& c : chunks_)
        if (!c.va || (c.bus & 0xFFFu) != 0)
            throw std::runtime_error("FpgaRing: DMA chunk not 4 KiB aligned");
    t_ = &t;
    cfg_ = cfg;
    entries_ = 1u << cfg.ring_log2;
    ring_ = reinterpret_cast<TfFpgaDesc*>(chunks_[0].va + kRingOff);
    ring_bus_ = chunks_[0].bus + kRingOff;
    status_va_ = chunks_[0].va + kStatusOff;
    status_bus_ = chunks_[0].bus + kStatusOff;
    std::memset(chunks_[0].va, 0, kArena0Off);
    for (uint32_t i = 0; i < entries_; ++i) status_slot(i)->seq_id = kSeqIdle;

    // chunk table (LO then HI commits), ring registers, reset, enable
    for (uint32_t i = 0; i < cfg.n_chunks; ++i) {
        t.write32(reg::kChunkTable + 8 * i, static_cast<uint32_t>(chunks_[i].bus));
        t.write32(reg::kChunkTable + 8 * i + 4, static_cast<uint32_t>(chunks_[i].bus >> 32));
    }
    t.write32(reg::kRingCtrl, 0);
    t.write32(reg::kRingBaseLo, static_cast<uint32_t>(ring_bus_));
    t.write32(reg::kRingBaseHi, static_cast<uint32_t>(ring_bus_ >> 32));
    t.write32(reg::kRingSizeLog2, cfg.ring_log2);
    const uint64_t wb = chunks_[0].bus + kHeadWbOff;
    t.write32(reg::kHeadWbLo, static_cast<uint32_t>(wb));
    t.write32(reg::kHeadWbHi, static_cast<uint32_t>(wb >> 32));
    t.write32(reg::kDoorbell, doorbell_value(kDbReset, 0));
    t.write32(reg::kErrFlags, 0xFFFF'FFFFu);
    t.write32(reg::kRingCtrl, 1u | (cfg.head_writeback ? 2u : 0u));
    tail_ = batch_first_ = completed_ = 0;
    seq_ = 1;
    doorbells_ = 0;
    arena_reset();
}

void FpgaRing::close() noexcept {
    if (!t_) return;
    try {
        t_->write32(reg::kRingCtrl, 0);
    } catch (...) {
    }
    t_->dma_free();
    t_ = nullptr;
    chunks_.clear();
    ring_ = nullptr;
}

TfFpgaStatus* FpgaRing::status_slot(uint32_t idx) const {
    return reinterpret_cast<TfFpgaStatus*>(status_va_ + static_cast<size_t>(idx & (entries_ - 1)) * sizeof(TfFpgaStatus));
}

FpgaRing::Buf FpgaRing::chunk(uint32_t index) const {
    if (index >= chunks_.size()) return {};
    Buf b;
    b.va = chunks_[index].va;
    b.bus = chunks_[index].bus;
    b.bytes = kChunkBytes;
    return b;
}

void FpgaRing::arena_reset() {
    // one batch (being built) starting at the arena base: it may fill the arena once, like the WP-3.1 bump allocator
    arena_pos_ = kArena0Off;
    arena_fence_ = kArena0Off;
    arena_fenced_ = true;
}

size_t FpgaRing::arena_max_alloc() const { return chunks_.size() > 1 ? kChunkBytes : kChunkBytes - kArena0Off; }

size_t FpgaRing::arena_capacity() const {
    return chunks_.empty() ? 0 : (kChunkBytes - kArena0Off) + (chunks_.size() - 1) * kChunkBytes;
}

FpgaRing::Buf FpgaRing::arena_alloc(size_t bytes, size_t align) {
    if (bytes == 0) bytes = 1;
    if (chunks_.empty() || bytes > arena_max_alloc()) return {};
    const uint64_t span = static_cast<uint64_t>(chunks_.size()) * kChunkBytes;
    uint64_t v = arena_pos_;
    for (int step = 0; step < 2 * static_cast<int>(chunks_.size()) + 2; ++step) {
        const uint64_t lin = v % span;
        const uint64_t chunk = lin / kChunkBytes;
        uint64_t off = lin % kChunkBytes;
        if (chunk == 0 && off < kArena0Off) off = kArena0Off;  // chunk 0 holds the ring + status slots
        off = (off + align - 1) & ~(static_cast<uint64_t>(align) - 1);
        if (off + bytes > kChunkBytes) {  // next chunk (wrapping to chunk 0 after the last one)
            v = v - lin + (chunk + 1) * kChunkBytes;
            continue;
        }
        const uint64_t start = v - lin + chunk * kChunkBytes + off;
        // the fence: an outstanding batch's first byte; the cursor may not run a full lap past it
        if (arena_fenced_ && start + bytes > arena_fence_ + span) return {};
        Buf b;
        b.va = chunks_[static_cast<size_t>(chunk)].va + off;
        b.bus = chunks_[static_cast<size_t>(chunk)].bus + off;
        b.bytes = bytes;
        arena_pos_ = start + bytes;
        return b;
    }
    return {};
}

uint32_t FpgaRing::free_entries() const { return entries_ - 1 - (tail_ - completed_); }

uint32_t FpgaRing::enqueue(const TfFpgaDesc& d, const RefHint* hint) {
    if (!t_) throw std::logic_error("FpgaRing::enqueue: ring not open");
    if (free_entries() == 0) throw std::runtime_error("FpgaRing::enqueue: ring full (wait for the outstanding batch)");
    const uint32_t idx = tail_ & (entries_ - 1);
    TfFpgaDesc x = d;
    x.seq_id = seq_++;
    if (seq_ == kSeqIdle) seq_ = 1;
    x.host_status_bus_addr = status_bus_ + static_cast<uint64_t>(idx) * sizeof(TfFpgaStatus);
    if (!cfg_.status_per_desc) x.flags = static_cast<uint16_t>(x.flags | kFlNoStatus);
    TfFpgaStatus* st = status_slot(idx);
    st->cycles_lo = st->cycles_hi = st->err_flags = 0;
    std::atomic_ref<uint32_t>(st->seq_id).store(kSeqIdle, std::memory_order_relaxed);
    ring_[idx] = x;
    if (hint) t_->set_ref_hint(x.seq_id, *hint);
    ++tail_;
    return x.seq_id;
}

RingTicket FpgaRing::doorbell() {
    RingTicket tk;
    tk.first = batch_first_;
    tk.count = tail_ - batch_first_;
    if (tk.count == 0) return tk;
    TfFpgaDesc& last = ring_[(tail_ - 1) & (entries_ - 1)];
    last.flags = static_cast<uint16_t>(last.flags & ~kFlNoStatus);  // the polled record is always written
    tk.last_seq = last.seq_id;
    std::atomic_thread_fence(std::memory_order_release);  // descriptors visible before the doorbell
    tk.t_doorbell = qpc_now();
    t_->write32(reg::kDoorbell, doorbell_value(kDbTail, tail_ & (entries_ - 1)));
    ++doorbells_;
    batch_first_ = tail_;
    return tk;
}

RingResult FpgaRing::wait(const RingTicket& tk) {
    RingResult r;
    if (tk.count == 0) return r;
    const uint32_t last_idx = tk.first + tk.count - 1;
    const TfFpgaStatus* st = status_slot(last_idx);
    std::atomic_ref<uint32_t> seq(const_cast<TfFpgaStatus*>(st)->seq_id);
    const int64_t t0 = qpc_now();
    if (seq.load(std::memory_order_acquire) != tk.last_seq) {
        const double limit_us = cfg_.timeout_s * 1e6;
        uint32_t spins = 0;
        while (seq.load(std::memory_order_acquire) != tk.last_seq) {
            _mm_pause();
            if ((++spins & 0x3FFu) == 0 && qpc_us(qpc_now() - t0) > limit_us) {
                char msg[160];
                std::snprintf(msg, sizeof(msg), "FpgaRing::wait: timeout after %.1f s on seq %u (%u descriptors)",
                              cfg_.timeout_s, tk.last_seq, tk.count);
                throw std::runtime_error(msg);
            }
        }
    }
    const int64_t t1 = qpc_now();
    r.wait_us = qpc_us(t1 - t0);
    r.roundtrip_us = qpc_us(t1 - tk.t_doorbell);
    const TfFpgaStatus& ls = *st;
    r.last_cycles = (static_cast<uint64_t>(ls.cycles_hi) << 32) | ls.cycles_lo;
    if (cfg_.status_per_desc) {
        for (uint32_t i = tk.first; i != tk.first + tk.count; ++i) {
            const TfFpgaStatus& s = *status_slot(i);
            r.cycles += (static_cast<uint64_t>(s.cycles_hi) << 32) | s.cycles_lo;
            if (s.err_flags && !r.err_flags) r.first_err_seq = s.seq_id;
            r.err_flags |= s.err_flags;
        }
    } else {
        r.cycles = r.last_cycles;
        r.err_flags = ls.err_flags;
        if (ls.err_flags) r.first_err_seq = ls.seq_id;
    }
    if (static_cast<int32_t>(tk.first + tk.count - completed_) > 0) completed_ = tk.first + tk.count;
    return r;
}

RingResult FpgaRing::run1(const TfFpgaDesc& d, const RefHint* hint) {
    enqueue(d, hint);
    return wait(doorbell());
}

uint64_t FpgaRing::record_cycles(uint32_t index) const {
    const TfFpgaStatus& s = *status_slot(index);
    return (static_cast<uint64_t>(s.cycles_hi) << 32) | s.cycles_lo;
}

uint32_t FpgaRing::read_err_flags() { return t_ ? t_->read32(reg::kErrFlags) : 0; }

void FpgaRing::clear_errors() {
    if (t_) t_->write32(reg::kErrFlags, 0xFFFF'FFFFu);
}

}  // namespace tritfabric::fpga
