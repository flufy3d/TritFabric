// TritFabric — WP-3.1a offline behavioral model of tf_shell (FPGA 1768, ABI 1.0).
//
// What is modeled (fpga/spec/ddr4_map_and_abi.md):
//   * BAR0: every register of section 2 (RO identity / geometry, SCRATCH, DOORBELL TAIL / RESET /
//     ABORT, STATUS, sticky ERR_FLAGS (RW1C) + ERR_SEQ, RING_*, HEAD_WB, DESC_DONE, BUSY_CYCLES,
//     DDR_RD_CH*, DDR_STATUS, DDR_QUIESCE, MAP_HASH, TIME_LO / HI latch, CHUNK_TABLE LO / HI commit).
//   * Host memory: the pinned 4 MiB chunks (fake, non-contiguous bus addresses above 4 GiB) and the
//     bit-63 host-window translation through the chunk table. Every DMA range must lie inside one
//     chunk, otherwise the op fails with ERR_PCIE_READ (as a TLP to an unmapped address would).
//   * DDR4: Ch0 / Ch1 of 72-byte words, sparse (4.5 MiB pages committed on first write).
//   * Ring engine: a worker thread fetches descriptors head .. tail-1 from host memory in ring
//     order, executes them, writes outputs, then the 16-byte record (bytes 4..15, then seq_id with
//     release ordering), the optional head write-back, and advances DESC_DONE.
//   * Ops: NOP, DMA_H2D_DDR, DMA_D2H_DDR, GEMM_{PTQ1 (single / slot / fused FFN), Q4K, Q6K,
//     BF16_FOR32, BF16_RAW, F32}, LM_HEAD_Q6K (+ Top-K). Weights are decoded from the DDR words with
//     the WP-2.1 unpackers and multiplied with the M3 reference kernels (bit-exact with the host
//     engine, using the RefHint side band) or the exact DSP model.
//   * Cycle model (reported cycles, *modeled*): DDR-stream bound, one 72-byte word per channel per
//     EMIF cycle in lockstep (38.4 GB/s peak), plus 256 cycles fixed latency; DMA at 7.105 GB/s.
#include "tritfabric/fpga_transport.hpp"

#include <windows.h>
#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::fpga {

namespace {

constexpr uint64_t kFakeBusBase = 0x0000'0008'0000'0000ull;
constexpr uint64_t kFakeBusStride = 0x0000'0000'0100'0000ull;  // 16 MiB apart: chunks are never contiguous
constexpr uint32_t kPageWords = 1u << 16;                        // 65,536 words = 4.5 MiB per page
constexpr uint32_t kFixedCycles = 256;
constexpr double kDmaBytesPerS = 7.105e9;

struct CacheKey {
    int ch;
    uint32_t addr, count;
    int fmt;
    int64_t K, rows;
    bool operator<(const CacheKey& o) const {
        if (ch != o.ch) return ch < o.ch;
        if (addr != o.addr) return addr < o.addr;
        if (count != o.count) return count < o.count;
        if (fmt != o.fmt) return fmt < o.fmt;
        if (K != o.K) return K < o.K;
        return rows < o.rows;
    }
};

struct OpError {
    uint32_t flags;
};

}  // namespace

struct MockFpgaTransport::Impl {
    MockOptions opt;
    bool open = false;

    // ---- host memory ----
    std::vector<DmaChunk> chunks;
    std::vector<uint8_t*> raw;

    // ---- registers ----
    std::atomic<uint32_t> scratch{0}, ring_base_lo{0}, ring_base_hi{0}, ring_size_log2{4}, ring_ctrl{0};
    std::atomic<uint32_t> head{0}, tail{0}, head_wb_lo{0}, head_wb_hi{0}, err_flags{0}, err_seq{0};
    std::atomic<uint32_t> desc_done{0}, ddr_rd[2]{}, quiesce_req{0}, map_hash_lo{0}, map_hash_hi{0};
    std::atomic<uint64_t> busy_cycles{0};
    std::atomic<bool> in_flight{false}, abort_req{false};
    uint32_t chunk_lo_pending[reg::kChunkTableEntries] = {};
    std::atomic<uint64_t> chunk_table[reg::kChunkTableEntries]{};
    uint32_t time_hi_latch = 0;
    std::chrono::steady_clock::time_point t_open = std::chrono::steady_clock::now();

    // ---- DDR ----
    std::vector<std::unique_ptr<uint8_t[]>> pages[2];
    mutable std::mutex ddr_mu;
    uint64_t committed = 0;

    // ---- worker ----
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    std::atomic<bool> sleeping{false};
    std::unique_ptr<ThreadPool> pool;

    // ---- side band / caches / stats ----
    std::mutex hint_mu;
    std::unordered_map<uint32_t, RefHint> hints;
    std::map<CacheKey, std::shared_ptr<std::vector<uint8_t>>> cache;
    uint64_t cache_bytes = 0;
    mutable std::mutex stat_mu;
    MockStats st;

    explicit Impl(const MockOptions& o) : opt(o) {
        if (opt.ddr_words_per_ch == 0 || opt.ddr_words_per_ch > kDdrWordsPerCh)
            throw std::invalid_argument("MockFpgaTransport: ddr_words_per_ch must be 1..2^25");
        const size_t np = static_cast<size_t>((opt.ddr_words_per_ch + kPageWords - 1) / kPageWords);
        for (auto& p : pages) p.resize(np);
    }

    // ------------------------------------------------------------------------------------------
    uint64_t now_cycles() const {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_open).count();
        return static_cast<uint64_t>(s * static_cast<double>(opt.clk_hz));
    }
    bool ddr_ready() const { return !opt.fail_calibration; }

    uint8_t* bus_to_va(uint64_t bus, uint64_t bytes) const {
        if (bus & kHostWindowBit) {
            const uint64_t off = bus & ~kHostWindowBit;
            const uint64_t base = chunk_table[(off >> kChunkShiftBits) % reg::kChunkTableEntries].load(std::memory_order_relaxed);
            bus = base + (off & (kChunkBytes - 1));
        }
        for (const DmaChunk& c : chunks)
            if (bus >= c.bus && bus + bytes <= c.bus + kChunkBytes) return c.va + (bus - c.bus);
        return nullptr;
    }

    // ---- DDR words ----
    uint8_t* page(int ch, uint32_t p, bool create) {
        std::unique_ptr<uint8_t[]>& pg = pages[ch][p];
        if (!pg && create) {
            std::lock_guard<std::mutex> lk(ddr_mu);
            if (!pg) {
                pg.reset(new uint8_t[size_t{kPageWords} * kDdrWordBytes]());
                committed += size_t{kPageWords} * kDdrWordBytes;
            }
        }
        return pg.get();
    }
    void ddr_write(int ch, uint32_t a, const uint8_t* src, uint64_t n) {
        invalidate(ch, a, n);
        while (n > 0) {
            const uint32_t p = a / kPageWords, o = a % kPageWords;
            const uint64_t k = std::min<uint64_t>(n, kPageWords - o);
            std::memcpy(page(ch, p, true) + size_t{o} * kDdrWordBytes, src, static_cast<size_t>(k) * kDdrWordBytes);
            src += k * kDdrWordBytes;
            a += static_cast<uint32_t>(k);
            n -= k;
        }
    }
    void ddr_read(int ch, uint32_t a, uint8_t* dst, uint64_t n) const {
        while (n > 0) {
            const uint32_t p = a / kPageWords, o = a % kPageWords;
            const uint64_t k = std::min<uint64_t>(n, kPageWords - o);
            const uint8_t* pg = pages[ch][p].get();
            if (pg)
                std::memcpy(dst, pg + size_t{o} * kDdrWordBytes, static_cast<size_t>(k) * kDdrWordBytes);
            else
                std::memset(dst, 0, static_cast<size_t>(k) * kDdrWordBytes);
            dst += k * kDdrWordBytes;
            a += static_cast<uint32_t>(k);
            n -= k;
        }
    }
    void invalidate(int ch, uint32_t a, uint64_t n) {
        for (auto it = cache.begin(); it != cache.end();) {
            const CacheKey& k = it->first;
            if (k.ch == ch && a < uint64_t{k.addr} + k.count && uint64_t{a} + n > k.addr) {
                cache_bytes -= it->second->size();
                it = cache.erase(it);
            } else {
                ++it;
            }
        }
    }
    void check_range(uint32_t addr, uint32_t count) const {
        if ((addr >> kDdrAddrBits) != 0 || uint64_t{addr} + count > kDdrWordsPerCh || uint64_t{addr} + count > opt.ddr_words_per_ch)
            throw OpError{kErrBadAddr};
    }

    // Decoded GGML rows of one channel slice (cached for trunk / lm_head streams).
    std::shared_ptr<std::vector<uint8_t>> rows_of(int ch, uint32_t addr, uint32_t count, PackFmt f, int64_t K, int64_t rows) {
        const CacheKey key{ch, addr, count, static_cast<int>(f), K, rows};
        const bool cacheable = f != PackFmt::PTQ1_0;
        if (cacheable) {
            auto it = cache.find(key);
            if (it != cache.end()) {
                std::lock_guard<std::mutex> lk(stat_mu);
                ++st.cache_hits;
                return it->second;
            }
        }
        std::vector<uint8_t> words(size_t{count} * kDdrWordBytes);
        ddr_read(ch, addr, words.data(), count);
        const size_t rb = ggml_row_bytes(pack_fmt_ggml_type(f), K);
        auto out = std::make_shared<std::vector<uint8_t>>(rb * static_cast<size_t>(rows));
        try {
            unpack_rows(f, words.data(), count, K, rows, out->data(), rb);
        } catch (const std::exception&) {
            throw OpError{f == PackFmt::BF16_FOR32 ? kErrFor32Decode : kErrWordCount};
        }
        if (cacheable) {
            std::lock_guard<std::mutex> lk(stat_mu);
            ++st.cache_misses;
            if (cache_bytes + out->size() > opt.unpack_cache_bytes) {
                cache.clear();
                cache_bytes = 0;
            }
            cache[key] = out;
            cache_bytes += out->size();
        }
        return out;
    }

    // ------------------------------------------------------------------------------------------
    // GEMM over two channel slices: out row t = [ch0 rows | ch1 rows] (2R floats)
    void gemm_channels(GgmlType type, const uint8_t* const w[2], size_t rb, int64_t K, int64_t R, const uint8_t* act,
                       int B, const RefHint& h, float* logits /* B x 2R */) {
        const int64_t n_out_full = h.n_out_full > 0 ? h.n_out_full : 4 * R;
        const int n_total = h.n_total > 0 ? h.n_total : B;
        constexpr int64_t kBlk = 64;
        const int64_t nb = (R + kBlk - 1) / kBlk;
        if (opt.numerics == MockNumerics::kM3) {
            pool->parallel_for(2 * nb, [&](int64_t b0, int64_t b1, int) {
                for (int64_t i = b0; i < b1; ++i) {
                    const int c = static_cast<int>(i / nb);
                    const int64_t r0 = (i % nb) * kBlk, r1 = std::min(R, r0 + kBlk);
                    kern::WeightRef wr;
                    wr.type = type;
                    wr.data = w[c];
                    wr.n_in = K;
                    wr.n_out = n_out_full;
                    wr.row_bytes = rb;
                    kern::matmul_rows(wr, act, B, r0, r1, logits + c * R, 2 * R, n_total, h.t_off);
                }
            });
        } else {
            pool->parallel_for(2 * nb, [&](int64_t b0, int64_t b1, int) {
                std::vector<float> tmp;
                for (int64_t i = b0; i < b1; ++i) {
                    const int c = static_cast<int>(i / nb);
                    const int64_t r0 = (i % nb) * kBlk, r1 = std::min(R, r0 + kBlk);
                    tmp.resize(static_cast<size_t>(B) * static_cast<size_t>(r1 - r0));
                    exact_matmul(type, w[c] + rb * static_cast<size_t>(r0), rb, K, r1 - r0, act, B, tmp.data());
                    for (int t = 0; t < B; ++t)
                        std::memcpy(logits + static_cast<size_t>(t) * static_cast<size_t>(2 * R) + static_cast<size_t>(c * R + r0),
                                    tmp.data() + static_cast<size_t>(t) * static_cast<size_t>(r1 - r0),
                                    static_cast<size_t>(r1 - r0) * sizeof(float));
                }
            });
        }
    }

    // Writes B output rows of n floats with the descriptor's row stride.
    void write_rows(const TfFpgaDesc& d, const float* src, int64_t n, uint32_t stride_bytes) {
        const uint32_t stride = stride_bytes ? stride_bytes : static_cast<uint32_t>(n * 4);
        if (stride < n * 4) throw OpError{kErrBadShape};
        const uint64_t total = uint64_t{stride} * (d.batch_B - 1u) + static_cast<uint64_t>(n) * 4;
        uint8_t* dst = bus_to_va(d.host_out_bus_addr, total);
        if (!dst) throw OpError{kErrPcieRead};
        for (uint32_t t = 0; t < d.batch_B; ++t)
            std::memcpy(dst + uint64_t{stride} * t, src + static_cast<size_t>(t) * static_cast<size_t>(n), static_cast<size_t>(n) * 4);
    }

    const uint8_t* fetch_act(const TfFpgaDesc& d, size_t bytes) const {
        const uint8_t* a = bus_to_va(d.host_act_bus_addr, bytes);
        if (!a) throw OpError{kErrPcieRead};
        return a;
    }

    RefHint hint_of(uint32_t seq) {
        std::lock_guard<std::mutex> lk(hint_mu);
        auto it = hints.find(seq);
        if (it == hints.end()) return RefHint{};
        RefHint h = it->second;
        hints.erase(it);
        return h;
    }

    // Returns modeled cycles.
    uint64_t execute(const TfFpgaDesc& d) {
        const RefHint h = hint_of(d.seq_id);
        const auto stream_cycles = [&](uint64_t words) {
            return kFixedCycles + static_cast<uint64_t>(static_cast<double>(words) * opt.clk_hz / kDdrUserClkHz + 0.5);
        };
        const auto dma_cycles = [&](uint64_t bytes) {
            return kFixedCycles + static_cast<uint64_t>(static_cast<double>(bytes) / kDmaBytesPerS * opt.clk_hz + 0.5);
        };
        if (d.op == kOpNop) return 16;
        switch (d.op) {
            case kOpDmaH2dDdr: case kOpDmaD2hDdr: case kOpGemmPtq1: case kOpGemmQ4k: case kOpGemmQ6k:
            case kOpGemmBf16For32: case kOpGemmBf16Raw: case kOpGemmF32: case kOpLmHeadQ6k: break;
            default: throw OpError{kErrBadOp};
        }
        if (!ddr_ready()) throw OpError{kErrDdrNotReady};
        if (quiesce_req.load() & 1u) throw OpError{kErrQuiesced};

        if (d.op == kOpDmaH2dDdr || d.op == kOpDmaD2hDdr) {
            const uint32_t c0 = d.ch0_word_count, c1 = d.ch1_word_count;
            if (c0) check_range(d.ch0_word_addr, c0);
            if (c1) check_range(d.ch1_word_addr, c1);
            const uint64_t bytes = (uint64_t{c0} + c1) * kDdrWordBytes;
            if (d.op == kOpDmaH2dDdr) {
                const uint8_t* src = bus_to_va(d.host_act_bus_addr, bytes);
                if (!src) throw OpError{kErrPcieRead};
                if (c0) ddr_write(0, d.ch0_word_addr, src, c0);
                if (c1) ddr_write(1, d.ch1_word_addr, src + size_t{c0} * kDdrWordBytes, c1);
                std::lock_guard<std::mutex> lk(stat_mu);
                st.h2d_words += uint64_t{c0} + c1;
            } else {
                uint8_t* dst = bus_to_va(d.host_out_bus_addr, bytes);
                if (!dst) throw OpError{kErrPcieRead};
                if (c0) ddr_read(0, d.ch0_word_addr, dst, c0);
                if (c1) ddr_read(1, d.ch1_word_addr, dst + size_t{c0} * kDdrWordBytes, c1);
                ddr_rd[0] += c0;
                ddr_rd[1] += c1;
                std::lock_guard<std::mutex> lk(stat_mu);
                st.d2h_words += uint64_t{c0} + c1;
            }
            return dma_cycles(bytes);
        }

        // ---- GEMM family ----
        const int B = d.batch_B;
        const int64_t K = d.cols_K, R = d.rows_per_ch;
        if (B < 1 || B > static_cast<int>(kMaxBatch) || K <= 0 || R <= 0) throw OpError{kErrBadShape};
        // tf_matrix_core v1 limits (same S_DEC4 checks as the silicon): NT * lpt <= ACT_DEPTH (fused 256),
        // non-Top-K B * rows_per_ch (fused B * 1024) <= OUT_WORDS_CH, K <= 8192
        if (K > 8192 || static_cast<uint32_t>(B) > core_max_batch(d.op, d.flags, static_cast<uint32_t>(R), static_cast<uint32_t>(K)))
            throw OpError{kErrBadShape};
        check_range(d.ch0_word_addr, d.ch0_word_count);
        check_range(d.ch1_word_addr, d.ch1_word_count);
        // streamer reads (core_stream_words): word_count once, x NT for the Top-K lm_head, 1,600 for a slot gate / up
        const uint64_t sw0 = core_stream_words(d, 0), sw1 = core_stream_words(d, 1);
        ddr_rd[0] += static_cast<uint32_t>(sw0);
        ddr_rd[1] += static_cast<uint32_t>(sw1);
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            st.gemm_words += sw0 + sw1;
        }
        const uint64_t cyc = stream_cycles(std::max(sw0, sw1));

        if (d.op == kOpGemmPtq1) {
            exec_ptq1(d, h);
            return cyc;
        }

        PackFmt f;
        ActFmt want;
        switch (d.op) {
            case kOpGemmQ4k: f = PackFmt::Q4_K, want = kActQ8_K; break;
            case kOpGemmQ6k:
            case kOpLmHeadQ6k: f = PackFmt::Q6_K, want = kActQ8_K; break;
            case kOpGemmBf16For32:
                f = PackFmt::BF16_FOR32, want = kActBf16;
                if (!(d.flags & kFlFor32Dir)) throw OpError{kErrBadOp};
                break;
            case kOpGemmBf16Raw: f = PackFmt::BF16_RAW, want = kActBf16; break;
            case kOpGemmF32: f = PackFmt::F32, want = kActF32; break;
            default: throw OpError{kErrBadOp};
        }
        if (d.act_fmt != want) throw OpError{kErrBadOp};
        try {
            check_geometry(f, K);
        } catch (const std::exception&) {
            throw OpError{kErrBadShape};
        }
        if (f != PackFmt::BF16_FOR32) {
            const uint64_t need = packed_words(f, K, R);
            if (d.ch0_word_count != need || d.ch1_word_count != need) throw OpError{kErrWordCount};
        }
        const GgmlType type = pack_fmt_ggml_type(f);
        const size_t rb = ggml_row_bytes(type, K);
        const auto w0 = rows_of(0, d.ch0_word_addr, d.ch0_word_count, f, K, R);
        const auto w1 = rows_of(1, d.ch1_word_addr, d.ch1_word_count, f, K, R);
        const uint8_t* const w[2] = {w0->data(), w1->data()};
        const uint8_t* act = fetch_act(d, act_row_bytes(want, K) * static_cast<size_t>(B));
        std::vector<float> logits(static_cast<size_t>(B) * static_cast<size_t>(2 * R));
        gemm_channels(type, w, rb, K, R, act, B, h, logits.data());
        if (d.op == kOpLmHeadQ6k && (d.flags & kFlTopK)) {
            const int k = d.aux16;
            if (k < 1 || k > static_cast<int>(kMaxTopK) || k > 2 * R) throw OpError{kErrBadShape};
            const size_t pb = size_t{8} * static_cast<size_t>(k);
            uint8_t* dst = bus_to_va(d.host_out_bus_addr, pb * static_cast<size_t>(B));
            if (!dst) throw OpError{kErrPcieRead};
            for (int t = 0; t < B; ++t)
                topk_pairs(logits.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * R), 2 * R, k, d.aux32,
                           dst + pb * static_cast<size_t>(t));
        } else {
            write_rows(d, logits.data(), 2 * R, d.op == kOpLmHeadQ6k ? 0u : d.aux32);
        }
        return cyc;
    }

    void exec_ptq1(const TfFpgaDesc& d, const RefHint& h) {
        const int B = d.batch_B;
        const int64_t K = d.cols_K, R = d.rows_per_ch;
        const bool fused = (d.flags & kFlFusedFfn) != 0, slot = (d.flags & kFlSlotLayout) != 0, fwht = (d.flags & kFlFwhtIn) != 0;
        const int proj = (d.flags & kFlProjMask) >> kFlProjShift;
        constexpr int64_t E = cfg::N_EMBD, F = cfg::FFN_EXP;
        if (fused) {
            if (!slot || !fwht || d.act_fmt != kActF32) throw OpError{kErrBadOp};
            if (K != E || R != E / 2) throw OpError{kErrBadShape};
            if (d.ch0_word_count != kExpSlotWordsPerCh || d.ch1_word_count != kExpSlotWordsPerCh) throw OpError{kErrWordCount};
            std::vector<uint8_t> g(kExpGuBytes), u(kExpGuBytes), dn(kExpDnBytes), words(size_t{kExpSlotWordsPerCh} * kDdrWordBytes);
            for (int c = 0; c < 2; ++c) {
                ddr_read(c, c ? d.ch1_word_addr : d.ch0_word_addr, words.data(), kExpSlotWordsPerCh);
                try {
                    unpack_expert(words.data(), c, g.data(), u.data(), dn.data());
                } catch (const std::exception&) {
                    throw OpError{kErrWordCount};
                }
            }
            const float* x = reinterpret_cast<const float*>(fetch_act(d, static_cast<size_t>(B) * E * 4));
            std::vector<float> out(static_cast<size_t>(B) * E);
            const bool exact = opt.numerics == MockNumerics::kDsp;
            pool->parallel_for(B, [&](int64_t t0, int64_t t1, int) {
                for (int64_t t = t0; t < t1; ++t)
                    ref_expert_ffn(g.data(), u.data(), dn.data(), x + t * E, 1, out.data() + t * E, nullptr, exact);
            });
            write_rows(d, out.data(), E, d.aux32);
            return;
        }
        // single projection
        if (proj > kProjDown) throw OpError{kErrBadOp};
        std::vector<uint8_t> mat;  // full device matrix rows [0, 2R) in GGML layout
        const size_t rb = ggml_row_bytes(GgmlType::PTQ1_0, K);
        if (slot) {
            const bool down = proj == kProjDown;
            if (K != (down ? F : E) || R != (down ? E / 2 : F / 2)) throw OpError{kErrBadShape};
            const uint32_t need = down ? kExpDnWordsPerCh : kExpGuWordsPerCh;
            if (d.ch0_word_count != need || d.ch1_word_count != need) throw OpError{kErrWordCount};
            std::vector<uint8_t> g(kExpGuBytes), u(kExpGuBytes), dn(kExpDnBytes);
            std::vector<uint8_t> words(size_t{kExpSlotWordsPerCh} * kDdrWordBytes);
            for (int c = 0; c < 2; ++c) {
                std::fill(words.begin(), words.end(), uint8_t{0});
                ddr_read(c, c ? d.ch1_word_addr : d.ch0_word_addr, words.data() + (down ? size_t{kExpGuWordsPerCh} * kDdrWordBytes : 0), need);
                try {
                    unpack_expert(words.data(), c, g.data(), u.data(), dn.data());
                } catch (const std::exception&) {
                    throw OpError{kErrWordCount};
                }
            }
            mat = proj == kProjGate ? std::move(g) : proj == kProjUp ? std::move(u) : std::move(dn);
        } else {
            try {
                check_geometry(PackFmt::PTQ1_0, K);
            } catch (const std::exception&) {
                throw OpError{kErrBadShape};
            }
            const uint64_t need = packed_words(PackFmt::PTQ1_0, K, R);
            if (d.ch0_word_count != need || d.ch1_word_count != need) throw OpError{kErrWordCount};
            mat.resize(rb * static_cast<size_t>(2 * R));
            for (int c = 0; c < 2; ++c) {
                const auto r = rows_of(c, c ? d.ch1_word_addr : d.ch0_word_addr, c ? d.ch1_word_count : d.ch0_word_count,
                                       PackFmt::PTQ1_0, K, R);
                std::memcpy(mat.data() + rb * static_cast<size_t>(c * R), r->data(), r->size());
            }
        }
        // activations: Q8_0 wire, or f32 + on-chip FWHT-512 + Q8_0
        std::vector<uint8_t> xq;
        const uint8_t* act = nullptr;
        if (fwht) {
            if (d.act_fmt != kActF32) throw OpError{kErrBadOp};
            const float* x = reinterpret_cast<const float*>(fetch_act(d, static_cast<size_t>(B) * static_cast<size_t>(K) * 4));
            std::vector<float> xr(static_cast<size_t>(B) * static_cast<size_t>(K));
            std::memcpy(xr.data(), x, xr.size() * 4);
            for (int t = 0; t < B; ++t) kern::fwht_rows(xr.data() + static_cast<size_t>(t) * static_cast<size_t>(K), K, cfg::FWHT_BLOCK);
            xq = quantize_act_wire(GgmlType::PTQ1_0, xr.data(), K, B);
            act = xq.data();
        } else {
            if (d.act_fmt != kActQ8_0) throw OpError{kErrBadOp};
            act = fetch_act(d, act_row_bytes(kActQ8_0, K) * static_cast<size_t>(B));
        }
        const uint8_t* const w[2] = {mat.data(), mat.data() + rb * static_cast<size_t>(R)};
        std::vector<float> o(static_cast<size_t>(B) * static_cast<size_t>(2 * R));
        RefHint hh = h;
        if (hh.n_out_full <= 0) hh.n_out_full = 2 * R;
        gemm_channels(GgmlType::PTQ1_0, w, rb, K, R, act, B, hh, o.data());
        write_rows(d, o.data(), 2 * R, d.aux32);
    }

    // ------------------------------------------------------------------------------------------
    void write_status(const TfFpgaDesc& d, uint32_t err, uint64_t cycles) {
        if (d.flags & kFlNoStatus) return;  // suppressed even on error (sticky ERR_FLAGS still records it)
        uint8_t* p = bus_to_va(d.host_status_bus_addr, sizeof(TfFpgaStatus));
        if (!p || (d.host_status_bus_addr & 15u)) return;
        auto* s = reinterpret_cast<TfFpgaStatus*>(p);
        s->cycles_lo = static_cast<uint32_t>(cycles);
        s->cycles_hi = static_cast<uint32_t>(cycles >> 32);
        s->err_flags = err;
        std::atomic_ref<uint32_t>(s->seq_id).store(d.seq_id, std::memory_order_release);  // written last
    }

    void process_one(uint32_t idx) {
        const uint64_t ring_bus = (uint64_t{ring_base_hi.load()} << 32) | ring_base_lo.load();
        const uint8_t* src = bus_to_va(ring_bus + uint64_t{idx} * kDescBytes, kDescBytes);
        TfFpgaDesc d{};
        if (!src) {
            err_flags |= kErrPcieRead | kErrAny;
            return;
        }
        std::memcpy(&d, src, sizeof(d));
        uint32_t err = 0;
        uint64_t cycles = 0;
        const uint64_t c0 = now_cycles();
        if (abort_req.load()) {
            err = kErrAborted;
        } else {
            try {
                cycles = execute(d);
            } catch (const OpError& e) {
                err = e.flags;
            } catch (const std::exception&) {
                err = kErrBadOp;
            }
        }
        if (err) {
            err |= kErrAny;
            if ((err_flags.load() & ~kErrAny) == 0) err_seq = d.seq_id;
            err_flags |= err;
            std::lock_guard<std::mutex> lk(stat_mu);
            ++st.errors;
        }
        busy_cycles += std::max<uint64_t>(1, now_cycles() - c0);
        write_status(d, err, cycles);
        {
            std::lock_guard<std::mutex> lk(stat_mu);
            ++st.descriptors;
        }
    }

    void run_worker() {
        ThreadPoolOptions po;
        po.n_threads = std::max(1, opt.compute_threads);
        po.pin_threads = false;
        po.spin_us = 50;
        pool = std::make_unique<ThreadPool>(po);
        const auto spin = std::chrono::microseconds(std::max(0, opt.worker_spin_us));
        while (!stop.load()) {
            const uint32_t mask = (1u << ring_size_log2.load()) - 1;
            const uint32_t h = head.load(), t = tail.load();
            if ((ring_ctrl.load() & 1u) && h != t) {
                in_flight = true;
                process_one(h);
                const uint32_t nh = (h + 1) & mask;
                head.store(nh);
                desc_done.fetch_add(1);
                if (ring_ctrl.load() & 2u) {
                    const uint64_t wb = (uint64_t{head_wb_hi.load()} << 32) | head_wb_lo.load();
                    if (uint8_t* p = bus_to_va(wb, 4)) std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(p)).store(nh, std::memory_order_release);
                }
                if (nh == tail.load()) abort_req = false;
                in_flight = false;
                continue;
            }
            // idle: spin briefly (low doorbell latency), then sleep until the next doorbell
            const auto t0 = std::chrono::steady_clock::now();
            bool work = false;
            while (std::chrono::steady_clock::now() - t0 < spin) {
                if (stop.load() || ((ring_ctrl.load() & 1u) && head.load() != tail.load())) {
                    work = true;
                    break;
                }
                _mm_pause();
            }
            if (work) continue;
            std::unique_lock<std::mutex> lk(mu);
            sleeping = true;
            cv.wait(lk, [&] { return stop.load() || ((ring_ctrl.load() & 1u) && head.load() != tail.load()); });
            sleeping = false;
        }
        pool.reset();
    }

    void kick() {
        if (sleeping.load()) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
    }
};

// ---------------------------------------------------------------------------------------------

MockFpgaTransport::MockFpgaTransport(const MockOptions& opt) : p_(std::make_unique<Impl>(opt)) {}

MockFpgaTransport::~MockFpgaTransport() { close(); }

void MockFpgaTransport::open() {
    if (p_->open) return;
    p_->stop = false;
    p_->t_open = std::chrono::steady_clock::now();
    p_->worker = std::thread([this] { p_->run_worker(); });
    p_->open = true;
}

void MockFpgaTransport::close() noexcept {
    if (!p_ || !p_->open) return;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->stop = true;
        p_->cv.notify_all();
    }
    if (p_->worker.joinable()) p_->worker.join();
    dma_free();
    p_->open = false;
}

bool MockFpgaTransport::is_open() const noexcept { return p_->open; }

uint32_t MockFpgaTransport::read32(uint32_t off) {
    Impl& s = *p_;
    if (!s.open) throw std::logic_error("MockFpgaTransport::read32: not open");
    if (off & 3u || off >= reg::kBar0Bytes) throw std::invalid_argument("MockFpgaTransport::read32: bad offset");
    switch (off) {
        case reg::kShellId: return kShellId;
        case reg::kCaps: return kCaps;
        case reg::kCaps2: return kCaps2;
        case reg::kPortIndex: return 0;
        case reg::kScratch: return s.scratch;
        case reg::kCounter: return static_cast<uint32_t>(s.now_cycles());
        case reg::kId: return kPcieId;
        case reg::kTemp: return (5u << 28) | 461u;  // ~47.1 C
        case reg::kVersion: return kAbiVersion;
        case reg::kClkHz: return s.opt.clk_hz;
        case reg::kActBufBytes: return 512u * 1024u;
        case reg::kChunkShift: return kChunkShiftBits;
        case reg::kChunkCount: return kChunkCountMax;
        case reg::kTimeLo: {
            const uint64_t c = s.now_cycles();
            s.time_hi_latch = static_cast<uint32_t>(c >> 32);
            return static_cast<uint32_t>(c);
        }
        case reg::kTimeHi: return s.time_hi_latch;
        case reg::kStatus: {
            const bool busy = s.in_flight.load() || s.head.load() != s.tail.load();
            uint32_t v = 0;
            if (s.ring_ctrl.load() & 1u) v |= kStRingEnabled;
            if (busy) v |= kStBusy;
            else v |= kStIdle;
            if (s.err_flags.load()) v |= kStError;
            if (s.ddr_ready()) v |= kStDdrReady;
            if ((s.quiesce_req.load() & 1u) && !busy) v |= kStQuiesced;
            return v;
        }
        case reg::kErrFlags: return s.err_flags;
        case reg::kErrSeq: return s.err_seq;
        case reg::kRingBaseLo: return s.ring_base_lo;
        case reg::kRingBaseHi: return s.ring_base_hi;
        case reg::kRingSizeLog2: return s.ring_size_log2;
        case reg::kRingCtrl: return s.ring_ctrl;
        case reg::kRingHead: return s.head;
        case reg::kRingTail: return s.tail;
        case reg::kHeadWbLo: return s.head_wb_lo;
        case reg::kHeadWbHi: return s.head_wb_hi;
        case reg::kDescDone: return s.desc_done;
        case reg::kBusyCycles: return static_cast<uint32_t>(s.busy_cycles.load());
        case reg::kDdrRdCh0: return s.ddr_rd[0];
        case reg::kDdrRdCh1: return s.ddr_rd[1];
        case reg::kDdrStatus:
            return kDdrEccOff | kDdrCh0CalPass | (s.opt.fail_calibration ? kDdrCh1CalFail : kDdrCh1CalPass);
        case reg::kDdrQuiesce: {
            const uint32_t r = s.quiesce_req.load() & 1u;
            const bool busy = s.in_flight.load() || s.head.load() != s.tail.load();
            return r | (r && !busy ? 2u : 0u);
        }
        case reg::kDdrInfo: return kDdrInfoValue;
        case reg::kDdrWordsCh: return kDdrWordsPerCh;
        case reg::kDdrWordBytes: return kDdrWordBytes;
        case reg::kDdrClkHz: return kDdrUserClkHz;
        case reg::kMapHashLo: return s.map_hash_lo;
        case reg::kMapHashHi: return s.map_hash_hi;
        default: return 0;  // reserved / write-only (chunk table) read as 0
    }
}

void MockFpgaTransport::write32(uint32_t off, uint32_t v) {
    Impl& s = *p_;
    if (!s.open) throw std::logic_error("MockFpgaTransport::write32: not open");
    if (off & 3u || off >= reg::kBar0Bytes) throw std::invalid_argument("MockFpgaTransport::write32: bad offset");
    if (off >= reg::kChunkTable && off < reg::kChunkTable + 8 * reg::kChunkTableEntries) {
        const uint32_t i = (off - reg::kChunkTable) / 8;
        if ((off & 4u) == 0)
            s.chunk_lo_pending[i] = v;
        else
            s.chunk_table[i] = (uint64_t{v} << 32) | s.chunk_lo_pending[i];
        return;
    }
    switch (off) {
        case reg::kScratch: s.scratch = v; break;
        case reg::kDoorbell: {
            const uint32_t cmd = v >> kDbCmdShift;
            if (cmd == kDbTail) {
                s.tail = v & 0xFFFFu & ((1u << s.ring_size_log2.load()) - 1);
                {
                    std::lock_guard<std::mutex> lk(s.stat_mu);
                    ++s.st.doorbells;
                }
                s.kick();
            } else if (cmd == kDbReset) {
                if (!s.in_flight.load() && s.head.load() == s.tail.load()) {
                    s.head = 0;
                    s.tail = 0;
                    s.err_flags = 0;
                    s.err_seq = 0;
                    s.abort_req = false;
                }
            } else if (cmd == kDbAbort) {
                if (s.in_flight.load() || s.head.load() != s.tail.load()) s.abort_req = true;
            }
            break;
        }
        case reg::kErrFlags: s.err_flags &= ~v; break;
        case reg::kRingBaseLo: s.ring_base_lo = v; break;
        case reg::kRingBaseHi: s.ring_base_hi = v; break;
        case reg::kRingSizeLog2:
            if (v >= kRingSizeLog2Min && v <= kRingSizeLog2Max) s.ring_size_log2 = v;
            break;
        case reg::kRingCtrl:
            s.ring_ctrl = v & 3u;
            s.kick();
            break;
        case reg::kHeadWbLo: s.head_wb_lo = v; break;
        case reg::kHeadWbHi: s.head_wb_hi = v; break;
        case reg::kDdrQuiesce: s.quiesce_req = v & 1u; break;
        case reg::kMapHashLo: s.map_hash_lo = v; break;
        case reg::kMapHashHi: s.map_hash_hi = v; break;
        default: break;  // RO registers ignore writes
    }
}

std::span<const DmaChunk> MockFpgaTransport::dma_alloc(uint32_t n) {
    Impl& s = *p_;
    if (!s.open) throw std::logic_error("MockFpgaTransport::dma_alloc: not open");
    if (n < 1 || n > kChunkCountMax) throw std::invalid_argument("MockFpgaTransport::dma_alloc: 1..64 chunks");
    dma_free();
    for (uint32_t i = 0; i < n; ++i) {
        auto* va = static_cast<uint8_t*>(_aligned_malloc(kChunkBytes, 4096));
        if (!va) {
            dma_free();
            throw std::bad_alloc();
        }
        std::memset(va, 0, kChunkBytes);
        s.raw.push_back(va);
        s.chunks.push_back(DmaChunk{va, kFakeBusBase + uint64_t{i} * kFakeBusStride});
    }
    return s.chunks;
}

void MockFpgaTransport::dma_free() noexcept {
    Impl& s = *p_;
    s.chunks.clear();
    for (uint8_t* p : s.raw) _aligned_free(p);
    s.raw.clear();
}

std::span<const DmaChunk> MockFpgaTransport::dma_chunks() const noexcept { return p_->chunks; }

void MockFpgaTransport::set_ref_hint(uint32_t seq_id, const RefHint& hint) {
    std::lock_guard<std::mutex> lk(p_->hint_mu);
    p_->hints[seq_id] = hint;
}

void MockFpgaTransport::ddr_write(int ch, uint32_t a, const uint8_t* src, uint64_t n) {
    if (ch < 0 || ch > 1 || uint64_t{a} + n > p_->opt.ddr_words_per_ch) throw std::out_of_range("MockFpgaTransport::ddr_write");
    p_->ddr_write(ch, a, src, n);
}

void MockFpgaTransport::ddr_read(int ch, uint32_t a, uint8_t* dst, uint64_t n) const {
    if (ch < 0 || ch > 1 || uint64_t{a} + n > p_->opt.ddr_words_per_ch) throw std::out_of_range("MockFpgaTransport::ddr_read");
    p_->ddr_read(ch, a, dst, n);
}

uint64_t MockFpgaTransport::ddr_committed_bytes() const {
    std::lock_guard<std::mutex> lk(p_->ddr_mu);
    return p_->committed;
}

MockStats MockFpgaTransport::stats() const {
    std::lock_guard<std::mutex> lk(p_->stat_mu);
    return p_->st;
}

}  // namespace tritfabric::fpga
