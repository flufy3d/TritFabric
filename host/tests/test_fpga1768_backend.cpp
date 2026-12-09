// TritFabric — WP-3.1a FPGA 1768 driver backend against the offline MockFpgaTransport.
// (Never touches the live PCIe board.)
//
//   1. BAR0 contract of the mock tf_shell (+ calibration-failure negative case)
//   2. ring protocol: OP_NOP round trips, error records (bad op / address / shape, sticky
//      ERR_FLAGS + RW1C clear), host-window (bit 63) addressing, multi-descriptor batches
//   3. OP_DMA_H2D_DDR / OP_DMA_D2H_DDR loopback on Ch0 and Ch1 (bit-exact, also via the back door)
//   4. all 78 WP-2.1 golden vectors executed by the mock from DDR4 words (M3 numerics: bit-exact
//      vs out_ref, exact Top-K) + the compact set in DSP numerics (vs out_exact)
//   5. Qwen4Engine + Fpga1768Backend(mock) with 50/50 trunk / lm_head TP AND Hit/Miss MoE active:
//      full 4.50 GiB map upload (read-back verified), oracle "short" prompt prefill + 64 greedy
//      tokens == oracle generated_tokens and logits bit-identical (rel L2 == 0) to the host-only
//      engine at every step; B = 64 prefill chunk and B = 4 speculative verify bit-identical too.
//   6. WP-3.1b (--images-dir DIR): XXH64 test vectors; a rebalanced split (hc 0.25, hc_up 0.125, q4k
//      0.375, lm_head 0.45, router host-only) planned in parallel, written as pre-packed images (ch0 / ch1 / manifest),
//      signature checks (split / map changes rejected), image upload into a fresh mock, BAR0 MAP_HASH
//      residency check (+ rejected after one corrupted DDR4 word), a corrupted image byte rejected by
//      the piece XXH64, and the engine on that map with moe_host_share = 4: greedy tokens and logits
//      bit-identical to the host-only engine. WP-3.2: the image directory also carries a prefill phase
//      image (prefill partner that fits below the decode expert base -> decode map unchanged); manifest
//      prefill record, file trunk images == live packing, and a prefill -> decode round trip on the mock
//      after which the decode image is resident again.
//   7. WP-3.2 ADR 0007 (with --images-dir): the rebalanced decode map + the 100% K-quant prefill map with
//      a raised shared expert region; corrupted RAM image rejected by the switch read-back (MAP_HASH 0, no
//      stale device region, recovery); DDR4 == prefill image and expert slots untouched after the switch;
//      a 64-token chunk on the prefill map and prefill -> switch -> greedy decode on the decode map are
//      bit-identical to the host-only engine (mock M3 numerics).
//   8. WP-3.3 (--mb-only, CTest fpga1768_microbatch): interleaved micro-batch prefill on a mixed-split prefill
//      map (host + device rows in every K-quant group, hot experts with MoE host share 0 / 2): every logits row
//      of a 160-token chunk and a 500-token prompt (202-token chunks: u0 / u1 = 100 / 102, pools straddling the
//      boundary, a chunk starting at position 202) + greedy decode == the serial engine == host-only, bit for bit.
//
// Usage: test_fpga1768_backend [--model GGUF] [--golden DIR] [--oracle-dir DIR] [--hotness JSON]
//                              [--threads N] [--n-gen N] [--skip-engine] [--skip-golden]
//                              [--images-dir DIR] [--variant-only] [--variant-n-gen N] [--phase-only] [--mb-only]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/engine.hpp"
#include "tritfabric/fpga1768_backend.hpp"
#include "tritfabric/fpga_gate_g4.hpp"
#include "tritfabric/fpga_image.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_transport.hpp"
#include "tritfabric/json_lite.hpp"
#include "tritfabric/thread_pool.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_ORACLE_ROOT
#define TRITFABRIC_ORACLE_ROOT "E:/Projects/TritFabric/runs/oracle"
#endif
#ifndef TRITFABRIC_GOLDEN_DIR
#define TRITFABRIC_GOLDEN_DIR "E:/Projects/TritFabric/runs/fpga-golden"
#endif

using namespace tritfabric;
using namespace tritfabric::fpga;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;

bool check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
    return ok;
}

std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof(b), f, ap);
    va_end(ap);
    return b;
}

// ---- 1. BAR0 ---------------------------------------------------------------------------------
void test_bar0() {
    std::printf("[1] mock BAR0 contract\n");
    MockFpgaTransport t;
    t.open();
    const Bar0Check c = check_bar0_contract(t);
    check(c.ok, "check_bar0_contract passes" + (c.ok ? std::string() : ": " + c.error));
    check(c.id == kPcieId && c.shell_id == kShellId && c.caps == kCaps && c.version == kAbiVersion,
          fmt("ID 0x%08X SHELL_ID 0x%08X CAPS 0x%08X VERSION 0x%08X", c.id, c.shell_id, c.caps, c.version));
    check((c.ddr_status & 3u) == 3u && (c.ddr_status & kDdrEccOff), fmt("DDR_STATUS 0x%08X: Ch0 + Ch1 calibrated, ECC off", c.ddr_status));
    check(c.temp_c > 20 && c.temp_c < 95, fmt("TEMP 0x%08X decodes to %.1f C", c.temp_raw, c.temp_c));
    t.write32(reg::kScratch, 0xC0FFEE42u);
    check(t.read32(reg::kScratch) == 0xC0FFEE42u, "SCRATCH read back");
    // (the mock's TIME counter follows steady_clock, which ticks every 100 ns on Windows: two back-to-back reads may
    // land in one tick, so poll for up to 10 ms)
    const uint32_t lo1 = t.read32(reg::kTimeLo);
    uint32_t lo2 = lo1;
    for (const auto tq = std::chrono::steady_clock::now();
         lo2 == lo1 && std::chrono::steady_clock::now() - tq < std::chrono::milliseconds(10);)
        lo2 = t.read32(reg::kTimeLo);
    check(lo2 != lo1, "TIME_LO advances");
    t.close();

    MockOptions bad;
    bad.fail_calibration = true;
    MockFpgaTransport tb(bad);
    tb.open();
    const Bar0Check cb = check_bar0_contract(tb);
    check(!cb.ok && cb.error.find("Ch1") != std::string::npos, "calibration failure is rejected: " + cb.error);
    FpgaRing ring;
    ring.open(tb, RingConfig{4, 6});
    TfFpgaDesc d{};
    d.op = kOpDmaD2hDdr;
    d.ch0_word_count = 1;
    d.host_out_bus_addr = ring.chunk(1).bus;
    check(ring.run1(d).err_flags & kErrDdrNotReady, "DDR op with an uncalibrated channel -> ERR_DDR_NOT_READY");
    ring.close();
}

// ---- 2. ring ---------------------------------------------------------------------------------
void test_ring() {
    std::printf("[2] ring protocol\n");
    MockFpgaTransport t;
    t.open();
    FpgaRing ring;
    RingConfig rc;
    rc.n_chunks = 8;
    rc.ring_log2 = 6;  // 64 entries: the 1000 NOPs wrap the ring many times
    ring.open(t, rc);
    const G4NopResult nop = g4_nop_latency(ring, 1000);
    check(nop.errors == 0, fmt("1000 OP_NOP round trips through a 64-entry ring (wraps), median %.2f us p99 %.2f us (modeled)",
                               nop.med_us, nop.p99_us));
    // batch of 40 NOPs with one doorbell, per-descriptor status
    for (int i = 0; i < 40; ++i) {
        TfFpgaDesc d{};
        ring.enqueue(d);
    }
    const RingTicket tk = ring.doorbell();
    const RingResult r = ring.wait(tk);
    check(tk.count == 40 && r.err_flags == 0, "40 descriptors published by one doorbell, all records clean");
    check(t.read32(reg::kRingHead) == t.read32(reg::kRingTail), "RING_HEAD == RING_TAIL after completion");

    auto run_err = [&](TfFpgaDesc d) { return ring.run1(d).err_flags; };
    TfFpgaDesc bad_op{};
    bad_op.op = 0x7F;
    bad_op.batch_B = 1;
    check((run_err(bad_op) & kErrBadOp) != 0, "unknown opcode -> ERR_BAD_OP");
    TfFpgaDesc bad_addr{};
    bad_addr.op = kOpDmaD2hDdr;
    bad_addr.ch0_word_addr = kDdrWordsPerCh - 4;
    bad_addr.ch0_word_count = 8;
    bad_addr.host_out_bus_addr = ring.chunk(1).bus;
    check((run_err(bad_addr) & kErrBadAddr) != 0, "word range past 2^25 -> ERR_BAD_ADDR");
    TfFpgaDesc bad_shape{};
    bad_shape.op = kOpGemmQ4k;
    bad_shape.act_fmt = kActQ8_K;
    bad_shape.batch_B = 0;
    bad_shape.cols_K = 2048;
    bad_shape.rows_per_ch = 16;
    check((run_err(bad_shape) & kErrBadShape) != 0, "batch_B = 0 -> ERR_BAD_SHAPE");
    // tf_matrix_core v1 limits (reports/m4-wp22-rtl-fit.md 6.1): the mock rejects what the silicon rejects
    auto shape_err = [&](uint8_t op, uint8_t af, uint16_t fl, int B, uint32_t R, uint32_t K) {
        TfFpgaDesc s{};
        s.op = op;
        s.act_fmt = af;
        s.flags = fl;
        s.batch_B = static_cast<uint16_t>(B);
        s.rows_per_ch = R;
        s.cols_K = K;
        s.aux16 = (fl & kFlTopK) ? 8 : 0;
        s.host_act_bus_addr = ring.chunk(1).bus;
        s.host_out_bus_addr = ring.chunk(2).bus;
        return (run_err(s) & kErrBadShape) != 0;
    };
    check(shape_err(kOpGemmQ6k, kActQ8_K, 0, 11, 3072, 2048) && !shape_err(kOpGemmQ6k, kActQ8_K, 0, 10, 3072, 2048),
          "Q6_K R = 3072: B = 11 -> ERR_BAD_SHAPE (B * R > OUT_WORDS_CH), B = 10 not a shape error");
    check(shape_err(kOpLmHeadQ6k, kActQ8_K, 0, 1, 62080, 2048) && !shape_err(kOpLmHeadQ6k, kActQ8_K, kFlTopK, 64, 62080, 2048),
          "LM_HEAD 62,080 rows / ch without FL_TOPK -> ERR_BAD_SHAPE at B = 1; with FL_TOPK B = 64 accepted");
    check(shape_err(kOpGemmBf16For32, kActBf16, kFlFor32Dir, 17, 64, 8192) && shape_err(kOpGemmF32, kActF32, 0, 33, 128, 2048) &&
              shape_err(kOpGemmPtq1, kActF32, kFlFwhtIn | kFlFusedFfn | kFlSlotLayout, 33, 1024, 2048),
          "FOR-32 K = 8192 B = 17, F32 K = 2048 B = 33, fused FFN B = 33 -> ERR_BAD_SHAPE (activation depth / fused outputs)");
    TfFpgaDesc bad_wc{};
    bad_wc.op = kOpGemmQ4k;
    bad_wc.act_fmt = kActQ8_K;
    bad_wc.batch_B = 1;
    bad_wc.cols_K = 2048;
    bad_wc.rows_per_ch = 16;
    bad_wc.ch0_word_count = bad_wc.ch1_word_count = 255;  // 16 rows x 16 words = 256
    bad_wc.host_act_bus_addr = ring.chunk(1).bus;
    bad_wc.host_out_bus_addr = ring.chunk(2).bus;
    check((run_err(bad_wc) & kErrWordCount) != 0, "Q4_K word count != geometry -> ERR_WORD_COUNT");
    TfFpgaDesc bad_pcie{};
    bad_pcie.op = kOpDmaH2dDdr;
    bad_pcie.ch0_word_count = 4;
    bad_pcie.host_act_bus_addr = 0x1234'5678'0000ull;  // not a pinned chunk
    check((run_err(bad_pcie) & kErrPcieRead) != 0, "DMA from an unmapped bus address -> ERR_PCIE_READ");
    const uint32_t sticky = ring.read_err_flags();
    check((sticky & (kErrBadOp | kErrBadAddr | kErrBadShape | kErrWordCount | kErrPcieRead | kErrAny)) ==
              (kErrBadOp | kErrBadAddr | kErrBadShape | kErrWordCount | kErrPcieRead | kErrAny),
          fmt("sticky ERR_FLAGS 0x%08X is the union of every failure", sticky));
    ring.clear_errors();
    check(ring.read_err_flags() == 0 && !(t.read32(reg::kStatus) & kStError), "ERR_FLAGS RW1C clear");

    // host-window addressing: bit 63 offset in chunk 3 -> CHUNK_TABLE[3]
    std::vector<uint8_t> words(72 * 10);
    for (size_t i = 0; i < words.size(); ++i) words[i] = static_cast<uint8_t>(i * 7 + 3);
    std::memcpy(ring.chunk(3).va + 4096, words.data(), words.size());
    TfFpgaDesc h2d{};
    h2d.op = kOpDmaH2dDdr;
    h2d.ch0_word_addr = 1000;
    h2d.ch0_word_count = 5;
    h2d.ch1_word_addr = 2000;
    h2d.ch1_word_count = 5;
    h2d.host_act_bus_addr = kHostWindowBit | (3ull * kChunkBytes + 4096);
    check(ring.run1(h2d).err_flags == 0, "H2D through the host window (bit 63, chunk table entry 3)");
    std::vector<uint8_t> b0(72 * 5), b1(72 * 5);
    t.ddr_read(0, 1000, b0.data(), 5);
    t.ddr_read(1, 2000, b1.data(), 5);
    check(std::memcmp(b0.data(), words.data(), 360) == 0 && std::memcmp(b1.data(), words.data() + 360, 360) == 0,
          "H2D packing: bytes [0, 72 c0) -> Ch0, [72 c0, 72 (c0 + c1)) -> Ch1");
    ring.close();
    t.close();
}

// ---- 3. loopback -----------------------------------------------------------------------------
void test_loopback() {
    std::printf("[3] H2D / D2H loopback\n");
    MockFpgaTransport t;
    t.open();
    FpgaRing ring;
    ring.open(t, RingConfig{});
    const std::vector<G4LoopResult> lb = g4_loopback(ring, 0x0010'0000u);
    for (const G4LoopResult& L : lb)
        check(L.bit_exact, fmt("Ch%d: %.1f MiB H2D -> D2H bit-exact (%llu bad words), modeled %.2f / %.2f GB/s", L.ch,
                               static_cast<double>(L.bytes) / (1 << 20), static_cast<unsigned long long>(L.mismatched_words),
                               L.h2d_dev_gbps, L.d2h_dev_gbps));
    ring.close();
    t.close();
}

// ---- 4. golden vectors -------------------------------------------------------------------------
void test_golden(const fs::path& golden) {
    std::printf("[4] WP-2.1 golden vectors executed by the mock from DDR4 words\n");
    {
        MockFpgaTransport t;
        t.open();
        FpgaRing ring;
        ring.open(t, RingConfig{});
        G4Options go;
        go.vectors_dir = golden / "vectors";
        go.verbose = true;
        const G4GoldenReport r = g4_golden(ring, go);
        int full = 0, compact = 0, topk = 0, topk_ok = 0;
        for (const G4CaseResult& c : r.cases) {
            (c.set == "full" ? full : compact)++;
            if (c.topk) {
                ++topk;
                topk_ok += c.topk_sets_equal;
            }
        }
        check(r.n == 78 && full == 39 && compact == 39, fmt("%d vectors (%d full + %d compact)", r.n, full, compact));
        check(r.n_pass == r.n, fmt("%d / %d pass (weights read back, rel L2 <= 1e-3, no error flags)", r.n_pass, r.n));
        check(r.n_bit_exact == r.n && r.max_rel_l2_ref == 0.0, fmt("%d / %d bit-exact vs M3 out_ref (max rel L2 %.3g)", r.n_bit_exact, r.n, r.max_rel_l2_ref));
        check(topk == 6 && topk_ok == topk, fmt("lm_head Top-K index sets exact on %d / %d vectors", topk_ok, topk));
        check(r.n_bw_gated > 0 && r.n_bw_pass == r.n_bw_gated,
              fmt("modeled effective DDR4 bandwidth >= 30 GB/s on %d / %d full-size vectors", r.n_bw_pass, r.n_bw_gated));
        ring.close();
        t.close();
    }
    {
        MockOptions mo;
        mo.numerics = MockNumerics::kDsp;
        MockFpgaTransport t(mo);
        t.open();
        FpgaRing ring;
        ring.open(t, RingConfig{});
        G4Options go;
        go.vectors_dir = golden / "vectors";
        go.set = "compact";
        go.verbose = false;
        const G4GoldenReport r = g4_golden(ring, go);
        double max_exact = 0;
        for (const G4CaseResult& c : r.cases) max_exact = std::max(max_exact, c.rel_l2_exact);
        check(r.n == 39 && r.n_pass == r.n, fmt("DSP numerics (RTL target): %d / %d compact vectors within 1e-3 of M3 (max %.3g)", r.n_pass, r.n,
                                                r.max_rel_l2_ref));
        check(max_exact <= 1e-6, fmt("DSP numerics == exporter's out_exact (max rel L2 %.3g)", max_exact));
        ring.close();
        t.close();
    }
}

// ---- 5. engine end to end ----------------------------------------------------------------------
double rel_l2(std::span<const float> a, std::span<const float> b, size_t* bit_diff) {
    double num = 0, den = 0;
    size_t bd = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        num += d * d;
        den += static_cast<double>(b[i]) * b[i];
        bd += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    if (bit_diff) *bit_diff = bd;
    return std::sqrt(num / std::max(den, 1e-300));
}

int32_t argmax_row(std::span<const float> r) {
    return static_cast<int32_t>(std::max_element(r.begin(), r.end()) - r.begin());
}

struct Trace {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;  // prefill + every decode step
    double ms = 0;
};

Trace greedy(Qwen4Engine& e, const std::vector<int32_t>& prompt, int n_gen) {
    Trace tr;
    e.reset();
    const auto t0 = fpga::qpc_now();
    std::span<const float> lg = e.forward(prompt, 0);
    tr.logits.emplace_back(lg.begin(), lg.end());
    for (int i = 0; i < n_gen; ++i) {
        const int32_t tok = argmax_row(tr.logits.back());
        tr.tokens.push_back(tok);
        if (i + 1 == n_gen) break;
        const int32_t one[1] = {tok};
        lg = e.forward(std::span<const int32_t>(one, 1), e.n_past());
        tr.logits.emplace_back(lg.begin(), lg.end());
    }
    tr.ms = fpga::qpc_us(fpga::qpc_now() - t0) * 1e-3;
    return tr;
}

void print_tel(const char* what, const FpgaTelemetry& t, double n_tok) {
    const uint64_t slots = t.hot_expert_hits + t.hot_expert_misses;
    std::printf("    %s: %llu doorbells, %llu descriptors (TP %llu in %llu groups, MoE %llu in %llu layers), "
                "hot hits %llu / misses %llu (%.2f%% on FPGA), %llu FPGA cycles (modeled), PCIe sync %.1f ms (blocked %.1f ms), "
                "payload %.1f KiB/token up + %.1f KiB/token down, %llu flushes\n",
                what, static_cast<unsigned long long>(t.total_doorbells), static_cast<unsigned long long>(t.total_descriptors),
                static_cast<unsigned long long>(t.tp_descriptors), static_cast<unsigned long long>(t.tp_groups),
                static_cast<unsigned long long>(t.moe_descriptors), static_cast<unsigned long long>(t.moe_layers),
                static_cast<unsigned long long>(t.hot_expert_hits), static_cast<unsigned long long>(t.hot_expert_misses),
                slots ? 100.0 * static_cast<double>(t.hot_expert_hits) / static_cast<double>(slots) : 0.0,
                static_cast<unsigned long long>(t.total_fpga_cycles), t.total_pcie_sync_us * 1e-3, t.total_wait_us * 1e-3,
                static_cast<double>(t.act_bytes) / 1024.0 / n_tok, static_cast<double>(t.out_bytes) / 1024.0 / n_tok,
                static_cast<unsigned long long>(t.flushes));
}

// ---- 6. WP-3.1b ------------------------------------------------------------------------------
void test_xxh64() {
    // libxxhash 0.8.4 reference values (python-xxhash 4.1.0); the xsum sanity buffer exercises the 8-byte tail
    // (14 bytes) and the 32-byte stripes (222 bytes)
    {
        std::vector<uint8_t> sb(222);
        uint64_t g = 2654435761ull;
        for (auto& b : sb) {
            b = static_cast<uint8_t>(g >> 56);
            g *= 11400714785074694797ull;
        }
        check(xxh64(sb.data(), 14) == 0x8282DCC4994E35C8ull && xxh64(sb.data(), 14, 2654435761ull) == 0xC3BD6BF63DEB6DF0ull &&
                  xxh64(sb.data(), 222) == 0xB641AE8CB691C174ull && xxh64(sb.data(), 222, 2654435761ull) == 0x20CB8AB7AE10C14Aull,
              fmt("XXH64 xsum sanity buffer: len 14 = 0x%016llX, len 222 = 0x%016llX (want 0x8282DCC4994E35C8 / 0xB641AE8CB691C174)",
                  static_cast<unsigned long long>(xxh64(sb.data(), 14)), static_cast<unsigned long long>(xxh64(sb.data(), 222))));
    }
    const char* s1 = "Nobody inspects the spammish repetition";
    check(xxh64("", 0) == 0xEF46DB3751D8E999ull, fmt("XXH64(\"\") = 0x%016llX (want 0xEF46DB3751D8E999)", static_cast<unsigned long long>(xxh64("", 0))));
    check(xxh64(s1, std::strlen(s1)) == 0xFBCEA83C8A378BF1ull,
          fmt("XXH64(\"%s\") = 0x%016llX (want 0xFBCEA83C8A378BF1)", s1, static_cast<unsigned long long>(xxh64(s1, std::strlen(s1)))));
    check(xxh64("xxhash", 6) == 0x32DD38952C4BC720ull, fmt("XXH64(\"xxhash\") = 0x%016llX (want 0x32DD38952C4BC720)",
                                                           static_cast<unsigned long long>(xxh64("xxhash", 6))));
    check(xxh64("xxhash", 6, 20141025) == 0xB559B98D844E0635ull, fmt("XXH64(\"xxhash\", seed 20141025) = 0x%016llX (want 0xB559B98D844E0635)",
                                                                     static_cast<unsigned long long>(xxh64("xxhash", 6, 20141025))));
}

struct RefRun {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;
    std::vector<int32_t> p64;  // 64-token prefill chunk
    std::vector<float> ref64;  // its 64 host-only logits rows
};

void test_variant(const Qwen4Model& model, const fs::path& model_path, const fs::path& hot_path, const HotnessData& hot,
                  const std::vector<int32_t>& prompt, const RefRun& ref, const EngineOptions& eo, int threads, const fs::path& dir,
                  int n_gen);
void test_phase(const Qwen4Model& model, const HotnessData& hot, const std::vector<int32_t>& prompt, const RefRun& ref, const EngineOptions& eo,
                int threads, int n_gen);
void test_microbatch(const Qwen4Model& model, const HotnessData& hot, int threads, int n_gen);

void test_engine(const fs::path& model_path, const fs::path& oracle_dir, const fs::path& hot_path, const fs::path& golden,
                 int threads, int n_gen, const fs::path& images_dir, bool variant_only, int variant_n_gen, bool phase_only,
                 bool mb_only) {
    std::printf("[5] Qwen4Engine + Fpga1768Backend(mock): 50/50 trunk / lm_head TP + Hit/Miss MoE\n");
    const json::Value man = json::parse_file(oracle_dir / "manifest.json");
    const std::vector<int32_t> prompt = man.get("prompt_tokens")->ints();
    const std::vector<int32_t> oracle_gen = man.get("generated_tokens")->ints();
    n_gen = std::min<int>(n_gen, static_cast<int>(oracle_gen.size()));

    Qwen4Model model(model_path);
    const HotnessData hot = load_hotness(hot_path);
    if (mb_only) {  // WP-3.3: the micro-batch pipeline regression alone
        test_microbatch(model, hot, threads, std::min(variant_n_gen, n_gen));
        return;
    }
    const DdrMap map = plan_ddr_map(model.w, hot);
    {
        const json::Value mj = json::parse_file(golden / "ddr4_map.json");
        char h[32];
        std::snprintf(h, sizeof(h), "0x%016llX", static_cast<unsigned long long>(map.hash));
        check(mj.get("map_hash")->str() == h, std::string("planned map == frozen runs/fpga-golden/ddr4_map.json (") + h + ")");
    }

    EngineOptions eo;
    eo.max_ctx = 1024;
    eo.max_chunk = 64;
    eo.max_logit_rows = 64;
    eo.max_verify = 4;
    eo.n_threads = threads;

    // ---- host-only reference
    Trace ref;
    std::vector<float> ref64, refv;
    const std::vector<int32_t> p64 = [&] {
        std::vector<int32_t> v = prompt;
        for (int32_t t : oracle_gen)
            if (v.size() < 64) v.push_back(t);
        return v;
    }();
    const std::vector<int32_t> vtok(oracle_gen.begin(), oracle_gen.begin() + 4);
    {
        Qwen4Engine A(model, eo);
        ref = greedy(A, prompt, n_gen);
        A.reset();
        const std::span<const float> l64 = A.forward(p64, 0, true);
        ref64.assign(l64.begin(), l64.end());
        A.reset();
        A.forward(prompt, 0);
        const std::span<const float> lv = A.verify(vtok);
        refv.assign(lv.begin(), lv.end());
        A.accept(4);
    }
    size_t same = 0;
    for (int i = 0; i < n_gen; ++i) same += ref.tokens[static_cast<size_t>(i)] == oracle_gen[static_cast<size_t>(i)];
    check(same == static_cast<size_t>(n_gen), fmt("host-only engine: %zu / %d greedy tokens == oracle (%.2f tok/s incl. prefill)", same, n_gen,
                                                  1000.0 * n_gen / ref.ms));
    if (phase_only) {  // WP-3.2: the ADR 0007 phase-switch regression alone (no image files)
        RefRun rr{ref.tokens, ref.logits, p64, ref64};
        test_phase(model, hot, prompt, rr, eo, threads, std::min(variant_n_gen, n_gen));
        return;
    }
    if (!images_dir.empty()) {
        RefRun rr{ref.tokens, ref.logits, p64, ref64};
        test_variant(model, model_path, hot_path, hot, prompt, rr, eo, threads, images_dir, std::min(variant_n_gen, n_gen));
        test_phase(model, hot, prompt, rr, eo, threads, std::min(variant_n_gen, n_gen));
    }
    if (variant_only) return;

    // ---- mock FPGA: upload the full 4.50 GiB map
    MockOptions mo;
    mo.compute_threads = 4;
    MockFpgaTransport mock(mo);
    Fpga1768Options bo;
    Fpga1768Backend be(mock, bo);
    be.open();
    UploadReport up;
    {
        ThreadPoolOptions po;
        po.n_threads = threads;
        po.pin_threads = false;
        ThreadPool pool(po);
        up = be.upload_model_weights(model.w, map, &pool);
    }
    check(up.mismatches == 0 && up.verified_pieces > 0,
          fmt("upload: %.3f GiB DDR4 (%.3f GiB payload) in %llu H2D descriptors / %llu doorbells, %.2f s (pack %.2f s), "
              "%llu pieces (%.1f MiB) read back with D2H, 0 mismatches",
              static_cast<double>(up.ddr_bytes) / (1ull << 30), static_cast<double>(up.payload_bytes) / (1ull << 30),
              static_cast<unsigned long long>(up.descriptors), static_cast<unsigned long long>(up.doorbells), up.seconds, up.pack_seconds,
              static_cast<unsigned long long>(up.verified_pieces), static_cast<double>(up.verified_bytes) / (1 << 20)));
    check(mock.read32(reg::kMapHashLo) == static_cast<uint32_t>(map.hash) && mock.read32(reg::kMapHashHi) == static_cast<uint32_t>(map.hash >> 32),
          "BAR0 MAP_HASH records the loaded map");
    {  // spot-check: one expert slot and the lm_head tail read straight from the mock DDR
        std::vector<uint8_t> want, got(size_t{kExpSlotWordsPerCh} * kDdrWordBytes);
        const uint32_t s = map.n_slots - 1;
        pack_slot(model.w, map, s, 1, want);
        mock.ddr_read(1, map.expert_base + s * kExpSlotWordsPerCh, got.data(), kExpSlotWordsPerCh);
        check(want == got, "last expert slot (Ch1) in mock DDR == pack_slot");
    }

    // the engine below is destroyed before the backend (declared after it)
    EngineOptions eb = eo;
    eb.accel = &be;
    Qwen4Engine B(model, eb);
    check(be.device_matrices() > 300, fmt("backend owns the device half of %d trunk / lm_head matrices", be.device_matrices()));
    check(be.supports_moe_offload(), "Hit/Miss MoE co-execution enabled");

    be.reset_telemetry();
    const Trace dev = greedy(B, prompt, n_gen);
    const FpgaTelemetry tel_gen = be.telemetry();
    size_t dsame = 0, steps_exact = 0, bit_diff_total = 0;
    double max_rel = 0;
    for (int i = 0; i < n_gen; ++i) dsame += dev.tokens[static_cast<size_t>(i)] == oracle_gen[static_cast<size_t>(i)];
    for (size_t s = 0; s < ref.logits.size() && s < dev.logits.size(); ++s) {
        size_t bd = 0;
        const double r = rel_l2(dev.logits[s], ref.logits[s], &bd);
        max_rel = std::max(max_rel, r);
        bit_diff_total += bd;
        steps_exact += bd == 0;
    }
    check(dsame == static_cast<size_t>(n_gen), fmt("FPGA(mock) engine: %zu / %d greedy tokens == oracle generated_tokens", dsame, n_gen));
    check(steps_exact == ref.logits.size() && max_rel == 0.0,
          fmt("logits bit-identical to the host-only engine at %zu / %zu steps (prefill + decode), max rel L2 %.3g, %zu differing floats",
              steps_exact, ref.logits.size(), max_rel, bit_diff_total));
    print_tel("decode run (prefill 18 + 64 tokens)", tel_gen, static_cast<double>(prompt.size()) + n_gen);
    check(tel_gen.hot_expert_hits > 0 && tel_gen.hot_expert_misses > 0 && tel_gen.tp_groups > 0,
          fmt("both paths exercised: %llu TP groups, %llu hot hits, %llu cold misses",
              static_cast<unsigned long long>(tel_gen.tp_groups), static_cast<unsigned long long>(tel_gen.hot_expert_hits),
              static_cast<unsigned long long>(tel_gen.hot_expert_misses)));
    std::printf("    host-only %.1f ms vs FPGA(mock) %.1f ms for prefill + %d tokens (mock compute; not a performance number)\n", ref.ms,
                dev.ms, n_gen);

    // ---- B = 64 prefill chunk (TP n_total = 64, MoE up to 64 tokens per expert descriptor)
    be.reset_telemetry();
    B.reset();
    const std::span<const float> d64 = B.forward(p64, 0, true);
    size_t bd64 = 0;
    const double r64 = rel_l2(d64, ref64, &bd64);
    check(bd64 == 0, fmt("B = 64 prefill chunk: all 64 logits rows bit-identical (rel L2 %.3g)", r64));
    print_tel("B = 64 prefill", be.telemetry(), 64.0);

    // ---- B = 4 speculative verify (decode numerics per row)
    be.reset_telemetry();
    B.reset();
    B.forward(prompt, 0);
    const std::span<const float> dv = B.verify(vtok);
    size_t bdv = 0;
    const double rv = rel_l2(dv, refv, &bdv);
    B.accept(4);
    check(bdv == 0, fmt("B = 4 speculative verify: 4 logits rows bit-identical (rel L2 %.3g)", rv));
    print_tel("B = 4 verify (+ 18-token prefill)", be.telemetry(), 22.0);

    const MockStats ms = mock.stats();
    std::printf("    mock: %llu doorbells, %llu descriptors, %.2f GiB H2D, %.2f GiB streamed by GEMMs, %llu errors, unpack cache %llu hits / %llu misses, "
                "%.2f GiB DDR committed\n",
                static_cast<unsigned long long>(ms.doorbells), static_cast<unsigned long long>(ms.descriptors),
                static_cast<double>(ms.h2d_words) * 72 / (1ull << 30), static_cast<double>(ms.gemm_words) * 72 / (1ull << 30),
                static_cast<unsigned long long>(ms.errors), static_cast<unsigned long long>(ms.cache_hits),
                static_cast<unsigned long long>(ms.cache_misses), static_cast<double>(mock.ddr_committed_bytes()) / (1ull << 30));
    check(ms.errors == 0, "no descriptor failed in the mock");
}

void test_variant(const Qwen4Model& model, const fs::path& model_path, const fs::path& hot_path, const HotnessData& hot,
                  const std::vector<int32_t>& prompt, const RefRun& ref, const EngineOptions& eo, int threads, const fs::path& dir,
                  int n_gen) {
    std::printf("[6] WP-3.1b: rebalanced split + pre-packed images + residency check + MoE host share (mock)\n");
    test_xxh64();
    ThreadPoolOptions po;
    po.n_threads = threads;
    po.pin_threads = false;
    ThreadPool pool(po);
    const DdrMap frozen = plan_ddr_map(model.w, hot);
    {
        PlanOptions p2;
        p2.pool = &pool;
        check(plan_ddr_map(model.w, hot, p2).hash == frozen.hash, "parallel planner (default split) reproduces the frozen map hash");
    }
    SplitConfig sp;
    sp[SplitClass::Hc] = 0.25;
    sp[SplitClass::HcUp] = 0.125;
    sp[SplitClass::Q4K] = 0.375;
    sp[SplitClass::LmHead] = 0.45;
    sp[SplitClass::F32] = 0.0;  // router entirely on the host (no DDR4 region)
    PlanOptions plo;
    plo.split = sp;
    plo.pool = &pool;
    const DdrMap map = plan_ddr_map(model.w, hot, plo);
    const std::string verr = verify_ddr_map(map);
    check(verr.empty(), "rebalanced map invariants" + (verr.empty() ? std::string() : ": " + verr));
    check(map.hash != frozen.hash && map.n_slots > frozen.n_slots && map.host_only.size() == frozen.host_only.size() + 40,
          fmt("rebalanced map {%s}: hash 0x%016llX != frozen, %u expert slots (frozen %u, +%u), %zu host-only matrices (+40 routers)",
              map.split.describe().c_str(), static_cast<unsigned long long>(map.hash), map.n_slots, frozen.n_slots, map.n_slots - frozen.n_slots,
              map.host_only.size()));
    bool rows_ok = true;
    for (const Region& r : map.regions) {
        if (r.kind != RegionKind::Trunk && r.kind != RegionKind::LmHead) continue;
        const double f = map.split[split_class_of(r.name, r.type, r.kind == RegionKind::LmHead)];
        const int64_t D = r.split.dev_end - r.split.dev_begin;
        // rebalanced Q6_K stripes are whole 3-row bundles; classes left at 0.5 keep the frozen split (tail bundles allowed)
        rows_ok = rows_ok && D == device_rows(r.M, f, r.fmt) && D % 2 == 0 && r.split.ch_rows[0] == r.split.ch_rows[1] &&
                  (r.fmt != PackFmt::Q6_K || f == 0.5 || r.split.ch_rows[0] % 3 == 0);
    }
    check(rows_ok, "every device region holds device_rows(M, f) rows in lockstep stripes (rebalanced Q6_K: whole 3-row bundles)");

    // WP-3.2 (ADR 0007): a prefill partner whose K-quant trunk fits below this decode map's own expert base
    // leaves the decode map bit-identical (same hash); the image directory then carries both phases
    const PhaseMaps pair = plan_phase_maps(model.w, hot, plo, prefill_split(0.5, 0.5, -1.0));
    check(pair.decode.hash == map.hash && pair.expert_base == map.expert_base && same_expert_region(pair.decode, pair.prefill) &&
              pair.prefill.trunk_end <= map.expert_base && verify_ddr_map(pair.prefill).empty(),
          fmt("phase pair (prefill q4k 0.5 / q6k 0.5): decode map unchanged (0x%016llX), prefill map 0x%016llX trunk end %u <= shared expert base %u",
              static_cast<unsigned long long>(pair.decode.hash), static_cast<unsigned long long>(pair.prefill.hash), pair.prefill.trunk_end, pair.expert_base));
    const ImageSignature sig = make_image_signature(*model.gguf, model_path, hot_path, map);
    const ImageWriteReport wr = write_fpga_images(model.w, map, hot, sig, dir, &pool, &pair.prefill);
    check(wr.words_per_ch == map.used_words[0] && wr.n_pieces == (wr.words_per_ch + kImagePieceWords - 1) / kImagePieceWords,
          fmt("images written: 2 x %llu words (%.3f GiB) in %llu pieces, pack %.1f s + writes %.1f s", static_cast<unsigned long long>(wr.words_per_ch),
              static_cast<double>(wr.bytes_total) / (1ull << 30), static_cast<unsigned long long>(wr.n_pieces), wr.pack_seconds, wr.write_seconds));
    const ImageManifest man = read_image_manifest(dir);
    check(image_mismatch(dir, man, sig).empty() && man.sig.map_hash == map.hash && man.ch[0].root == wr.root[0] && man.ch[1].root == wr.root[1],
          "manifest round trip: signature matches, roots match the writer");
    check(man.prefill.present && man.prefill.map_hash == pair.prefill.hash && man.prefill.ch[0].words == pair.expert_base &&
              prefill_image_mismatch(dir, man, pair.prefill).empty() && !prefill_image_mismatch(dir, man, pair.decode).empty(),
          fmt("manifest prefill record: map 0x%016llX, 2 x %llu words in %zu pieces; a different map is rejected",
              static_cast<unsigned long long>(man.prefill.map_hash), static_cast<unsigned long long>(man.prefill.ch[0].words),
              man.prefill.ch[0].pieces.size()));
    const uint64_t pf_words = prefill_switch_words(pair);
    const TrunkImage pf_file = read_trunk_image(dir / man.prefill.ch[0].file, dir / man.prefill.ch[1].file, pf_words, man.prefill.ch[0].words,
                                                man.prefill.ch[0].pieces, man.prefill.ch[1].pieces, pair.prefill.hash, &pool);
    const TrunkImage pf_pack = pack_trunk_image(model.w, pair.prefill, pf_words, &pool);
    check(pf_words < pair.expert_base && pf_words >= pair.prefill.trunk_end && pf_words % kImagePieceWords == 0 && pf_file.n_words == pf_words &&
              pf_file.ch[0] == pf_pack.ch[0] && pf_file.ch[1] == pf_pack.ch[1] && pf_file.pieces[0] == pf_pack.pieces[0] &&
              pf_file.pieces[1] == pf_pack.pieces[1],
          fmt("prefill trunk image (switch-in range: whole pieces to the trunk end, %llu < %u words): file read (%.2f s) == live packing "
              "(%.2f s), %.1f MiB, %llu pieces",
              static_cast<unsigned long long>(pf_words), pair.expert_base, pf_file.seconds, pf_pack.seconds,
              static_cast<double>(pf_file.bytes()) / 1048576.0, static_cast<unsigned long long>(pf_file.n_pieces())));
    const TrunkImage dec_file = read_trunk_image(dir / man.ch[0].file, dir / man.ch[1].file, pair.expert_base, man.ch[0].words, man.ch[0].pieces,
                                                 man.ch[1].pieces, map.hash, &pool);
    const TrunkImage dec_pack = pack_trunk_image(model.w, map, map.expert_base, &pool);
    {
        const size_t nb = size_t{map.expert_base} * kDdrWordBytes;
        check(dec_file.n_words >= map.expert_base && dec_file.n_words % kImagePieceWords == 0 &&
                  std::memcmp(dec_file.ch[0].data(), dec_pack.ch[0].data(), nb) == 0 && std::memcmp(dec_file.ch[1].data(), dec_pack.ch[1].data(), nb) == 0,
              fmt("decode trunk image: %llu words read (whole pieces, manifest-verified) == live packing below the expert base",
                  static_cast<unsigned long long>(dec_file.n_words)));
    }
    {
        ImageSignature s2 = sig;
        s2.split[SplitClass::Hc] = 0.30;
        const std::string why = image_mismatch(dir, man, s2);
        check(!why.empty(), "a different split is rejected: " + why);
        const std::string why2 = image_mismatch(dir, man, make_image_signature(*model.gguf, model_path, hot_path, frozen));
        check(!why2.empty(), "the frozen map's signature is rejected: " + why2);
    }

    MockOptions mo;
    mo.compute_threads = 4;
    MockFpgaTransport mock(mo);
    Fpga1768Options bo;
    bo.moe_host_share = 4;
    Fpga1768Backend be(mock, bo);
    be.open();
    check(!be.resident_matches(man, map, 16, nullptr, &pool), "a fresh mock DDR4 is not resident (MAP_HASH 0)");
    const UploadReport up = be.upload_images(dir, man, map, &pool);
    check(up.mismatches == 0 && up.verified_pieces > 2 && up.descriptors == man.n_pieces(),
          fmt("image upload: %.3f GiB in %llu H2D descriptors, %.2f s (file reads %.2f s, xxh64 %.2f s), %llu pieces read back, 0 mismatches",
              static_cast<double>(up.ddr_bytes) / (1ull << 30), static_cast<unsigned long long>(up.descriptors), up.seconds, up.read_seconds,
              up.hash_seconds, static_cast<unsigned long long>(up.verified_pieces)));
    {  // the image bytes in DDR4 == pack_slot / pack_region of the same map
        std::vector<uint8_t> want, got(size_t{kExpSlotWordsPerCh} * kDdrWordBytes);
        const uint32_t sl = map.n_slots - 1;
        pack_slot(model.w, map, sl, 0, want);
        mock.ddr_read(0, map.expert_base + sl * kExpSlotWordsPerCh, got.data(), kExpSlotWordsPerCh);
        check(want == got, "last expert slot (Ch0) in mock DDR4 == pack_slot");
    }
    UploadReport rr;
    const bool resident = be.resident_matches(man, map, 16, &rr, &pool);
    check(resident && rr.mismatches == 0 && rr.verified_pieces > 2,
          fmt("resident: MAP_HASH == map and %llu read-back pieces match (%.3f s)", static_cast<unsigned long long>(rr.verified_pieces), rr.seconds));
    {
        uint8_t w[kDdrWordBytes];
        mock.ddr_read(1, 100, w, 1);
        w[7] ^= 0x10;
        mock.ddr_write(1, 100, w, 1);
        check(!be.resident_matches(man, map, 16, nullptr, &pool), "one flipped DDR4 bit in piece 0 (Ch1) -> not resident");
        w[7] ^= 0x10;
        mock.ddr_write(1, 100, w, 1);
    }
    {  // a corrupted image byte is caught by its piece hash before it is sent
        const fs::path f1 = dir / man.ch[1].file;
        const uint64_t off = 3 * kImagePieceBytes + 12345;
        FILE* f = _wfopen(f1.c_str(), L"r+b");
        uint8_t b = 0;
        _fseeki64(f, static_cast<int64_t>(off), SEEK_SET);
        std::fread(&b, 1, 1, f);
        const uint8_t nb = static_cast<uint8_t>(b ^ 0x5A);
        _fseeki64(f, static_cast<int64_t>(off), SEEK_SET);
        std::fwrite(&nb, 1, 1, f);
        std::fclose(f);
        std::string what;
        try {
            be.upload_images(dir, man, map, &pool);
        } catch (const std::exception& e) {
            what = e.what();
        }
        check(what.find("XXH64") != std::string::npos, "corrupted image byte rejected: " + what);
        check(mock.read32(reg::kMapHashLo) == 0 && mock.read32(reg::kMapHashHi) == 0, "MAP_HASH stays 0 after the failed load");
        f = _wfopen(f1.c_str(), L"r+b");
        _fseeki64(f, static_cast<int64_t>(off), SEEK_SET);
        std::fwrite(&b, 1, 1, f);
        std::fclose(f);
        const UploadReport up2 = be.upload_images(dir, man, map, &pool);
        check(up2.mismatches == 0, "restored image uploads again");
    }

    EngineOptions eb = eo;
    eb.accel = &be;
    Qwen4Engine B(model, eb);
    check(be.supports_moe_offload() && be.device_matrices() > 250,
          fmt("engine on the rebalanced map: device rows of %d matrices, host FOR-32 %.1f MiB", be.device_matrices(),
              static_cast<double>(B.for32_bytes()) / 1048576.0));
    be.reset_telemetry();
    const Trace dev = greedy(B, prompt, n_gen);
    const FpgaTelemetry tel = be.telemetry();
    size_t tok_same = 0, rows_exact = 0, bd_total = 0;
    double max_rel = 0;
    for (int i = 0; i < n_gen; ++i) tok_same += dev.tokens[static_cast<size_t>(i)] == ref.tokens[static_cast<size_t>(i)];
    const size_t nr = std::min(dev.logits.size(), std::min(ref.logits.size(), static_cast<size_t>(n_gen)));
    for (size_t k = 0; k < nr; ++k) {
        size_t bd = 0;
        max_rel = std::max(max_rel, rel_l2(dev.logits[k], ref.logits[k], &bd));
        bd_total += bd;
        rows_exact += bd == 0;
    }
    check(tok_same == static_cast<size_t>(n_gen) && rows_exact == nr && max_rel == 0.0,
          fmt("rebalanced + host share: %zu / %d greedy tokens and %zu / %zu logits rows bit-identical to host-only (max rel L2 %.3g, %zu differing floats)",
              tok_same, n_gen, rows_exact, nr, max_rel, bd_total));
    print_tel("rebalanced decode run", tel, static_cast<double>(prompt.size()) + n_gen);
    check(tel.hot_expert_shared > 0 && tel.hot_expert_hits > 0 && tel.flushes == 0,
          fmt("host share active: %llu resident slots on the host, %llu on the device, 0 arena flushes",
              static_cast<unsigned long long>(tel.hot_expert_shared), static_cast<unsigned long long>(tel.hot_expert_hits)));
    uint64_t cls_desc = 0;
    for (int c = 0; c < kDevClasses; ++c) cls_desc += tel.cls[c].descriptors;
    check(cls_desc == tel.tp_descriptors + tel.moe_descriptors && tel.cls[static_cast<int>(SplitClass::F32)].descriptors == 0,
          fmt("per-class telemetry covers all %llu descriptors; no router descriptor (router host-only)", static_cast<unsigned long long>(cls_desc)));

    // WP-3.2: phase round trip on this mock from the image files: prefill map, a 64-token chunk on it, back to
    // the decode map; the decode image is then resident again (MAP_HASH + read-back incl. expert pieces)
    {
        const SwitchReport s1 = be.switch_map(pair.prefill, pf_file, &pool);
        B.replan_accel();
        be.set_moe_host_share(2);
        check(s1.mismatches == 0 && s1.bytes == 2ull * pf_words * kDdrWordBytes && mock.read32(reg::kMapHashLo) == static_cast<uint32_t>(pair.prefill.hash) &&
                  mock.read32(reg::kMapHashHi) == static_cast<uint32_t>(pair.prefill.hash >> 32),
              fmt("switch -> prefill (file image): %.1f MiB in %llu H2D descriptors, %llu pieces read back, MAP_HASH = prefill map",
                  static_cast<double>(s1.bytes) / 1048576.0, static_cast<unsigned long long>(s1.descriptors),
                  static_cast<unsigned long long>(s1.verified_pieces)));
        B.reset();
        const std::span<const float> d64 = B.forward(ref.p64, 0, true);
        size_t bd = 0;
        const double r64 = rel_l2(d64, ref.ref64, &bd);
        check(bd == 0, fmt("prefill map (q4k / q6k 0.5, host BF16 / F32 / lm_head, MoE host share 2): 64-token chunk, 64 logits rows bit-identical "
                           "to host-only (rel L2 %.3g)", r64));
        const SwitchReport s2 = be.switch_map(map, dec_file, &pool);
        B.replan_accel();
        be.set_moe_host_share(4);
        UploadReport rr2;
        const bool res2 = be.resident_matches(man, map, 4, &rr2, &pool);
        check(s2.mismatches == 0 && res2 && rr2.mismatches == 0,
              fmt("switch -> decode (file image, %llu words = whole pieces): the decode image is resident again (%llu pieces incl. expert slots "
                  "read back, 0 mismatches)",
                  static_cast<unsigned long long>(dec_file.n_words), static_cast<unsigned long long>(rr2.verified_pieces)));
    }
}

// ---- 7. WP-3.2 (ADR 0007) phase switch with the expert region raised ------------------------------------
void test_phase(const Qwen4Model& model, const HotnessData& hot, const std::vector<int32_t>& prompt, const RefRun& ref, const EngineOptions& eo,
                int threads, int n_gen) {
    std::printf("[7] WP-3.2 ADR 0007: decode <-> 100%% K-quant prefill map (shared expert region), mock M3 numerics\n");
    ThreadPoolOptions po;
    po.n_threads = threads;
    po.pin_threads = false;
    ThreadPool pool(po);
    // the WP-3.1b rebalanced decode split + the ADR 0007 prefill map (whole K-quant trunk on the device)
    PlanOptions plo;
    plo.bf16_fmt = PackFmt::BF16_RAW;
    plo.split[SplitClass::Hc] = 0.28;
    plo.split[SplitClass::HcUp] = 0.25;
    plo.split[SplitClass::Q4K] = 0.38;
    plo.split[SplitClass::Q6K] = 0.47;
    plo.split[SplitClass::LmHead] = 0.45;
    plo.split[SplitClass::Bf16] = 0.20;
    plo.split[SplitClass::F32] = 0.65;
    plo.pool = &pool;
    const DdrMap standalone = plan_ddr_map(model.w, hot, plo);
    const PhaseMaps pm = plan_phase_maps(model.w, hot, plo, prefill_split(1.0, 1.0, -1.0));
    bool host_classes = true, kq_all = true;
    for (const Region& r : pm.prefill.regions) {
        if (r.kind == RegionKind::LmHead) host_classes = false;
        if (r.kind != RegionKind::Trunk) continue;
        if (r.type != GgmlType::Q4_K && r.type != GgmlType::Q6_K) host_classes = false;
        if (r.fmt == PackFmt::Q4_K && r.split.dev_begin != 0) kq_all = false;                    // Q4_K: every row on the device
        if (r.fmt == PackFmt::Q6_K && r.split.dev_end - r.split.dev_begin != r.M - r.M % 6) kq_all = false;  // Q6_K: whole 3-row bundles
    }
    check(verify_ddr_map(pm.decode).empty() && verify_ddr_map(pm.prefill).empty() && same_expert_region(pm.decode, pm.prefill) &&
              pm.decode.expert_base == pm.prefill.expert_base && pm.prefill.trunk_end > standalone.expert_base && pm.decode.hash != standalone.hash &&
              pm.decode.n_slots < standalone.n_slots && pm.decode.trunk_end == standalone.trunk_end,
          fmt("phase pair: prefill trunk end %u > standalone decode expert base %u -> shared expert base %u, %u slots (standalone %u), both "
              "maps valid, identical slot tables",
              pm.prefill.trunk_end, standalone.expert_base, pm.expert_base, pm.decode.n_slots, standalone.n_slots));
    check(host_classes && kq_all, "prefill map: only Q4_K / Q6_K trunk regions (every BF16 / F32 / lm_head row host-only), whole K-quant matrices");

    MockOptions mo;
    mo.compute_threads = 4;
    MockFpgaTransport mock(mo);
    Fpga1768Options bo;
    bo.moe_host_share = 4;
    Fpga1768Backend be(mock, bo);
    be.open();
    const UploadReport up = be.upload_model_weights(model.w, pm.decode, &pool);
    check(up.mismatches == 0, fmt("paired decode map uploaded by live packing: %.3f GiB in %.2f s", static_cast<double>(up.ddr_bytes) / (1ull << 30), up.seconds));
    const TrunkImage img_pf = pack_trunk_image(model.w, pm.prefill, prefill_switch_words(pm), &pool);
    const TrunkImage img_dec = pack_trunk_image(model.w, pm.decode, pm.expert_base, &pool);
    check(prefill_switch_words(pm) == pm.expert_base, "100% K-quant prefill trunk ends at the shared expert base: both directions rewrite [0, expert_base)");
    std::vector<uint8_t> slot_before(size_t{kExpSlotWordsPerCh} * kDdrWordBytes), slot_after(slot_before.size());
    mock.ddr_read(1, pm.expert_base, slot_before.data(), kExpSlotWordsPerCh);  // the lowest expert slot (Ch1)

    EngineOptions eb = eo;
    eb.accel = &be;
    Qwen4Engine B(model, eb);
    be.set_pool(&B.pool());
    const int dev_decode = be.device_matrices();

    // a corrupted RAM image is caught by the read-back; MAP_HASH stays 0 and every device region is dropped
    {
        TrunkImage bad = img_pf;
        bad.ch[0][1000] ^= 0x01;  // piece 0 is always read back
        std::string what;
        try {
            be.switch_map(pm.prefill, bad, &pool);
        } catch (const std::exception& e) {
            what = e.what();
        }
        check(what.find("mismatch") != std::string::npos && mock.read32(reg::kMapHashLo) == 0 && mock.read32(reg::kMapHashHi) == 0 &&
                  be.device_matrices() == 0,
              "corrupted trunk image rejected by the switch read-back (MAP_HASH 0, no stale device region): " + what);
        // recover: restore the decode trunk words (the backend bound nothing; rebind via the residency check)
        be.bind_map(pm.prefill);  // expert region identical; the trunk words are rewritten next
        const SwitchReport rs = be.switch_map(pm.decode, img_dec, &pool);
        B.replan_accel();
        check(rs.mismatches == 0 && be.device_matrices() == dev_decode && be.resident_trunk_matches(pm.decode, img_dec, 1, &pool),
              "recovered: decode trunk rewritten and fully read back (every piece), engine re-planned");
    }

    // ---- switch -> prefill: DDR4 words [0, expert_base) == the prefill image, expert slots untouched
    be.reset_telemetry();
    const SwitchReport s1 = be.switch_map(pm.prefill, img_pf, &pool);
    be.set_moe_host_share(0);
    B.replan_accel();
    {
        std::vector<uint8_t> got(size_t{kImagePieceWords} * kDdrWordBytes);
        bool same = true;
        for (int c = 0; c < 2; ++c)
            for (uint64_t k = 0; k < img_pf.n_pieces(); k += 7) {
                const uint64_t n = img_pf.piece_word_count(k);
                mock.ddr_read(c, static_cast<uint32_t>(k * kImagePieceWords), got.data(), n);
                same = same && std::memcmp(got.data(), img_pf.ch[c].data() + k * kImagePieceBytes, static_cast<size_t>(n * kDdrWordBytes)) == 0;
            }
        mock.ddr_read(1, pm.expert_base, slot_after.data(), kExpSlotWordsPerCh);
        int dev_bf16 = 0;
        for (const Region& r : pm.prefill.regions) dev_bf16 += r.kind == RegionKind::Trunk && r.type == GgmlType::BF16;
        check(same && slot_after == slot_before && s1.bytes == 2ull * pm.expert_base * kDdrWordBytes && dev_bf16 == 0 &&
                  mock.read32(reg::kMapHashLo) == static_cast<uint32_t>(pm.prefill.hash),
              fmt("switch -> prefill: %.1f MiB (= [0, expert_base) x 2 ch) in %llu descriptors; DDR4 == prefill image (every 7th piece), lowest "
                  "expert slot untouched, MAP_HASH = prefill map, %d device matrices",
                  static_cast<double>(s1.bytes) / 1048576.0, static_cast<unsigned long long>(s1.descriptors), be.device_matrices()));
    }
    // prefill on the prefill map (K-quant 100% device, everything else host) == host-only, bit for bit
    B.reset();
    const std::span<const float> d64 = B.forward(ref.p64, 0, true);
    size_t bd64 = 0;
    const double r64 = rel_l2(d64, ref.ref64, &bd64);
    const FpgaTelemetry tp = be.telemetry();
    check(bd64 == 0 && tp.cls[static_cast<int>(SplitClass::Hc)].descriptors == 0 && tp.cls[static_cast<int>(SplitClass::HcUp)].descriptors == 0 &&
              tp.cls[static_cast<int>(SplitClass::LmHead)].descriptors == 0 && tp.cls[static_cast<int>(SplitClass::F32)].descriptors == 0 &&
              tp.cls[static_cast<int>(SplitClass::Q4K)].descriptors > 0 && tp.hot_expert_shared == 0,
          fmt("prefill map, 64-token chunk: 64 logits rows bit-identical to host-only (rel L2 %.3g); device classes q4k %llu / q6k %llu / moe %llu "
              "descriptors, 0 hc / hc_up / lm_head / f32, MoE host share 0",
              r64, static_cast<unsigned long long>(tp.cls[static_cast<int>(SplitClass::Q4K)].descriptors),
              static_cast<unsigned long long>(tp.cls[static_cast<int>(SplitClass::Q6K)].descriptors),
              static_cast<unsigned long long>(tp.cls[kDevClassMoe].descriptors)));

    // ---- the real flow: prefill (prefill map) -> switch -> greedy decode (decode map) == host-only
    B.reset();
    std::span<const float> lg = B.forward(prompt, 0);
    std::vector<std::vector<float>> rows{std::vector<float>(lg.begin(), lg.end())};
    const SwitchReport s2 = be.switch_map(pm.decode, img_dec, &pool);
    be.set_moe_host_share(4);
    B.replan_accel();
    std::vector<int32_t> toks;
    for (int i = 0; i < n_gen; ++i) {
        const int32_t tok = argmax_row(rows.back());
        toks.push_back(tok);
        if (i + 1 == n_gen) break;
        const int32_t one[1] = {tok};
        lg = B.forward(std::span<const int32_t>(one, 1), B.n_past());
        rows.emplace_back(lg.begin(), lg.end());
    }
    size_t same_tok = 0, rows_exact = 0;
    double max_rel = 0;
    for (int i = 0; i < n_gen; ++i) same_tok += toks[static_cast<size_t>(i)] == ref.tokens[static_cast<size_t>(i)];
    for (size_t k = 0; k < rows.size() && k < ref.logits.size(); ++k) {
        size_t bd = 0;
        max_rel = std::max(max_rel, rel_l2(rows[k], ref.logits[k], &bd));
        rows_exact += bd == 0;
    }
    check(s2.mismatches == 0 && mock.read32(reg::kMapHashLo) == static_cast<uint32_t>(pm.decode.hash) && be.device_matrices() == dev_decode,
          fmt("switch -> decode: %.1f MiB, MAP_HASH = decode map, %d device matrices again", static_cast<double>(s2.bytes) / 1048576.0, be.device_matrices()));
    check(same_tok == static_cast<size_t>(n_gen) && rows_exact == rows.size() && max_rel == 0.0,
          fmt("prefill (prefill map) -> switch -> decode (decode map, host share 4): %zu / %d greedy tokens and %zu / %zu logits rows "
              "bit-identical to host-only (max rel L2 %.3g)",
              same_tok, n_gen, rows_exact, rows.size(), max_rel));
    check(mock.stats().errors == 0, "no descriptor failed in the mock");
}

// ---- 8. WP-3.3 interleaved micro-batch prefill (Host || FPGA pipeline) ---------------------------------
// A prefill map with mixed K-quant row splits (host and device rows in every K-quant group) and hot-expert
// offload with and without a MoE host share, mock M3 numerics: chunks run as two interleaved micro-batches
// (auto mode: the prefill map keeps every filler stage host-only) and must equal the serial engine and the
// host-only engine bit for bit. Chunk size 202: u0 / u1 = 100 / 102 tokens, so indexer pools straddle the
// micro-batch boundary, and the second chunk starts at position 202 (not a multiple of the pool size 4).
// Every logits row of a 160-token chunk is compared, then a 500-token prompt (chunks 202 + 202 micro-batched,
// 96 serial) followed by greedy decode steps (the recurrent / KV / indexer state after the pipeline).
void test_microbatch(const Qwen4Model& model, const HotnessData& hot, int threads, int n_gen) {
    std::printf("[8] WP-3.3 interleaved micro-batch prefill vs serial vs host-only (prefill map, mock M3 numerics)\n");
    ThreadPoolOptions po;
    po.n_threads = threads;
    po.pin_threads = false;
    ThreadPool pool(po);
    PlanOptions plo;
    plo.bf16_fmt = PackFmt::BF16_RAW;
    plo.split[SplitClass::Hc] = 0.28;
    plo.split[SplitClass::HcUp] = 0.25;
    plo.split[SplitClass::Q4K] = 0.38;
    plo.split[SplitClass::Q6K] = 0.47;
    plo.split[SplitClass::LmHead] = 0.45;
    plo.split[SplitClass::Bf16] = 0.20;
    plo.split[SplitClass::F32] = 0.65;
    plo.pool = &pool;
    const PhaseMaps pm = plan_phase_maps(model.w, hot, plo, prefill_split(0.6, 0.55, 0.8));

    EngineOptions eo;
    eo.max_ctx = 1024;
    eo.max_chunk = 202;
    eo.max_logit_rows = 160;
    eo.n_threads = threads;
    uint64_t seed = 0x3355AA11u;
    auto next_tok = [&] {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<int32_t>((seed >> 33) % 200000u) + 1000;
    };
    std::vector<int32_t> p160(160), p500(500);
    for (int32_t& t : p160) t = next_tok();
    for (int32_t& t : p500) t = next_tok();

    struct Out {
        std::vector<float> rows160;
        std::vector<std::vector<float>> steps;  // last prefill row + decode rows
        std::vector<int32_t> toks;
        double ms = 0;
    };
    auto run = [&](Qwen4Engine& e) {
        Out o;
        e.reset();
        const std::span<const float> l160 = e.forward(p160, 0, true);
        o.rows160.assign(l160.begin(), l160.end());
        e.reset();
        const auto t0 = std::chrono::steady_clock::now();
        std::span<const float> lg = e.forward(p500, 0);
        o.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        o.steps.emplace_back(lg.begin(), lg.end());
        for (int i = 0; i < n_gen; ++i) {
            const int32_t tok = argmax_row(o.steps.back());
            o.toks.push_back(tok);
            const int32_t one[1] = {tok};
            lg = e.forward(std::span<const int32_t>(one, 1), e.n_past());
            o.steps.emplace_back(lg.begin(), lg.end());
        }
        return o;
    };
    Out ref;
    {
        Qwen4Engine A(model, eo);
        ref = run(A);
    }

    MockOptions mo;
    mo.compute_threads = 4;
    MockFpgaTransport mock(mo);
    Fpga1768Options bo;
    Fpga1768Backend be(mock, bo);
    be.open();
    const UploadReport up = be.upload_model_weights(model.w, pm.decode, &pool);
    const TrunkImage img_pf = pack_trunk_image(model.w, pm.prefill, prefill_switch_words(pm), &pool);
    const SwitchReport s1 = be.switch_map(pm.prefill, img_pf, &pool);
    check(up.mismatches == 0 && s1.mismatches == 0, fmt("decode map uploaded, switched to the prefill map (q4k 0.6 / q6k 0.55): %.1f MiB", static_cast<double>(s1.bytes) / 1048576.0));

    auto compare = [&](const Out& o, const char* what) {
        size_t bd = 0;
        const double r = rel_l2(o.rows160, ref.rows160, &bd);
        size_t steps_exact = 0, bd_all = 0;
        for (size_t k = 0; k < o.steps.size() && k < ref.steps.size(); ++k) {
            size_t b = 0;
            rel_l2(o.steps[k], ref.steps[k], &b);
            steps_exact += b == 0;
            bd_all += b;
        }
        const bool toks_same = o.toks == ref.toks;
        check(bd == 0 && steps_exact == ref.steps.size() && toks_same,
              fmt("%s: 160 / 160 logits rows of a 160-token chunk (rel L2 %.3g, %zu differing floats); 500-token prompt (chunks 202 / 202 / 96) "
                  "+ %d greedy steps: %zu / %zu logits rows bit-identical, tokens %s",
                  what, r, bd, n_gen, steps_exact, ref.steps.size(), toks_same ? "identical" : "DIFFER"));
        (void)bd_all;
    };
    // a 4-chunk pinned pool: every micro-batch group overflows the arena (flushes while tickets are outstanding,
    // ring wrap-around under the fence) — same bits
    {
        MockOptions ms;
        ms.compute_threads = 4;
        MockFpgaTransport mock2(ms);
        Fpga1768Options bo2;
        bo2.ring.n_chunks = 4;
        bo2.moe_host_share = 2;
        Fpga1768Backend be2(mock2, bo2);
        be2.open();
        be2.upload_model_weights(model.w, pm.decode, &pool);
        be2.switch_map(pm.prefill, img_pf, &pool);
        EngineOptions eb = eo;
        eb.accel = &be2;
        Qwen4Engine B(model, eb);
        be2.set_pool(&B.pool());
        const Out o = run(B);
        const FpgaTelemetry t = be2.telemetry();
        char what[200];
        std::snprintf(what, sizeof(what), "4-chunk arena (12 MiB I/O), micro-batched: %llu flushes, %llu tickets, max %llu in flight",
                      static_cast<unsigned long long>(t.flushes), static_cast<unsigned long long>(t.tickets),
                      static_cast<unsigned long long>(t.max_inflight));
        compare(o, what);
        check(t.flushes > 0 && B.mb_chunks() == 3, "small arena: flushes happened inside micro-batched chunks");
        be2.set_pool(nullptr);
        check(mock2.stats().errors == 0, "no descriptor failed in the small-arena mock");
    }
    for (const int share : {0, 2}) {
        be.set_moe_host_share(share);
        for (const int mb : {0, 1}) {
            EngineOptions eb = eo;
            eb.accel = &be;
            eb.prefill_mb = mb;  // 0 = auto (on: the prefill map keeps the fillers host-only), 1 = serial
            Qwen4Engine B(model, eb);
            be.set_pool(&B.pool());
            be.reset_telemetry();
            const Out o = run(B);
            const FpgaTelemetry t = be.telemetry();
            const uint64_t mbc = B.mb_chunks();
            char what[160];
            std::snprintf(what, sizeof(what),
                          "MoE host share %d, %s (%llu micro-batched chunks, %llu TP groups, %llu hot hits, %llu shared, %llu tickets, max %llu in "
                          "flight)",
                          share, mb == 0 ? "micro-batched u0/u1" : "serial", static_cast<unsigned long long>(mbc),
                          static_cast<unsigned long long>(t.tp_groups), static_cast<unsigned long long>(t.hot_expert_hits),
                          static_cast<unsigned long long>(t.hot_expert_shared), static_cast<unsigned long long>(t.tickets),
                          static_cast<unsigned long long>(t.max_inflight));
            compare(o, what);
            if (mb == 0) check(t.max_inflight >= 2, "deep pipeline: >= 2 device groups in flight at once");
            check(mb == 0 ? mbc == 3 : mbc == 0, fmt("%s: micro-batched chunks %llu (expected %d: 160 + 202 + 202 tokens)", mb == 0 ? "auto" : "off",
                                                     static_cast<unsigned long long>(mbc), mb == 0 ? 3 : 0));
            be.set_pool(nullptr);
        }
    }
    check(mock.stats().errors == 0, "no descriptor failed in the mock");
}

}  // namespace

int main(int argc, char** argv) {
    fs::path model = TRITFABRIC_MODEL_GGUF, golden = TRITFABRIC_GOLDEN_DIR;
    fs::path oracle = fs::path(TRITFABRIC_ORACLE_ROOT) / "short";
    fs::path hotp = fs::path(TRITFABRIC_ORACLE_ROOT) / "hotness_3domain.json";
    int threads = 6, n_gen = 64, variant_n_gen = 16;
    bool skip_engine = false, skip_golden = false, variant_only = false, phase_only = false, mb_only = false;
    fs::path images_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 < argc && a == "--model") model = argv[++i];
        else if (i + 1 < argc && a == "--golden") golden = argv[++i];
        else if (i + 1 < argc && a == "--oracle-dir") oracle = argv[++i];
        else if (i + 1 < argc && a == "--hotness") hotp = argv[++i];
        else if (i + 1 < argc && a == "--threads") threads = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--n-gen") n_gen = std::atoi(argv[++i]);
        else if (a == "--skip-engine") skip_engine = true;
        else if (a == "--skip-golden") skip_golden = true;
        else if (i + 1 < argc && a == "--images-dir") images_dir = argv[++i];
        else if (a == "--variant-only") variant_only = true;
        else if (a == "--phase-only") phase_only = true;
        else if (a == "--mb-only") mb_only = true;
        else if (i + 1 < argc && a == "--variant-n-gen") variant_n_gen = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: test_fpga1768_backend [--model GGUF] [--golden DIR] [--oracle-dir DIR] [--hotness JSON]\n"
                                 "                             [--threads N] [--n-gen N] [--skip-engine] [--skip-golden]\n"
                                 "                             [--images-dir DIR] [--variant-only] [--variant-n-gen N] [--phase-only]\n"
                                 "                             [--mb-only]\n");
            return 2;
        }
    }
    try {
        test_bar0();
        test_ring();
        test_loopback();
        if (!skip_golden) test_golden(golden);
        if (!skip_engine)
            test_engine(model, oracle, hotp, golden, threads, n_gen, images_dir, variant_only, variant_n_gen, phase_only, mb_only);
    } catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("test_fpga1768_backend: %s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
