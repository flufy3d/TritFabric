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
//
// Usage: test_fpga1768_backend [--model GGUF] [--golden DIR] [--oracle-dir DIR] [--hotness JSON]
//                              [--threads N] [--n-gen N] [--skip-engine] [--skip-golden]
#include <algorithm>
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
    const uint32_t lo1 = t.read32(reg::kTimeLo);
    const uint32_t lo2 = t.read32(reg::kTimeLo);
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

void test_engine(const fs::path& model_path, const fs::path& oracle_dir, const fs::path& hot_path, const fs::path& golden,
                 int threads, int n_gen) {
    std::printf("[5] Qwen4Engine + Fpga1768Backend(mock): 50/50 trunk / lm_head TP + Hit/Miss MoE\n");
    const json::Value man = json::parse_file(oracle_dir / "manifest.json");
    const std::vector<int32_t> prompt = man.get("prompt_tokens")->ints();
    const std::vector<int32_t> oracle_gen = man.get("generated_tokens")->ints();
    n_gen = std::min<int>(n_gen, static_cast<int>(oracle_gen.size()));

    Qwen4Model model(model_path);
    const HotnessData hot = load_hotness(hot_path);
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

}  // namespace

int main(int argc, char** argv) {
    fs::path model = TRITFABRIC_MODEL_GGUF, golden = TRITFABRIC_GOLDEN_DIR;
    fs::path oracle = fs::path(TRITFABRIC_ORACLE_ROOT) / "short";
    fs::path hotp = fs::path(TRITFABRIC_ORACLE_ROOT) / "hotness_3domain.json";
    int threads = 6, n_gen = 64;
    bool skip_engine = false, skip_golden = false;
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
        else {
            std::fprintf(stderr, "usage: test_fpga1768_backend [--model GGUF] [--golden DIR] [--oracle-dir DIR] [--hotness JSON]\n"
                                 "                             [--threads N] [--n-gen N] [--skip-engine] [--skip-golden]\n");
            return 2;
        }
    }
    try {
        test_bar0();
        test_ring();
        test_loopback();
        if (!skip_golden) test_golden(golden);
        if (!skip_engine) test_engine(model, oracle, hotp, golden, threads, n_gen);
    } catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("test_fpga1768_backend: %s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
