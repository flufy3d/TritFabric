// TritFabric — WP-3.1a Gate G4 single-layer verification CLI for the FPGA 1768 (tf_shell.sof).
//
//   --mock   offline: MockFpgaTransport (behavioral tf_shell model; latencies / GB/s are MODELED)
//   --live   on board: Win32PcieTransport through the Lab KMDF driver 1.1 (only once tf_shell.sof
//            is loaded; the loopback and golden steps overwrite DDR4 words, re-run the weight
//            upload afterwards)
//
// Steps: [1] BAR0 contract  [2] OP_NOP round trip (gate median < 10 us)  [3] H2D / D2H loopback on
// Ch0 and Ch1 (bit-exact + GB/s)  [4] every WP-2.1 golden vector (rel L2 <= 1e-3 vs M3 out_ref,
// --live also rel L2 == 0 vs the DSP model; exact Top-K index sets; batches over the core's v1
// limits as sub-batches; cycles -> matrix GB/s, BAR0 DDR_RD counters -> DDR4 read GB/s; Gate G4
// >= 30 GB/s on DDR-bound full-size vectors: Q6_K / LM_HEAD_Q6K / F32, B <= 4, >= 1 MiB / ch)
// + die temperature trace.
//
// Usage: fpga_gate_g4_verify (--mock | --live) [--golden DIR] [--set full|compact|all] [--only STR]
//                            [--iters N] [--chunks N] [--loop-addr WORD] [--dsp] [--no-hints]
//                            [--skip-golden] [--json PATH]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

#include "tritfabric/fpga_gate_g4.hpp"
#include "tritfabric/fpga_protocol.hpp"
#include "tritfabric/fpga_transport.hpp"

#ifndef TRITFABRIC_GOLDEN_DIR
#define TRITFABRIC_GOLDEN_DIR "E:/Projects/TritFabric/runs/fpga-golden"
#endif

using namespace tritfabric::fpga;
namespace fs = std::filesystem;

namespace {

// JSON number (non-finite -> null, so the file always parses)
std::string jnum(double x, bool fixed4 = false) {
    if (!std::isfinite(x)) return "null";
    char b[64];
    if (fixed4)
        std::snprintf(b, sizeof(b), "%.4f", x);
    else
        std::snprintf(b, sizeof(b), "%.6g", x);
    return b;
}

void json_case(FILE* f, const G4CaseResult& c, bool last) {
    std::fprintf(f,
                 "    {\"set\":\"%s\",\"prefix\":\"%s\",\"op\":\"%s\",\"fmt\":\"%s\",\"B\":%d,\"topk\":%s,\"n_sub\":%d,\"sub_B\":%d,"
                 "\"weight_bytes\":%llu,\"ddr_read_bytes\":%llu,\"ddr_read_bytes_expected\":%llu,"
                 "\"err_flags\":%u,\"weights_verified\":%s,\"rel_l2_ref\":%s,\"rel_l2_exact\":%s,\"bit_exact_ref\":%s,"
                 "\"topk_sets_equal\":%s,\"cycles\":%llu,\"dev_gbps\":%s,\"ddr_gbps\":%s,\"wall_us\":%.2f,\"temp_c\":%.2f,"
                 "\"ddr_bound\":%s,\"bw_gated\":%s,\"bw_pass\":%s,\"pass\":%s}%s\n",
                 c.set.c_str(), c.prefix.c_str(), c.op.c_str(), c.fmt.c_str(), c.B, c.topk ? "true" : "false", c.n_sub, c.sub_B,
                 static_cast<unsigned long long>(c.weight_bytes), static_cast<unsigned long long>(c.ddr_read_bytes),
                 static_cast<unsigned long long>(c.ddr_read_bytes_expected), c.err_flags, c.weights_verified ? "true" : "false",
                 jnum(c.rel_l2_ref).c_str(), jnum(c.rel_l2_exact).c_str(), c.bit_exact_ref ? "true" : "false",
                 c.topk_sets_equal ? "true" : "false", static_cast<unsigned long long>(c.cycles), jnum(c.dev_gbps, true).c_str(),
                 jnum(c.ddr_gbps, true).c_str(), c.wall_us, c.temp_c, c.ddr_bound ? "true" : "false", c.bw_gated ? "true" : "false",
                 c.bw_pass ? "true" : "false", c.pass ? "true" : "false", last ? "" : ",");
}

}  // namespace

int main(int argc, char** argv) {
    bool mock = false, live = false, dsp = false, hints = true, skip_golden = false;
    fs::path golden = fs::path(TRITFABRIC_GOLDEN_DIR) / "vectors", json_out;
    std::string set = "all", only;
    int iters = 1000;
    uint32_t chunks = 16, loop_addr = 0x0010'0000u;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mock") mock = true;
        else if (a == "--live") live = true;
        else if (a == "--dsp") dsp = true;
        else if (a == "--no-hints") hints = false;
        else if (a == "--skip-golden") skip_golden = true;
        else if (i + 1 < argc && a == "--golden") golden = argv[++i];
        else if (i + 1 < argc && a == "--set") set = argv[++i];
        else if (i + 1 < argc && a == "--only") only = argv[++i];
        else if (i + 1 < argc && a == "--iters") iters = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--chunks") chunks = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (i + 1 < argc && a == "--loop-addr") loop_addr = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
        else if (i + 1 < argc && a == "--json") json_out = argv[++i];
        else {
            std::fprintf(stderr,
                         "usage: fpga_gate_g4_verify (--mock | --live) [--golden DIR] [--set full|compact|all] [--only STR]\n"
                         "                           [--iters N] [--chunks N] [--loop-addr WORD] [--dsp] [--no-hints]\n"
                         "                           [--skip-golden] [--json PATH]\n");
            return 2;
        }
    }
    if (mock == live) {
        std::fprintf(stderr, "fpga_gate_g4_verify: pass exactly one of --mock / --live\n");
        return 2;
    }
    if (fs::is_directory(golden / "vectors")) golden /= "vectors";

    std::unique_ptr<FpgaTransport> tr;
    if (mock) {
        MockOptions mo;
        mo.numerics = dsp ? MockNumerics::kDsp : MockNumerics::kM3;
        tr = std::make_unique<MockFpgaTransport>(mo);
    } else {
        Win32Options wo;
        wo.validate_contract = false;  // reported (and gated) by step 1 below
        tr = std::make_unique<Win32PcieTransport>(wo);
    }
    const char* label = mock ? " (MODELED by the mock)" : "";
    int fails = 0;
    try {
        tr->open();
        std::printf("fpga_gate_g4_verify: transport %s\n", tr->name());

        // ---- [1] BAR0 contract
        const Bar0Check b0 = check_bar0_contract(*tr);
        std::printf("[1] BAR0 contract: ID 0x%08X SHELL_ID 0x%08X CAPS 0x%08X VERSION 0x%08X DDR_STATUS 0x%08X (Ch0 %s, Ch1 %s)\n"
                    "    CLK %u Hz, chunks %u x 2^%u, DDR %u words x %u B/ch, TEMP 0x%08X = %.1f C -> %s%s%s\n",
                    b0.id, b0.shell_id, b0.caps, b0.version, b0.ddr_status, (b0.ddr_status & kDdrCh0CalPass) ? "cal OK" : "NOT cal",
                    (b0.ddr_status & kDdrCh1CalPass) && !(b0.ddr_status & kDdrCh1CalFail) ? "cal OK" : "NOT cal", b0.clk_hz,
                    b0.chunk_count, b0.chunk_shift, b0.ddr_words_ch, b0.ddr_word_bytes, b0.temp_raw, b0.temp_c,
                    b0.ok ? "PASS" : "FAIL: ", b0.ok ? "" : b0.error.c_str(), "");
        if (!b0.ok) {
            std::printf("fpga_gate_g4_verify: FAILED (BAR0 contract)\n");
            return 1;
        }

        FpgaRing ring;
        RingConfig rc;
        rc.n_chunks = chunks;
        ring.open(*tr, rc);

        // ---- [2] NOP
        const G4NopResult nop = g4_nop_latency(ring, iters);
        std::printf("[2] OP_NOP single-doorbell round trip x %d%s: median %.2f us, p99 %.2f us (min %.2f, max %.2f) -> %s (gate < 10 us)\n",
                    iters, label, nop.med_us, nop.p99_us, nop.min_us, nop.max_us, nop.pass ? "PASS" : "FAIL");
        fails += !nop.pass;

        // ---- [3] loopback
        const std::vector<G4LoopResult> lb = g4_loopback(ring, loop_addr);
        for (const G4LoopResult& L : lb) {
            std::printf("[3] Ch%d loopback %.1f MiB at word %u: %s (%llu bad words) H2D %.2f GB/s wall / %.2f GB/s dev, "
                        "D2H %.2f GB/s wall / %.2f GB/s dev%s\n",
                        L.ch, static_cast<double>(L.bytes) / (1 << 20), L.word_addr, L.bit_exact ? "bit-exact" : "MISMATCH",
                        static_cast<unsigned long long>(L.mismatched_words), L.h2d_wall_gbps, L.h2d_dev_gbps, L.d2h_wall_gbps,
                        L.d2h_dev_gbps, label);
            fails += !L.bit_exact;
        }

        // ---- [4] golden vectors
        G4GoldenReport gr;
        if (!skip_golden) {
            G4Options go;
            go.vectors_dir = golden;
            go.set = set;
            go.only = only;
            go.ref_hints = hints;
            go.require_exact = live;  // silicon must match the DSP model bit for bit
            std::printf("[4] golden vectors (%s, set %s)%s:\n", golden.string().c_str(), set.c_str(), label);
            gr = g4_golden(ring, go);
            std::printf("[4] %d / %d vectors pass (rel L2 <= 1e-3 vs M3, Top-K sets exact, weights read back%s), max rel L2(ref) %.3g,\n"
                        "    rel L2(exact) == 0 on %d / %d (max %.3g), %d bit-exact vs M3, %d split into core-limit sub-batches, "
                        "DDR_RD counters == words x passes on %d / %d;\n"
                        "    Gate G4 DDR4 read >= 30 GB/s on %d / %d DDR-bound full-size vectors (Q6_K / LM_HEAD / F32, B <= 4, "
                        ">= 1 MiB / ch)%s; temp %.1f .. %.1f C -> %s\n",
                        gr.n_pass, gr.n, live ? ", rel L2 == 0 vs DSP model" : "", gr.max_rel_l2_ref, gr.n_exact, gr.n,
                        gr.max_rel_l2_exact, gr.n_bit_exact, gr.n_split, gr.n_ddr_count_match, gr.n, gr.n_bw_pass, gr.n_bw_gated, label,
                        gr.temp_min, gr.temp_max, gr.pass ? "PASS" : "FAIL");
            fails += !gr.pass;
        }

        const double temp_end = tr->read_temp_c();
        std::printf("    die temperature: %.1f C at start, %.1f C at end\n", b0.temp_c, temp_end);
        if (!json_out.empty()) {
            FILE* f = std::fopen(json_out.string().c_str(), "wb");
            if (!f) throw std::runtime_error("cannot write " + json_out.string());
            std::fprintf(f, "{\n  \"tool\":\"fpga_gate_g4_verify\",\"transport\":\"%s\",\"modeled\":%s,\"abi_version\":\"0x%08X\",\n",
                         tr->name(), mock ? "true" : "false", kAbiVersion);
            std::fprintf(f, "  \"bar0\":{\"ok\":%s,\"shell_id\":\"0x%08X\",\"ddr_status\":\"0x%08X\",\"temp_c\":%.2f},\n",
                         b0.ok ? "true" : "false", b0.shell_id, b0.ddr_status, b0.temp_c);
            std::fprintf(f, "  \"clk_hz\":%u,\"temp_start_c\":%.2f,\"temp_end_c\":%.2f,\n", b0.clk_hz, b0.temp_c, temp_end);
            std::fprintf(f, "  \"nop\":{\"iters\":%d,\"med_us\":%.3f,\"p99_us\":%.3f,\"min_us\":%.3f,\"max_us\":%.3f,\"pass\":%s},\n",
                         nop.iters, nop.med_us, nop.p99_us, nop.min_us, nop.max_us, nop.pass ? "true" : "false");
            std::fprintf(f, "  \"loopback\":[\n");
            for (size_t i = 0; i < lb.size(); ++i)
                std::fprintf(f, "    {\"ch\":%d,\"bytes\":%llu,\"bit_exact\":%s,\"h2d_wall_gbps\":%.3f,\"h2d_dev_gbps\":%.3f,\"d2h_wall_gbps\":%.3f,\"d2h_dev_gbps\":%.3f}%s\n",
                             lb[i].ch, static_cast<unsigned long long>(lb[i].bytes), lb[i].bit_exact ? "true" : "false",
                             lb[i].h2d_wall_gbps, lb[i].h2d_dev_gbps, lb[i].d2h_wall_gbps, lb[i].d2h_dev_gbps, i + 1 < lb.size() ? "," : "");
            std::fprintf(f,
                         "  ],\n  \"golden\":{\"n\":%d,\"pass\":%d,\"bit_exact\":%d,\"exact_zero\":%d,\"split\":%d,\"ddr_count_match\":%d,"
                         "\"bw_gated\":%d,\"bw_pass\":%d,\"max_rel_l2\":%s,\"max_rel_l2_exact\":%s,\"temp_min_c\":%.2f,\"temp_max_c\":%.2f,"
                         "\"cases\":[\n",
                         gr.n, gr.n_pass, gr.n_bit_exact, gr.n_exact, gr.n_split, gr.n_ddr_count_match, gr.n_bw_gated, gr.n_bw_pass,
                         jnum(gr.max_rel_l2_ref).c_str(), jnum(gr.max_rel_l2_exact).c_str(), gr.n ? gr.temp_min : 0.0,
                         gr.n ? gr.temp_max : 0.0);
            for (size_t i = 0; i < gr.cases.size(); ++i) json_case(f, gr.cases[i], i + 1 == gr.cases.size());
            std::fprintf(f, "  ]},\n  \"pass\":%s\n}\n", fails ? "false" : "true");
            std::fclose(f);
        }
        ring.close();
        tr->close();
    } catch (const std::exception& e) {
        std::printf("fpga_gate_g4_verify: exception: %s\n", e.what());
        return 1;
    }
    std::printf("fpga_gate_g4_verify: %s (%d failing step%s)%s\n", fails ? "FAILED" : "PASSED", fails, fails == 1 ? "" : "s",
                mock ? " [mock: latencies and GB/s are modeled, not measured]" : "");
    return fails ? 1 : 0;
}
