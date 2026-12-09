// TritFabric — WP-3.1a Gate G4 single-layer on-board verification steps (shared by
// tools/fpga_gate_g4_verify.cpp and tests/test_fpga1768_backend.cpp).
//
//   1. BAR0 contract (check_bar0_contract in fpga_transport.hpp)
//   2. OP_NOP single-doorbell round trip (doorbell WRITE32 -> pinned seq_id observed), median / p99
//   3. OP_DMA_H2D_DDR + OP_DMA_D2H_DDR loopback per channel: bit-exact + GB/s (wall and device cycles)
//   4. every WP-2.1 golden vector (runs/fpga-golden/vectors/manifest.json): weights -> DDR4 via
//      H2D (read back with D2H), activations -> pinned arena, the vector's own descriptor (host
//      addresses patched), rel L2 vs out_ref (M3) and out_exact (DSP model), exact Top-K index sets,
//      FPGA cycles -> GB/s, die temperature per case. A vector whose batch exceeds the core's v1
//      limits (core_max_batch: non-Top-K B * rows_per_ch <= 32,768, NT * lpt <= 512) runs as
//      4-token-aligned sub-batches (outputs concatenated, cycles summed).
//      Bandwidth: weight_bytes / time (matrix rate) and DDR4 read bytes / time, the bytes taken from
//      the BAR0 DDR_RD_CH0/1 counters around the op (expected: words x streamer passes). The Gate G4
//      >= 30 GB/s criterion applies to DDR-bound full-size vectors: Q6_K / LM_HEAD_Q6K / F32 with
//      B <= 4 and >= 1 MiB per channel; Q4_K / BF16 (1 word / cycle / channel engines, <= 25.2 GB/s
//      at 175 MHz) and B > 4 (engine-bound) are reported, not gated.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "tritfabric/fpga_transport.hpp"

namespace tritfabric::fpga {

struct G4NopResult {
    int iters = 0;
    double med_us = 0, p99_us = 0, min_us = 0, max_us = 0, mean_wait_us = 0;
    uint32_t errors = 0;
    bool pass = false;  // med < gate_us and no errors
};
G4NopResult g4_nop_latency(FpgaRing& ring, int iters, double gate_us = 10.0);

struct G4LoopResult {
    int ch = 0;
    uint32_t word_addr = 0;
    uint64_t words = 0, bytes = 0;
    uint64_t mismatched_words = 0;
    bool bit_exact = false;
    double h2d_wall_gbps = 0, d2h_wall_gbps = 0;  // host wall clock (doorbell -> completion)
    double h2d_dev_gbps = 0, d2h_dev_gbps = 0;    // from completion-record cycles at CLK_HZ
    uint32_t err_flags = 0;
};
// Random words through chunks 1..n-1 of the pinned pool (one doorbell per direction).
std::vector<G4LoopResult> g4_loopback(FpgaRing& ring, uint32_t word_addr, uint64_t seed = 0x6A09E667F3BCC908ull);

struct G4Options {
    std::filesystem::path vectors_dir;  // .../runs/fpga-golden/vectors
    std::string set = "all";            // "full", "compact" or "all"
    std::string only;                   // substring filter on the vector prefix ("" = every vector)
    double tol_rel_l2 = 1e-3;
    bool verify_weights = true;         // D2H read-back of every loaded weight image
    bool ref_hints = true;              // pass n_total / t_off / M_full to a mock (M3 numerics)
    double gate_gbps = 30.0;
    uint64_t gate_min_bytes_per_ch = 1ull << 20;  // "full-size" vectors the bandwidth gate applies to
    int gate_max_batch = 4;                       // DDR-bound: one 4-token tile per word
    bool require_exact = false;                   // also require rel L2 == 0 vs out_exact (DSP model; on silicon)
    bool verbose = true;
};

struct G4CaseResult {
    std::string set, prefix, fmt, op;
    int B = 0;
    bool topk = false, fused = false;
    uint64_t weight_bytes = 0;  // both channels
    uint32_t err_flags = 0;
    bool weights_verified = false;
    double rel_l2_ref = -1, rel_l2_exact = -1;
    bool bit_exact_ref = false;
    bool topk_sets_equal = true;
    uint64_t cycles = 0;
    int n_sub = 1, sub_B = 0;              // descriptors issued (core-limit sub-batches) and their batch
    uint64_t ddr_read_bytes = 0;           // BAR0 DDR_RD_CH0 + CH1 delta x 72 B (both channels)
    uint64_t ddr_read_bytes_expected = 0;  // (ch0 + ch1 words) x 72 B x streamer passes, summed over sub-batches
    double dev_gbps = 0;                   // matrix rate: words one streamer pass reads x 72 B x descriptors / device time
    double ddr_gbps = 0;                   // DDR4 read bytes / device time
    double wall_us = 0, temp_c = 0;
    bool ddr_bound = false;                // Q6_K / LM_HEAD_Q6K / F32 at B <= gate_max_batch
    bool bw_gated = false, bw_pass = true;
    bool pass = false;
};

struct G4GoldenReport {
    std::vector<G4CaseResult> cases;
    int n = 0, n_pass = 0, n_bit_exact = 0, n_exact = 0, n_bw_gated = 0, n_bw_pass = 0, n_split = 0;
    int n_ddr_count_match = 0;  // DDR_RD counter delta == words x passes (informational)
    double max_rel_l2_ref = 0, max_rel_l2_exact = 0;
    double temp_min = 1e9, temp_max = -1e9;
    uint32_t clk_hz = 0;
    bool pass = false;
};
G4GoldenReport g4_golden(FpgaRing& ring, const G4Options& opt);

// Helpers (golden file formats).
std::vector<uint8_t> read_hex_lines(const std::filesystem::path& p, size_t line_bytes);

}  // namespace tritfabric::fpga
