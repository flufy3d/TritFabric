// TritFabric — WP-3.1a FPGA 1768 accelerator backend (M5 seam) over an FpgaTransport.
//
// * Startup: upload_model_weights() packs the frozen 4.50 GiB DDR4 map (header, 354 trunk regions,
//   lm_head, 5,645 hot expert slots; fpga_packer) and streams both channel images with
//   OP_DMA_H2D_DDR through a double-banked staging area in the pinned pool (chunks 1..n-1; one
//   paired [Ch0 n words | Ch1 n words] piece per descriptor, never crossing a 4 MiB chunk), then
//   reads back the header and a deterministic sample of pieces with OP_DMA_D2H_DDR (FNV-1a check)
//   and records the map hash in BAR0 MAP_HASH.
// * 50/50 trunk / lm_head tensor parallelism: plan_rows() gives the device the frozen map's
//   [M/2, M) rows of every FPGA-resident matrix. submit() stages the group's activations in the
//   device wire format (Q8_K / Q8_0 / BF16 / F32, bit-identical to the host kernels' quantization)
//   into pinned memory and publishes every descriptor of the group with ONE doorbell BEFORE the
//   engine starts its own [0, M/2) rows; wait() spins on the pinned completion record right after
//   the host half (wall clock = max(host half, device half)) and copies the device rows out.
// * Hit/Miss MoE: submit_moe_hot_experts() looks up the frozen resident[40][256] map, issues one
//   fused-FFN descriptor (OP_GEMM_PTQ1 FWHT_IN | FUSED_FFN | SLOT_LAYOUT) per resident expert of
//   the layer's top-8 (all of its tokens, B <= 64 per descriptor) with one doorbell, and the host
//   computes the cold misses + the shared expert meanwhile. No weight byte crosses PCIe.
// Large prefill chunks that exceed the pinned arena or the ring are split into sequential
// flushes (correct, with less overlap; counted in telemetry.flushes).
// Every descriptor respects the tf_matrix_core v1 shape limits (core_max_batch in fpga_protocol.hpp):
// tokens are split into batches of at most core_max_batch(op, flags, rows_per_ch, K), and the
// full-logit lm_head (62,080 rows / channel > OUT_WORDS_CH) is cut into Q6_K-bundle-aligned row
// slices of <= 32,768 / B rows per channel (exact: every row is computed by the same engine math).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "tritfabric/fpga_device_iface.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_transport.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::fpga {

struct Fpga1768Options {
    RingConfig ring;
    bool trunk_tp = true;        // 50/50 trunk + lm_head row split
    bool moe_offload = true;     // Hit/Miss MoE co-execution
    bool validate_contract = true;
    uint32_t verify_every = 16;  // upload read-back: header, first / last piece and every n-th piece
};

struct FpgaTelemetry {
    uint64_t total_doorbells = 0;
    uint64_t total_descriptors = 0;
    uint64_t tp_groups = 0, tp_descriptors = 0;
    uint64_t moe_layers = 0, moe_descriptors = 0;
    uint64_t hot_expert_hits = 0;    // (token, slot) pairs computed on the FPGA
    uint64_t hot_expert_misses = 0;  // (token, slot) pairs the host computed
    uint64_t total_fpga_cycles = 0;  // sum of completion-record cycles
    double total_pcie_sync_us = 0;   // host time in the link: staging + doorbell + blocked wait + copy-out
    double total_wait_us = 0;        // host time blocked in the completion poll (after its own half)
    uint64_t act_bytes = 0;          // PCIe payload host -> FPGA (activations)
    uint64_t out_bytes = 0;          // PCIe payload FPGA -> host (outputs)
    uint64_t flushes = 0;            // arena / ring exhaustion -> synchronous partial flush
    double last_temp_c = 0;
};

struct UploadReport {
    uint64_t ddr_bytes = 0;       // bytes written to DDR4 (both channels, incl. lockstep zero pad)
    uint64_t payload_bytes = 0;   // exact packed bytes of the map
    uint64_t descriptors = 0, doorbells = 0;
    double seconds = 0, pack_seconds = 0, gbps = 0;
    uint64_t verified_pieces = 0, verified_bytes = 0, mismatches = 0;
    uint64_t map_hash = 0;
    double temp_c_before = 0, temp_c_after = 0;
};

class Fpga1768Backend final : public accel::AcceleratorBackend {
public:
    Fpga1768Backend(FpgaTransport& t, const Fpga1768Options& opt = {});
    ~Fpga1768Backend() override;
    Fpga1768Backend(const Fpga1768Backend&) = delete;
    Fpga1768Backend& operator=(const Fpga1768Backend&) = delete;

    // Opens the transport, checks the BAR0 contract and programs the ring + pinned pool.
    void open();
    void close() noexcept;
    // Binds the frozen DDR4 map (row splits, residency, word addresses) without uploading.
    void bind_map(const DdrMap& map);
    // Binds the map and streams both channel images to DDR4 (verifying a read-back sample).
    UploadReport upload_model_weights(const Qwen4Weights& w, const DdrMap& map, ThreadPool* pool = nullptr);

    // ---- AcceleratorBackend ----
    const char* name() const noexcept override { return "fpga1768"; }
    accel::RowSplit plan_rows(const char* name, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) override;
    void submit(const accel::MatmulDescriptor* descs, int n) override;
    void wait() override;
    bool supports_moe_offload() const noexcept override { return opt_.moe_offload && map_ != nullptr; }
    int submit_moe_hot_experts(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, uint8_t* on_dev,
                               float* slot_out) override;
    void wait_moe_hot_experts() override;

    FpgaRing& ring() { return ring_; }
    FpgaTransport& transport() { return t_; }
    const FpgaTelemetry& telemetry() const { return tel_; }
    void reset_telemetry() { tel_ = FpgaTelemetry{}; }
    double sample_temp_c();  // one MMIO read (never on the hot path)
    // Matrices the device owns rows of (after the engine registered them).
    int device_matrices() const;

private:
    struct Copy {
        const float* src;  // pinned output rows (packed: n floats per token)
        float* dst;        // engine row 0 of the slice
        int64_t ld;        // engine row stride (floats)
        int64_t n;         // floats per token
        int nt;            // tokens
        int64_t src_ld = 0;  // pinned token stride (floats); 0 = n (packed)
    };
    struct Pending {
        RingTicket tk;
        bool active = false;
        std::vector<Copy> copies;
    };
    void flush(Pending& p);                       // doorbell (if anything enqueued) + finish
    void finish(Pending& p, const RingTicket& tk);  // wait + error check + copy-out + arena reset
    bool reserve(size_t act_bytes, size_t out_bytes, FpgaRing::Buf& a, FpgaRing::Buf& o);

    FpgaTransport& t_;
    Fpga1768Options opt_;
    FpgaRing ring_;
    const DdrMap* map_ = nullptr;
    std::unordered_map<std::string, const Region*> by_name_;
    std::vector<const Region*> by_id_;  // matrix_id -> device region (nullptr = host only)
    Pending tp_, moe_;
    Pending* cur_ = nullptr;  // batch being built (for flushes inside a submit)
    FpgaTelemetry tel_;
    // MoE grouping scratch
    std::vector<int32_t> slot_list_;
    // lm_head row slices: wire-format activations staged once per token group
    std::vector<uint8_t> act_scratch_;
};

}  // namespace tritfabric::fpga
