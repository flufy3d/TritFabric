// TritFabric — accelerator seam for the M5 50/50 heterogeneous tensor parallelism
// (docs/dev-plan.md: "fpga/device_iface: unified acceleration interface (local CPU mock /
// 1768 PCIe ring)"; WP-2.1 frozen descriptor fields op_type / batch / ddr_addr / M,N,K /
// expert_ids[8] / bf16_packed_flag; WP-3.1 polling backend).
//
// Contract
// --------
// * The host engine owns every row range of every trunk / lm_head matrix by default. At engine
//   construction the backend is asked once per matrix for a RowSplit; the engine computes the
//   host slice [host_begin, host_end) with its own kernels and the device computes the rest.
// * Per fused projection group the engine calls submit() with one descriptor per device slice
//   BEFORE it starts its own dispatch, then wait() after its own rows are done and before any
//   consumer of the outputs runs (epilogues that need every row run after wait()).
// * PCIe carries only activations and outputs: the descriptor's `act` is the group's f32 input
//   (n tokens x k floats, 8 KiB per token at k = 2048) and `out` the host rows the device writes;
//   weights stay resident in device DDR (`ddr_addr`, assigned by the backend). The host pointers
//   `weight_host` / `type` exist for CPU mocks and shard export (WP-2.1 golden vectors).
// * Results must be bit-identical to the host kernels for the same rows (the oracle path of the
//   group's ubatch n_total, see xbyak_trunk.hpp), so a split never changes the model output.
//
// NullCpuBackend is the default: it owns no rows, and the engine keeps a nullptr instead of
// calling into it, so the decode hot path pays one predictable branch per group and nothing else.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tritfabric/tensor_types.hpp"

namespace tritfabric::accel {

enum class OpType : uint32_t {
    kTrunkMatmul = 1,    // Q4_K / Q6_K / BF16 / F32 projection slice (HC, GDN, QSA, shared expert, router)
    kLmHead = 2,         // lm_head vocab slice (device may return a Top-K filter in later versions)
    kRoutedExperts = 3,  // hot routed PTQ1_0 experts (Hit/Miss MoE, WP-3.1)
};

// One device matmul (mirrors the WP-2.1 descriptor; field widths are the ring format's).
struct MatmulDescriptor {
    OpType op_type = OpType::kTrunkMatmul;
    uint32_t batch = 1;           // B = 1..64 tokens
    uint64_t ddr_addr = 0;        // device DDR address of the weight shard (backend-assigned)
    int64_t m = 0;                // rows of this slice (row_end - row_begin)
    int64_t n = 0;                // tokens (== batch)
    int64_t k = 0;                // inner dimension
    int32_t expert_ids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint32_t bf16_packed = 0;     // lossless exponent-packed BF16 shard
    // slice of the full matrix and ubatch semantics (oracle kernel path)
    int64_t row_begin = 0;
    int64_t row_end = 0;
    int32_t n_total = 1;          // ubatch tokens the arithmetic must reproduce
    int32_t t_off = 0;            // global token index of activation row 0
    int32_t matrix_id = -1;       // index returned by plan_rows' caller (engine registry)
    // host side: activations in, outputs out (PCIe payload); weights only for mocks / export
    const float* act = nullptr;   // n rows of k floats, ld_act floats apart
    int64_t ld_act = 0;
    float* out = nullptr;         // out[t * ld_out + r] for r in [row_begin, row_end)
    int64_t ld_out = 0;
    GgmlType type = GgmlType::F32;
    const void* weight_host = nullptr;  // row 0 of the full host matrix (mock / export only)
    int64_t n_out_full = 0;
};

// Device / host partition of one matrix's rows: host [host_begin, host_end), device the rest.
struct RowSplit {
    int64_t host_begin = 0;
    int64_t host_end = 0;
    int64_t dev_begin = 0;
    int64_t dev_end = 0;
    bool device_owns_rows() const { return dev_end > dev_begin; }
};

class AcceleratorBackend {
public:
    virtual ~AcceleratorBackend() = default;
    virtual const char* name() const noexcept = 0;
    // True when the device computes nothing (the engine then drops the backend from the hot path).
    virtual bool is_null() const noexcept { return false; }
    // Called once per trunk / lm_head matrix at engine construction. `name` is the GGUF tensor
    // name, `matrix_id` the engine's index for it (echoed in descriptors).
    virtual RowSplit plan_rows(const char* name, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) = 0;
    // Starts the device slices of one projection group (asynchronous on real hardware). A backend
    // may defer the start until kick() (WP-3.1b: the engine kicks from its dispatching thread right
    // after the host half's dispatch is published, so a slow doorbell overlaps the host rows).
    virtual void submit(const MatmulDescriptor* descs, int n) = 0;
    // Starts a submit() whose start was deferred (no-op otherwise; wait() kicks if still needed).
    virtual void kick() {}
    // Blocks until every submitted descriptor's outputs are in host memory.
    virtual void wait() = 0;

    // ---- WP-3.1 Hit/Miss MoE co-execution (optional) ------------------------------------------
    // A backend holding resident routed experts computes the router's choices that hit its
    // residency map while the host computes the misses (and the shared expert) concurrently. No
    // weight crosses the link: the device gets the f32 expert input rows and returns one 2048-wide
    // unweighted expert output per (token, slot); the host applies the router-weighted sum in
    // router order, so the result is bit-identical to the host-only MoE.
    virtual bool supports_moe_offload() const noexcept { return false; }
    // Starts the resident experts of layer `layer` for T tokens (x: T rows of 2048 floats, ldx
    // apart; sel: T x 8 router choices). Writes on_dev[t * 8 + k] = 1 for every slot the device
    // computes, 0 for the host's misses, and returns the number of device slots. The device output
    // of slot s = t * 8 + k goes to slot_out + s * 2048 (valid after wait_moe_hot_experts()).
    virtual int submit_moe_hot_experts(int layer, int T, const float* x, int64_t ldx, const int32_t* sel,
                                       uint8_t* on_dev, float* slot_out) {
        (void)layer;
        (void)x;
        (void)ldx;
        (void)sel;
        (void)slot_out;
        for (int i = 0; i < 8 * T; ++i) on_dev[i] = 0;
        return 0;
    }
    // Blocks until every device slot of the last submit_moe_hot_experts() is in slot_out.
    virtual void wait_moe_hot_experts() {}

    // ---- WP-3.3 outstanding device groups (deep Host || FPGA pipeline) ---------------------------
    // Right after submit() (+ kick()) or submit_moe_hot_experts(), take_ticket() detaches that batch: later
    // submits no longer join it, so several batches can be in flight (the device runs them in submission order).
    // wait_ticket(t) blocks until the outputs of ticket t and of every older ticket are in host memory. Tickets
    // are > 0; take_ticket() returns 0 when nothing is pending (wait_ticket(0) is a no-op). Without ticket support
    // take_ticket() simply joins the batch (synchronous behaviour, same results).
    virtual bool supports_tickets() const noexcept { return false; }
    virtual uint64_t take_ticket() {
        wait();
        wait_moe_hot_experts();
        return 0;
    }
    virtual void wait_ticket(uint64_t ticket) { (void)ticket; }
};

// Default backend: the host owns every row; submit / wait are never called by the engine.
class NullCpuBackend final : public AcceleratorBackend {
public:
    const char* name() const noexcept override { return "null-cpu"; }
    bool is_null() const noexcept override { return true; }
    RowSplit plan_rows(const char*, int32_t, GgmlType, int64_t n_rows, int64_t) override {
        return RowSplit{0, n_rows, n_rows, n_rows};
    }
    void submit(const MatmulDescriptor*, int) override {}
    void wait() override {}
};

// Row split helper for tensor-parallel shards: the host keeps the first `host_fraction` of the
// rows rounded down to `align` rows (kernel tile / FPGA burst granularity).
inline RowSplit split_rows(int64_t n_rows, double host_fraction, int64_t align = 64) {
    int64_t h = static_cast<int64_t>(static_cast<double>(n_rows) * host_fraction);
    if (align > 1) h -= h % align;
    if (h < 0) h = 0;
    if (h > n_rows) h = n_rows;
    return RowSplit{0, h, h, n_rows};
}

}  // namespace tritfabric::accel
