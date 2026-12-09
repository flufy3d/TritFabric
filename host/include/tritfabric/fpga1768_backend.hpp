// TritFabric — WP-3.1a/b FPGA 1768 accelerator backend (M5 seam) over an FpgaTransport.
//
// * Startup, three ways to fill the DDR4 map (header, trunk / lm_head regions, hot expert slots):
//   - upload_model_weights(): packs the map from the GGUF (fpga_packer) and streams both channel
//     images with OP_DMA_H2D_DDR through a double-banked staging area in the pinned pool (chunks
//     1..n-1; one paired [Ch0 n words | Ch1 n words] piece per descriptor, never crossing a 4 MiB
//     chunk), then reads back the header and a sample of pieces with OP_DMA_D2H_DDR (FNV-1a check);
//   - upload_images() (WP-3.1b): streams pre-packed images (fpga_image.hpp) straight from disk into
//     the staging chunks, one image piece pair per descriptor, verifying every piece against the
//     manifest's XXH64 before it is sent and a sample of pieces after a DDR4 read-back;
//   - resident_matches() (WP-3.1b): BAR0 MAP_HASH already names this map (the DDR4 contents persist
//     while tf_shell.sof stays configured) and a sampled DDR4 read-back matches the manifest: no
//     upload at all. MAP_HASH is cleared before any DDR4 write and set only after a verified load.
// * 50/50 (WP-3.1b: per-class configurable, see fpga_packer.hpp SplitConfig) trunk / lm_head tensor
//   parallelism: plan_rows() gives the device the map's [host_end, M) rows of every FPGA-resident
//   matrix. submit() stages the group's activations in the device wire format (Q8_K / Q8_0 / BF16 /
//   F32, bit-identical to the host kernels' quantization) into pinned memory and publishes every
//   descriptor of the group with ONE doorbell BEFORE the engine starts its own rows; wait() spins on
//   the pinned completion record right after the host half (wall clock = max(host half, device
//   half)) and copies the device rows out.
// * Hit/Miss MoE: submit_moe_hot_experts() looks up the map's resident[40][256] table, issues one
//   fused-FFN descriptor (OP_GEMM_PTQ1 FWHT_IN | FUSED_FFN | SLOT_LAYOUT) per resident expert of the
//   layer's top-8 (all of its tokens, B <= 32 per descriptor) with one doorbell, and the host computes
//   the cold misses + the shared expert meanwhile. No weight byte crosses PCIe. WP-3.1b: with
//   moe_host_share = K the host additionally takes, per token, that token's lowest-ranked resident
//   experts while it holds fewer than K of the token's experts (misses included), always leaving at
//   least one resident expert of the token on the device (decided per token, so a verify batch splits
//   every token exactly as its B = 1 step would); at T = 1 every expert descriptor reads the one
//   staged input row.
// Large prefill chunks that exceed the pinned arena or the ring are split into sequential flushes
// (correct, with less overlap; counted in telemetry.flushes).
// Every descriptor respects the tf_matrix_core v1 shape limits (core_max_batch in fpga_protocol.hpp):
// tokens are split into batches of at most core_max_batch(op, flags, rows_per_ch, K), and a full-logit
// lm_head stripe above OUT_WORDS_CH rows is cut into Q6_K-bundle-aligned row slices of <= 32,768 / B
// rows per channel (exact: every row is computed by the same engine math).
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <deque>
#include <unordered_map>
#include <vector>

#include "tritfabric/fpga_device_iface.hpp"
#include "tritfabric/fpga_image.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_transport.hpp"
#include "tritfabric/profiler.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::fpga {

struct Fpga1768Options {
    RingConfig ring;
    bool trunk_tp = true;        // trunk + lm_head row split (map split classes)
    bool moe_offload = true;     // Hit/Miss MoE co-execution
    bool validate_contract = true;
    uint32_t verify_every = 16;  // upload / residency read-back: header, first / last piece and every n-th piece
    int moe_host_share = 0;      // WP-3.1b: host expert budget per token and layer (0 = every resident expert on the device)
    bool defer_doorbell = true;  // WP-3.1b: a trunk group's doorbell waits for kick() (engine dispatch hook)
};

// Device work classes for the per-class balance telemetry: the six SplitClass values (TP) + MoE.
inline constexpr int kDevClassMoe = kNumSplitClasses;
inline constexpr int kDevClasses = kNumSplitClasses + 1;
const char* dev_class_name(int c);  // split_class_name(), "moe" for kDevClassMoe

struct FpgaClassStats {
    uint64_t groups = 0;       // device tickets whose largest device share is this class
    uint64_t descriptors = 0;
    uint64_t cycles = 0;       // device core cycles of this class's descriptors
    uint64_t ddr_words = 0;    // DDR4 words its descriptors stream (both channels)
    double host_us = 0;        // host time between the group's doorbell and its completion poll (host half)
    double wait_us = 0;        // host blocked in the completion poll afterwards (device critical path)
};

struct FpgaTelemetry {
    uint64_t total_doorbells = 0;
    uint64_t total_descriptors = 0;
    uint64_t tp_groups = 0, tp_descriptors = 0;
    uint64_t moe_layers = 0, moe_descriptors = 0;
    uint64_t hot_expert_hits = 0;    // (token, slot) pairs computed on the FPGA
    uint64_t hot_expert_shared = 0;  // resident (token, slot) pairs the host took (moe_host_share)
    uint64_t hot_expert_misses = 0;  // non-resident (token, slot) pairs (host)
    uint64_t total_fpga_cycles = 0;  // sum of completion-record cycles
    double total_pcie_sync_us = 0;   // host time in the link: staging + doorbell + blocked wait + copy-out
    double total_wait_us = 0;        // host time blocked in the completion poll (after its own half)
    double stage_us = 0;             // activation quantization / staging into pinned memory + descriptor build
    double doorbell_us = 0;          // doorbell MMIO writes on the host critical path (one IOCTL each on the live board)
    double doorbell_overlap_us = 0;  // deferred doorbells rung by kick() while the other host threads compute
    double copy_us = 0;              // output copy-out from pinned memory into engine buffers
    uint64_t act_bytes = 0;          // PCIe payload host -> FPGA (activations)
    uint64_t out_bytes = 0;          // PCIe payload FPGA -> host (outputs)
    uint64_t ctrl_bytes = 0;         // descriptor fetches (64 B) + completion records (16 B)
    uint64_t ddr_words = 0;          // device DDR4 words streamed by GEMM descriptors (core_stream_words, both channels)
    uint64_t flushes = 0;            // arena / ring exhaustion -> synchronous partial flush
    uint64_t act_reused = 0;         // descriptors that reused an activation staged earlier in the same group
    uint64_t tickets = 0;            // WP-3.3 detached batches (take_ticket)
    uint64_t max_inflight = 0;       // most detached batches outstanding at once
    double last_temp_c = 0;
    FpgaClassStats cls[kDevClasses];
};

// WP-3.2 (ADR 0007): one phase switch (decode <-> prefill map) of the DDR4 trunk words.
struct SwitchReport {
    uint64_t from_hash = 0, to_hash = 0;
    uint64_t bytes = 0;               // DDR4 bytes written (both channels)
    uint64_t descriptors = 0, doorbells = 0;
    double seconds = 0;               // whole switch: MAP_HASH clear, H2D stream, read-back, MAP_HASH set, rebind
    double dma_seconds = 0;           // H2D stream (staging memcpy of the next bank overlaps the current bank's DMA)
    double verify_seconds = 0;        // sampled D2H read-back + XXH64
    double gbps = 0;                  // bytes / dma_seconds
    uint64_t verified_pieces = 0, verified_bytes = 0, mismatches = 0;
    double temp_c = 0;
};

struct UploadReport {
    std::string source;           // "pack" (live packing), "images", "resident"
    uint64_t ddr_bytes = 0;       // bytes written to DDR4 (both channels, incl. lockstep zero pad)
    uint64_t payload_bytes = 0;   // exact packed bytes of the map
    uint64_t descriptors = 0, doorbells = 0;
    double seconds = 0, pack_seconds = 0, gbps = 0;
    double read_seconds = 0, hash_seconds = 0;    // images: parallel file reads incl. their fused XXH64 piece checks / read-back hashing
    double verify_seconds = 0;                    // read-back (or residency) verification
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
    // Binds the DDR4 map (row splits, residency, word addresses) without uploading.
    void bind_map(const DdrMap& map);
    // Binds the map and streams both channel images to DDR4 (verifying a read-back sample).
    UploadReport upload_model_weights(const Qwen4Weights& w, const DdrMap& map, ThreadPool* pool = nullptr);
    // WP-3.1b: binds the map and streams the pre-packed images of `dir` (manifest already checked
    // against the map with image_mismatch()); throws on any piece hash or read-back mismatch.
    UploadReport upload_images(const std::filesystem::path& dir, const ImageManifest& man, const DdrMap& map, ThreadPool* pool = nullptr);
    // WP-3.1b: true when BAR0 MAP_HASH == map.hash and a DDR4 read-back of every `every`-th piece (plus
    // the first and last) matches the manifest; binds the map in that case. rep gets the timings.
    bool resident_matches(const ImageManifest& man, const DdrMap& map, uint32_t every, UploadReport* rep, ThreadPool* pool = nullptr);
    // WP-3.2 (ADR 0007) phase switch: `to` must share the bound map's expert region (plan_phase_maps).
    // Clears MAP_HASH, rewrites words [0, img.n_words) of both channels from the RAM image with
    // OP_DMA_H2D_DDR (one piece pair per descriptor, two staging banks: the pool copies the next bank
    // while the current one streams), reads back every opts().verify_every-th piece (+ first / last) with
    // OP_DMA_D2H_DDR against the image's piece XXH64, then sets MAP_HASH = to.hash and binds `to`. No
    // weight byte moves at any other time. Every matrix loses its device region until the engine
    // re-plans its rows (Qwen4Engine::replan_accel): a submit() in between throws. Throws on a mismatch.
    SwitchReport switch_map(const DdrMap& to, const TrunkImage& img, ThreadPool* pool = nullptr);
    // WP-3.2: true when BAR0 MAP_HASH == map.hash and a sampled read-back of the trunk image's pieces matches
    // (e.g. a process that ended inside a long prefill left the prefill map resident); binds map in that case.
    bool resident_trunk_matches(const DdrMap& map, const TrunkImage& img, uint32_t every, ThreadPool* pool = nullptr);
    // WP-3.2: per-phase MoE host share (decode: per-token budget for lossless speculation; prefill: balance).
    void set_moe_host_share(int k) { opt_.moe_host_share = k; }
    // WP-3.2: thread pool for large T > 1 activation staging / output copy-out (called from the engine's
    // dispatching thread between pool dispatches; nullptr = single-threaded as in WP-3.1b).
    void set_pool(ThreadPool* p) { pool_ = p; }

    // ---- AcceleratorBackend ----
    const char* name() const noexcept override { return "fpga1768"; }
    accel::RowSplit plan_rows(const char* name, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) override;
    void submit(const accel::MatmulDescriptor* descs, int n) override;
    void kick() override;
    void wait() override;
    bool supports_moe_offload() const noexcept override { return opt_.moe_offload && map_ != nullptr; }
    int submit_moe_hot_experts(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, uint8_t* on_dev,
                               float* slot_out) override;
    void wait_moe_hot_experts() override;
    // WP-3.3: detached batches stay in flight (FIFO) until wait_ticket(); their pinned buffers are fenced off in
    // the arena ring, every synchronous wait / flush / map switch / upload first completes the older tickets.
    bool supports_tickets() const noexcept override { return true; }
    uint64_t take_ticket() override;
    void wait_ticket(uint64_t ticket) override;
    size_t tickets_in_flight() const { return inflight_.size(); }

    // WP-3.1b per-op attribution: link / wait times, device cycles, descriptors and bytes of every
    // ticket go to p->cur (the engine's active profiler bucket) until set_profile(nullptr).
    void set_profile(ProfileStats* p) { prof_ = p; }

    FpgaRing& ring() { return ring_; }
    FpgaTransport& transport() { return t_; }
    const Fpga1768Options& options() const { return opt_; }
    const FpgaTelemetry& telemetry() const { return tel_; }
    void reset_telemetry() { tel_ = FpgaTelemetry{}; }
    double sample_temp_c();  // one MMIO read (never on the hot path)
    // Matrices the device owns rows of (after the engine registered them).
    int device_matrices() const;
    const DdrMap* map() const { return map_; }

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
        std::vector<uint8_t> cls;  // device class of every enqueued descriptor (ring order)
        int64_t t_ready = 0;       // QPC right after the doorbell (the host half starts)
        bool deferred = false;     // enqueued, doorbell waits for kick()
        uint64_t id = 0;           // WP-3.3 ticket (detached batches)
        uint64_t arena_start = 0;  // arena cursor when the batch began (its buffers lie at or after it)
    };
    struct Staged {                // an activation staged in pinned memory for this group
        const float* act;
        int64_t ld;
        uint8_t fmt;
        int64_t K;
        int nt;
        uint64_t bus;
    };
    // WP-3.2: activation staging deferred to one (pool-parallel when large) pass before the doorbell / a flush
    struct StageJob {
        uint8_t* dst;          // pinned destination
        const float* x;        // nt rows, ld floats apart
        int64_t ld;
        int64_t K;
        int nt;
        GgmlType type;         // wire format (kern::quantize_acts of the weight type)
        bool raw;              // plain f32 row copy (MoE expert input rows) instead of quantize_acts
        size_t act_row;        // wire-format bytes per row
    };
    void run_staging();
    void flush(Pending& p);                       // doorbell (if anything enqueued) + finish
    void finish(Pending& p, const RingTicket& tk);  // older tickets first, then wait + error check + copy-out + arena reset
    void complete(Pending& p, const RingTicket& tk);  // wait + error check + copy-out of one batch (no arena change)
    void drain_inflight();                        // completes every detached batch (FIFO)
    void begin_batch(Pending& p);                 // a new batch starts building at the arena cursor
    std::deque<Pending> inflight_;                // WP-3.3 detached batches, oldest first
    uint64_t ticket_seq_ = 0;
    bool reserve(size_t act_bytes, size_t out_bytes, FpgaRing::Buf& a, FpgaRing::Buf& o);
    void enqueue(const TfFpgaDesc& d, int cls, size_t act_bytes, const RefHint* hint = nullptr);
    RingTicket doorbell_timed(bool overlapped = false);
    void attribute_link(int64_t ticks);
    // image helpers: D2H-verify pieces (grid of kImagePieceWords words, `total_words` per channel) against
    // the per-channel piece hashes (returns mismatching channel pieces)
    uint64_t verify_pieces(const std::vector<uint64_t>& hash0, const std::vector<uint64_t>& hash1, uint64_t total_words,
                           const std::vector<uint64_t>& pieces, ThreadPool* pool, UploadReport* rep);
    uint64_t verify_pieces(const ImageManifest& man, const std::vector<uint64_t>& pieces, ThreadPool* pool, UploadReport* rep) {
        return verify_pieces(man.ch[0].pieces, man.ch[1].pieces, man.ch[0].words, pieces, pool, rep);
    }

    FpgaTransport& t_;
    Fpga1768Options opt_;
    FpgaRing ring_;
    const DdrMap* map_ = nullptr;
    std::unordered_map<std::string, const Region*> by_name_;
    std::vector<const Region*> by_id_;  // matrix_id -> device region (nullptr = host only)
    std::vector<uint8_t> cls_by_id_;    // matrix_id -> SplitClass of its device region
    Pending tp_, moe_;
    Pending* cur_ = nullptr;  // batch being built (for flushes inside a submit)
    FpgaTelemetry tel_;
    ProfileStats* prof_ = nullptr;
    ThreadPool* pool_ = nullptr;  // WP-3.2 large-T staging / copy-out
    std::vector<StageJob> stage_jobs_;
    size_t stage_bytes_ = 0;
    // MoE grouping scratch
    std::vector<int32_t> slot_list_;
    // lm_head row slices: wire-format activations staged once per token group
    std::vector<uint8_t> act_scratch_;
    std::vector<Staged> staged_;  // activations staged by the current submit() (cleared by flushes)
};

}  // namespace tritfabric::fpga
