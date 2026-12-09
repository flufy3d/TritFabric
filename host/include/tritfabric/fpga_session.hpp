// TritFabric — WP-3.1b FPGA 1768 integration for the CLI tools (tritfabric.exe, bench_decode_profile.exe).
//
// FpgaSession owns the transport (live board through the Lab KMDF driver 1.1, or the offline mock), the
// Fpga1768Backend, the planned DDR4 map and the startup load:
//   1. plan the map from the model + hotness + split (fpga_packer, FOR-32 sizing in parallel);
//   2. --fpga-images DIR (without split options the image's own split / BF16 format is adopted): check
//      the manifest signature (fpga_image.hpp); if BAR0 MAP_HASH already names
//      this map and a sampled DDR4 read-back matches, nothing is uploaded ("resident"); otherwise the
//      images stream from disk; a missing / mismatching image falls back to live packing (or fails with
//      --fpga-images-strict) with the reason printed;
//   3. without --fpga-images: live packing from the GGUF (upload_model_weights, ~90 s cold).
// The engine is then built with EngineOptions::accel = session.accel() (the session must outlive it).
//
// Telemetry: window() snapshots the backend counters + BAR0 DDR_RD_CH0/1 (two MMIO reads, call it outside
// timed regions); stats(a, b, tokens) gives per-token figures (fpga_wait, pcie_sync = staging + doorbell +
// copy-out, device busy, descriptors, hot-hit share, PCIe / DDR bytes). sample_temp() reads BAR0 TEMP (one
// MMIO read) and tracks start / min / peak / last (+ an optional CSV temperature log, <= 1 line / s).
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>

#include "tritfabric/fpga1768_backend.hpp"
#include "tritfabric/fpga_image.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_transport.hpp"

namespace tritfabric {
struct Qwen4Model;
}

namespace tritfabric::fpga {

struct FpgaCliOptions {
    enum class Mode : uint8_t { Off, Live, Mock };
    Mode mode = Mode::Off;                     // --fpga | --fpga-mock | --fpga-mock-dsp
    std::filesystem::path images;              // --fpga-images DIR
    std::filesystem::path hotness;             // --fpga-hotness PATH ("" = runs/oracle/hotness_3domain.json)
    SplitConfig split;                         // --fpga-{hc,hc-down,hc-up,q4k,q6k,lm,bf16,f32}-frac F (resolve() applies hc)
    PackFmt bf16_fmt = PackFmt::BF16_FOR32;    // --fpga-bf16-raw
    int moe_host_share = 0;                    // --fpga-moe-host-share K
    bool no_tp = false;                        // --fpga-no-tp   (diagnostics: MoE offload only)
    bool no_moe = false;                       // --fpga-no-moe  (diagnostics: trunk TP only)
    bool mock_dsp = false;                     // --fpga-mock-dsp: mock with the RTL's DSP numerics
    bool reload = false;                       // --fpga-reload: upload even when the map is resident
    bool images_strict = false;                // --fpga-images-strict: no fallback to live packing
    uint32_t chunks = 16;                      // --fpga-chunks N (pinned 4 MiB chunks, 3..64)
    uint32_t verify_every = 16;                // --fpga-verify-every N (read-back sample)
    std::string temp_log;                      // --fpga-temp-log FILE (CSV t_s,temp_c,tokens)
    bool any_given = false;                    // some --fpga* option was parsed
    double hc_all = -1, hc_down = -1, hc_up = -1;  // --fpga-hc-frac sets both HC classes; the specific ones win
    bool split_given = false;  // a --fpga-*-frac / --fpga-bf16-raw option was given (else --fpga-images adopts the image's split)
    bool active() const { return mode != Mode::Off; }
    void resolve();  // folds hc_all / hc_down / hc_up into split (call after parsing)
};

// Parses argv[i] if it is an --fpga* option (advancing i past its value) and returns true; returns
// false for any other argument. Throws std::invalid_argument on a bad value or unknown --fpga* name.
bool parse_fpga_option(int argc, char** argv, int& i, FpgaCliOptions& o);
const char* fpga_options_usage();
// runs/oracle/hotness_3domain.json relative to the working directory if present, else under build_root.
std::filesystem::path default_hotness_path(const std::filesystem::path& build_oracle_root);

struct FpgaWindow {
    FpgaTelemetry tel;
    uint32_t ddr_rd[2] = {0, 0};
    int64_t qpc = 0;
};

// Per-token figures of one telemetry window.
struct FpgaPhaseStats {
    double tokens = 0;
    double wait_ms = 0;       // host blocked in completion polls
    double sync_ms = 0;       // pcie_sync: staging + doorbell + copy-out
    double stage_ms = 0, doorbell_ms = 0, copy_ms = 0;
    double doorbell_overlap_ms = 0;  // deferred doorbells rung while the other host threads compute (off the critical path)
    double act_reused = 0;           // descriptors that re-read an activation staged earlier in their group
    double busy_ms = 0;       // device core busy (completion-record cycles / CLK_HZ)
    double descs = 0, doorbells = 0, tp_groups = 0;
    double hot_hit_pct = 0;   // resident (layer, expert) share of all routed slots
    double fpga_moe_pct = 0;  // share of routed slots computed on the device
    double shared_pct = 0;    // resident slots the host took (moe_host_share)
    double pcie_up_mb = 0, pcie_down_mb = 0, ctrl_mb = 0;
    double ddr_mb = 0;        // descriptor accounting (core_stream_words)
    double ddr_mb_counter = 0;  // BAR0 DDR_RD_CH0 + CH1 deltas (-1: a 32-bit word counter may have wrapped in the window)
    double flushes = 0;
};

class FpgaSession {
public:
    FpgaSession(const FpgaCliOptions& o, const Qwen4Model& model, const std::filesystem::path& model_path,
                const std::filesystem::path& hotness_path, int n_threads);
    ~FpgaSession();
    FpgaSession(const FpgaSession&) = delete;
    FpgaSession& operator=(const FpgaSession&) = delete;

    accel::AcceleratorBackend* accel() { return be_.get(); }
    Fpga1768Backend& backend() { return *be_; }
    FpgaTransport& transport() { return *t_; }
    const DdrMap& map() const { return map_; }
    const UploadReport& upload() const { return up_; }
    const FpgaCliOptions& options() const { return o_; }
    double clk_hz() const { return clk_hz_; }
    double plan_seconds() const { return plan_s_; }
    double hit_rate_decode() const { return hit_decode_; }
    std::string describe() const;

    FpgaWindow window();
    FpgaPhaseStats stats(const FpgaWindow& a, const FpgaWindow& b, double n_tokens) const;
    // "[fpga] <what>: fpga_wait ... | pcie_sync ... | ..." (+ bytes/token line when host_mb >= 0)
    void print_stats(const char* what, const FpgaPhaseStats& s, double host_mb_per_tok = -1.0) const;
    // per device class: groups, descriptors, device busy vs host half vs blocked wait, DDR MB, GB/s
    void print_classes(const char* what, const FpgaWindow& a, const FpgaWindow& b, double n_tokens) const;

    double sample_temp(int64_t tokens = -1);
    double temp_start() const { return temp_start_; }
    double temp_min() const { return temp_min_; }
    double temp_peak() const { return temp_peak_; }
    double temp_last() const { return temp_last_; }
    uint64_t temp_samples() const { return temp_n_; }

private:
    FpgaCliOptions o_;
    std::unique_ptr<FpgaTransport> t_;
    std::unique_ptr<Fpga1768Backend> be_;
    HotnessData hot_;
    DdrMap map_;
    ImageSignature sig_;
    UploadReport up_;
    double clk_hz_ = 0;
    double plan_s_ = 0;
    double hit_decode_ = 0;
    double temp_start_ = 0, temp_min_ = 1e9, temp_peak_ = -1e9, temp_last_ = 0;
    uint64_t temp_n_ = 0;
    std::FILE* temp_log_ = nullptr;
    int64_t t0_qpc_ = 0, last_log_qpc_ = 0;
};

}  // namespace tritfabric::fpga
