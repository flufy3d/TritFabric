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

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "tritfabric/fpga1768_backend.hpp"
#include "tritfabric/fpga_image.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_transport.hpp"

namespace tritfabric {
struct Qwen4Model;
class Qwen4Engine;
}

namespace tritfabric::fpga {

// WP-3.2 (ADR 0007): default MoE host share of the long-prefill phase: per token the host computes its cold
// misses + resident experts up to 4 of the 8 (the device's fused-FFN engines and the 12-thread host run experts
// at about the same rate, ~0.25 TMAC/s; measured optimum K = 4 in reports/m5-prefill-adr0007-g5.md, sweep B)
// WP-3.3: with the micro-batch pipeline the measured long-prompt (32k) optimum is 0: every resident hot expert on
// the device, the host computes the misses (WP-3.2 serial: 4)
inline constexpr int kDefaultPrefillMoeHostShare = 0;
inline constexpr int kDefaultPrefillMoeHostShareFast = 1;  // with --fast-math (see kPrefillQ4kShareFast)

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
    // WP-3.2 (ADR 0007) phase-level DDR4 residency for long prefills
    enum class Prefill : uint8_t { Default, Off, Auto, On };
    Prefill prefill = Prefill::Default;        // --fpga-prefill off|auto|on (--fpga-prefill-auto); Default = auto iff the
                                               // image carries a prefill record, else off
    int prefill_min = 4096;                    // --fpga-prefill-min N: auto switches for prefill calls of >= N tokens
    double prefill_q4k = -1, prefill_q6k = -1; // --fpga-prefill-q4k-frac / --fpga-prefill-q6k-frac (default: the image's
                                               // prefill split, else 1.0 / 1.0 = ADR 0007)
    int prefill_moe_host_share = -1;           // --fpga-prefill-moe-host-share K (default kDefaultPrefillMoeHostShare)
    double prefill_out = -2;                   // WP-3.3 --fpga-prefill-out-frac F (ssm_out / attn_output share; -1 = class
                                               // shares; default: the image's prefill split, else kPrefillOutShare)
    bool fast_math = false;  // WP-3.3: the engine's numerics (set by the caller): selects the measured prefill defaults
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
    const DdrMap& map() const { return maps_.decode; }  // the decode map (with --fpga-prefill: the decode half of the phase pair)

    // ---- WP-3.2 (ADR 0007) phase-level residency ----
    enum class Phase : uint8_t { Decode = 0, Prefill = 1 };
    bool prefill_enabled() const { return pf_enabled_; }
    // true when a prefill call of n tokens should run on the prefill map (auto: n >= --fpga-prefill-min; on: n >= 2)
    bool want_prefill(int64_t n_tokens) const;
    Phase phase() const { return phase_; }
    // Switches the DDR4 trunk residency to phase p (no-op when already there): backend switch_map from the
    // RAM trunk image, per-phase MoE host share, engine row re-plan. Prints one "[fpga] phase ..." line.
    SwitchReport enter(Phase p, Qwen4Engine& eng);
    const std::vector<SwitchReport>& switches() const { return switches_; }
    const DdrMap& prefill_map() const { return maps_.prefill; }
    uint32_t switch_words() const { return maps_.expert_base; }
    uint64_t trunk_image_bytes() const { return img_dec_.bytes() + img_pf_.bytes(); }  // (decode part once loaded)
    const TrunkImage& prefill_trunk_image() const { return img_pf_; }
    int moe_host_share(Phase p) const { return p == Phase::Prefill ? pf_moe_share_ : o_.moe_host_share; }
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
    // WP-3.2: samples BAR0 TEMP once per period on a helper thread (live board only) while a long prefill
    // runs on the calling thread (one IOCTL per second, off the hot path); stop_ joins it.
    void start_temp_sampler(int period_ms = 1000);
    void stop_temp_sampler();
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
    PhaseMaps maps_;  // decode map (+ prefill partner when pf_enabled_)
    bool pf_enabled_ = false;
    Phase phase_ = Phase::Decode;
    int pf_moe_share_ = kDefaultPrefillMoeHostShare;
    TrunkImage img_dec_, img_pf_;  // RAM-resident words [0, expert_base) (+ whole decode pieces) of both maps
    std::future<TrunkImage> img_dec_future_;  // decode image read on a helper thread (joined at the first switch back)
    const TrunkImage& decode_image();
    std::vector<SwitchReport> switches_;
    ImageSignature sig_;
    UploadReport up_;
    double clk_hz_ = 0;
    double plan_s_ = 0;
    double hit_decode_ = 0;
    double temp_start_ = 0, temp_min_ = 1e9, temp_peak_ = -1e9, temp_last_ = 0;
    uint64_t temp_n_ = 0;
    std::FILE* temp_log_ = nullptr;
    int64_t t0_qpc_ = 0, last_log_qpc_ = 0;
    void record_temp(double t, int64_t tokens);  // under temp_mu_
    std::mutex temp_mu_;
    std::thread temp_thr_;
    std::mutex temp_cv_mu_;
    std::condition_variable temp_cv_;
    bool temp_stop_ = false;
};

}  // namespace tritfabric::fpga
