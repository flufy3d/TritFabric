// TritFabric — WP-3.1b FPGA 1768 integration for the CLI tools. See tritfabric/fpga_session.hpp.
#include "tritfabric/fpga_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "tritfabric/engine.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::fpga {

namespace fs = std::filesystem;

namespace {

double parse_frac(const std::string& name, const std::string& v) {
    char* e = nullptr;
    const double f = std::strtod(v.c_str(), &e);
    if (v.empty() || *e || !(f >= 0.0 && f <= 1.0)) throw std::invalid_argument(name + " needs a fraction in [0, 1], got '" + v + "'");
    return f;
}

long parse_long(const std::string& name, const std::string& v, long lo, long hi) {
    char* e = nullptr;
    const long x = std::strtol(v.c_str(), &e, 10);
    if (v.empty() || *e || x < lo || x > hi)
        throw std::invalid_argument(name + " needs an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got '" + v + "'");
    return x;
}

double mb(double bytes) { return bytes / 1e6; }

}  // namespace

bool parse_fpga_option(int argc, char** argv, int& i, FpgaCliOptions& o) {
    const std::string a = argv[i];
    if (a.rfind("--fpga", 0) != 0) return false;
    auto val = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        return argv[++i];
    };
    o.any_given = true;
    if (a.find("-frac") != std::string::npos || a == "--fpga-bf16-raw") o.split_given = true;
    if (a == "--fpga") o.mode = FpgaCliOptions::Mode::Live;
    else if (a == "--fpga-mock") o.mode = FpgaCliOptions::Mode::Mock;
    else if (a == "--fpga-mock-dsp") {
        o.mode = FpgaCliOptions::Mode::Mock;
        o.mock_dsp = true;
    } else if (a == "--fpga-images") o.images = val();
    else if (a == "--fpga-hotness") o.hotness = val();
    else if (a == "--fpga-hc-frac") o.hc_all = parse_frac(a, val());
    else if (a == "--fpga-hc-down-frac") o.hc_down = parse_frac(a, val());
    else if (a == "--fpga-hc-up-frac") o.hc_up = parse_frac(a, val());
    else if (a == "--fpga-q4k-frac") o.split[SplitClass::Q4K] = parse_frac(a, val());
    else if (a == "--fpga-q6k-frac") o.split[SplitClass::Q6K] = parse_frac(a, val());
    else if (a == "--fpga-lm-frac") o.split[SplitClass::LmHead] = parse_frac(a, val());
    else if (a == "--fpga-bf16-frac") o.split[SplitClass::Bf16] = parse_frac(a, val());
    else if (a == "--fpga-f32-frac") o.split[SplitClass::F32] = parse_frac(a, val());
    else if (a == "--fpga-bf16-raw") o.bf16_fmt = PackFmt::BF16_RAW;
    else if (a == "--fpga-moe-host-share") o.moe_host_share = static_cast<int>(parse_long(a, val(), 0, cfg::N_EXPERTS_USED));
    else if (a == "--fpga-no-tp") o.no_tp = true;
    else if (a == "--fpga-no-moe") o.no_moe = true;
    else if (a == "--fpga-reload") o.reload = true;
    else if (a == "--fpga-images-strict") o.images_strict = true;
    else if (a == "--fpga-chunks") o.chunks = static_cast<uint32_t>(parse_long(a, val(), 3, static_cast<long>(kChunkCountMax)));
    else if (a == "--fpga-verify-every") o.verify_every = static_cast<uint32_t>(parse_long(a, val(), 0, 1 << 20));
    else if (a == "--fpga-temp-log") o.temp_log = val();
    else throw std::invalid_argument("unknown FPGA option " + a);
    o.resolve();
    return true;
}

void FpgaCliOptions::resolve() {
    if (hc_all >= 0) split[SplitClass::Hc] = split[SplitClass::HcUp] = hc_all;
    if (hc_down >= 0) split[SplitClass::Hc] = hc_down;
    if (hc_up >= 0) split[SplitClass::HcUp] = hc_up;
}

const char* fpga_options_usage() {
    return "  FPGA 1768 (WP-3.1b):\n"
           "    --fpga | --fpga-mock | --fpga-mock-dsp   live board (tf_shell.sof) | offline mock (host numerics | RTL DSP numerics)\n"
           "    --fpga-images DIR          pre-packed DDR4 images (fpga_pack_weights --out-dir); skipped when already resident\n"
           "    --fpga-hotness PATH        expert hotness (default runs/oracle/hotness_3domain.json)\n"
           "    --fpga-hc-frac F (both HC classes) --fpga-hc-down-frac F --fpga-hc-up-frac F --fpga-q4k-frac F --fpga-q6k-frac F\n"
           "    --fpga-lm-frac F --fpga-bf16-frac F --fpga-f32-frac F\n"
           "                               FPGA share of the rows per weight class (default 0.5 = frozen WP-2.1 map)\n"
           "    --fpga-bf16-raw            BF16 matrices as BF16_RAW on the device (default FOR-32)\n"
           "    --fpga-moe-host-share K    host expert budget per layer: takes resident experts while < K (default 0)\n"
           "    --fpga-reload --fpga-images-strict --fpga-chunks N --fpga-verify-every N --fpga-temp-log FILE\n"
           "    --fpga-no-tp --fpga-no-moe (diagnostics)\n";
}

fs::path default_hotness_path(const fs::path& build_oracle_root) {
    const fs::path rel = fs::path("runs") / "oracle" / "hotness_3domain.json";
    if (fs::exists(rel)) return rel;
    return build_oracle_root / "hotness_3domain.json";
}

FpgaSession::FpgaSession(const FpgaCliOptions& o, const Qwen4Model& model, const fs::path& model_path, const fs::path& hotness_path,
                         int n_threads)
    : o_(o) {
    if (!o.active()) throw std::logic_error("FpgaSession: no --fpga / --fpga-mock mode");
    t0_qpc_ = qpc_now();
    if (o.mode == FpgaCliOptions::Mode::Live) {
        t_ = std::make_unique<Win32PcieTransport>(Win32Options{});
    } else {
        MockOptions mo;
        mo.numerics = o.mock_dsp ? MockNumerics::kDsp : MockNumerics::kM3;
        mo.compute_threads = 4;
        t_ = std::make_unique<MockFpgaTransport>(mo);
    }
    Fpga1768Options bo;
    bo.ring.n_chunks = o.chunks;
    bo.trunk_tp = !o.no_tp;
    bo.moe_offload = !o.no_moe;
    bo.verify_every = o.verify_every;
    bo.moe_host_share = o.moe_host_share;
    be_ = std::make_unique<Fpga1768Backend>(*t_, bo);
    be_->open();
    clk_hz_ = static_cast<double>(t_->read32(reg::kClkHz));
    if (!o.temp_log.empty()) {
        const bool fresh = !fs::exists(o.temp_log);
        temp_log_ = std::fopen(o.temp_log.c_str(), "a");
        if (!temp_log_) throw std::runtime_error("FpgaSession: cannot open --fpga-temp-log " + o.temp_log);
        if (fresh) std::fprintf(temp_log_, "t_s,temp_c,tokens\n");
    }
    temp_start_ = sample_temp(0);

    ThreadPoolOptions po;
    po.n_threads = std::max(1, n_threads);
    po.pin_threads = false;
    ThreadPool pool(po);

    // --fpga-images without split options: run the image's own split / BF16 device format
    if (!o.images.empty() && !o.split_given) {
        try {
            const ImageManifest man = read_image_manifest(o.images);
            o_.split = man.sig.split;
            o_.bf16_fmt = man.sig.bf16_fmt;
        } catch (const std::exception&) {
            // missing / unreadable manifest: keep the defaults; the load below reports why
        }
    }
    const int64_t tp0 = qpc_now();
    hot_ = load_hotness(hotness_path);
    PlanOptions plo;
    plo.split = o_.split;
    plo.bf16_fmt = o_.bf16_fmt;
    plo.pool = &pool;
    map_ = plan_ddr_map(model.w, hot_, plo);
    const std::string err = verify_ddr_map(map_);
    if (!err.empty()) throw std::runtime_error("FpgaSession: DDR4 map invariant: " + err);
    plan_s_ = qpc_us(qpc_now() - tp0) * 1e-6;
    hit_decode_ = hit_rate(map_.resident, hot_.decode);
    sig_ = make_image_signature(*model.gguf, model_path, hotness_path, map_);
    std::printf("[fpga] %s: map 0x%016llX {%s, %s}: %u expert slots (%.2f%%, hotness decode hit %.2f%%), trunk %.1f MiB + lm_head %.1f MiB "
                "on the device, planned in %.2f s\n",
                t_->name(), static_cast<unsigned long long>(map_.hash), map_.split.describe().c_str(), pack_fmt_name(map_.bf16_fmt),
                map_.n_slots, 100.0 * map_.n_slots / (cfg::N_LAYERS * cfg::N_EXPERTS), 100.0 * hit_decode_,
                static_cast<double>(map_.trunk_packed_bytes) / 1048576.0, static_cast<double>(map_.lm_packed_bytes) / 1048576.0, plan_s_);

    bool loaded = false;
    if (!o.images.empty()) {
        std::string why;
        ImageManifest man;
        try {
            man = read_image_manifest(o.images);
            why = image_mismatch(o.images, man, sig_);
        } catch (const std::exception& e) {
            why = e.what();
        }
        if (why.empty()) {
            if (!o.reload && be_->resident_matches(man, map_, o.verify_every, &up_, &pool)) {
                loaded = true;
            } else {
                up_ = be_->upload_images(o.images, man, map_, &pool);
                loaded = true;
            }
        } else {
            std::fprintf(stderr,
                         "[fpga] image cache %s is not usable: %s\n"
                         "[fpga]   re-pack it with: fpga_pack_weights --out-dir %s --hc-down-fpga-frac %.3f --hc-up-fpga-frac %.3f --q4k-fpga-frac %.3f "
                         "--q6k-fpga-frac %.3f --lm-fpga-frac %.3f --bf16-fpga-frac %.3f --f32-fpga-frac %.3f%s\n",
                         o.images.string().c_str(), why.c_str(), o.images.string().c_str(), o_.split[SplitClass::Hc], o_.split[SplitClass::HcUp],
                         o_.split[SplitClass::Q4K], o_.split[SplitClass::Q6K], o_.split[SplitClass::LmHead], o_.split[SplitClass::Bf16],
                         o_.split[SplitClass::F32], o_.bf16_fmt == PackFmt::BF16_RAW ? " --bf16-raw" : "");
            if (o.images_strict) throw std::runtime_error("FpgaSession: --fpga-images-strict: " + why);
            std::fprintf(stderr, "[fpga]   falling back to live packing from the GGUF (slow on a cold page cache)\n");
        }
    }
    if (!loaded) up_ = be_->upload_model_weights(model.w, map_, &pool);
    const double gib = static_cast<double>(up_.source == "resident" ? up_.payload_bytes : up_.ddr_bytes) / (1ull << 30);
    std::printf("[fpga] DDR4 load (%s%s%s): %.3f GiB in %.2f s (%.2f GB/s; pack %.2f s, file read %.2f s, xxh64 %.2f s, read-back %.2f s: "
                "%llu pieces %.1f MiB, %llu mismatches), TEMP %.1f -> %.1f C\n",
                up_.source.c_str(), o.images.empty() ? "" : ", ", o.images.empty() ? "" : o.images.string().c_str(), gib, up_.seconds,
                up_.source == "resident" ? 0.0 : up_.gbps, up_.pack_seconds, up_.read_seconds, up_.hash_seconds, up_.verify_seconds,
                static_cast<unsigned long long>(up_.verified_pieces), static_cast<double>(up_.verified_bytes) / 1048576.0,
                static_cast<unsigned long long>(up_.mismatches), up_.temp_c_before, up_.temp_c_after);
    sample_temp(0);
}

FpgaSession::~FpgaSession() {
    if (temp_log_) std::fclose(temp_log_);
    be_.reset();
    if (t_) t_->close();
}

std::string FpgaSession::describe() const {
    char b[512];
    std::snprintf(b, sizeof(b), "%s @ %.0f MHz, split {%s}, %s, moe_host_share %d%s%s, map 0x%016llX, %u slots", t_->name(), clk_hz_ / 1e6,
                  map_.split.describe().c_str(), pack_fmt_name(map_.bf16_fmt), o_.moe_host_share, o_.no_tp ? ", no TP" : "",
                  o_.no_moe ? ", no MoE offload" : "", static_cast<unsigned long long>(map_.hash), map_.n_slots);
    return b;
}

FpgaWindow FpgaSession::window() {
    FpgaWindow w;
    w.tel = be_->telemetry();
    w.ddr_rd[0] = t_->read32(reg::kDdrRdCh0);
    w.ddr_rd[1] = t_->read32(reg::kDdrRdCh1);
    w.qpc = qpc_now();
    return w;
}

FpgaPhaseStats FpgaSession::stats(const FpgaWindow& a, const FpgaWindow& b, double n_tokens) const {
    FpgaPhaseStats s;
    const double inv = n_tokens > 0 ? 1.0 / n_tokens : 0.0;
    const FpgaTelemetry& x = a.tel;
    const FpgaTelemetry& y = b.tel;
    s.tokens = n_tokens;
    s.wait_ms = (y.total_wait_us - x.total_wait_us) * 1e-3 * inv;
    s.stage_ms = (y.stage_us - x.stage_us) * 1e-3 * inv;
    s.doorbell_ms = (y.doorbell_us - x.doorbell_us) * 1e-3 * inv;
    s.copy_ms = (y.copy_us - x.copy_us) * 1e-3 * inv;
    s.doorbell_overlap_ms = (y.doorbell_overlap_us - x.doorbell_overlap_us) * 1e-3 * inv;
    s.act_reused = static_cast<double>(y.act_reused - x.act_reused) * inv;
    s.sync_ms = s.stage_ms + s.doorbell_ms + s.copy_ms;
    s.busy_ms = clk_hz_ > 0 ? static_cast<double>(y.total_fpga_cycles - x.total_fpga_cycles) / clk_hz_ * 1e3 * inv : 0.0;
    s.descs = static_cast<double>(y.total_descriptors - x.total_descriptors) * inv;
    s.doorbells = static_cast<double>(y.total_doorbells - x.total_doorbells) * inv;
    s.tp_groups = static_cast<double>(y.tp_groups - x.tp_groups) * inv;
    const double hits = static_cast<double>(y.hot_expert_hits - x.hot_expert_hits);
    const double shared = static_cast<double>(y.hot_expert_shared - x.hot_expert_shared);
    const double miss = static_cast<double>(y.hot_expert_misses - x.hot_expert_misses);
    const double all = hits + shared + miss;
    if (all > 0) {
        s.hot_hit_pct = 100.0 * (hits + shared) / all;
        s.fpga_moe_pct = 100.0 * hits / all;
        s.shared_pct = 100.0 * shared / all;
    }
    s.pcie_up_mb = mb(static_cast<double>(y.act_bytes - x.act_bytes)) * inv;
    s.pcie_down_mb = mb(static_cast<double>(y.out_bytes - x.out_bytes)) * inv;
    s.ctrl_mb = mb(static_cast<double>(y.ctrl_bytes - x.ctrl_bytes)) * inv;
    s.ddr_mb = mb(static_cast<double>(y.ddr_words - x.ddr_words) * kDdrWordBytes) * inv;
    const uint64_t dc = static_cast<uint64_t>(static_cast<uint32_t>(b.ddr_rd[0] - a.ddr_rd[0])) +
                        static_cast<uint64_t>(static_cast<uint32_t>(b.ddr_rd[1] - a.ddr_rd[1]));
    s.ddr_mb_counter = mb(static_cast<double>(dc) * kDdrWordBytes) * inv;
    // the 32-bit DDR_RD word counters wrap every 2^32 words (309 GB): no cross-check for longer windows
    if (std::max(y.ddr_words - x.ddr_words, dc) >= (uint64_t{1} << 32)) s.ddr_mb_counter = -1.0;
    s.flushes = static_cast<double>(y.flushes - x.flushes) * inv;
    return s;
}

void FpgaSession::print_stats(const char* what, const FpgaPhaseStats& s, double host_mb_per_tok) const {
    char ctr[32];
    if (s.ddr_mb_counter < 0)
        std::snprintf(ctr, sizeof(ctr), "n/a: wrapped");
    else
        std::snprintf(ctr, sizeof(ctr), "%.1f", s.ddr_mb_counter);
    std::printf("[fpga] %s: fpga_wait %.3f ms/tok | pcie_sync %.3f ms/tok (stage %.3f + doorbell %.3f + copy-out %.3f; +%.3f doorbell overlapped "
                "with the host half) | dev_busy %.3f ms/tok | %.1f desc/tok (%.1f re-read a staged activation), %.1f doorbells/tok | hot_hit %.2f%% "
                "(FPGA %.2f%%, host-shared %.2f%%) | PCIe up %.3f + down %.3f MB/tok (+%.3f ctrl) | FPGA DDR %.1f MB/tok (counters %s) | "
                "TEMP start %.1f C, peak %.1f C, now %.1f C%s\n",
                what, s.wait_ms, s.sync_ms, s.stage_ms, s.doorbell_ms, s.copy_ms, s.doorbell_overlap_ms, s.busy_ms, s.descs, s.act_reused,
                s.doorbells, s.hot_hit_pct, s.fpga_moe_pct, s.shared_pct, s.pcie_up_mb, s.pcie_down_mb, s.ctrl_mb, s.ddr_mb, ctr,
                temp_start_, temp_peak_, temp_last_, s.flushes > 0 ? " (arena flushes!)" : "");
    if (host_mb_per_tok >= 0)
        std::printf("[fpga] %s bytes/tok: host %.1f MB + FPGA DDR4 %.1f MB + PCIe %.2f MB = %.1f MB\n", what, host_mb_per_tok, s.ddr_mb,
                    s.pcie_up_mb + s.pcie_down_mb + s.ctrl_mb, host_mb_per_tok + s.ddr_mb + s.pcie_up_mb + s.pcie_down_mb + s.ctrl_mb);
}

void FpgaSession::print_classes(const char* what, const FpgaWindow& a, const FpgaWindow& b, double n_tokens) const {
    const double inv = n_tokens > 0 ? 1.0 / n_tokens : 0.0;
    std::printf("[fpga] %s per device class (per token; a ticket's host half / wait go to its largest class):\n", what);
    std::printf("[fpga]   %-8s %8s %8s %10s %10s %10s %10s %8s\n", "class", "groups", "descs", "dev_busy", "host_half", "fpga_wait", "DDR MB",
                "dev GB/s");
    for (int c = 0; c < kDevClasses; ++c) {
        const FpgaClassStats& x = a.tel.cls[c];
        const FpgaClassStats& y = b.tel.cls[c];
        const double g = static_cast<double>(y.groups - x.groups) * inv;
        const double d = static_cast<double>(y.descriptors - x.descriptors) * inv;
        const double busy = clk_hz_ > 0 ? static_cast<double>(y.cycles - x.cycles) / clk_hz_ * 1e3 * inv : 0.0;
        const double host = (y.host_us - x.host_us) * 1e-3 * inv;
        const double wt = (y.wait_us - x.wait_us) * 1e-3 * inv;
        const double ddr = mb(static_cast<double>(y.ddr_words - x.ddr_words) * kDdrWordBytes) * inv;
        if (d == 0 && g == 0) continue;
        std::printf("[fpga]   %-8s %8.1f %8.1f %10.3f %10.3f %10.3f %10.2f %8.2f\n", dev_class_name(c), g, d, busy, host, wt, ddr,
                    busy > 0 ? ddr / busy : 0.0);
    }
}

double FpgaSession::sample_temp(int64_t tokens) {
    const double t = be_->sample_temp_c();
    temp_last_ = t;
    temp_min_ = std::min(temp_min_, t);
    temp_peak_ = std::max(temp_peak_, t);
    ++temp_n_;
    if (temp_log_) {
        const int64_t now = qpc_now();
        if (last_log_qpc_ == 0 || qpc_us(now - last_log_qpc_) >= 1e6) {
            std::fprintf(temp_log_, "%.3f,%.2f,%lld\n", qpc_us(now - t0_qpc_) * 1e-6, t, static_cast<long long>(tokens));
            std::fflush(temp_log_);
            last_log_qpc_ = now;
        }
    }
    return t;
}

}  // namespace tritfabric::fpga
