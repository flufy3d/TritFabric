// TritFabric — WP-3.1b FPGA 1768 integration for the CLI tools. See tritfabric/fpga_session.hpp.
#include "tritfabric/fpga_session.hpp"

#include <algorithm>
#include <chrono>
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
    // decode-map split options (the --fpga-prefill-* shares belong to the prefill map)
    if ((a.find("-frac") != std::string::npos && a.rfind("--fpga-prefill", 0) != 0) || a == "--fpga-bf16-raw") o.split_given = true;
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
    else if (a == "--fpga-prefill") {
        const std::string m = val();
        if (m == "off") o.prefill = FpgaCliOptions::Prefill::Off;
        else if (m == "auto") o.prefill = FpgaCliOptions::Prefill::Auto;
        else if (m == "on") o.prefill = FpgaCliOptions::Prefill::On;
        else throw std::invalid_argument("--fpga-prefill needs off, auto or on, got '" + m + "'");
    } else if (a == "--fpga-prefill-auto") o.prefill = FpgaCliOptions::Prefill::Auto;
    else if (a == "--fpga-prefill-min") o.prefill_min = static_cast<int>(parse_long(a, val(), 2, 1 << 30));
    else if (a == "--fpga-prefill-q4k-frac") o.prefill_q4k = parse_frac(a, val());
    else if (a == "--fpga-prefill-q6k-frac") o.prefill_q6k = parse_frac(a, val());
    else if (a == "--fpga-prefill-moe-host-share") o.prefill_moe_host_share = static_cast<int>(parse_long(a, val(), 0, cfg::N_EXPERTS_USED));
    else if (a == "--fpga-prefill-out-frac") {
        const std::string v = val();
        o.prefill_out = v == "class" ? -1.0 : parse_frac(a, v.c_str());
    }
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
           "    --fpga-no-tp --fpga-no-moe (diagnostics)\n"
           "  WP-3.2 (ADR 0007) phase-level DDR4 residency for long prefills:\n"
           "    --fpga-prefill off|auto|on  switch the device to the prefill map (K-quant trunk only, every BF16 / F32 / lm_head row on\n"
           "                               the host, shared hot-expert region) around prefill calls: auto = calls of >= --fpga-prefill-min\n"
           "                               tokens (default when the image carries a prefill record), on = every multi-token prefill\n"
           "    --fpga-prefill-auto        same as --fpga-prefill auto;  --fpga-prefill-min N (default 4096)\n"
           "    --fpga-prefill-q4k-frac F --fpga-prefill-q6k-frac F   K-quant device shares of the prefill map (default: the image's, else\n"
           "                               0.60 / 0.60 = the measured 32k optimum of the WP-3.3 micro-batch pipeline)\n"
           "    --fpga-prefill-moe-host-share K   MoE host share during the prefill phase (default 0; with --fast-math 0.55 / 0.55,\n"
           "                               out 0.80, MoE host share 1)\n"
           "    --fpga-prefill-out-frac F|class   WP-3.3: device share of ssm_out / attn_output in the prefill map (default: the\n"
           "                               image's, else the measured default; class = the Q4_K / Q6_K class shares)\n";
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
    // the offline mock executes every descriptor in software (the DSP model in exact double arithmetic):
    // a prefill-sized batch can take minutes on a loaded host, far beyond the board's 10 s completion timeout
    if (o.mode == FpgaCliOptions::Mode::Mock) bo.ring.timeout_s = 3600.0;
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
    ImageManifest man;
    std::string man_err = "no --fpga-images";
    if (!o.images.empty()) {
        try {
            man = read_image_manifest(o.images);
            man_err.clear();
        } catch (const std::exception& e) {
            man_err = e.what();  // missing / unreadable manifest: keep the defaults; the load below reports why
        }
    }
    if (man_err.empty() && !o.split_given) {
        o_.split = man.sig.split;
        o_.bf16_fmt = man.sig.bf16_fmt;
    }
    // WP-3.2 (ADR 0007): the prefill phase map is planned as the decode map's partner (shared expert region)
    FpgaCliOptions::Prefill pmode = o.prefill;
    if (pmode == FpgaCliOptions::Prefill::Default)
        pmode = man_err.empty() && man.prefill.present ? FpgaCliOptions::Prefill::Auto : FpgaCliOptions::Prefill::Off;
    o_.prefill = pmode;
    pf_enabled_ = pmode != FpgaCliOptions::Prefill::Off;
    // measured defaults per numerics mode (WP-3.3: the micro-batch pipeline's 32k optima)
    pf_moe_share_ = o.prefill_moe_host_share >= 0 ? o.prefill_moe_host_share
                    : o.fast_math                  ? kDefaultPrefillMoeHostShareFast
                                                   : kDefaultPrefillMoeHostShare;
    SplitConfig pf_split = o.fast_math ? prefill_split(kPrefillQ4kShareFast, kPrefillQ6kShareFast, kPrefillOutShareFast) : prefill_split();
    if (man_err.empty() && man.prefill.present) pf_split = man.prefill.split;
    if (o.prefill_q4k >= 0) pf_split[SplitClass::Q4K] = o.prefill_q4k;
    if (o.prefill_q6k >= 0) pf_split[SplitClass::Q6K] = o.prefill_q6k;
    if (o.prefill_out >= -1.0) pf_split.out_frac = o.prefill_out;

    const int64_t tp0 = qpc_now();
    hot_ = load_hotness(hotness_path);
    PlanOptions plo;
    plo.split = o_.split;
    plo.bf16_fmt = o_.bf16_fmt;
    plo.pool = &pool;
    if (pf_enabled_) {
        maps_ = plan_phase_maps(model.w, hot_, plo, pf_split);
    } else {
        maps_.decode = plan_ddr_map(model.w, hot_, plo);
        maps_.expert_base = maps_.decode.expert_base;
    }
    const DdrMap& map = maps_.decode;
    for (const DdrMap* m : {&maps_.decode, pf_enabled_ ? &maps_.prefill : nullptr}) {
        if (!m) continue;
        const std::string err = verify_ddr_map(*m);
        if (!err.empty()) throw std::runtime_error("FpgaSession: DDR4 map invariant: " + err);
    }
    plan_s_ = qpc_us(qpc_now() - tp0) * 1e-6;
    hit_decode_ = hit_rate(map.resident, hot_.decode);
    sig_ = make_image_signature(*model.gguf, model_path, hotness_path, map);
    std::printf("[fpga] %s: map 0x%016llX {%s, %s}: %u expert slots (%.2f%%, hotness decode hit %.2f%%), trunk %.1f MiB + lm_head %.1f MiB "
                "on the device, planned in %.2f s\n",
                t_->name(), static_cast<unsigned long long>(map.hash), map.split.describe().c_str(), pack_fmt_name(map.bf16_fmt),
                map.n_slots, 100.0 * map.n_slots / (cfg::N_LAYERS * cfg::N_EXPERTS), 100.0 * hit_decode_,
                static_cast<double>(map.trunk_packed_bytes) / 1048576.0, static_cast<double>(map.lm_packed_bytes) / 1048576.0, plan_s_);
    if (pf_enabled_)
        std::printf("[fpga] ADR 0007 prefill map 0x%016llX {%s}: K-quant trunk %.1f MiB on the device (BF16 / F32 / lm_head on the host), "
                    "shared expert region at word %u (%u slots, hotness prefill hit %.2f%%); a switch into prefill rewrites %.1f MiB, back to "
                    "decode %.1f MiB (both channels); --fpga-prefill %s (>= %d tokens), prefill MoE host share %d\n",
                    static_cast<unsigned long long>(maps_.prefill.hash), maps_.prefill.split.describe().c_str(),
                    static_cast<double>(maps_.prefill.trunk_packed_bytes) / 1048576.0, maps_.expert_base, maps_.prefill.n_slots,
                    100.0 * hit_rate(maps_.prefill.resident, hot_.prefill), 2.0 * static_cast<double>(prefill_switch_words(maps_)) * kDdrWordBytes / 1048576.0,
                    2.0 * maps_.expert_base * kDdrWordBytes / 1048576.0, pmode == FpgaCliOptions::Prefill::On ? "on" : "auto", o.prefill_min,
                    pf_moe_share_);

    // decode image usable for this (paired) decode map?
    std::string why = man_err;
    if (why.empty()) why = image_mismatch(o.images, man, sig_);
    // WP-3.2: the RAM-resident trunk images (sources of the phase switches), before any DDR4 write
    if (pf_enabled_) {
        // the decode trunk image is needed only when switching back: from the image files it is read on a
        // helper thread (~0.75 GiB, seconds on a cold HDD) while the process starts / prefills
        if (why.empty()) {
            const fs::path f0 = o.images / man.ch[0].file, f1 = o.images / man.ch[1].file;
            const uint64_t eb = maps_.expert_base, fw = man.ch[0].words, mh = map.hash;
            img_dec_future_ = std::async(std::launch::async, [f0, f1, eb, fw, mh, h0 = man.ch[0].pieces, h1 = man.ch[1].pieces] {
                return read_trunk_image(f0, f1, eb, fw, h0, h1, mh, nullptr);
            });
        } else {
            img_dec_ = pack_trunk_image(model.w, map, maps_.expert_base, &pool);
        }
        const std::string pwhy = man_err.empty() ? prefill_image_mismatch(o.images, man, maps_.prefill) : man_err;
        const uint64_t pf_words = prefill_switch_words(maps_);
        if (pwhy.empty()) {
            img_pf_ = read_trunk_image(o.images / man.prefill.ch[0].file, o.images / man.prefill.ch[1].file, pf_words, man.prefill.ch[0].words,
                                       man.prefill.ch[0].pieces, man.prefill.ch[1].pieces, maps_.prefill.hash, &pool);
        } else {
            if (!o.images.empty() && o.prefill_q4k < 0 && o.prefill_q6k < 0)
                std::printf("[fpga] prefill image not usable (%s): packing the prefill trunk from the GGUF\n", pwhy.c_str());
            img_pf_ = pack_trunk_image(model.w, maps_.prefill, pf_words, &pool);
        }
        const uint64_t dec_bytes = img_dec_future_.valid() ? 2 * std::min<uint64_t>(man.ch[0].words, (maps_.expert_base + kImagePieceWords - 1) /
                                                                                       kImagePieceWords * kImagePieceWords) * kDdrWordBytes
                                                           : img_dec_.bytes();
        std::printf("[fpga] ADR 0007 trunk images in host RAM: decode %.1f MiB (%s) + prefill %.1f MiB (%s, %.2f s) = %.1f MiB\n",
                    static_cast<double>(dec_bytes) / 1048576.0, img_dec_future_.valid() ? "file, loading on a helper thread" : "pack",
                    static_cast<double>(img_pf_.bytes()) / 1048576.0, img_pf_.source.c_str(), img_pf_.seconds,
                    static_cast<double>(dec_bytes + img_pf_.bytes()) / 1048576.0);
        std::fflush(stdout);
    }

    bool loaded = false;
    if (!o.images.empty()) {
        if (why.empty() && pf_enabled_ && !o.reload && be_->resident_trunk_matches(maps_.prefill, img_pf_, o.verify_every, &pool)) {
            // an earlier process ended inside a long prefill: the prefill map is resident -> switch back (trunk words only)
            const SwitchReport sr = be_->switch_map(map, decode_image(), &pool);
            switches_.push_back(sr);
            std::printf("[fpga] the prefill map was resident: switched back to the decode map in %.3f s (%.1f MiB at %.2f GB/s)\n", sr.seconds,
                        static_cast<double>(sr.bytes) / 1048576.0, sr.gbps);
        }
        if (why.empty()) {
            if (!o.reload && be_->resident_matches(man, map, o.verify_every, &up_, &pool)) {
                loaded = true;
            } else {
                up_ = be_->upload_images(o.images, man, map, &pool);
                loaded = true;
            }
        } else {
            char pf_flags[128] = "";
            if (pf_enabled_)
                std::snprintf(pf_flags, sizeof(pf_flags), " --prefill --prefill-q4k-frac %.3f --prefill-q6k-frac %.3f", maps_.prefill.split[SplitClass::Q4K],
                              maps_.prefill.split[SplitClass::Q6K]);
            std::fprintf(stderr,
                         "[fpga] image cache %s is not usable: %s\n"
                         "[fpga]   re-pack it with: fpga_pack_weights --out-dir %s --hc-down-fpga-frac %.3f --hc-up-fpga-frac %.3f --q4k-fpga-frac %.3f "
                         "--q6k-fpga-frac %.3f --lm-fpga-frac %.3f --bf16-fpga-frac %.3f --f32-fpga-frac %.3f%s%s\n",
                         o.images.string().c_str(), why.c_str(), o.images.string().c_str(), o_.split[SplitClass::Hc], o_.split[SplitClass::HcUp],
                         o_.split[SplitClass::Q4K], o_.split[SplitClass::Q6K], o_.split[SplitClass::LmHead], o_.split[SplitClass::Bf16],
                         o_.split[SplitClass::F32], o_.bf16_fmt == PackFmt::BF16_RAW ? " --bf16-raw" : "", pf_flags);
            if (o.images_strict) throw std::runtime_error("FpgaSession: --fpga-images-strict: " + why);
            std::fprintf(stderr, "[fpga]   falling back to live packing from the GGUF (slow on a cold page cache)\n");
        }
    }
    if (!loaded) up_ = be_->upload_model_weights(model.w, map, &pool);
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
    stop_temp_sampler();
    if (temp_log_) std::fclose(temp_log_);
    be_.reset();
    if (t_) t_->close();
}

std::string FpgaSession::describe() const {
    char b[768];
    const DdrMap& m = maps_.decode;
    int n = std::snprintf(b, sizeof(b), "%s @ %.0f MHz, split {%s}, %s, moe_host_share %d%s%s, map 0x%016llX, %u slots", t_->name(), clk_hz_ / 1e6,
                          m.split.describe().c_str(), pack_fmt_name(m.bf16_fmt), o_.moe_host_share, o_.no_tp ? ", no TP" : "",
                          o_.no_moe ? ", no MoE offload" : "", static_cast<unsigned long long>(m.hash), m.n_slots);
    if (pf_enabled_ && n > 0 && n < static_cast<int>(sizeof(b))) {
        char when[48];
        if (o_.prefill == FpgaCliOptions::Prefill::On)
            std::snprintf(when, sizeof(when), "on: every multi-token prefill");
        else
            std::snprintf(when, sizeof(when), "auto: prefills >= %d tok", o_.prefill_min);
        std::snprintf(b + n, sizeof(b) - static_cast<size_t>(n), "; ADR 0007 prefill map 0x%016llX (q4k %.3f, q6k %.3f, %s, MoE host share %d)",
                      static_cast<unsigned long long>(maps_.prefill.hash), maps_.prefill.split[SplitClass::Q4K], maps_.prefill.split[SplitClass::Q6K],
                      when, pf_moe_share_);
    }
    return b;
}

const TrunkImage& FpgaSession::decode_image() {
    if (img_dec_future_.valid()) {
        const int64_t t0 = qpc_now();
        img_dec_ = img_dec_future_.get();  // rethrows a read / piece-hash failure of the helper thread
        const double waited = qpc_us(qpc_now() - t0) * 1e-6;
        std::printf("[fpga] decode trunk image: %.1f MiB read on the helper thread in %.2f s (%.2f s waited at the switch)\n",
                    static_cast<double>(img_dec_.bytes()) / 1048576.0, img_dec_.seconds, waited);
    }
    return img_dec_;
}

bool FpgaSession::want_prefill(int64_t n_tokens) const {
    if (!pf_enabled_) return false;
    if (o_.prefill == FpgaCliOptions::Prefill::On) return n_tokens >= 2;
    return n_tokens >= o_.prefill_min;
}

SwitchReport FpgaSession::enter(Phase p, Qwen4Engine& eng) {
    if (p == phase_) return SwitchReport{};
    if (p == Phase::Prefill && !pf_enabled_) throw std::logic_error("FpgaSession::enter: the prefill map is not enabled (--fpga-prefill)");
    const DdrMap& to = p == Phase::Prefill ? maps_.prefill : maps_.decode;
    const TrunkImage& img = p == Phase::Prefill ? img_pf_ : decode_image();
    const int64_t t0 = qpc_now();
    SwitchReport r = be_->switch_map(to, img, &eng.pool());
    be_->set_moe_host_share(moe_host_share(p));
    eng.replan_accel();
    phase_ = p;
    const double total = qpc_us(qpc_now() - t0) * 1e-6;
    switches_.push_back(r);
    {
        std::lock_guard<std::mutex> lk(temp_mu_);
        record_temp(r.temp_c, -1);
    }
    std::printf("[fpga] phase -> %s: map 0x%016llX, %.1f MiB H2D in %.3f s (%.2f GB/s, %llu descriptors), read-back %llu pieces %.1f MiB in %.3f s, "
                "0 mismatches, total %.3f s incl. engine re-plan (%d device matrices, MoE host share %d), TEMP %.1f C\n",
                p == Phase::Prefill ? "prefill" : "decode", static_cast<unsigned long long>(to.hash), static_cast<double>(r.bytes) / 1048576.0,
                r.dma_seconds, r.gbps, static_cast<unsigned long long>(r.descriptors), static_cast<unsigned long long>(r.verified_pieces),
                static_cast<double>(r.verified_bytes) / 1048576.0, r.verify_seconds, total, be_->device_matrices(), moe_host_share(p), r.temp_c);
    std::fflush(stdout);  // long runs are watched through redirected logs
    return r;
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
    std::lock_guard<std::mutex> lk(temp_mu_);
    record_temp(t, tokens);
    return t;
}

void FpgaSession::record_temp(double t, int64_t tokens) {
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
}

void FpgaSession::start_temp_sampler(int period_ms) {
    if (temp_thr_.joinable() || t_->is_mock()) return;
    {
        std::lock_guard<std::mutex> lk(temp_cv_mu_);
        temp_stop_ = false;
    }
    temp_thr_ = std::thread([this, period_ms] {
        std::unique_lock<std::mutex> lk(temp_cv_mu_);
        while (!temp_cv_.wait_for(lk, std::chrono::milliseconds(period_ms), [this] { return temp_stop_; })) {
            lk.unlock();
            double t = 0;
            try {
                t = t_->read_temp_c();  // the transport directly: one MMIO read, no backend state touched
            } catch (...) {
                lk.lock();
                break;
            }
            {
                std::lock_guard<std::mutex> g(temp_mu_);
                record_temp(t, -1);
            }
            lk.lock();
        }
    });
}

void FpgaSession::stop_temp_sampler() {
    if (!temp_thr_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(temp_cv_mu_);
        temp_stop_ = true;
    }
    temp_cv_.notify_all();
    temp_thr_.join();
}

}  // namespace tritfabric::fpga
