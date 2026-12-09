// TritFabric — WP-2.1 frozen 4.50 GiB FPGA 1768 DDR4 map + 72-byte weight packing.
//
// Loads AitherZeal-35B-v2-PTQ1_0-MoTE.gguf and runs/oracle/hotness_3domain.json, lays out Ch0 / Ch1
// (50% of every FPGA trunk matrix + 50% of lm_head + the hottest routed experts filling the rest),
// writes runs/fpga-golden/ddr4_map.json and prints the utilization / hit-rate summary.
//
//   --verify          pack every region and expert slot of both channels and unpack it again:
//                     the rebuilt GGML rows must equal the source bytes (0 bit mismatches)
//   --images DIR      also write the full channel images DIR/ddr4_ch0.bin / ddr4_ch1.bin
//                     (2,304 MiB each: exactly what the startup H2D load writes)
//   --bf16-raw        plan with BF16_RAW instead of FOR-32 (comparison only)
//   --out-dir DIR     WP-3.1b startup cache: DIR/ch0.bin, DIR/ch1.bin (words [0, used_words) of each
//                     channel, ~2.3 GB each), DIR/manifest.json (signature + XXH64 of every 2 MiB piece)
//                     and DIR/ddr4_map.json; tritfabric / bench_decode_profile load it with
//                     --fpga-images DIR (fpga_image.hpp)
//   --hc-fpga-frac F (both HC classes) --hc-down-fpga-frac F --hc-up-fpga-frac F --q4k-fpga-frac F
//   --q6k-fpga-frac F --lm-fpga-frac F --bf16-fpga-frac F --f32-fpga-frac F
//                     WP-3.1b software rebalancing: FPGA share of the rows per weight class (default
//                     0.5 = the frozen WP-2.1 map; 0 keeps a class on the host, freeing DDR4 for experts)
//   --prefill [--prefill-q4k-frac F] [--prefill-q6k-frac F]
//                     WP-3.2 (ADR 0007): plan the decode map above together with its long-prefill
//                     partner (K-quant trunk at the given device shares, default 0.48 / 0.45 = the measured
//                     balance point; 1.0 / 1.0 puts the whole K-quant trunk on the device; every BF16 /
//                     F32 / lm_head row on the host) sharing ONE expert region at max(both trunk ends);
//                     with --out-dir also DIR/prefill_ch0.bin, DIR/prefill_ch1.bin (words [0, expert_base)
//                     of the prefill map), DIR/ddr4_map_prefill.json and the manifest's "prefill" record;
//                     --prefill-only adds / replaces just these in an existing decode image directory whose
//                     manifest matches the planned decode map (the decode channel files are not rewritten)
// The frozen runs/fpga-golden/ddr4_map.json is only (re)written for the frozen 50/50 FOR-32 plan
// without --out-dir, or when --out is given explicitly.
//
// Usage: fpga_pack_weights [--model GGUF] [--hotness JSON] [--out JSON] [--verify] [--images DIR]
//                          [--out-dir DIR] [--<class>-fpga-frac F ...] [--threads N] [--bf16-raw]
//                          [--prefill [--prefill-q4k-frac F] [--prefill-q6k-frac F]]
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/fpga_image.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/gguf_loader.hpp"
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

namespace {

struct Options {
    std::filesystem::path model = TRITFABRIC_MODEL_GGUF;
    std::filesystem::path hotness = std::filesystem::path(TRITFABRIC_ORACLE_ROOT) / "hotness_3domain.json";
    std::filesystem::path out = std::filesystem::path(TRITFABRIC_GOLDEN_DIR) / "ddr4_map.json";
    std::filesystem::path images;
    std::filesystem::path out_dir;  // WP-3.1b image cache
    bool out_given = false;
    bool verify = false;
    bool bf16_raw = false;
    int threads = 6;
    SplitConfig split;
    double hc_all = -1, hc_down = -1, hc_up = -1;
    bool prefill = false;                  // WP-3.2 phase pair
    bool prefill_only = false;             // add the prefill image to an existing matching decode image directory
    double prefill_q4k = kPrefillQ4kShare, prefill_q6k = kPrefillQ6kShare;  // measured balance (WP-3.3 micro-batch pipeline)
    double prefill_out = kPrefillOutShare;  // ssm_out / attn_output share (--prefill-out-frac F | class)
};

double parse_frac(const std::string& name, const std::string& v) {
    char* e = nullptr;
    const double f = std::strtod(v.c_str(), &e);
    if (v.empty() || *e || !(f >= 0.0 && f <= 1.0)) {
        std::fprintf(stderr, "%s needs a fraction in [0, 1], got '%s'\n", name.c_str(), v.c_str());
        std::exit(2);
    }
    return f;
}

double gib(double b) { return b / (1024.0 * 1024.0 * 1024.0); }
double mib(double b) { return b / (1024.0 * 1024.0); }

// Packs + unpacks every region / slot of both channels; returns mismatching bytes.
uint64_t verify_all(const Qwen4Weights& w, const DdrMap& m, ThreadPool& pool, uint64_t* checked_bytes) {
    std::atomic<uint64_t> bad{0}, checked{0};
    std::vector<const Region*> regs;
    for (const Region& r : m.regions)
        if (r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) regs.push_back(&r);
    pool.parallel_for(static_cast<int64_t>(regs.size()) * 2, [&](int64_t b, int64_t e, int) {
        std::vector<uint8_t> words, rows;
        for (int64_t i = b; i < e; ++i) {
            const Region& r = *regs[static_cast<size_t>(i / 2)];
            const int ch = static_cast<int>(i % 2);
            words.clear();
            pack_region(r, ch, words);
            if (words.size() != size_t{r.words[ch]} * kDdrWordBytes) {
                std::fprintf(stderr, "  [FAIL] %s ch%d: %zu words packed, map says %u\n", r.name.c_str(), ch, words.size() / kDdrWordBytes, r.words[ch]);
                bad += 1;
                continue;
            }
            const size_t rb = ggml_row_bytes(r.type, r.K);
            rows.assign(rb * static_cast<size_t>(r.split.ch_rows[ch]), 0xA5);
            unpack_rows(r.fmt, words.data(), r.words[ch], r.K, r.split.ch_rows[ch], rows.data(), rb);
            const uint8_t* src = static_cast<const uint8_t*>(r.tensor->data) + rb * static_cast<size_t>(r.split.ch_begin[ch]);
            uint64_t nb = 0;
            for (size_t k = 0; k < rows.size(); ++k) nb += rows[k] != src[k];
            if (nb) std::fprintf(stderr, "  [FAIL] %s ch%d: %llu bytes differ\n", r.name.c_str(), ch, static_cast<unsigned long long>(nb));
            bad += nb;
            checked += rows.size();
        }
    });
    pool.parallel_for(m.n_slots, [&](int64_t b, int64_t e, int) {
        std::vector<uint8_t> words;
        std::vector<uint8_t> g(kExpGuBytes), u(kExpGuBytes), d(kExpDnBytes);
        for (int64_t s = b; s < e; ++s) {
            const LE le = m.slots[static_cast<size_t>(s)];
            const LayerWeights& lw = w.layers[static_cast<size_t>(le.layer)];
            const size_t ex = static_cast<size_t>(le.expert);
            std::memset(g.data(), 0xA5, g.size());
            std::memset(u.data(), 0xA5, u.size());
            std::memset(d.data(), 0xA5, d.size());
            for (int ch = 0; ch < 2; ++ch) {
                words.clear();
                pack_slot(w, m, static_cast<uint32_t>(s), ch, words);
                unpack_expert(words.data(), ch, g.data(), u.data(), d.data());
            }
            uint64_t nb = 0;
            const uint8_t* sg = lw.ffn_gate_exps->as<uint8_t>() + ex * kExpGuBytes;
            const uint8_t* su = lw.ffn_up_exps->as<uint8_t>() + ex * kExpGuBytes;
            const uint8_t* sd = lw.ffn_down_exps->as<uint8_t>() + ex * kExpDnBytes;
            for (size_t k = 0; k < kExpGuBytes; ++k) nb += (g[k] != sg[k]) + (u[k] != su[k]);
            for (size_t k = 0; k < kExpDnBytes; ++k) nb += d[k] != sd[k];
            bad += nb;
            checked += 2 * kExpGuBytes + kExpDnBytes;
        }
    });
    *checked_bytes = checked.load();
    return bad.load();
}

void write_images(const Qwen4Weights& w, const DdrMap& m, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    for (int ch = 0; ch < 2; ++ch) {
        const std::filesystem::path p = dir / ("ddr4_ch" + std::to_string(ch) + ".bin");
        std::ofstream o(p, std::ios::binary | std::ios::trunc);
        if (!o) throw std::runtime_error("cannot write " + p.string());
        uint64_t pos = 0;  // words written
        std::vector<uint8_t> buf;
        const auto pad_to = [&](uint64_t word) {
            static const std::vector<uint8_t> zero(size_t{1} << 20, 0);
            uint64_t n = (word - pos) * kDdrWordBytes;
            while (n) {
                const size_t k = static_cast<size_t>(std::min<uint64_t>(n, zero.size()));
                o.write(reinterpret_cast<const char*>(zero.data()), static_cast<std::streamsize>(k));
                n -= k;
            }
            pos = word;
        };
        for (const Region& r : m.regions) {
            pad_to(r.word_addr);
            buf.clear();
            if (r.kind == RegionKind::Experts) {
                for (uint32_t s = 0; s < m.n_slots; ++s) {
                    buf.clear();
                    pack_slot(w, m, s, ch, buf);
                    o.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                    pos += buf.size() / kDdrWordBytes;
                }
                continue;
            }
            if (r.kind == RegionKind::Scratch) continue;
            pack_region(r, ch, buf);
            o.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            pos += buf.size() / kDdrWordBytes;
        }
        pad_to(kDdrWordsPerCh);
        std::printf("  wrote %s (%llu bytes)\n", p.string().c_str(), static_cast<unsigned long long>(pos * kDdrWordBytes));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = next();
        else if (a == "--hotness") o.hotness = next();
        else if (a == "--out") {
            o.out = next();
            o.out_given = true;
        } else if (a == "--images") o.images = next();
        else if (a == "--out-dir") o.out_dir = next();
        else if (a == "--verify") o.verify = true;
        else if (a == "--bf16-raw") o.bf16_raw = true;
        else if (a == "--threads") o.threads = std::atoi(next().c_str());
        else if (a == "--hc-fpga-frac") o.hc_all = parse_frac(a, next());
        else if (a == "--hc-down-fpga-frac") o.hc_down = parse_frac(a, next());
        else if (a == "--hc-up-fpga-frac") o.hc_up = parse_frac(a, next());
        else if (a == "--q4k-fpga-frac") o.split[SplitClass::Q4K] = parse_frac(a, next());
        else if (a == "--q6k-fpga-frac") o.split[SplitClass::Q6K] = parse_frac(a, next());
        else if (a == "--lm-fpga-frac") o.split[SplitClass::LmHead] = parse_frac(a, next());
        else if (a == "--bf16-fpga-frac") o.split[SplitClass::Bf16] = parse_frac(a, next());
        else if (a == "--f32-fpga-frac") o.split[SplitClass::F32] = parse_frac(a, next());
        else if (a == "--prefill") o.prefill = true;
        else if (a == "--prefill-only") {
            o.prefill = true;
            o.prefill_only = true;
        }
        else if (a == "--prefill-q4k-frac") {
            o.prefill_q4k = parse_frac(a, next());
            o.prefill = true;
        } else if (a == "--prefill-q6k-frac") {
            o.prefill_q6k = parse_frac(a, next());
            o.prefill = true;
        } else if (a == "--prefill-out-frac") {
            const std::string v = next();
            o.prefill_out = v == "class" ? -1.0 : parse_frac(a, v);
            o.prefill = true;
        } else {
            std::fprintf(stderr,
                         "usage: fpga_pack_weights [--model GGUF] [--hotness JSON] [--out JSON] [--verify] [--images DIR] [--out-dir DIR]\n"
                         "                         [--hc-fpga-frac F] [--hc-down-fpga-frac F] [--hc-up-fpga-frac F] [--q4k-fpga-frac F]\n"
                         "                         [--q6k-fpga-frac F] [--lm-fpga-frac F]\n"
                         "                         [--bf16-fpga-frac F] [--f32-fpga-frac F] [--threads N] [--bf16-raw]\n"
                         "                         [--prefill | --prefill-only] [--prefill-q4k-frac F] [--prefill-q6k-frac F]\n"
                         "                         [--prefill-out-frac F|class]\n");
            return 2;
        }
    }
    if (o.hc_all >= 0) o.split[SplitClass::Hc] = o.split[SplitClass::HcUp] = o.hc_all;
    if (o.hc_down >= 0) o.split[SplitClass::Hc] = o.hc_down;
    if (o.hc_up >= 0) o.split[SplitClass::HcUp] = o.hc_up;
    try {
        const auto t0 = std::chrono::steady_clock::now();
        GgufFile gguf(o.model);
        const Qwen4Weights w = bind_qwen4_weights(gguf);
        const HotnessData hot = load_hotness(o.hotness);
        ThreadPoolOptions tpo;
        tpo.n_threads = o.threads;
        ThreadPool pool(tpo);
        PlanOptions po;
        if (o.bf16_raw) po.bf16_fmt = PackFmt::BF16_RAW;
        po.split = o.split;
        po.pool = &pool;
        const auto tpl = std::chrono::steady_clock::now();
        PhaseMaps pm;
        if (o.prefill)
            pm = plan_phase_maps(w, hot, po, prefill_split(o.prefill_q4k, o.prefill_q6k, o.prefill_out));
        else
            pm.decode = plan_ddr_map(w, hot, po);
        const DdrMap& m = pm.decode;
        const double plan_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tpl).count();
        const std::string err = verify_ddr_map(m);
        const std::string perr = o.prefill ? verify_ddr_map(pm.prefill) : std::string();
        if (!err.empty() || !perr.empty()) {
            std::fprintf(stderr, "[FAIL] DDR map invariant: %s%s\n", err.c_str(), perr.c_str());
            return 1;
        }
        if (o.prefill) {
            const DdrMap natural = plan_ddr_map(w, hot, po);
            std::printf("[fpga_pack_weights] ADR 0007 prefill map 0x%016llX {%s}: K-quant trunk %.2f MiB packed (%zu device regions, trunk end word "
                        "%u); shared expert region at word %u (%u slots, %.4f%%); the decode map %s its standalone plan 0x%016llX (%u slots); a phase "
                        "switch rewrites words [0, %u) = %.1f MiB per direction\n",
                        static_cast<unsigned long long>(pm.prefill.hash), pm.prefill.split.describe().c_str(),
                        mib(static_cast<double>(pm.prefill.trunk_packed_bytes)), pm.prefill.regions.size() - 3, pm.prefill.trunk_end, pm.expert_base,
                        m.n_slots, 100.0 * m.n_slots / (cfg::N_LAYERS * cfg::N_EXPERTS), natural.hash == m.hash ? "equals" : "differs from",
                        static_cast<unsigned long long>(natural.hash), natural.n_slots, pm.expert_base,
                        2.0 * pm.expert_base * kDdrWordBytes / 1048576.0);
            std::printf("  prefill hit rate: prefill %.6f  decode %.6f (same resident set as the decode map)\n", hit_rate(pm.prefill.resident, hot.prefill),
                        hit_rate(pm.prefill.resident, hot.decode));
        }
        // never overwrite the frozen golden map with a rebalanced / BF16_RAW plan unless asked to
        const bool frozen = po.split.is_default() && !o.bf16_raw && !o.prefill;
        const bool write_json = o.out_given || (frozen && o.out_dir.empty());
        if (write_json) write_ddr_map_json(m, hot, o.out, o.model.string(), o.hotness.string());
        const std::string json_dst = write_json ? o.out.string()
                                                : (o.out_dir.empty() ? std::string("(map JSON not written)") : (o.out_dir / "ddr4_map.json").string());
        std::printf("[fpga_pack_weights] map 0x%016llX (%s BF16, split {%s}, planned in %.2f s)  -> %s\n", static_cast<unsigned long long>(m.hash),
                    pack_fmt_name(po.bf16_fmt), m.split.describe().c_str(), plan_s, json_dst.c_str());
        for (int ch = 0; ch < 2; ++ch)
            std::printf("  Ch%d: used %u / %u words (%.4f%%), payload %llu words (%.4f%%), scratch %u words @ %u\n", ch,
                        m.used_words[ch], kDdrWordsPerCh, 100.0 * m.used_words[ch] / kDdrWordsPerCh,
                        static_cast<unsigned long long>(m.payload_words[ch]), 100.0 * static_cast<double>(m.payload_words[ch]) / kDdrWordsPerCh,
                        kDdrWordsPerCh - m.scratch_base, m.scratch_base);
        std::printf("  trunk  : %.2f MiB src -> %.2f MiB packed (device rows of %zu matrices; %zu matrices host-only)\n",
                    mib(static_cast<double>(m.trunk_src_bytes)), mib(static_cast<double>(m.trunk_packed_bytes)), m.regions.size() - 4,
                    m.host_only.size());
        std::printf("  lm_head: %.2f MiB src -> %.2f MiB packed\n", mib(static_cast<double>(m.lm_src_bytes)), mib(static_cast<double>(m.lm_packed_bytes)));
        std::printf("  BF16   : %.2f MiB src -> %.2f MiB packed (ratio %.4f, stream-only %.4f, %.4f exp bits/elem)\n",
                    mib(static_cast<double>(m.bf16_src_bytes)), mib(static_cast<double>(m.bf16_packed_bytes)),
                    m.bf16_src_bytes ? static_cast<double>(m.bf16_packed_bytes) / static_cast<double>(m.bf16_src_bytes) : 0.0,
                    m.bf16_src_bytes ? static_cast<double>(m.for32.stream_bits) / (8.0 * static_cast<double>(m.bf16_src_bytes)) : 0.0,
                    m.for32.blocks ? static_cast<double>(m.for32.stream_bits) / (32.0 * static_cast<double>(m.for32.blocks)) - 8.0 : 0.0);
        std::printf("  experts: %u slots @ word %u (%.4f%% of 10240, %.3f GiB packed)\n", m.n_slots, m.expert_base,
                    100.0 * m.n_slots / (cfg::N_LAYERS * cfg::N_EXPERTS), gib(static_cast<double>(m.expert_packed_bytes)));
        std::printf("  hit rate: prefill %.6f  decode %.6f  total %.6f\n", hit_rate(m.resident, hot.prefill),
                    hit_rate(m.resident, hot.decode), hit_rate(m.resident, hot.total));
        std::printf("  host-only matrices: %zu (shared expert + its gate%s)\n", m.host_only.size(),
                    m.host_only.size() > 160 ? " + classes at FPGA share 0" : "");

        if (o.verify || !o.images.empty()) {
            if (o.verify) {
                uint64_t checked = 0;
                const uint64_t bad = verify_all(w, m, pool, &checked);
                std::printf("  verify: %.3f GiB of source rows packed -> unpacked, %llu mismatching bytes %s\n", gib(static_cast<double>(checked)),
                            static_cast<unsigned long long>(bad), bad ? "[FAIL]" : "[PASS]");
                if (bad) return 1;
            }
            if (!o.images.empty()) write_images(w, m, o.images);
        }
        if (!o.out_dir.empty()) {
            const ImageSignature sig = make_image_signature(gguf, o.model, o.hotness, m);
            if (o.prefill_only) {  // WP-3.2: keep the existing (matching) decode image, add / replace the prefill image only
                const ImageWriteReport r = add_prefill_image(w, m, pm.prefill, hot, sig, o.out_dir, &pool);
                std::printf("  prefill image added to %s: {prefill_ch0,prefill_ch1}.bin = 2 x %llu words (%.1f MiB), pack %.2f s, writes %.2f s; "
                            "decode image untouched, manifest rewritten\n",
                            o.out_dir.string().c_str(), static_cast<unsigned long long>(r.words_per_ch),
                            static_cast<double>(r.bytes_total) / 1048576.0, r.pack_seconds, r.write_seconds);
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  done in %.1f s\n", s);
                return 0;
            }
            const ImageWriteReport r = write_fpga_images(w, m, hot, sig, o.out_dir, &pool, o.prefill ? &pm.prefill : nullptr);
            if (o.prefill)
                std::printf("  prefill image: %s/{prefill_ch0,prefill_ch1}.bin = 2 x %u words (%.1f MiB total) + ddr4_map_prefill.json\n",
                            o.out_dir.string().c_str(), pm.expert_base, 2.0 * pm.expert_base * kDdrWordBytes / 1048576.0);
            std::printf("  images: %s/{ch0,ch1}.bin = 2 x %llu words (%.3f GiB total, %llu pieces of %u words / channel), root xxh64 "
                        "0x%016llX / 0x%016llX; pack %.1f s, disk writes %.1f s, total %.1f s\n",
                        o.out_dir.string().c_str(), static_cast<unsigned long long>(r.words_per_ch), gib(static_cast<double>(r.bytes_total)),
                        static_cast<unsigned long long>(r.n_pieces), kImagePieceWords, static_cast<unsigned long long>(r.root[0]),
                        static_cast<unsigned long long>(r.root[1]), r.pack_seconds, r.write_seconds, r.total_seconds);
            std::printf("  manifest: %s (model %llu B, fingerprint 0x%016llX; hotness xxh64 0x%016llX)\n", (o.out_dir / "manifest.json").string().c_str(),
                        static_cast<unsigned long long>(sig.model_bytes), static_cast<unsigned long long>(sig.model_fingerprint),
                        static_cast<unsigned long long>(sig.hotness_xxh64));
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  done in %.1f s\n", s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fpga_pack_weights: %s\n", e.what());
        return 1;
    }
    return 0;
}
