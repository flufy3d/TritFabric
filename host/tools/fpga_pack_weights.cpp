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
//
// Usage: fpga_pack_weights [--model GGUF] [--hotness JSON] [--out JSON] [--verify] [--images DIR]
//                          [--threads N] [--bf16-raw]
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
    bool verify = false;
    bool bf16_raw = false;
    int threads = 6;
};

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
        else if (a == "--out") o.out = next();
        else if (a == "--images") o.images = next();
        else if (a == "--verify") o.verify = true;
        else if (a == "--bf16-raw") o.bf16_raw = true;
        else if (a == "--threads") o.threads = std::atoi(next().c_str());
        else {
            std::fprintf(stderr, "usage: fpga_pack_weights [--model GGUF] [--hotness JSON] [--out JSON] [--verify] [--images DIR] [--threads N] [--bf16-raw]\n");
            return 2;
        }
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        GgufFile gguf(o.model);
        const Qwen4Weights w = bind_qwen4_weights(gguf);
        const HotnessData hot = load_hotness(o.hotness);
        PlanOptions po;
        if (o.bf16_raw) po.bf16_fmt = PackFmt::BF16_RAW;
        const DdrMap m = plan_ddr_map(w, hot, po);
        const std::string err = verify_ddr_map(m);
        if (!err.empty()) {
            std::fprintf(stderr, "[FAIL] DDR map invariant: %s\n", err.c_str());
            return 1;
        }
        write_ddr_map_json(m, hot, o.out, o.model.string(), o.hotness.string());

        std::printf("[fpga_pack_weights] map 0x%016llX (%s BF16)  -> %s\n", static_cast<unsigned long long>(m.hash),
                    pack_fmt_name(po.bf16_fmt), o.out.string().c_str());
        for (int ch = 0; ch < 2; ++ch)
            std::printf("  Ch%d: used %u / %u words (%.4f%%), payload %llu words (%.4f%%), scratch %u words @ %u\n", ch,
                        m.used_words[ch], kDdrWordsPerCh, 100.0 * m.used_words[ch] / kDdrWordsPerCh,
                        static_cast<unsigned long long>(m.payload_words[ch]), 100.0 * static_cast<double>(m.payload_words[ch]) / kDdrWordsPerCh,
                        kDdrWordsPerCh - m.scratch_base, m.scratch_base);
        std::printf("  trunk  : %.2f MiB src -> %.2f MiB packed (FPGA 50%% of %zu matrices)\n", mib(static_cast<double>(m.trunk_src_bytes)),
                    mib(static_cast<double>(m.trunk_packed_bytes)), m.regions.size() - 4);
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
        std::printf("  host-only matrices: %zu (shared expert + its gate)\n", m.host_only.size());

        if (o.verify || !o.images.empty()) {
            ThreadPoolOptions tpo;
            tpo.n_threads = o.threads;
            ThreadPool pool(tpo);
            if (o.verify) {
                uint64_t checked = 0;
                const uint64_t bad = verify_all(w, m, pool, &checked);
                std::printf("  verify: %.3f GiB of source rows packed -> unpacked, %llu mismatching bytes %s\n", gib(static_cast<double>(checked)),
                            static_cast<unsigned long long>(bad), bad ? "[FAIL]" : "[PASS]");
                if (bad) return 1;
            }
            if (!o.images.empty()) write_images(w, m, o.images);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  done in %.1f s\n", s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fpga_pack_weights: %s\n", e.what());
        return 1;
    }
    return 0;
}
