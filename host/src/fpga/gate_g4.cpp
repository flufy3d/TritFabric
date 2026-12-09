// TritFabric — WP-3.1a Gate G4 verification steps. See tritfabric/fpga_gate_g4.hpp.
#include "tritfabric/fpga_gate_g4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>

#include "tritfabric/config.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/json_lite.hpp"

namespace tritfabric::fpga {

namespace fs = std::filesystem;

namespace {

uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5));
    return v[i];
}

constexpr uint32_t kPieceWords = static_cast<uint32_t>(kChunkBytes / kDdrWordBytes);  // 58,254 words per chunk

// Single-channel H2D of n words at addr through staging chunks 1..n-1 (batched doorbells).
RingResult h2d_channel(FpgaRing& ring, int ch, uint32_t addr, const uint8_t* src, uint64_t n) {
    RingResult acc;
    const uint32_t nst = ring.n_chunks() - 1;
    uint64_t done = 0;
    while (done < n) {
        uint32_t used = 0;
        while (done < n && used < nst && ring.free_entries() > 0) {
            const FpgaRing::Buf c = ring.chunk(1 + used);
            const uint32_t k = static_cast<uint32_t>(std::min<uint64_t>(n - done, kPieceWords));
            std::memcpy(c.va, src + done * kDdrWordBytes, size_t{k} * kDdrWordBytes);
            TfFpgaDesc d{};
            d.op = kOpDmaH2dDdr;
            (ch ? d.ch1_word_addr : d.ch0_word_addr) = addr + static_cast<uint32_t>(done);
            (ch ? d.ch1_word_count : d.ch0_word_count) = k;
            d.host_act_bus_addr = c.bus;
            ring.enqueue(d);
            done += k;
            ++used;
        }
        const RingResult r = ring.wait(ring.doorbell());
        acc.err_flags |= r.err_flags;
        acc.cycles += r.cycles;
        acc.roundtrip_us += r.roundtrip_us;
    }
    return acc;
}

// Single-channel D2H of n words into dst.
RingResult d2h_channel(FpgaRing& ring, int ch, uint32_t addr, uint8_t* dst, uint64_t n) {
    RingResult acc;
    const uint32_t nst = ring.n_chunks() - 1;
    uint64_t done = 0;
    while (done < n) {
        uint32_t used = 0;
        uint64_t first = done;
        while (done < n && used < nst && ring.free_entries() > 0) {
            const FpgaRing::Buf c = ring.chunk(1 + used);
            const uint32_t k = static_cast<uint32_t>(std::min<uint64_t>(n - done, kPieceWords));
            TfFpgaDesc d{};
            d.op = kOpDmaD2hDdr;
            (ch ? d.ch1_word_addr : d.ch0_word_addr) = addr + static_cast<uint32_t>(done);
            (ch ? d.ch1_word_count : d.ch0_word_count) = k;
            d.host_out_bus_addr = c.bus;
            ring.enqueue(d);
            done += k;
            ++used;
        }
        const RingResult r = ring.wait(ring.doorbell());
        acc.err_flags |= r.err_flags;
        acc.cycles += r.cycles;
        acc.roundtrip_us += r.roundtrip_us;
        for (uint32_t i = 0; i < used; ++i) {
            const uint64_t k = std::min<uint64_t>(n - first, kPieceWords);
            std::memcpy(dst + first * kDdrWordBytes, ring.chunk(1 + i).va, static_cast<size_t>(k) * kDdrWordBytes);
            first += k;
        }
    }
    return acc;
}

double rel_l2(const uint8_t* a, const uint8_t* b, size_t n_f32, bool skip_odd) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n_f32; ++i) {
        if (skip_odd && (i & 1)) continue;
        float x, y;
        std::memcpy(&x, a + 4 * i, 4);
        std::memcpy(&y, b + 4 * i, 4);
        if (!std::isfinite(x) || !std::isfinite(y)) return INFINITY;
        num += (static_cast<double>(x) - y) * (static_cast<double>(x) - y);
        den += static_cast<double>(y) * y;
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

const char* op_name(uint8_t op) {
    switch (op) {
        case kOpGemmPtq1: return "GEMM_PTQ1";
        case kOpGemmQ4k: return "GEMM_Q4K";
        case kOpGemmQ6k: return "GEMM_Q6K";
        case kOpGemmBf16For32: return "GEMM_BF16_FOR32";
        case kOpGemmBf16Raw: return "GEMM_BF16_RAW";
        case kOpGemmF32: return "GEMM_F32";
        case kOpLmHeadQ6k: return "LM_HEAD_Q6K";
        default: return "?";
    }
}

}  // namespace

std::vector<uint8_t> read_hex_lines(const fs::path& p, size_t line_bytes) {
    const std::vector<uint8_t> t = read_bin(p);
    std::vector<uint8_t> out;
    size_t i = 0;
    const auto nib = [](uint8_t c) { return static_cast<uint8_t>(c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10); };
    while (i < t.size()) {
        size_t e = i;
        while (e < t.size() && t[e] != '\n') ++e;
        if (e - i >= 2 * line_bytes)
            for (size_t b = 0; b < line_bytes; ++b) {
                const size_t k = i + 2 * (line_bytes - 1 - b);
                out.push_back(static_cast<uint8_t>(nib(t[k]) << 4 | nib(t[k + 1])));
            }
        i = e + 1;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
G4NopResult g4_nop_latency(FpgaRing& ring, int iters, double gate_us) {
    G4NopResult r;
    r.iters = iters;
    std::vector<double> rt;
    rt.reserve(static_cast<size_t>(iters));
    double wsum = 0;
    for (int i = 0; i < iters + 16; ++i) {  // 16 warm-up round trips
        TfFpgaDesc d{};
        d.op = kOpNop;
        const RingResult x = ring.run1(d);
        if (x.err_flags) ++r.errors;
        if (i >= 16) {
            rt.push_back(x.roundtrip_us);
            wsum += x.wait_us;
        }
    }
    r.med_us = percentile(rt, 0.5);
    r.p99_us = percentile(rt, 0.99);
    r.min_us = rt.empty() ? 0 : *std::min_element(rt.begin(), rt.end());
    r.max_us = rt.empty() ? 0 : *std::max_element(rt.begin(), rt.end());
    r.mean_wait_us = iters ? wsum / iters : 0;
    r.pass = r.errors == 0 && r.med_us < gate_us;
    return r;
}

std::vector<G4LoopResult> g4_loopback(FpgaRing& ring, uint32_t word_addr, uint64_t seed) {
    std::vector<G4LoopResult> out;
    const uint32_t clk = ring.transport().read32(reg::kClkHz);
    // the loopback overwrites DDR4 words: no weight map is resident afterwards (WP-3.1b residency check)
    ring.transport().write32(reg::kMapHashLo, 0);
    ring.transport().write32(reg::kMapHashHi, 0);
    const uint64_t n = uint64_t{ring.n_chunks() - 1} * kPieceWords;
    std::vector<uint8_t> src(static_cast<size_t>(n) * kDdrWordBytes), back(src.size());
    for (int ch = 0; ch < 2; ++ch) {
        G4LoopResult L;
        L.ch = ch;
        L.word_addr = word_addr;
        L.words = n;
        L.bytes = n * kDdrWordBytes;
        uint64_t s = seed ^ (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(ch + 1));
        for (size_t i = 0; i < src.size(); i += 8) {
            const uint64_t v = xorshift(s);
            std::memcpy(src.data() + i, &v, std::min<size_t>(8, src.size() - i));
        }
        const RingResult h = h2d_channel(ring, ch, word_addr, src.data(), n);
        std::fill(back.begin(), back.end(), uint8_t{0x5A});
        for (uint32_t i = 1; i < ring.n_chunks(); ++i) std::memset(ring.chunk(i).va, 0xA5, kChunkBytes);
        const RingResult d = d2h_channel(ring, ch, word_addr, back.data(), n);
        L.err_flags = h.err_flags | d.err_flags;
        for (uint64_t w = 0; w < n; ++w)
            L.mismatched_words += std::memcmp(src.data() + w * kDdrWordBytes, back.data() + w * kDdrWordBytes, kDdrWordBytes) != 0;
        L.bit_exact = L.mismatched_words == 0 && L.err_flags == 0;
        L.h2d_wall_gbps = static_cast<double>(L.bytes) / std::max(h.roundtrip_us, 1e-3) / 1e3;
        L.d2h_wall_gbps = static_cast<double>(L.bytes) / std::max(d.roundtrip_us, 1e-3) / 1e3;
        if (clk) {
            L.h2d_dev_gbps = static_cast<double>(L.bytes) / (static_cast<double>(std::max<uint64_t>(h.cycles, 1)) / clk) / 1e9;
            L.d2h_dev_gbps = static_cast<double>(L.bytes) / (static_cast<double>(std::max<uint64_t>(d.cycles, 1)) / clk) / 1e9;
        }
        out.push_back(L);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
G4GoldenReport g4_golden(FpgaRing& ring, const G4Options& opt) {
    G4GoldenReport rep;
    FpgaTransport& t = ring.transport();
    rep.clk_hz = t.read32(reg::kClkHz);
    // the golden vectors overwrite DDR4 words: no weight map is resident afterwards (WP-3.1b residency check)
    t.write32(reg::kMapHashLo, 0);
    t.write32(reg::kMapHashHi, 0);
    const fs::path mp = opt.vectors_dir / "manifest.json";
    if (!fs::exists(mp)) throw std::runtime_error("g4_golden: " + mp.string() + " missing (run fpga_export_golden)");
    const json::Value man = json::parse_file(mp);
    for (const json::Value& v : man.get("vectors")->arr()) {
        const std::string set = v.get("set")->str(), prefix = v.get("prefix")->str();
        if (opt.set != "all" && opt.set != set) continue;
        if (!opt.only.empty() && prefix.find(opt.only) == std::string::npos) continue;
        G4CaseResult c;
        c.set = set;
        c.prefix = prefix;
        c.fmt = v.get("fmt")->str();
        c.B = static_cast<int>(v.get("B")->num());
        c.topk = std::get<bool>(v.get("topk")->v);
        c.fused = std::get<bool>(v.get("fused_ffn")->v);
        const bool full = set == "full";
        const fs::path vd = opt.vectors_dir / set;
        std::vector<uint8_t> w[2], desc_b, act, out_ref, out_exact;
        for (int ch = 0; ch < 2; ++ch) {
            const fs::path p = vd / v.get("weights")->arr()[static_cast<size_t>(ch)].str();
            w[ch] = full ? read_bin(p) : read_words_hex(p);
        }
        if (full) {
            desc_b = read_bin(vd / (prefix + "_desc.bin"));
            act = read_bin(vd / (prefix + "_act.bin"));
            out_ref = read_bin(vd / (prefix + "_out_ref.bin"));
            out_exact = read_bin(vd / (prefix + "_out_exact.bin"));
        } else {
            desc_b = read_hex_lines(vd / (prefix + "_desc.hex"), 64);
            act = read_hex_lines(vd / (prefix + "_act.hex"), 32);
            out_ref = read_hex_lines(vd / (prefix + "_out_ref.hex"), 4);
            out_exact = read_hex_lines(vd / (prefix + "_out_exact.hex"), 4);
        }
        TfFpgaDesc d{};
        if (desc_b.size() < sizeof(d)) throw std::runtime_error("g4_golden: short descriptor " + prefix);
        std::memcpy(&d, desc_b.data(), sizeof(d));
        c.op = op_name(d.op);
        const int64_t K = d.cols_K;
        act.resize(static_cast<size_t>(d.batch_B) * act_row_bytes(static_cast<ActFmt>(d.act_fmt), c.fused ? cfg::N_EMBD : K));
        c.weight_bytes = (uint64_t{d.ch0_word_count} + d.ch1_word_count) * kDdrWordBytes;
        if (w[0].size() != size_t{d.ch0_word_count} * kDdrWordBytes || w[1].size() != size_t{d.ch1_word_count} * kDdrWordBytes)
            throw std::runtime_error("g4_golden: weight image size != descriptor word count in " + prefix);

        // 1. weights -> DDR4 (H2D), read back (D2H)
        c.temp_c = t.read_temp_c();
        rep.temp_min = std::min(rep.temp_min, c.temp_c);
        rep.temp_max = std::max(rep.temp_max, c.temp_c);
        uint32_t err = 0;
        err |= h2d_channel(ring, 0, d.ch0_word_addr, w[0].data(), d.ch0_word_count).err_flags;
        err |= h2d_channel(ring, 1, d.ch1_word_addr, w[1].data(), d.ch1_word_count).err_flags;
        c.weights_verified = !opt.verify_weights;
        if (opt.verify_weights) {
            bool same = true;
            for (int ch = 0; ch < 2; ++ch) {
                std::vector<uint8_t> back(w[ch].size());
                err |= d2h_channel(ring, ch, ch ? d.ch1_word_addr : d.ch0_word_addr, back.data(), back.size() / kDdrWordBytes).err_flags;
                same = same && back == w[ch];
            }
            c.weights_verified = same;
        }

        // 2. activations + outputs in the pinned arena, the vector's own descriptor; a batch over the
        //    core's v1 limits runs as 4-token-aligned sub-batches (same weights, outputs concatenated)
        const bool lmh = d.op == kOpLmHeadQ6k;
        const size_t act_row = act.size() / std::max<size_t>(d.batch_B, 1);
        const size_t out_row = out_ref.size() / std::max<size_t>(d.batch_B, 1);  // packed golden output
        if (!lmh && d.aux32 != 0 && d.aux32 != out_row) throw std::runtime_error("g4_golden: strided-output vector not supported: " + prefix);
        const uint32_t b_hw = core_max_batch(d.op, d.flags, d.rows_per_ch, d.cols_K);
        if (b_hw < 1) throw std::runtime_error("g4_golden: " + prefix + " exceeds the core's shape limits at B = 1");
        const int B = d.batch_B;
        const int b_sub = B <= static_cast<int>(b_hw) ? B : static_cast<int>(b_hw >= 4 ? b_hw / 4 * 4 : b_hw);
        c.sub_B = b_sub;
        c.n_sub = (B + b_sub - 1) / b_sub;
        std::vector<uint8_t> got(out_ref.size());
        uint64_t rd_words = 0, stream1 = 0;  // stream1: words one streamer pass reads (both channels)
        for (int t0 = 0; t0 < B; t0 += b_sub) {
            const int nb = std::min(b_sub, B - t0);
            ring.arena_reset();
            const FpgaRing::Buf a = ring.arena_alloc(act_row * static_cast<size_t>(nb) + 64);
            const FpgaRing::Buf o = ring.arena_alloc(out_row * static_cast<size_t>(nb));
            if (!a || !o) throw std::runtime_error("g4_golden: activation / output does not fit a pinned chunk: " + prefix);
            std::memcpy(a.va, act.data() + act_row * static_cast<size_t>(t0), act_row * static_cast<size_t>(nb));
            std::memset(o.va, 0xFF, out_row * static_cast<size_t>(nb));
            TfFpgaDesc ds = d;
            ds.batch_B = static_cast<uint16_t>(nb);
            ds.host_act_bus_addr = a.bus;
            ds.host_out_bus_addr = o.bus;
            RefHint hint;
            if (opt.ref_hints) {
                hint.n_total = static_cast<int32_t>(v.get("n_total")->num());
                hint.t_off = static_cast<int32_t>(v.get("t_off")->num()) + t0;
                hint.n_out_full = d.op == kOpGemmPtq1 ? 0 : static_cast<int64_t>(v.get("M_full")->num());
                if (d.op == kOpGemmPtq1) hint.n_total = nb, hint.t_off = 0;
            }
            const uint32_t rd0 = t.read32(reg::kDdrRdCh0), rd1 = t.read32(reg::kDdrRdCh1);
            const int64_t tw = qpc_now();
            const RingResult r = ring.run1(ds, opt.ref_hints ? &hint : nullptr);
            c.wall_us += qpc_us(qpc_now() - tw);
            const uint32_t dr0 = t.read32(reg::kDdrRdCh0) - rd0, dr1 = t.read32(reg::kDdrRdCh1) - rd1;  // mod 2^32
            rd_words += uint64_t{dr0} + dr1;
            err |= r.err_flags;
            c.cycles += r.cycles;
            c.ddr_read_bytes_expected += (core_stream_words(ds, 0) + core_stream_words(ds, 1)) * kDdrWordBytes;
            stream1 = (core_stream_words(ds, 0) + core_stream_words(ds, 1)) / core_weight_passes(ds.op, ds.flags, ds.batch_B);
            std::memcpy(got.data() + out_row * static_cast<size_t>(t0), o.va, out_row * static_cast<size_t>(nb));
        }
        c.err_flags = err;
        c.ddr_read_bytes = rd_words * kDdrWordBytes;
        if (rep.clk_hz && c.cycles) {
            const double sec = static_cast<double>(c.cycles) / rep.clk_hz;
            // matrix rate: the bytes one pass streams, once per descriptor (sub-batches re-stream them)
            c.dev_gbps = static_cast<double>(stream1 * kDdrWordBytes * static_cast<uint64_t>(c.n_sub)) / sec / 1e9;
            c.ddr_gbps = static_cast<double>(c.ddr_read_bytes) / sec / 1e9;
        }

        // 3. compare
        const size_t nf = out_ref.size() / 4;
        c.bit_exact_ref = std::memcmp(got.data(), out_ref.data(), out_ref.size()) == 0;
        c.rel_l2_ref = rel_l2(got.data(), out_ref.data(), nf, c.topk);
        c.rel_l2_exact = out_exact.size() == out_ref.size() ? rel_l2(got.data(), out_exact.data(), nf, c.topk) : -1;
        if (c.topk) {
            const size_t k = d.aux16;
            for (int tk = 0; tk < d.batch_B; ++tk) {
                std::set<uint32_t> gs, want;
                for (size_t j = 0; j < k; ++j) {
                    uint32_t gi, wi;
                    std::memcpy(&gi, got.data() + (static_cast<size_t>(tk) * k + j) * 8 + 4, 4);
                    std::memcpy(&wi, out_ref.data() + (static_cast<size_t>(tk) * k + j) * 8 + 4, 4);
                    gs.insert(gi);
                    want.insert(wi);
                }
                c.topk_sets_equal = c.topk_sets_equal && gs == want;
            }
        }
        // DDR-bound: the Q6_K (1.46 w/c) / F32 (2.0 w/c) engines outrun the EMIF word rate at B <= 4
        // (one 4-token tile per streamed word); Q4_K / BF16 stream 1 word / cycle / channel (engine-bound).
        c.ddr_bound = (d.op == kOpGemmQ6k || lmh || d.op == kOpGemmF32) && B <= opt.gate_max_batch;
        c.bw_gated = full && c.ddr_bound && std::min(d.ch0_word_count, d.ch1_word_count) * uint64_t{kDdrWordBytes} >= opt.gate_min_bytes_per_ch;
        c.bw_pass = !c.bw_gated || c.ddr_gbps >= opt.gate_gbps;
        const bool exact_ok = !opt.require_exact || c.rel_l2_exact == 0;
        c.pass = c.err_flags == 0 && c.weights_verified && c.rel_l2_ref <= opt.tol_rel_l2 && c.topk_sets_equal && exact_ok;
        ring.arena_reset();

        ++rep.n;
        rep.n_pass += c.pass;
        rep.n_bit_exact += c.bit_exact_ref;
        rep.n_exact += c.rel_l2_exact == 0;
        rep.n_split += c.n_sub > 1;
        rep.n_ddr_count_match += c.ddr_read_bytes == c.ddr_read_bytes_expected;
        rep.n_bw_gated += c.bw_gated;
        rep.n_bw_pass += c.bw_gated && c.bw_pass;
        rep.max_rel_l2_ref = std::max(rep.max_rel_l2_ref, c.rel_l2_ref);
        rep.max_rel_l2_exact = std::max(rep.max_rel_l2_exact, c.rel_l2_exact);
        if (opt.verbose) {
            char split[32] = "";
            if (c.n_sub > 1) std::snprintf(split, sizeof(split), " (%dxB%d)", c.n_sub, c.sub_B);
            std::printf("    %-7s %-30s %-15s B=%-2d%-8s %8.3f MiB  relL2(ref) %.3g  relL2(exact) %.3g%s%s  %9llu cyc  %6.2f GB/s  DDR %6.2f GB/s %s%s  %5.1f C  %s\n",
                        c.set.c_str(), c.prefix.c_str(), c.op.c_str(), c.B, split, static_cast<double>(c.weight_bytes) / (1 << 20),
                        c.rel_l2_ref, c.rel_l2_exact, c.bit_exact_ref ? " (bit-exact)" : "",
                        c.topk ? (c.topk_sets_equal ? " topk==" : " TOPK!=") : "", static_cast<unsigned long long>(c.cycles),
                        c.dev_gbps, c.ddr_gbps, c.ddr_bound ? "ddr" : "eng", c.bw_gated ? (c.bw_pass ? " [G4]" : " [G4 FAIL]") : "",
                        c.temp_c, c.pass ? "PASS" : "FAIL");
        }
        rep.cases.push_back(std::move(c));
    }
    rep.pass = rep.n > 0 && rep.n_pass == rep.n && rep.n_bw_pass == rep.n_bw_gated;
    return rep;
}

}  // namespace tritfabric::fpga
