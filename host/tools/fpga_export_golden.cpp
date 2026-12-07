// TritFabric — WP-2.1 single-layer full-format golden vectors from the M3 engine.
//
// Real weights (AitherZeal-35B-v2-PTQ1_0-MoTE.gguf) and real activations of the oracle "short"
// prompt (runs/oracle/short/manifest.json) are captured on the engine's M5 seam: a capture
// backend owns the FPGA half of every trunk / lm_head matrix (the frozen DDR4 map split), computes
// it with the M3 reference kernels (bit-identical to the host path) and records the shipped f32
// activations and the device outputs of the watched matrices. Three runs:
//   B = 1   prefill 18 tokens, then decode_0 (the oracle's first generated token) — the run whose
//           logits / ffn_moe_out-0 are checked bit for bit against runs/oracle/short/decode_0;
//   B = 4   one 4-token ubatch (prompt[0..4), all logits);
//   B = 16  one 16-token ubatch (prompt[0..16), all logits).
// Layer-0 routed-expert inputs / routing / ffn_moe_out come from the engine's oracle hook.
//
// Per (case, B) two sets go to runs/fpga-golden/vectors/:
//   full/     the device half of the real matrix (exactly the words of the DDR4 map region, real
//             word addresses) as .bin: <case>[_e<E>]_ch{0,1}.bin (weights, shared by every B) and
//             <case>_B<n>_{desc,act,act_f32,out_ref,out_exact}.bin (+ lm_head _logits_ref.bin,
//             PTQ1 _dbg_{xr,g,u,h}.bin);
//   compact/  16 rows per channel (an expert slot for the fused FFN) at word 0, as $readmemh hex:
//             <case>_B<n>_{ch0,ch1,act,out_ref,out_exact,desc}.hex.
// out_ref = M3 output (bit-exact; every vector is replayed from its packed Ch0/Ch1 words here and
// in test_fpga_packer with rel L2 == 0.0); out_exact = exact DSP model (integer sub-block sums,
// double accumulation) with its rel L2 vs M3 gated per format. manifest.json lists everything.
//
// Usage: fpga_export_golden [--model GGUF] [--oracle-dir DIR] [--hotness JSON] [--out DIR] [--threads N]
#if defined(__clang__)
#pragma clang fp contract(off)  // the router-weighted MoE sum must round like the engine (mul, then add)
#endif
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/engine.hpp"
#include "tritfabric/fpga_device_iface.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_protocol.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/json_lite.hpp"
#include "tritfabric/kernels.hpp"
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
namespace fs = std::filesystem;

namespace {

// Symbolic host bus addresses used by every golden descriptor (testbench memory model).
constexpr uint64_t kSimAct = 0x0000'0001'0000'0000ull;
constexpr uint64_t kSimOut = 0x0000'0001'0100'0000ull;
constexpr uint64_t kSimStatus = 0x0000'0001'0200'0000ull;
constexpr int kCompactRows = 16;
constexpr int kTopKFull = 32;
constexpr int kTopKCompact = 8;

struct Options {
    fs::path model = TRITFABRIC_MODEL_GGUF;
    fs::path oracle = fs::path(TRITFABRIC_ORACLE_ROOT) / "short";
    fs::path hotness = fs::path(TRITFABRIC_ORACLE_ROOT) / "hotness_3domain.json";
    fs::path out = TRITFABRIC_GOLDEN_DIR;
    int threads = 6;
};

// ---- capture backend ------------------------------------------------------------------------
struct Cap {
    int T = 0, n_total = 1, t_off = 0;
    int64_t K = 0, D = 0, row_begin = 0, n_out_full = 0;
    GgmlType type = GgmlType::F32;
    std::vector<float> act;  // T x K
    std::vector<float> out;  // T x D (device rows, ascending)
};

class CaptureBackend final : public accel::AcceleratorBackend {
public:
    const char* name() const noexcept override { return "wp21-golden-capture"; }
    accel::RowSplit plan_rows(const char* nm, int32_t id, GgmlType, int64_t n_rows, int64_t) override {
        if (static_cast<size_t>(id) >= names.size()) names.resize(static_cast<size_t>(id) + 1);
        names[static_cast<size_t>(id)] = nm;
        if (std::string(nm).find("shexp") != std::string::npos) return accel::RowSplit{0, n_rows, n_rows, n_rows};
        const ChannelSplit c = device_split(n_rows);
        return accel::RowSplit{c.host_begin, c.host_end, c.dev_begin, c.dev_end};
    }
    void submit(const accel::MatmulDescriptor* d, int n) override {
        for (int i = 0; i < n; ++i) {
            const accel::MatmulDescriptor& m = d[i];
            if (!m.act || !m.out || !m.weight_host) throw std::runtime_error("capture: descriptor without act / out / weights");
            const int B = static_cast<int>(m.n);
            std::vector<float> x(static_cast<size_t>(B) * static_cast<size_t>(m.k));
            for (int t = 0; t < B; ++t)
                std::memcpy(x.data() + static_cast<size_t>(t) * static_cast<size_t>(m.k), m.act + t * m.ld_act, static_cast<size_t>(m.k) * 4);
            const std::vector<uint8_t> xq = quantize_act_wire(m.type, x.data(), m.k, B);
            kern::WeightRef w;
            w.type = m.type;
            w.data = m.weight_host;
            w.n_in = m.k;
            w.n_out = m.n_out_full;
            w.row_bytes = ggml_row_bytes(m.type, m.k);
            const int64_t D = m.row_end - m.row_begin;
            pool->parallel_for(D, [&](int64_t b, int64_t e, int) {
                if (b < e) kern::matmul_rows(w, xq.data(), B, m.row_begin + b, m.row_begin + e, m.out, m.ld_out, m.n_total, m.t_off);
            });
            ++descs;
            const std::string& nm = names.at(static_cast<size_t>(m.matrix_id));
            if (!on || !watch.count(nm)) continue;
            Cap c;
            c.T = B;
            c.n_total = m.n_total;
            c.t_off = m.t_off;
            c.K = m.k;
            c.D = D;
            c.row_begin = m.row_begin;
            c.n_out_full = m.n_out_full;
            c.type = m.type;
            c.act = std::move(x);
            c.out.resize(static_cast<size_t>(B) * static_cast<size_t>(D));
            for (int t = 0; t < B; ++t)
                std::memcpy(c.out.data() + static_cast<size_t>(t) * static_cast<size_t>(D), m.out + t * m.ld_out + m.row_begin,
                            static_cast<size_t>(D) * 4);
            caps[nm] = std::move(c);
        }
    }
    void wait() override {}

    std::vector<std::string> names;
    std::set<std::string> watch;
    std::map<std::string, Cap> caps;
    bool on = false;
    uint64_t descs = 0;
    ThreadPool* pool = nullptr;
};

struct HookCap {
    bool on = false;
    std::set<std::string> watch;
    std::map<std::string, std::vector<float>> f;
    std::map<std::string, std::vector<int32_t>> i;
    std::map<std::string, int> rows;
};
void hook_fn(void* u, const HookTensor& t) {
    HookCap& h = *static_cast<HookCap*>(u);
    if (!h.on || !h.watch.count(t.name)) return;
    h.rows[t.name] = t.n_rows;
    if (t.dtype == HookDType::I32) {
        std::vector<int32_t>& v = h.i[t.name];
        v.resize(static_cast<size_t>(t.n_rows * t.row_elems));
        for (int r = 0; r < t.n_rows; ++r)
            std::memcpy(v.data() + r * t.row_elems, static_cast<const int32_t*>(t.data) + r * t.row_stride, static_cast<size_t>(t.row_elems) * 4);
    } else {
        std::vector<float>& v = h.f[t.name];
        v.resize(static_cast<size_t>(t.n_rows * t.row_elems));
        for (int r = 0; r < t.n_rows; ++r)
            std::memcpy(v.data() + r * t.row_elems, static_cast<const float*>(t.data) + r * t.row_stride, static_cast<size_t>(t.row_elems) * 4);
    }
}

struct Run {
    int B = 0;
    std::string label;
    std::map<std::string, Cap> caps;
    HookCap hook;
    std::vector<float> logits;
};

// ---- numerics helpers -------------------------------------------------------------------------
struct Diff {
    double rel_l2 = 0.0, max_abs = 0.0;
    uint64_t mismatches = 0, n = 0;
};
Diff diff(const float* a, const float* ref, size_t n) {
    Diff d;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(a[i]) - static_cast<double>(ref[i]);
        num += e * e;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        d.max_abs = std::max(d.max_abs, std::fabs(e));
        uint32_t x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, ref + i, 4);
        d.mismatches += x != y;
    }
    d.n = n;
    d.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return d;
}

std::vector<float> read_f32(const fs::path& p) {
    const std::vector<uint8_t> b = read_bin(p);
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

// exact_matmul over rows in parallel (out: B x rows)
void exact_par(ThreadPool& pool, GgmlType type, const uint8_t* w, size_t rb, int64_t K, int64_t rows, const uint8_t* act, int B,
               float* out) {
    pool.parallel_for(rows, [&](int64_t b, int64_t e, int) {
        if (b >= e) return;
        std::vector<float> tmp(static_cast<size_t>(B) * static_cast<size_t>(e - b));
        exact_matmul(type, w + rb * static_cast<size_t>(b), rb, K, e - b, act, B, tmp.data());
        for (int t = 0; t < B; ++t)
            std::memcpy(out + static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(b),
                        tmp.data() + static_cast<size_t>(t) * static_cast<size_t>(e - b), static_cast<size_t>(e - b) * 4);
    });
}

double tolerance(PackFmt f) { return f == PackFmt::BF16_FOR32 || f == PackFmt::BF16_RAW || f == PackFmt::F32 ? 1e-4 : 1e-3; }

// ---- vector emission -------------------------------------------------------------------------
struct Entry {  // one manifest record
    std::string set, id, case_id, tensor, fmt, weights[2], prefix;
    int B = 0, layer = -1, expert = -1, n_total = 1, t_off = 0;
    int64_t K = 0, rows_per_ch = 0, out_elems = 0, M_full = 0, row_begin[2] = {0, 0};
    TfFpgaDesc desc{};
    GgmlType type = GgmlType::F32;
    bool topk = false, ffn = false;
    Diff replay, exact;
    double tol = 0.0;
    uint64_t out_fnv = 0;
};

struct Emitter {
    fs::path full, compact;
    std::vector<Entry> entries;
    std::set<std::string> weights_written;
    uint32_t seq = 1;
    int failures = 0;

    TfFpgaDesc desc0(Op op, ActFmt act, uint16_t flags, int B, int64_t rows_per_ch, int64_t K) {
        TfFpgaDesc d{};
        d.seq_id = seq++;
        d.op = op;
        d.act_fmt = act;
        d.flags = flags;
        d.batch_B = static_cast<uint16_t>(B);
        d.rows_per_ch = static_cast<uint32_t>(rows_per_ch);
        d.cols_K = static_cast<uint32_t>(K);
        d.host_act_bus_addr = kSimAct;
        d.host_out_bus_addr = kSimOut;
        d.host_status_bus_addr = kSimStatus;
        return d;
    }
    void write_weights_bin(const std::string& name, const std::vector<uint8_t>* ch) {
        if (weights_written.insert(name).second)
            for (int c = 0; c < 2; ++c) write_bin(full / (name + "_ch" + std::to_string(c) + ".bin"), ch[c].data(), ch[c].size());
    }
    void finish(Entry& e, const std::vector<uint8_t>* ch, const std::vector<uint8_t>& act, const std::vector<float>& act_f32,
                const std::vector<uint8_t>& out_ref, const std::vector<float>& out_exact) {
        e.out_fnv = fnv1a64(out_ref.data(), out_ref.size());
        const bool ok_replay = e.replay.mismatches == 0;
        const bool ok_exact = e.exact.rel_l2 <= e.tol;
        if (!ok_replay || !ok_exact) ++failures;
        std::printf("  %-8s %-34s B=%-2d K=%-5lld rows/ch=%-6lld words=%u/%u  replay %s (rel L2 %.1e)  DSP-exact rel L2 %.3e max|d| %.2e %s\n",
                    e.set.c_str(), e.case_id.c_str(), e.B, static_cast<long long>(e.K), static_cast<long long>(e.rows_per_ch),
                    e.desc.ch0_word_count, e.desc.ch1_word_count, ok_replay ? "bit-exact" : "MISMATCH", e.replay.rel_l2, e.exact.rel_l2,
                    e.exact.max_abs, ok_exact ? "[ok]" : "[FAIL tol]");
        if (e.set == "full") {
            const fs::path p = full / e.prefix;
            write_bin(fs::path(p.string() + "_desc.bin"), &e.desc, sizeof(e.desc));
            write_bin(fs::path(p.string() + "_act.bin"), act.data(), act.size());
            write_bin(fs::path(p.string() + "_act_f32.bin"), act_f32.data(), act_f32.size() * 4);
            write_bin(fs::path(p.string() + "_out_ref.bin"), out_ref.data(), out_ref.size());
            write_bin(fs::path(p.string() + "_out_exact.bin"), out_exact.data(), out_exact.size() * 4);
        } else {
            const fs::path p = compact / e.prefix;
            for (int c = 0; c < 2; ++c)
                write_words_hex(fs::path(p.string() + "_ch" + std::to_string(c) + ".hex"), ch[c].data(), ch[c].size() / kDdrWordBytes);
            write_bytes_hex(fs::path(p.string() + "_desc.hex"), reinterpret_cast<const uint8_t*>(&e.desc), sizeof(e.desc), 64);
            write_bytes_hex(fs::path(p.string() + "_act.hex"), act.data(), act.size(), 32);
            write_bytes_hex(fs::path(p.string() + "_out_ref.hex"), out_ref.data(), out_ref.size(), 4);
            write_bytes_hex(fs::path(p.string() + "_out_exact.hex"), reinterpret_cast<const uint8_t*>(out_exact.data()), out_exact.size() * 4, 4);
            e.weights[0] = e.prefix + "_ch0.hex";
            e.weights[1] = e.prefix + "_ch1.hex";
        }
        entries.push_back(e);
    }
};

std::vector<uint8_t> f32_bytes(const float* p, size_t n) {
    std::vector<uint8_t> b(n * 4);
    std::memcpy(b.data(), p, n * 4);
    return b;
}

// Trunk / lm_head case: full device half + compact 16 rows per channel.
struct TrunkCase {
    std::string id, tensor;
    PackFmt fmt;
    bool lm_head = false;
};

void emit_trunk(Emitter& em, ThreadPool& pool, const Qwen4Weights& w, const DdrMap& map, const TrunkCase& tc, const Run& run) {
    const auto it = run.caps.find(tc.tensor);
    if (it == run.caps.end()) throw std::runtime_error("no capture of " + tc.tensor + " in run " + run.label);
    const Cap& cap = it->second;
    const Region* reg = nullptr;
    for (const Region& r : map.regions)
        if (r.name == tc.tensor) reg = &r;
    if (!reg) throw std::runtime_error(tc.tensor + " is not in the DDR4 map");
    Region r = *reg;
    const bool standalone = r.fmt != tc.fmt;  // BF16_RAW: not part of the frozen map
    if (standalone) {
        r.fmt = tc.fmt;
        r.op = pack_fmt_op(tc.fmt);
        r.word_addr = 0;
        for (int ch = 0; ch < 2; ++ch) r.words[ch] = static_cast<uint32_t>(packed_words(tc.fmt, r.K, r.split.ch_rows[ch]));
    }
    if (r.split.ch_rows[0] != r.split.ch_rows[1]) throw std::runtime_error(tc.tensor + ": unequal channel rows");
    if (cap.D != r.split.dev_end - r.split.dev_begin || cap.row_begin != r.split.dev_begin) throw std::runtime_error(tc.tensor + ": capture rows != map split");
    const int B = cap.T;
    const int64_t K = r.K, R = r.split.ch_rows[0], D = 2 * R;
    const size_t rb = ggml_row_bytes(r.type, K);
    const uint8_t* src = static_cast<const uint8_t*>(r.tensor->data);
    const std::vector<uint8_t> act = quantize_act_wire(r.type, cap.act.data(), K, B);
    const ActFmt af = pack_fmt_act(tc.fmt);
    if (act.size() != act_row_bytes(af, K) * static_cast<size_t>(B)) throw std::runtime_error("activation wire size mismatch");

    // DSP-exact model of every device row
    std::vector<float> exact(static_cast<size_t>(B) * static_cast<size_t>(D));
    exact_par(pool, r.type, src + rb * static_cast<size_t>(r.split.dev_begin), rb, K, D, act.data(), B, exact.data());

    for (int set = 0; set < 2; ++set) {
        const bool full = set == 0;
        const int64_t rows = full ? R : std::min<int64_t>(kCompactRows, R);
        std::vector<uint8_t> ch[2];
        for (int c = 0; c < 2; ++c) {
            if (full && !standalone) pack_region(r, c, ch[c]);
            else pack_rows(tc.fmt, src + rb * static_cast<size_t>(r.split.ch_begin[c]), rb, K, rows, ch[c]);
        }
        Entry e;
        e.set = full ? "full" : "compact";
        e.case_id = tc.id;
        e.tensor = tc.tensor;
        e.fmt = pack_fmt_name(tc.fmt);
        e.B = B;
        e.layer = r.layer;
        e.n_total = cap.n_total;
        e.t_off = cap.t_off;
        e.K = K;
        e.rows_per_ch = rows;
        e.M_full = r.M;
        e.type = r.type;
        e.row_begin[0] = r.split.ch_begin[0];
        e.row_begin[1] = r.split.ch_begin[1];
        e.topk = tc.lm_head;
        e.tol = tolerance(tc.fmt);
        e.prefix = tc.id + "_B" + std::to_string(B);
        uint16_t flags = tc.fmt == PackFmt::BF16_FOR32 ? kFlFor32Dir : 0;
        if (tc.lm_head) flags |= kFlTopK;
        e.desc = em.desc0(tc.lm_head ? kOpLmHeadQ6k : pack_fmt_op(tc.fmt), af, flags, B, rows, K);
        e.desc.ch0_word_addr = full ? r.word_addr : 0;
        e.desc.ch1_word_addr = full ? r.word_addr : 0;
        e.desc.ch0_word_count = static_cast<uint32_t>(ch[0].size() / kDdrWordBytes);
        e.desc.ch1_word_count = static_cast<uint32_t>(ch[1].size() / kDdrWordBytes);
        if (full && !standalone && (e.desc.ch0_word_count != r.words[0] || e.desc.ch1_word_count != r.words[1]))
            throw std::runtime_error(tc.tensor + ": packed words != map");
        const int k = full ? kTopKFull : kTopKCompact;
        if (tc.lm_head) {
            e.desc.aux16 = static_cast<uint16_t>(k);
            e.desc.aux32 = full ? static_cast<uint32_t>(r.split.dev_begin) : 0u;
        }

        // M3 reference (captured engine outputs) for these rows, ch0 rows then ch1 rows
        std::vector<float> ref(static_cast<size_t>(B) * static_cast<size_t>(2 * rows)), ex(ref.size());
        for (int t = 0; t < B; ++t)
            for (int c = 0; c < 2; ++c)
                for (int64_t q = 0; q < rows; ++q) {
                    const size_t dst = static_cast<size_t>(t) * static_cast<size_t>(2 * rows) + static_cast<size_t>(c * rows + q);
                    const size_t s = static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(c * R + q);
                    ref[dst] = cap.out[s];
                    ex[dst] = exact[s];
                }
        // replay: unpack the packed words, recompute with the M3 kernels -> must equal the engine
        std::vector<float> rep(ref.size());
        for (int c = 0; c < 2; ++c) {
            std::vector<uint8_t> rows_b(rb * static_cast<size_t>(rows));
            unpack_rows(tc.fmt, ch[c].data(), ch[c].size() / kDdrWordBytes, K, rows, rows_b.data(), rb);
            std::vector<float> o(static_cast<size_t>(B) * static_cast<size_t>(rows));
            ref_matmul(r.type, rows_b.data(), rb, K, rows, r.M, act.data(), B, cap.n_total, cap.t_off, o.data());
            for (int t = 0; t < B; ++t)
                std::memcpy(rep.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * rows) + static_cast<size_t>(c * rows),
                            o.data() + static_cast<size_t>(t) * static_cast<size_t>(rows), static_cast<size_t>(rows) * 4);
        }
        e.replay = diff(rep.data(), ref.data(), ref.size());
        e.exact = diff(ex.data(), ref.data(), ref.size());
        std::vector<uint8_t> out_ref;
        std::vector<float> out_exact = ex;
        if (tc.lm_head) {
            // device output = Top-K (value, index) pairs per token; logits kept for debugging
            out_ref.resize(static_cast<size_t>(B) * static_cast<size_t>(k) * 8);
            std::vector<uint8_t> tk_ex(out_ref.size());
            int overlap = 0;
            for (int t = 0; t < B; ++t) {
                const float* lg = ref.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * rows);
                topk_pairs(lg, 2 * rows, k, e.desc.aux32, out_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(k) * 8);
                topk_pairs(ex.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * rows), 2 * rows, k, e.desc.aux32,
                           tk_ex.data() + static_cast<size_t>(t) * static_cast<size_t>(k) * 8);
                std::set<uint32_t> a, b;
                for (int i = 0; i < k; ++i) {
                    uint32_t x, y;
                    std::memcpy(&x, out_ref.data() + (static_cast<size_t>(t) * k + i) * 8 + 4, 4);
                    std::memcpy(&y, tk_ex.data() + (static_cast<size_t>(t) * k + i) * 8 + 4, 4);
                    a.insert(x);
                    b.insert(y);
                }
                for (uint32_t x : a) overlap += b.count(x) ? 1 : 0;
            }
            std::printf("           lm_head Top-%d index overlap M3 vs DSP-exact: %d / %d\n", k, overlap, B * k);
            if (full) write_bin(em.full / (e.prefix + "_logits_ref.bin"), ref.data(), ref.size() * 4);
            else write_bytes_hex(em.compact / (e.prefix + "_logits_ref.hex"), reinterpret_cast<const uint8_t*>(ref.data()), ref.size() * 4, 4);
            out_exact.assign(tk_ex.size() / 4, 0.0f);
            std::memcpy(out_exact.data(), tk_ex.data(), tk_ex.size());
            e.out_elems = static_cast<int64_t>(k) * 2;
        } else {
            out_ref = f32_bytes(ref.data(), ref.size());
            e.out_elems = 2 * rows;
        }
        if (full) {
            const std::string wname = tc.id;
            em.write_weights_bin(wname, ch);
            e.weights[0] = wname + "_ch0.bin";
            e.weights[1] = wname + "_ch1.bin";
        }
        em.finish(e, ch, act, cap.act, out_ref, out_exact);
    }
}

// Routed expert (layer 0) cases: gate / up / down single projections + fused FFN.
struct MoeIn {
    std::vector<float> x, wts, out;
    std::vector<int32_t> sel;
    int T = 0;
};

void emit_ptq1(Emitter& em, ThreadPool& pool, const Qwen4Weights& w, const DdrMap& map, const MoeIn& mi, int B, const char* label) {
    const int layer = 0;
    const LayerWeights& lw = w.layers[layer];
    constexpr int64_t E = cfg::N_EMBD, F = cfg::FFN_EXP;
    const size_t gurb = ggml_row_bytes(GgmlType::PTQ1_0, E), dnrb = ggml_row_bytes(GgmlType::PTQ1_0, F);
    // the first of token 0's routed experts that is FPGA-resident
    int ex = -1;
    for (int k = 0; k < cfg::N_EXPERTS_USED && ex < 0; ++k)
        if (map.resident[layer][static_cast<size_t>(mi.sel[static_cast<size_t>(k)])] >= 0) ex = mi.sel[static_cast<size_t>(k)];
    if (ex < 0) throw std::runtime_error("no resident expert among token 0's top-8");
    const uint32_t slot = static_cast<uint32_t>(map.resident[layer][static_cast<size_t>(ex)]);
    const uint32_t slot_addr = map.expert_base + slot * kExpSlotWordsPerCh;
    const uint8_t* g = lw.ffn_gate_exps->as<uint8_t>() + static_cast<size_t>(ex) * kExpGuBytes;
    const uint8_t* u = lw.ffn_up_exps->as<uint8_t>() + static_cast<size_t>(ex) * kExpGuBytes;
    const uint8_t* d = lw.ffn_down_exps->as<uint8_t>() + static_cast<size_t>(ex) * kExpDnBytes;
    std::printf("  [%s] layer-0 expert %d (slot %u @ word %u) for all %d tokens\n", label, ex, slot, slot_addr, B);

    // M3 chain for every token through expert ex (+ intermediates), and the DSP-exact chain
    std::vector<float> ffn(static_cast<size_t>(B) * E), ffn_ex(ffn.size());
    ExpertDbg dbg;
    ref_expert_ffn(g, u, d, mi.x.data(), B, ffn.data(), &dbg, false);
    ref_expert_ffn(g, u, d, mi.x.data(), B, ffn_ex.data(), nullptr, true);
    const std::vector<uint8_t> xq = quantize_act_wire(GgmlType::PTQ1_0, dbg.xr.data(), E, B);
    const std::vector<uint8_t> hq = quantize_act_wire(GgmlType::PTQ1_0, dbg.h.data(), F, B);
    std::vector<float> g_ex(static_cast<size_t>(B) * F), u_ex(g_ex.size()), d_ex(static_cast<size_t>(B) * E);
    exact_par(pool, GgmlType::PTQ1_0, g, gurb, E, F, xq.data(), B, g_ex.data());
    exact_par(pool, GgmlType::PTQ1_0, u, gurb, E, F, xq.data(), B, u_ex.data());
    exact_par(pool, GgmlType::PTQ1_0, d, dnrb, F, E, hq.data(), B, d_ex.data());

    std::vector<uint8_t> slot_w[2];
    for (int c = 0; c < 2; ++c) pack_slot(w, map, slot, c, slot_w[c]);
    // replay helper: unpack a slot, run the M3 chain / projections
    std::vector<uint8_t> ug(kExpGuBytes), uu(kExpGuBytes), ud(kExpDnBytes);
    for (int c = 0; c < 2; ++c) unpack_expert(slot_w[c].data(), c, ug.data(), uu.data(), ud.data());
    if (std::memcmp(ug.data(), g, kExpGuBytes) || std::memcmp(uu.data(), u, kExpGuBytes) || std::memcmp(ud.data(), d, kExpDnBytes))
        throw std::runtime_error("expert slot round trip mismatch");

    struct P {
        const char* id;
        int proj;  // 0 gate, 1 up, 2 down, 3 fused
    };
    const P projs[4] = {{"ptq1_gate_l0", kProjGate}, {"ptq1_up_l0", kProjUp}, {"ptq1_down_l0", kProjDown}, {"ptq1_ffn_l0", 3}};
    for (const P& p : projs) {
        const bool fused = p.proj == 3;
        const int64_t K = p.proj == kProjDown ? F : E;
        const int64_t Mrows = p.proj == kProjDown || fused ? E : F;
        const float* ref_all = p.proj == kProjGate ? dbg.g.data() : p.proj == kProjUp ? dbg.u.data() : ffn.data();
        const float* ex_all = p.proj == kProjGate ? g_ex.data() : p.proj == kProjUp ? u_ex.data() : fused ? ffn_ex.data() : d_ex.data();
        const uint8_t* mat = p.proj == kProjGate ? g : p.proj == kProjUp ? u : d;
        const size_t rb = p.proj == kProjDown ? dnrb : gurb;
        const std::vector<uint8_t>& act_q = p.proj == kProjDown ? hq : xq;
        for (int set = 0; set < 2; ++set) {
            const bool full = set == 0;
            const int64_t R = Mrows / 2;
            const int64_t rows = full || fused ? R : kCompactRows;
            std::vector<uint8_t> ch[2];
            uint32_t addr = 0;
            uint16_t flags = 0;
            if (fused) {
                flags = kFlFusedFfn | kFlFwhtIn | kFlSlotLayout;
                for (int c = 0; c < 2; ++c) ch[c] = slot_w[c];
                addr = full ? slot_addr : 0;
            } else if (full) {
                flags = static_cast<uint16_t>(kFlSlotLayout | (p.proj << kFlProjShift));
                const size_t off = p.proj == kProjDown ? size_t{kExpGuWordsPerCh} * kDdrWordBytes : 0;
                const size_t len = size_t{p.proj == kProjDown ? kExpDnWordsPerCh : kExpGuWordsPerCh} * kDdrWordBytes;
                for (int c = 0; c < 2; ++c) ch[c].assign(slot_w[c].begin() + static_cast<std::ptrdiff_t>(off), slot_w[c].begin() + static_cast<std::ptrdiff_t>(off + len));
                addr = slot_addr + (p.proj == kProjDown ? kExpGuWordsPerCh : 0);
            } else {
                flags = static_cast<uint16_t>(p.proj << kFlProjShift);
                for (int c = 0; c < 2; ++c) pack_rows(PackFmt::PTQ1_0, mat + rb * static_cast<size_t>(c * R), rb, K, rows, ch[c]);
            }
            Entry e;
            e.set = full ? "full" : "compact";
            e.case_id = p.id;
            e.tensor = fused ? "blk.0.ffn_{gate,up,down}_exps.weight" : p.proj == kProjGate ? "blk.0.ffn_gate_exps.weight"
                                                                      : p.proj == kProjUp  ? "blk.0.ffn_up_exps.weight"
                                                                                           : "blk.0.ffn_down_exps.weight";
            e.fmt = "PTQ1_0";
            e.B = B;
            e.layer = layer;
            e.expert = ex;
            e.K = fused ? E : K;
            e.rows_per_ch = rows;
            e.M_full = Mrows;
            e.type = GgmlType::PTQ1_0;
            e.row_begin[0] = 0;
            e.row_begin[1] = R;
            e.ffn = fused;
            e.tol = tolerance(PackFmt::PTQ1_0);
            e.prefix = std::string(p.id) + "_B" + std::to_string(B);
            e.desc = em.desc0(kOpGemmPtq1, fused ? kActF32 : kActQ8_0, flags, B, rows, e.K);
            e.desc.aux16 = static_cast<uint16_t>(layer << 8 | ex);
            e.desc.ch0_word_addr = e.desc.ch1_word_addr = addr;
            e.desc.ch0_word_count = static_cast<uint32_t>(ch[0].size() / kDdrWordBytes);
            e.desc.ch1_word_count = static_cast<uint32_t>(ch[1].size() / kDdrWordBytes);
            std::vector<float> ref(static_cast<size_t>(B) * static_cast<size_t>(2 * rows)), exv(ref.size());
            for (int t = 0; t < B; ++t)
                for (int c = 0; c < 2; ++c)
                    for (int64_t q = 0; q < rows; ++q) {
                        const size_t dst = static_cast<size_t>(t) * static_cast<size_t>(2 * rows) + static_cast<size_t>(c * rows + q);
                        const size_t s = static_cast<size_t>(t) * static_cast<size_t>(Mrows) + static_cast<size_t>(c * R + q);
                        ref[dst] = ref_all[s];
                        exv[dst] = ex_all[s];
                    }
            // replay from the packed words
            std::vector<float> rep(ref.size());
            if (fused || full) {
                std::vector<uint8_t> g2(kExpGuBytes, 0), u2(kExpGuBytes, 0), d2(kExpDnBytes, 0);
                for (int c = 0; c < 2; ++c) {
                    std::vector<uint8_t> slotc(size_t{kExpSlotWordsPerCh} * kDdrWordBytes, 0);
                    if (fused) slotc = ch[c];
                    else if (p.proj == kProjDown) std::memcpy(slotc.data() + size_t{kExpGuWordsPerCh} * kDdrWordBytes, ch[c].data(), ch[c].size());
                    else std::memcpy(slotc.data(), ch[c].data(), ch[c].size());
                    unpack_expert(slotc.data(), c, g2.data(), u2.data(), d2.data());
                }
                std::vector<float> o(static_cast<size_t>(B) * static_cast<size_t>(Mrows));
                if (fused) ref_expert_ffn(g2.data(), u2.data(), d2.data(), mi.x.data(), B, o.data());
                else ref_matmul(GgmlType::PTQ1_0, p.proj == kProjGate ? g2.data() : p.proj == kProjUp ? u2.data() : d2.data(), rb, K, Mrows, Mrows,
                                act_q.data(), B, B, 0, o.data());
                rep = o;
            } else {
                for (int c = 0; c < 2; ++c) {
                    std::vector<uint8_t> rows_b(rb * static_cast<size_t>(rows));
                    unpack_rows(PackFmt::PTQ1_0, ch[c].data(), ch[c].size() / kDdrWordBytes, K, rows, rows_b.data(), rb);
                    std::vector<float> o(static_cast<size_t>(B) * static_cast<size_t>(rows));
                    ref_matmul(GgmlType::PTQ1_0, rows_b.data(), rb, K, rows, rows, act_q.data(), B, B, 0, o.data());
                    for (int t = 0; t < B; ++t)
                        std::memcpy(rep.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * rows) + static_cast<size_t>(c * rows),
                                    o.data() + static_cast<size_t>(t) * static_cast<size_t>(rows), static_cast<size_t>(rows) * 4);
                }
            }
            e.replay = diff(rep.data(), ref.data(), ref.size());
            e.exact = diff(exv.data(), ref.data(), ref.size());
            e.out_elems = 2 * rows;
            const std::vector<float>& act_f32 = fused ? mi.x : p.proj == kProjDown ? dbg.h : dbg.xr;
            const std::vector<uint8_t> act = fused ? f32_bytes(mi.x.data(), mi.x.size()) : act_q;
            if (full) {
                const std::string wname = std::string(p.id) + "_e" + std::to_string(ex);
                em.write_weights_bin(wname, ch);
                e.weights[0] = wname + "_ch0.bin";
                e.weights[1] = wname + "_ch1.bin";
                if (fused) {
                    const fs::path pre = em.full / e.prefix;
                    write_bin(fs::path(pre.string() + "_dbg_xr.bin"), dbg.xr.data(), dbg.xr.size() * 4);
                    write_bin(fs::path(pre.string() + "_dbg_g.bin"), dbg.g.data(), dbg.g.size() * 4);
                    write_bin(fs::path(pre.string() + "_dbg_u.bin"), dbg.u.data(), dbg.u.size() * 4);
                    write_bin(fs::path(pre.string() + "_dbg_h.bin"), dbg.h.data(), dbg.h.size() * 4);
                }
            }
            em.finish(e, ch, act, act_f32, f32_bytes(ref.data(), ref.size()), exv);
        }
    }
}

// Full layer-0 MoE of the run: every (token, slot) expert through the M3 chain + the router-weighted
// sum (router order, mul then add) must reproduce the engine's ffn_moe_out-0 bit for bit; reports
// the FPGA hit / host miss split under the frozen residency.
bool check_moe_layer(const Qwen4Weights& w, const DdrMap& map, const MoeIn& mi, const char* label, std::string* json) {
    const LayerWeights& lw = w.layers[0];
    constexpr int64_t E = cfg::N_EMBD;
    const int T = mi.T, K8 = cfg::N_EXPERTS_USED;
    std::vector<float> sum(static_cast<size_t>(T) * E), dn(E);
    int hits = 0;
    std::string routing;
    for (int t = 0; t < T; ++t) {
        float* o = sum.data() + static_cast<size_t>(t) * E;
        routing += t ? ",[" : "[";
        for (int k = 0; k < K8; ++k) {
            const int ex = mi.sel[static_cast<size_t>(t * K8 + k)];
            const bool hit = map.resident[0][static_cast<size_t>(ex)] >= 0;
            hits += hit;
            routing += (k ? "," : "") + std::string("[") + std::to_string(ex) + "," + (hit ? "1" : "0") + "]";
            ref_expert_ffn(lw.ffn_gate_exps->as<uint8_t>() + static_cast<size_t>(ex) * kExpGuBytes,
                           lw.ffn_up_exps->as<uint8_t>() + static_cast<size_t>(ex) * kExpGuBytes,
                           lw.ffn_down_exps->as<uint8_t>() + static_cast<size_t>(ex) * kExpDnBytes, mi.x.data() + static_cast<size_t>(t) * E, 1,
                           dn.data());
            const float wk = mi.wts[static_cast<size_t>(t * K8 + k)];
            for (int64_t i = 0; i < E; ++i) {
                const float p = dn[static_cast<size_t>(i)] * wk;
                o[i] = k == 0 ? p : o[i] + p;
            }
        }
        routing += "]";
    }
    const Diff dd = diff(sum.data(), mi.out.data(), sum.size());
    std::printf("  [%s] layer-0 MoE: %d tokens x 8 experts, FPGA hits %d / %d (%.1f%%); expert chain + weighted sum vs engine ffn_moe_out-0: %s (rel L2 %.1e)\n",
                label, T, hits, T * K8, 100.0 * hits / (T * K8), dd.mismatches ? "MISMATCH" : "bit-exact", dd.rel_l2);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "{\"run\":\"%s\",\"tokens\":%d,\"hits\":%d,\"pairs\":%d,\"bit_exact\":%s,\"routing\":[", label, T, hits, T * K8,
                  dd.mismatches ? "false" : "true");
    *json += buf + routing + "]}";
    return dd.mismatches == 0;
}

MoeIn moe_inputs(const Run& r) {
    MoeIn m;
    m.x = r.hook.f.at("hc_mixed-0_1");
    m.out = r.hook.f.at("ffn_moe_out-0");
    m.wts = r.hook.f.at("ffn_moe_weights_norm-0");
    m.sel = r.hook.i.at("ffn_moe_topk-0");
    m.T = r.hook.rows.at("hc_mixed-0_1");
    return m;
}

const char* jb(bool b) { return b ? "true" : "false"; }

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
        else if (a == "--oracle-dir") o.oracle = next();
        else if (a == "--hotness") o.hotness = next();
        else if (a == "--out") o.out = next();
        else if (a == "--threads") o.threads = std::atoi(next().c_str());
        else {
            std::fprintf(stderr, "usage: fpga_export_golden [--model GGUF] [--oracle-dir DIR] [--hotness JSON] [--out DIR] [--threads N]\n");
            return 2;
        }
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        Qwen4Model model(o.model);
        const Qwen4Weights& w = model.w;
        const HotnessData hot = load_hotness(o.hotness);
        const DdrMap map = plan_ddr_map(w, hot);
        if (const std::string err = verify_ddr_map(map); !err.empty()) throw std::runtime_error("DDR map: " + err);
        const json::Value man = json::parse_file(o.oracle / "manifest.json");
        const std::vector<int32_t> prompt = man.get("prompt_tokens")->ints();
        const std::vector<int32_t> gen = man.get("generated_tokens")->ints();
        std::printf("[fpga_export_golden] map 0x%016llX, prompt %zu tokens, decode_0 token %d\n", static_cast<unsigned long long>(map.hash),
                    prompt.size(), gen.at(0));

        const std::vector<TrunkCase> cases = {
            {"q4k_attn_q_l3", "blk.3.attn_q.weight", PackFmt::Q4_K},
            {"q4k_ssm_out_l0", "blk.0.ssm_out.weight", PackFmt::Q4_K},
            {"q6k_qkv_gate_l0", "blk.0.attn_qkv_gate.weight", PackFmt::Q6_K},
            {"q6k_attn_v_l3", "blk.3.attn_v.weight", PackFmt::Q6_K},
            {"bf16for32_hc_attn_down_l0", "blk.0.hc_attn_down_inject.weight", PackFmt::BF16_FOR32},
            {"bf16for32_idx_q_l3", "blk.3.indexer.q_proj.weight", PackFmt::BF16_FOR32},
            {"bf16raw_hc_attn_down_l0", "blk.0.hc_attn_down_inject.weight", PackFmt::BF16_RAW},
            {"f32_router_l3", "blk.3.ffn_gate_inp.weight", PackFmt::F32},
            {"lm_head_q6k", "output.weight", PackFmt::Q6_K, true},
        };

        // ---- three capture runs ----
        std::vector<Run> runs;
        bool oracle_ok = true;
        std::string oracle_json;
        for (const int B : {1, 4, 16}) {
            CaptureBackend be;
            for (const TrunkCase& c : cases) be.watch.insert(c.tensor);
            EngineOptions eo;
            eo.max_ctx = 256;
            eo.max_chunk = B == 1 ? 512 : B;
            eo.max_logit_rows = B == 1 ? 1 : B;
            eo.n_threads = o.threads;
            eo.accel = &be;
            Qwen4Engine eng(model, eo);
            be.pool = &eng.pool();
            Run r;
            r.B = B;
            r.label = B == 1 ? "B1-decode_0" : "B" + std::to_string(B) + "-ubatch";
            r.hook.watch = {"hc_mixed-0_1", "ffn_moe_topk-0", "ffn_moe_weights_norm-0", "ffn_moe_out-0"};
            OracleHook hk{hook_fn, &r.hook};
            std::span<const float> lg;
            if (B == 1) {
                eng.forward(prompt, 0);
                be.on = r.hook.on = true;
                const int32_t tok = gen.at(0);
                lg = eng.forward(std::span<const int32_t>(&tok, 1), eng.n_past(), false, &hk);
            } else {
                be.on = r.hook.on = true;
                lg = eng.forward(std::span<const int32_t>(prompt.data(), static_cast<size_t>(B)), 0, true, &hk);
            }
            r.logits.assign(lg.begin(), lg.end());
            r.caps = std::move(be.caps);
            std::printf("  run %-12s: %llu device descriptors, %zu watched captures\n", r.label.c_str(), static_cast<unsigned long long>(be.descs),
                        r.caps.size());
            if (B == 1) {  // oracle parity of the 50/50 split engine on the captured step
                const std::vector<float> ref_logits = read_f32(o.oracle / "decode_0" / "result_output.bin");
                const std::vector<float> ref_moe = read_f32(o.oracle / "decode_0" / "ffn_moe_out-0.bin");
                const std::vector<float> ref_x = read_f32(o.oracle / "decode_0" / "hc_mixed-0_1.bin");
                const Diff dl = diff(r.logits.data(), ref_logits.data(), ref_logits.size());
                const Diff dm = diff(r.hook.f.at("ffn_moe_out-0").data(), ref_moe.data(), ref_moe.size());
                const Diff dx = diff(r.hook.f.at("hc_mixed-0_1").data(), ref_x.data(), ref_x.size());
                const auto argmax = [](const std::vector<float>& v) { return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin()); };
                std::printf("  oracle decode_0 (50/50 host + capture engine): logits rel L2 %.3e (%llu / %llu bit-different, argmax %d vs %d), "
                            "hc_mixed-0_1 rel L2 %.1e, ffn_moe_out-0 rel L2 %.1e\n",
                            dl.rel_l2, static_cast<unsigned long long>(dl.mismatches), static_cast<unsigned long long>(dl.n), argmax(r.logits),
                            argmax(ref_logits), dx.rel_l2, dm.rel_l2);
                oracle_ok = dl.rel_l2 <= 1e-4 && dm.rel_l2 <= 1e-4 && argmax(r.logits) == argmax(ref_logits);
                char b[512];
                std::snprintf(b, sizeof(b),
                              "{\"logits_rel_l2\":%.6e,\"logits_bit_mismatches\":%llu,\"argmax\":%d,\"oracle_argmax\":%d,"
                              "\"hc_mixed_0_1_rel_l2\":%.6e,\"ffn_moe_out_0_rel_l2\":%.6e,\"ffn_moe_out_0_bit_mismatches\":%llu,\"pass\":%s}",
                              dl.rel_l2, static_cast<unsigned long long>(dl.mismatches), argmax(r.logits), argmax(ref_logits), dx.rel_l2, dm.rel_l2,
                              static_cast<unsigned long long>(dm.mismatches), jb(oracle_ok));
                oracle_json = b;
            }
            runs.push_back(std::move(r));
        }

        // ---- emit ----
        Emitter em;
        em.full = o.out / "vectors" / "full";
        em.compact = o.out / "vectors" / "compact";
        fs::create_directories(em.full);
        fs::create_directories(em.compact);
        ThreadPoolOptions tpo;
        tpo.n_threads = o.threads;
        ThreadPool pool(tpo);
        bool moe_ok = true;
        std::string moe_json;
        for (const Run& r : runs) {
            std::printf("[run %s]\n", r.label.c_str());
            for (const TrunkCase& c : cases) emit_trunk(em, pool, w, map, c, r);
            const MoeIn mi = moe_inputs(r);
            if (mi.T != r.B) throw std::runtime_error("MoE hook rows != B");
            emit_ptq1(em, pool, w, map, mi, r.B, r.label.c_str());
            if (!moe_json.empty()) moe_json += ",";
            moe_ok = check_moe_layer(w, map, mi, r.label.c_str(), &moe_json) && moe_ok;
        }

        // ---- manifest ----
        const fs::path mp = o.out / "vectors" / "manifest.json";
        FILE* f = std::fopen(mp.string().c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + mp.string());
        std::fprintf(f, "{\n\"tool\":\"fpga_export_golden\",\"abi_version\":\"0x%08X\",\"map_hash\":\"0x%016llX\",\"model\":\"%s\",\n", kAbiVersion,
                     static_cast<unsigned long long>(map.hash), o.model.generic_string().c_str());
        std::fprintf(f, "\"oracle_dir\":\"%s\",\"oracle_commit\":\"104431274\",\"prompt_tokens\":%zu,\"decode_0_token\":%d,\n",
                     o.oracle.generic_string().c_str(), prompt.size(), gen.at(0));
        std::fprintf(f, "\"sim_bus_addr\":{\"act\":\"0x%016llX\",\"out\":\"0x%016llX\",\"status\":\"0x%016llX\"},\n",
                     static_cast<unsigned long long>(kSimAct), static_cast<unsigned long long>(kSimOut), static_cast<unsigned long long>(kSimStatus));
        std::fprintf(f, "\"hex_conventions\":\"words: 144 hex digits per line, byte 71 first; desc: 128 digits (512-bit, byte 63 first); act: 32 bytes per line, "
                        "MSB first; out_ref/out_exact: one 32-bit little-endian word per line (f32 bits; lm_head Top-K: value line then index line)\",\n");
        std::fprintf(f, "\"oracle_decode_0\":%s,\n\"moe_layer0\":[%s],\n", oracle_json.c_str(), moe_json.c_str());
        std::fprintf(f, "\"vectors\":[\n");
        for (size_t i = 0; i < em.entries.size(); ++i) {
            const Entry& e = em.entries[i];
            const TfFpgaDesc& d = e.desc;
            std::fprintf(f,
                         " {\"set\":\"%s\",\"case\":\"%s\",\"prefix\":\"%s\",\"B\":%d,\"tensor\":\"%s\",\"fmt\":\"%s\",\"ggml_type\":\"%s\",\"layer\":%d,"
                         "\"expert\":%d,\"K\":%lld,\"rows_per_ch\":%lld,\"M_full\":%lld,\"ch_row_begin\":[%lld,%lld],\"out_elems_per_token\":%lld,"
                         "\"n_total\":%d,\"t_off\":%d,\"topk\":%s,\"fused_ffn\":%s,\"weights\":[\"%s\",\"%s\"],",
                         e.set.c_str(), e.case_id.c_str(), e.prefix.c_str(), e.B, e.tensor.c_str(), e.fmt.c_str(), ggml_type_name(e.type), e.layer,
                         e.expert, static_cast<long long>(e.K), static_cast<long long>(e.rows_per_ch), static_cast<long long>(e.M_full),
                         static_cast<long long>(e.row_begin[0]), static_cast<long long>(e.row_begin[1]), static_cast<long long>(e.out_elems), e.n_total,
                         e.t_off, jb(e.topk), jb(e.ffn), e.weights[0].c_str(), e.weights[1].c_str());
            std::fprintf(f,
                         "\"desc\":{\"seq_id\":%u,\"op\":\"0x%02X\",\"act_fmt\":%u,\"flags\":\"0x%04X\",\"batch_B\":%u,\"aux16\":%u,\"rows_per_ch\":%u,"
                         "\"cols_K\":%u,\"ch0_word_addr\":%u,\"ch1_word_addr\":%u,\"ch0_word_count\":%u,\"ch1_word_count\":%u,\"aux32\":%u},",
                         d.seq_id, d.op, d.act_fmt, d.flags, d.batch_B, d.aux16, d.rows_per_ch, d.cols_K, d.ch0_word_addr, d.ch1_word_addr,
                         d.ch0_word_count, d.ch1_word_count, d.aux32);
            std::fprintf(f,
                         "\"replay_rel_l2\":%.1f,\"replay_bit_mismatches\":%llu,\"dsp_exact_rel_l2\":%.6e,\"dsp_exact_max_abs\":%.6e,\"dsp_tol_rel_l2\":%.0e,"
                         "\"out_ref_fnv1a64\":\"0x%016llX\"}%s\n",
                         e.replay.rel_l2, static_cast<unsigned long long>(e.replay.mismatches), e.exact.rel_l2, e.exact.max_abs, e.tol,
                         static_cast<unsigned long long>(e.out_fnv), i + 1 < em.entries.size() ? "," : "");
        }
        std::fprintf(f, "]\n}\n");
        std::fclose(f);

        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[fpga_export_golden] %zu vectors (%d failing), oracle decode_0 %s, layer-0 MoE %s -> %s (%.1f s)\n", em.entries.size(), em.failures,
                    oracle_ok ? "PASS" : "FAIL", moe_ok ? "bit-exact" : "MISMATCH", mp.string().c_str(), s);
        return em.failures == 0 && oracle_ok && moe_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fpga_export_golden: %s\n", e.what());
        return 1;
    }
}
