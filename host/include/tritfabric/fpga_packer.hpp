// TritFabric — WP-2.1 bit-exact 72-byte DDR4 weight packers / unpackers and the frozen 4.50 GiB
// FPGA 1768 DDR4 map planner.
//
// Six formats (fpga/spec/ddr4_map_and_abi.md section 4). Every packer takes `rows` contiguous
// GGML rows of K elements (one channel's slice) and appends whole 72-byte words; every unpacker
// rebuilds the exact GGML row bytes. Words are byte arrays: byte i of a word = EMIF bits
// [8i+7:8i]; a bit stream (FOR-32) is LSB first: stream bit p = word p / 576, bit p % 576.
//
//   PTQ1_0      bundles of 64 blocks (28 B) = 1792 B -> 25 words (8 B zero pad), 8192 / K rows per
//               bundle (K = 2048: 4 rows, K = 512: 16 rows), block-major / row-minor inside.
//   Q4_K        row-major, 144 B block = exactly 2 words.
//   Q6_K        3-row bundles, block-major / row-minor (630 B per block column; K = 2048: 70 words,
//               K = 4096: 140 words, 0 pad); a tail bundle zero-fills its missing rows.
//   BF16_FOR32  row directory (R + 1 u32 bit offsets, 18 per word) + one continuous LSB-first bit
//               stream of 32-weight blocks {min_exp:8, width_k:4, 32 x raw(sign|mant7):8,
//               32 x delta:width_k}; zero pad to the word end. Lossless for any BF16 data.
//   BF16_RAW    36 BF16 per word, each row zero-padded to a word boundary.
//   F32         18 FP32 per word, each row zero-padded to a word boundary.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/fpga_protocol.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/tensor_types.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::fpga {

enum class PackFmt : uint8_t { PTQ1_0 = 0, Q4_K = 1, Q6_K = 2, BF16_FOR32 = 3, BF16_RAW = 4, F32 = 5 };
inline constexpr int kNumPackFmts = 6;
const char* pack_fmt_name(PackFmt f);
GgmlType pack_fmt_ggml_type(PackFmt f);  // BF16_FOR32 / BF16_RAW -> BF16
Op pack_fmt_op(PackFmt f);               // GEMM opcode streaming this format
ActFmt pack_fmt_act(PackFmt f);          // host-quantized activation wire format (bit-exact path)

// GGML row bytes of K elements of `type`.
size_t ggml_row_bytes(GgmlType type, int64_t K);
// Activation wire-format bytes per row.
size_t act_row_bytes(ActFmt a, int64_t K);

// Rows per bundle: PTQ1_0 8192 / K, Q6_K 3, every other format 1.
int64_t bundle_rows(PackFmt f, int64_t K);
// Words for `rows` rows of K (fixed-size formats; BF16_FOR32 throws — use for32_* below).
uint64_t packed_words(PackFmt f, int64_t K, int64_t rows);
// Throws std::invalid_argument when (f, K) is not a legal geometry.
void check_geometry(PackFmt f, int64_t K);

// Appends the packed words of rows [0, rows) (row r at src + r * row_bytes) to out.
void pack_rows(PackFmt f, const uint8_t* src, size_t row_bytes, int64_t K, int64_t rows, std::vector<uint8_t>& out);
// Rebuilds rows [0, rows) into dst (row r at dst + r * row_bytes) from n_words words.
// Throws std::runtime_error on any structural mismatch (word count, FOR-32 directory, width > 8).
void unpack_rows(PackFmt f, const uint8_t* words, uint64_t n_words, int64_t K, int64_t rows, uint8_t* dst,
                 size_t row_bytes);

// ---- FOR-32 details (exposed for statistics and RTL vector generation) ---------------------
struct For32Stats {
    uint64_t blocks = 0;
    uint64_t stream_bits = 0;           // header + raw + delta bits (no directory, no pad)
    uint64_t width_hist[kFor32MaxWidth + 1] = {};
};
// Bits of one encoded 32-weight block.
inline constexpr uint32_t for32_block_bits(uint32_t width_k) { return kFor32HdrBits + kFor32RawBits + 32 * width_k; }
// Directory words for R rows (R + 1 entries incl. the end sentinel).
inline constexpr uint64_t for32_dir_words(int64_t rows) {
    return (static_cast<uint64_t>(rows) + 1 + kFor32DirPerWord - 1) / kFor32DirPerWord;
}
// Exact words of the FOR-32 encoding of rows [0, rows) (stats accumulated if non-null).
uint64_t for32_words(const uint16_t* bf16, size_t row_elems_stride, int64_t K, int64_t rows, For32Stats* st = nullptr);

// ---- Device split (Host vs FPGA rows, Ch0 / Ch1 stripes) ---------------------------------------
// Host owns rows [0, M/2); the FPGA owns [M/2, M), Ch0 the first half of those, Ch1 the second.
struct ChannelSplit {
    int64_t M = 0;
    int64_t host_begin = 0, host_end = 0;
    int64_t dev_begin = 0, dev_end = 0;
    int64_t ch_begin[2] = {0, 0};
    int64_t ch_rows[2] = {0, 0};
};
ChannelSplit device_split(int64_t M);  // the frozen WP-2.1 50/50 split
// The device owns the last D rows [M - D, M) (D even: lockstep Ch0 / Ch1 stripes of D / 2 rows).
ChannelSplit device_split_rows(int64_t M, int64_t D);

// ---- WP-3.1b software rebalancing (0 RTL / ABI changes) ---------------------------------------
// FPGA share of the rows of every FPGA-capable trunk / lm_head matrix, by weight class. All 0.5 =
// the frozen WP-2.1 map (bit-identical regions and map hash). A class at 0 keeps its matrices on the
// host (no DDR4 reservation); every word freed below scratch becomes additional hot-expert slots.
enum class SplitClass : uint8_t {
    Hc = 0,      // BF16 Hyper-Connection down / inject matrices (K = 8192): hc_{attn,ffn}_down_inject, output_hc_down
    Q4K = 1,     // Q4_K trunk (attn_qkv_gate / ssm_out / attn_q,k,v,output / ple_key,value of Q4_K type)
    Q6K = 2,     // Q6_K trunk (lm_head excluded)
    LmHead = 3,  // output.weight (Q6_K)
    Bf16 = 4,    // other BF16 trunk (indexer q / k, ssm_beta_alpha)
    F32 = 5,     // router (ffn_gate_inp)
    HcUp = 6,    // BF16 Hyper-Connection up matrices (K = 256): hc_{attn,ffn}_up, output_hc_up
};
inline constexpr int kNumSplitClasses = 7;
const char* split_class_name(SplitClass c);  // "hc", "q4k", "q6k", "lm_head", "bf16", "f32", "hc_up"
SplitClass split_class_of(const std::string& tensor_name, GgmlType type, bool lm_head);
struct SplitConfig {
    double frac[kNumSplitClasses] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    // WP-3.3 (prefill maps): when >= 0, the device share of the K-quant block-output projections (ssm_out,
    // attn_output) instead of their Q4K / Q6K class share. The micro-batch pipeline runs those groups under the
    // host-heavy recurrence / attention stages, the input projections (qkv_gate, attn_q / k / v) under lighter ones.
    double out_frac = -1.0;
    double& operator[](SplitClass c) { return frac[static_cast<int>(c)]; }
    double operator[](SplitClass c) const { return frac[static_cast<int>(c)]; }
    bool is_default() const;
    std::string describe() const;  // "hc=0.500 q4k=0.500 q6k=0.500 lm_head=0.500 bf16=0.500 f32=0.500 hc_up=0.500"
};
// Device rows of an M-row matrix at FPGA fraction f in [0, 1]: exactly M / 2 at f = 0.5 (frozen map),
// otherwise round(M * f) to a multiple of 2 (Q6_K: 6, i.e. whole 3-row bundles on both channels),
// clamped to [0, M - M % g].
int64_t device_rows(int64_t M, double f, PackFmt fmt);

// ---- Routed expert slot (4800 words per channel) -------------------------------------------
// gate / up: 512 rows x 16 blocks, down: 2048 rows x 4 blocks (GGML bytes of one expert).
void pack_expert(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int ch, std::vector<uint8_t>& out);
void unpack_expert(const uint8_t* words, int ch, uint8_t* gate, uint8_t* up, uint8_t* down);
inline constexpr size_t kExpGuBytes = static_cast<size_t>(cfg::FFN_EXP) * (cfg::N_EMBD / QK_PTQ1_0) * sizeof(BlockPTQ1_0);
inline constexpr size_t kExpDnBytes = static_cast<size_t>(cfg::N_EMBD) * (cfg::FFN_EXP / QK_PTQ1_0) * sizeof(BlockPTQ1_0);
static_assert(kExpGuBytes == 229'376 && kExpDnBytes == 229'376);

// ---- Expert hotness (runs/oracle/hotness_3domain.json) --------------------------------------
using LayerCounts = std::vector<std::array<uint64_t, cfg::N_EXPERTS>>;  // [40][256]
struct HotnessData {
    LayerCounts prefill, decode, total;
    struct Prompt {
        std::string file;
        LayerCounts prefill, decode;
    };
    std::vector<Prompt> prompts;
    uint64_t prefill_tokens = 0, decode_tokens = 0;
    double ref_global55_coverage_total = -1.0;  // budget_55.global_nonuniform (cross-check)
    uint64_t ref_global55_experts = 0;
};
HotnessData load_hotness(const std::filesystem::path& p);

// (layer, expert) pairs ranked hottest first: score desc, then tie counts desc, then layer, expert.
struct LE {
    int layer = 0, expert = 0;
};
std::vector<LE> rank_experts(const LayerCounts& score, const LayerCounts* tie = nullptr);
// Invocation-weighted hit rate of the resident set (resident[l][e] >= 0) on `counts`.
double hit_rate(const std::vector<std::array<int32_t, cfg::N_EXPERTS>>& resident, const LayerCounts& counts);

// ---- DDR4 map ------------------------------------------------------------------------------
enum class RegionKind : uint8_t { Header, Trunk, LmHead, Experts, Scratch };
const char* region_kind_name(RegionKind k);

struct Region {
    RegionKind kind = RegionKind::Trunk;
    std::string name;            // GGUF tensor name (or "header" / "experts" / "scratch")
    int layer = -1;
    PackFmt fmt = PackFmt::F32;
    Op op = kOpNop;
    GgmlType type = GgmlType::F32;
    int64_t K = 0, M = 0;
    ChannelSplit split;
    uint32_t word_addr = 0;      // identical base on Ch0 and Ch1 (lockstep layout)
    uint32_t words[2] = {0, 0};  // exact packed words per channel
    uint32_t reserved = 0;       // words reserved on each channel (>= max(words), burst aligned)
    uint64_t src_bytes[2] = {0, 0};  // GGML bytes of the device rows per channel
    const TensorView* tensor = nullptr;
};

struct PlanOptions {
    PackFmt bf16_fmt = PackFmt::BF16_FOR32;
    uint32_t header_words = 8;
    uint32_t scratch_words = 8192;  // top of each channel: bring-up / compact golden vectors
    SplitConfig split;              // WP-3.1b device row shares (default = frozen 50/50)
    ThreadPool* pool = nullptr;     // optional: size the regions (FOR-32 scans) in parallel
    uint32_t min_expert_base = 0;   // WP-3.2 (ADR 0007): the expert region starts at >= this word (paired phase maps)
};

struct DdrMap {
    std::vector<Region> regions;   // ascending word_addr: header, trunk, lm_head, scratch (experts separate)
    std::vector<Region> host_only; // tensors the host keeps entirely (shared expert)
    uint32_t expert_base = 0;
    uint32_t n_slots = 0;
    uint32_t scratch_base = 0;
    std::vector<std::array<int32_t, cfg::N_EXPERTS>> resident;  // [40][256] slot index or -1
    std::vector<LE> slots;                                      // slot -> (layer, expert)
    uint32_t trunk_end = 0;              // first word after the header + trunk + lm_head reservations
    uint32_t used_words[2] = {0, 0};     // highest occupied word + 1 below scratch (incl. alignment)
    uint64_t payload_words[2] = {0, 0};  // exact packed words (no alignment gaps)
    // statistics
    uint64_t trunk_src_bytes = 0, trunk_packed_bytes = 0;
    uint64_t lm_src_bytes = 0, lm_packed_bytes = 0;
    uint64_t bf16_src_bytes = 0, bf16_packed_bytes = 0, bf16_stream_bits = 0;
    For32Stats for32;
    uint64_t expert_src_bytes = 0, expert_packed_bytes = 0;
    uint64_t hash = 0;  // FNV-1a-64 over every region / slot record (+ the split rows when not 50/50)
    SplitConfig split;  // the device row shares this map was planned with
    PackFmt bf16_fmt = PackFmt::BF16_FOR32;
};

// Plans the frozen map from the bound model and the hotness counts (ranking: total counts).
DdrMap plan_ddr_map(const Qwen4Weights& w, const HotnessData& hot, const PlanOptions& opt = {});

// ---- WP-3.2 (ADR 0007) phase-level DDR4 residency ----------------------------------------------
// Default K-quant device shares of the prefill map: the measured balance point on the live 1768 at 175 MHz
// (the device's Q4_K / Q6_K engines run at ~0.164 TMAC/s, the 12-thread host at ~0.19: device time ==
// host time at ~0.48 / ~0.45 with operator-level overlap; reports/m5-prefill-adr0007-g5.md, sweeps A / B).
// WP-3.3: with the interleaved micro-batch pipeline (Qwen4Engine, EngineOptions::prefill_mb) the device's queue
// keeps it busy under the host-only operators, so the balance moves to the device: q4k / q6k 0.60 with the block
// output projections (ssm_out / attn_output, run under the host-heavy recurrence / attention stages) at 0.85 — the
// measured optimum of the 32k text (the long prompts this map serves; 4k hot_code peaks at 0.55 / 0.80, within 2 %;
// reports/m5-wp33-prefill-opt.md §3.2 / §5; the WP-3.2 serial balance was 0.48 / 0.45, class shares).
inline constexpr double kPrefillQ4kShare = 0.60;
inline constexpr double kPrefillQ6kShare = 0.60;
inline constexpr double kPrefillOutShare = 0.85;
// --fast-math leaves the host less work (vectorized HC sigmoid, FA softmax, gated norm): its 32k optimum keeps more on
// the host (0.60 / 0.85 / MoE share 0 would make the device the bottleneck: 314.5 vs 310.4 s)
inline constexpr double kPrefillQ4kShareFast = 0.55;
inline constexpr double kPrefillQ6kShareFast = 0.55;
inline constexpr double kPrefillOutShareFast = 0.80;
// The long-prefill map keeps only the K-quant trunk on the device (Q4_K / Q6_K shares q4k / q6k); every
// BF16 (hc, hc_up, indexer, beta_alpha), F32 (router) and lm_head row stays on the host.
// out >= 0: the ssm_out / attn_output share (SplitConfig::out_frac); < 0: their class shares
SplitConfig prefill_split(double q4k = kPrefillQ4kShare, double q6k = kPrefillQ6kShare, double out = kPrefillOutShare);
struct PhaseMaps {
    DdrMap decode;   // the decode map (split = PlanOptions::split)
    DdrMap prefill;  // the prefill map (split = prefill_split(...))
    uint32_t expert_base = 0;  // the shared expert region: [expert_base, expert_base + n_slots * slot words) on both maps
    uint32_t switch_words() const { return expert_base; }  // a phase switch rewrites words [0, expert_base) of both channels
};
// Plans both maps with ONE hot-expert region: the identical slot table starts at expert_base =
// max(natural decode expert base, natural prefill expert base) in both, so switching phases rewrites
// only the trunk words below it and leaves every expert slot untouched. When the prefill trunk fits
// below the decode map's own expert base, the decode map is identical (same hash) to
// plan_ddr_map(w, hot, dec).
PhaseMaps plan_phase_maps(const Qwen4Weights& w, const HotnessData& hot, const PlanOptions& dec, const SplitConfig& prefill);
// True when both maps place the same expert slot table at the same word address (phase partners).
bool same_expert_region(const DdrMap& a, const DdrMap& b);
// Packs one channel of one region (trunk / lm_head) — the bytes the H2D load writes at word_addr.
void pack_region(const Region& r, int ch, std::vector<uint8_t>& out);
// Packs expert slot `slot` of channel ch.
void pack_slot(const Qwen4Weights& w, const DdrMap& m, uint32_t slot, int ch, std::vector<uint8_t>& out);
// Verifies the map's invariants (bounds, no overlap, alignment, counts); returns "" or the first error.
std::string verify_ddr_map(const DdrMap& m);
// Writes runs/fpga-golden/ddr4_map.json.
void write_ddr_map_json(const DdrMap& m, const HotnessData& hot, const std::filesystem::path& out,
                        const std::string& model_path, const std::string& hot_path);

// ---- reference compute shared by the golden exporter and the replay test ----------------------
// M3 arithmetic (kern::matmul_rows, bit-exact with the engine): out[t * rows + r] = W[r] . act[t]
// for `rows` GGML rows (row r at w + r * row_bytes), act in the wire format of the type
// (Q8_K / Q8_0 / bf16 / f32 rows back to back), with the ubatch semantics (n_total, t_off).
// n_out_full is the full matrix row count (the BF16 tinyBLAS rule depends on it).
void ref_matmul(GgmlType type, const uint8_t* w, size_t row_bytes, int64_t K, int64_t rows, int64_t n_out_full,
                const uint8_t* act, int B, int n_total, int t_off, float* out);
// Activation wire format of a weight type (M3 quantization: quantize_row_q8_K / _q8_0 / bf16 RNE / f32).
std::vector<uint8_t> quantize_act_wire(GgmlType type, const float* x, int64_t K, int B);
// Exact "DSP model": integer sub-block dot products of the same quantized operands, scaled and
// accumulated in double, rounded once to f32 (the target any fixed-point / FP32 DSP pipeline
// approximates; differs from M3 only by M3's f32 accumulation order).
void exact_matmul(GgmlType type, const uint8_t* w, size_t row_bytes, int64_t K, int64_t rows, const uint8_t* act, int B,
                  float* out);
// One routed expert, M3 sequence (moe_ptq1): FWHT-512 + Q8_0, gate / up, SwiGLU, FWHT-512 + Q8_0,
// down. gate / up / down: full expert GGML bytes; x: B rows of 2048; out: B rows of 2048.
// Optional intermediates (B rows each): xr (FWHT input, 2048), g / u (512), h (FWHT'd SwiGLU, 512).
// exact = true replaces the three matmuls with exact_matmul (DSP model of the fused op).
struct ExpertDbg {
    std::vector<float> xr, g, u, h;
};
void ref_expert_ffn(const uint8_t* gate, const uint8_t* up, const uint8_t* down, const float* x, int B, float* out,
                    ExpertDbg* dbg = nullptr, bool exact = false);
// Top-K (value desc, ties: lower index first) of n logits as {f32 value, u32 base + index} pairs.
void topk_pairs(const float* logits, int64_t n, int k, uint32_t base, uint8_t* out /* 8 * k bytes */);

// ---- small helpers shared by the tools -----------------------------------------------------
// One line per 72-byte word, 144 hex digits, byte 71 first ($readmemh into logic [575:0]).
void write_words_hex(const std::filesystem::path& p, const uint8_t* words, uint64_t n_words);
// Arbitrary bytes as hex lines of `line_bytes` (zero-padded), most significant byte first.
void write_bytes_hex(const std::filesystem::path& p, const uint8_t* bytes, size_t n, size_t line_bytes);
void write_bin(const std::filesystem::path& p, const void* data, size_t n);
std::vector<uint8_t> read_bin(const std::filesystem::path& p);
std::vector<uint8_t> read_words_hex(const std::filesystem::path& p);
uint64_t fnv1a64(const void* data, size_t n, uint64_t h = 0xcbf29ce484222325ull);

}  // namespace tritfabric::fpga
