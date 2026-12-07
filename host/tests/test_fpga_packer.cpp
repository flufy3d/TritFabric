// TritFabric — WP-2.1 frozen FPGA ABI, 72-byte DDR4 packers, DDR4 map and golden-vector replay.
//
//   1. ABI: sizeof(TfFpgaDesc) == 64, sizeof(TfFpgaStatus) == 16, and fpga/rtl/tf_abi_pkg.sv is
//      parsed: every shared constant has the same value and both packed structs have the same
//      width and the same LSB position for every field as the C++ structs (bit for bit).
//   2. Synthetic edge cases of all 6 formats: every legal PTQ1_0 K, Q6_K tail bundles (1 / 2 rows),
//      FOR-32 widths 0..8 (zeros, denormals, Inf / NaN exponents), BF16_RAW / F32 row pads; and
//      corruption detection (non-zero pad, directory / width errors are rejected).
//   3. Exhaustive real-GGUF round trips (0 bit mismatches): every FPGA trunk matrix and lm_head
//      (all rows, map format), every BF16 trunk matrix also as BF16_RAW, and every one of the
//      10,240 routed experts through the 4800-word slot layout and the plain PTQ1_0 bundle layout.
//   4. DDR4 map: 0 overlaps, Ch0 / Ch1 <= 33,554,432 words, slot table == resident table, equal to
//      runs/fpga-golden/ddr4_map.json (hash); prints utilization, hot-expert count and hit rates.
//   5. Golden replay: every vector of runs/fpga-golden/vectors/manifest.json is rebuilt from its
//      packed Ch0 / Ch1 words (bin or hex), recomputed with the M3 kernels and compared with
//      out_ref (rel L2 == 0.0, bitwise); full vectors must equal the map's region words and
//      addresses; the DSP-exact outputs must meet their tolerance.
//
// Usage: test_fpga_packer [--model GGUF] [--golden DIR] [--hotness JSON] [--sv PKG] [--threads N]
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/fpga_packer.hpp"
#include "tritfabric/fpga_protocol.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/json_lite.hpp"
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
#ifndef TRITFABRIC_SV_PKG
#define TRITFABRIC_SV_PKG "E:/Projects/TritFabric/fpga/rtl/tf_abi_pkg.sv"
#endif

using namespace tritfabric;
using namespace tritfabric::fpga;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
bool check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
    return ok;
}

// ---- 1. ABI --------------------------------------------------------------------------------------
uint64_t sv_number(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
    const size_t q = s.find('\'');
    if (q == std::string::npos) return std::stoull(s);
    const char base = static_cast<char>(std::tolower(static_cast<unsigned char>(s[q + 1])));
    const std::string digits = s.substr(q + 2);
    return std::stoull(digits, nullptr, base == 'h' ? 16 : base == 'b' ? 2 : 10);
}

struct SvStruct {
    std::vector<std::pair<std::string, int>> fields;  // MSB first: name, width
    int bits() const {
        int b = 0;
        for (const auto& f : fields) b += f.second;
        return b;
    }
    int lsb(const std::string& name) const {  // LSB position of a field
        int pos = bits();
        for (const auto& f : fields) {
            pos -= f.second;
            if (f.first == name) return pos;
        }
        return -1;
    }
};

void test_abi(const fs::path& sv) {
    std::printf("[1] ABI: C++ structs and SystemVerilog package\n");
    check(sizeof(TfFpgaDesc) == 64, "sizeof(TfFpgaDesc) == 64");
    check(sizeof(TfFpgaStatus) == 16, "sizeof(TfFpgaStatus) == 16");
    const std::vector<uint8_t> raw = read_bin(sv);
    const std::string text(raw.begin(), raw.end());
    std::map<std::string, uint64_t> c;
    const std::regex lp(R"(localparam\s+(?:logic\s*\[[^\]]*\]|int\s+unsigned)\s+(TF_\w+)\s*=\s*([0-9a-fA-FhHbBdD'_]+)\s*;)");
    for (std::sregex_iterator it(text.begin(), text.end(), lp), end; it != end; ++it) c[(*it)[1]] = sv_number((*it)[2]);
    const std::regex en(R"((TF_(?:OP|ACT)_\w+)\s*=\s*([0-9]+'[hHdD][0-9a-fA-F_]+))");
    for (std::sregex_iterator it(text.begin(), text.end(), en), end; it != end; ++it) c[(*it)[1]] = sv_number((*it)[2]);
    std::printf("    parsed %zu constants from %s\n", c.size(), sv.string().c_str());
    const std::vector<std::pair<const char*, uint64_t>> want = {
        {"TF_ABI_VERSION", kAbiVersion}, {"TF_SHELL_ID", kShellId}, {"TF_PCIE_ID", kPcieId}, {"TF_CAPS", kCaps}, {"TF_CAPS2", kCaps2},
        {"TF_CAP_DDR4", kCapDdr4}, {"TF_CAP_DMA", kCapDma}, {"TF_PCIE_VENDOR_ID", kPcieVendorId}, {"TF_PCIE_DEVICE_ID", kPcieDeviceId},
        {"TF_REG_SHELL_ID", reg::kShellId}, {"TF_REG_CAPS", reg::kCaps}, {"TF_REG_CAPS2", reg::kCaps2}, {"TF_REG_PORT_INDEX", reg::kPortIndex},
        {"TF_REG_SCRATCH", reg::kScratch}, {"TF_REG_COUNTER", reg::kCounter}, {"TF_REG_ID", reg::kId}, {"TF_REG_TEMP", reg::kTemp},
        {"TF_REG_VERSION", reg::kVersion}, {"TF_REG_CLK_HZ", reg::kClkHz}, {"TF_REG_ACT_BUF_BYTES", reg::kActBufBytes},
        {"TF_REG_CHUNK_SHIFT", reg::kChunkShift}, {"TF_REG_CHUNK_COUNT", reg::kChunkCount}, {"TF_REG_TIME_LO", reg::kTimeLo},
        {"TF_REG_TIME_HI", reg::kTimeHi}, {"TF_REG_DOORBELL", reg::kDoorbell}, {"TF_REG_STATUS", reg::kStatus},
        {"TF_REG_ERR_FLAGS", reg::kErrFlags}, {"TF_REG_ERR_SEQ", reg::kErrSeq}, {"TF_REG_RING_BASE_LO", reg::kRingBaseLo},
        {"TF_REG_RING_BASE_HI", reg::kRingBaseHi}, {"TF_REG_RING_SIZE_LOG2", reg::kRingSizeLog2}, {"TF_REG_RING_CTRL", reg::kRingCtrl},
        {"TF_REG_RING_HEAD", reg::kRingHead}, {"TF_REG_RING_TAIL", reg::kRingTail}, {"TF_REG_HEAD_WB_LO", reg::kHeadWbLo},
        {"TF_REG_HEAD_WB_HI", reg::kHeadWbHi}, {"TF_REG_DESC_DONE", reg::kDescDone}, {"TF_REG_BUSY_CYCLES", reg::kBusyCycles},
        {"TF_REG_DDR_RD_CH0", reg::kDdrRdCh0}, {"TF_REG_DDR_RD_CH1", reg::kDdrRdCh1}, {"TF_REG_DDR_STATUS", reg::kDdrStatus},
        {"TF_REG_DDR_QUIESCE", reg::kDdrQuiesce}, {"TF_REG_DDR_INFO", reg::kDdrInfo}, {"TF_REG_DDR_WORDS_CH", reg::kDdrWordsCh},
        {"TF_REG_DDR_WORD_BYTES", reg::kDdrWordBytes}, {"TF_REG_DDR_CLK_HZ", reg::kDdrClkHz}, {"TF_REG_MAP_HASH_LO", reg::kMapHashLo},
        {"TF_REG_MAP_HASH_HI", reg::kMapHashHi}, {"TF_REG_CHUNK_TABLE", reg::kChunkTable},
        {"TF_REG_CHUNK_TABLE_ENTRIES", reg::kChunkTableEntries}, {"TF_REG_BAR0_BYTES", reg::kBar0Bytes},
        {"TF_DB_TAIL", kDbTail}, {"TF_DB_RESET", kDbReset}, {"TF_DB_ABORT", kDbAbort}, {"TF_DB_CMD_SHIFT", kDbCmdShift},
        {"TF_CHUNK_SHIFT_BITS", kChunkShiftBits}, {"TF_CHUNK_COUNT_MAX", kChunkCountMax},
        {"TF_DDR_CHANNELS", kDdrChannels}, {"TF_DDR_WORD_BYTES", kDdrWordBytes}, {"TF_DDR_WORD_BITS", kDdrWordBits},
        {"TF_DDR_ADDR_BITS", kDdrAddrBits}, {"TF_DDR_WORDS_PER_CH", kDdrWordsPerCh}, {"TF_DDR_USER_CLK_HZ", kDdrUserClkHz},
        {"TF_DDR_INFO_VALUE", kDdrInfoValue}, {"TF_DDR_BURST_WORDS", kDdrBurstWords},
        {"TF_OP_NOP", kOpNop}, {"TF_OP_DMA_H2D_DDR", kOpDmaH2dDdr}, {"TF_OP_DMA_D2H_DDR", kOpDmaD2hDdr}, {"TF_OP_GEMM_PTQ1", kOpGemmPtq1},
        {"TF_OP_GEMM_Q4K", kOpGemmQ4k}, {"TF_OP_GEMM_Q6K", kOpGemmQ6k}, {"TF_OP_GEMM_BF16_FOR32", kOpGemmBf16For32},
        {"TF_OP_GEMM_BF16_RAW", kOpGemmBf16Raw}, {"TF_OP_GEMM_F32", kOpGemmF32}, {"TF_OP_LM_HEAD_Q6K", kOpLmHeadQ6k},
        {"TF_ACT_F32", kActF32}, {"TF_ACT_Q8_0", kActQ8_0}, {"TF_ACT_Q8_K", kActQ8_K}, {"TF_ACT_BF16", kActBf16},
        {"TF_DESC_BYTES", kDescBytes}, {"TF_DESC_BEAT_BYTES", kDescBeatBytes}, {"TF_MAX_BATCH", kMaxBatch}, {"TF_MAX_TOPK", kMaxTopK},
        {"TF_RING_SIZE_LOG2_MIN", kRingSizeLog2Min}, {"TF_RING_SIZE_LOG2_MAX", kRingSizeLog2Max},
        {"TF_Q4K_BLOCK_BYTES", kQ4kBlockBytes}, {"TF_Q6K_BLOCK_BYTES", kQ6kBlockBytes}, {"TF_Q6K_BUNDLE_ROWS", kQ6kBundleRows},
        {"TF_PTQ1_BLOCK_BYTES", kPtq1BlockBytes}, {"TF_PTQ1_BUNDLE_BLOCKS", kPtq1BundleBlocks}, {"TF_PTQ1_BUNDLE_WORDS", kPtq1BundleWords},
        {"TF_BF16_PER_WORD", kBf16PerWord}, {"TF_F32_PER_WORD", kF32PerWord}, {"TF_FOR32_BLOCK", kFor32Block},
        {"TF_FOR32_HDR_BITS", kFor32HdrBits}, {"TF_FOR32_RAW_BITS", kFor32RawBits}, {"TF_FOR32_MAX_WIDTH", kFor32MaxWidth},
        {"TF_FOR32_DIR_PER_WORD", kFor32DirPerWord}, {"TF_EXP_GU_BUNDLES_PER_CH", kExpGuBundlesPerCh},
        {"TF_EXP_DN_BUNDLES_PER_CH", kExpDnBundlesPerCh}, {"TF_EXP_GU_WORDS_PER_CH", kExpGuWordsPerCh},
        {"TF_EXP_DN_WORDS_PER_CH", kExpDnWordsPerCh}, {"TF_EXP_SLOT_WORDS_PER_CH", kExpSlotWordsPerCh},
    };
    // bit-position constants
    const std::vector<std::pair<const char*, uint64_t>> bitpos = {
        {"TF_FL_FWHT_IN", std::countr_zero(static_cast<unsigned>(kFlFwhtIn))}, {"TF_FL_FUSED_FFN", std::countr_zero(static_cast<unsigned>(kFlFusedFfn))},
        {"TF_FL_PROJ_LSB", kFlProjShift}, {"TF_FL_TOPK", std::countr_zero(static_cast<unsigned>(kFlTopK))},
        {"TF_FL_SLOT_LAYOUT", std::countr_zero(static_cast<unsigned>(kFlSlotLayout))}, {"TF_FL_FOR32_DIR", std::countr_zero(static_cast<unsigned>(kFlFor32Dir))},
        {"TF_FL_NO_STATUS", std::countr_zero(static_cast<unsigned>(kFlNoStatus))}, {"TF_FL_FENCE", std::countr_zero(static_cast<unsigned>(kFlFence))},
        {"TF_ST_RING_ENABLED", 0}, {"TF_ST_BUSY", 1}, {"TF_ST_IDLE", 2}, {"TF_ST_ERROR", 3}, {"TF_ST_DDR_READY", 4}, {"TF_ST_QUIESCED", 5},
        {"TF_ERR_BAD_OP", std::countr_zero(static_cast<unsigned>(kErrBadOp))}, {"TF_ERR_BAD_ADDR", std::countr_zero(static_cast<unsigned>(kErrBadAddr))},
        {"TF_ERR_BAD_SHAPE", std::countr_zero(static_cast<unsigned>(kErrBadShape))}, {"TF_ERR_DDR_NOT_READY", std::countr_zero(static_cast<unsigned>(kErrDdrNotReady))},
        {"TF_ERR_PCIE_READ", std::countr_zero(static_cast<unsigned>(kErrPcieRead))}, {"TF_ERR_FOR32_DECODE", std::countr_zero(static_cast<unsigned>(kErrFor32Decode))},
        {"TF_ERR_TIMEOUT", std::countr_zero(static_cast<unsigned>(kErrTimeout))}, {"TF_ERR_ABORTED", std::countr_zero(static_cast<unsigned>(kErrAborted))},
        {"TF_ERR_QUIESCED", std::countr_zero(static_cast<unsigned>(kErrQuiesced))}, {"TF_ERR_WORD_COUNT", std::countr_zero(static_cast<unsigned>(kErrWordCount))},
        {"TF_ERR_ANY", 31},
        {"TF_DESC_BIT_SEQ_ID", desc_bit::kSeqId}, {"TF_DESC_BIT_OP", desc_bit::kOp}, {"TF_DESC_BIT_ACT_FMT", desc_bit::kActFmt},
        {"TF_DESC_BIT_FLAGS", desc_bit::kFlags}, {"TF_DESC_BIT_BATCH_B", desc_bit::kBatchB}, {"TF_DESC_BIT_AUX16", desc_bit::kAux16},
        {"TF_DESC_BIT_ROWS_PER_CH", desc_bit::kRowsPerCh}, {"TF_DESC_BIT_COLS_K", desc_bit::kColsK},
        {"TF_DESC_BIT_CH0_WORD_ADDR", desc_bit::kCh0WordAddr}, {"TF_DESC_BIT_CH1_WORD_ADDR", desc_bit::kCh1WordAddr},
        {"TF_DESC_BIT_CH0_WORD_COUNT", desc_bit::kCh0WordCount}, {"TF_DESC_BIT_CH1_WORD_COUNT", desc_bit::kCh1WordCount},
        {"TF_DESC_BIT_AUX32", desc_bit::kAux32}, {"TF_DESC_BIT_HOST_ACT_BUS_ADDR", desc_bit::kHostActBusAddr},
        {"TF_DESC_BIT_HOST_OUT_BUS_ADDR", desc_bit::kHostOutBusAddr}, {"TF_DESC_BIT_HOST_STATUS_BUS_ADDR", desc_bit::kHostStatusBusAddr},
    };
    int bad = 0, n = 0;
    for (const auto* list : {&want, &bitpos})
        for (const auto& [name, v] : *list) {
            ++n;
            const auto it = c.find(name);
            if (it == c.end() || it->second != v) {
                std::printf("    mismatch %s: sv=%s c++=%llu\n", name, it == c.end() ? "missing" : std::to_string(it->second).c_str(),
                            static_cast<unsigned long long>(v));
                ++bad;
            }
        }
    check(bad == 0, std::to_string(n) + " shared constants identical in fpga_protocol.hpp and tf_abi_pkg.sv");

    // packed structs: width and LSB of every field
    const auto parse_struct = [&](const std::string& tname) {
        SvStruct s;
        const size_t end = text.find("} " + tname + ";");
        const size_t beg = text.rfind("typedef struct packed {", end);
        if (end == std::string::npos || beg == std::string::npos) return s;
        const std::string body = text.substr(beg, end - beg);
        const std::regex fl(R"(logic\s*\[(\d+):(\d+)\]\s+(\w+)\s*;)");
        for (std::sregex_iterator it(body.begin(), body.end(), fl), e; it != e; ++it)
            s.fields.push_back({(*it)[3], std::stoi((*it)[1]) - std::stoi((*it)[2]) + 1});
        return s;
    };
    const SvStruct d = parse_struct("tf_fpga_desc_t"), st = parse_struct("tf_fpga_status_t");
    struct F {
        const char* sv;
        size_t off, size;
    };
    const F df[] = {{"seq_id", offsetof(TfFpgaDesc, seq_id), 4}, {"op", offsetof(TfFpgaDesc, op), 1}, {"act_fmt", offsetof(TfFpgaDesc, act_fmt), 1},
                    {"flags", offsetof(TfFpgaDesc, flags), 2}, {"batch_b", offsetof(TfFpgaDesc, batch_B), 2}, {"aux16", offsetof(TfFpgaDesc, aux16), 2},
                    {"rows_per_ch", offsetof(TfFpgaDesc, rows_per_ch), 4}, {"cols_k", offsetof(TfFpgaDesc, cols_K), 4},
                    {"ch0_word_addr", offsetof(TfFpgaDesc, ch0_word_addr), 4}, {"ch1_word_addr", offsetof(TfFpgaDesc, ch1_word_addr), 4},
                    {"ch0_word_count", offsetof(TfFpgaDesc, ch0_word_count), 4}, {"ch1_word_count", offsetof(TfFpgaDesc, ch1_word_count), 4},
                    {"aux32", offsetof(TfFpgaDesc, aux32), 4}, {"host_act_bus_addr", offsetof(TfFpgaDesc, host_act_bus_addr), 8},
                    {"host_out_bus_addr", offsetof(TfFpgaDesc, host_out_bus_addr), 8},
                    {"host_status_bus_addr", offsetof(TfFpgaDesc, host_status_bus_addr), 8}};
    const F sf[] = {{"seq_id", 0, 4}, {"cycles_lo", 4, 4}, {"cycles_hi", 8, 4}, {"err_flags", 12, 4}};
    int sbad = 0;
    for (const F& f : df) {
        int w = -1;
        for (const auto& x : d.fields)
            if (x.first == f.sv) w = x.second;
        if (d.lsb(f.sv) != static_cast<int>(8 * f.off) || w != static_cast<int>(8 * f.size)) {
            std::printf("    desc field %s: sv lsb %d width %d, c++ bit %zu width %zu\n", f.sv, d.lsb(f.sv), w, 8 * f.off, 8 * f.size);
            ++sbad;
        }
    }
    for (const F& f : sf)
        if (st.lsb(f.sv) != static_cast<int>(8 * f.off)) ++sbad;
    check(d.bits() == 512 && d.fields.size() == 16 && st.bits() == 128 && st.fields.size() == 4 && sbad == 0,
          "tf_fpga_desc_t (" + std::to_string(d.bits()) + " bits) / tf_fpga_status_t (" + std::to_string(st.bits()) +
              " bits) match TfFpgaDesc / TfFpgaStatus field for field");

    // a descriptor's byte image places each field at its declared bit position
    TfFpgaDesc x{};
    x.seq_id = 0x11223344u;
    x.op = kOpLmHeadQ6k;
    x.cols_K = 0xA5A5A5A5u;
    x.host_status_bus_addr = 0x0123456789ABCDEFull;
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&x);
    const auto field = [&](uint32_t bit, int nbytes) {
        uint64_t v = 0;
        for (int i = nbytes - 1; i >= 0; --i) v = v << 8 | b[bit / 8 + static_cast<uint32_t>(i)];
        return v;
    };
    check(field(desc_bit::kSeqId, 4) == 0x11223344u && field(desc_bit::kOp, 1) == kOpLmHeadQ6k && field(desc_bit::kColsK, 4) == 0xA5A5A5A5u &&
              field(desc_bit::kHostStatusBusAddr, 8) == 0x0123456789ABCDEFull,
          "descriptor byte image is little-endian at the frozen bit positions");
}

// ---- 2. synthetic edge cases ------------------------------------------------------------------
bool roundtrip(PackFmt f, const std::vector<uint8_t>& rows, size_t rb, int64_t K, int64_t R, uint64_t* words = nullptr) {
    std::vector<uint8_t> w;
    pack_rows(f, rows.data(), rb, K, R, w);
    if (w.size() % kDdrWordBytes) return false;
    if (f != PackFmt::BF16_FOR32 && w.size() / kDdrWordBytes != packed_words(f, K, R)) return false;
    if (f == PackFmt::BF16_FOR32 && w.size() / kDdrWordBytes != for32_words(reinterpret_cast<const uint16_t*>(rows.data()), rb / 2, K, R)) return false;
    std::vector<uint8_t> back(rows.size(), 0x5A);
    unpack_rows(f, w.data(), w.size() / kDdrWordBytes, K, R, back.data(), rb);
    if (words) *words = w.size() / kDdrWordBytes;
    return back == rows;
}

bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

void test_synthetic() {
    std::printf("[2] synthetic edge cases\n");
    std::mt19937_64 rng(20261207);
    const auto rnd = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& x : v) x = static_cast<uint8_t>(rng());
        return v;
    };
    bool ok = true;
    // PTQ1_0: every legal K, odd row counts (partial last bundle)
    for (int64_t K : {128, 256, 512, 1024, 2048, 4096, 8192})
        for (int64_t R : {1, 3, 4, 5, 16, 17, 63})
            ok = roundtrip(PackFmt::PTQ1_0, rnd(static_cast<size_t>(R * K / 128 * 28)), static_cast<size_t>(K / 128 * 28), K, R) && ok;
    ok = packed_words(PackFmt::PTQ1_0, 2048, 4) == 25 && packed_words(PackFmt::PTQ1_0, 512, 16) == 25 && ok;
    check(ok, "PTQ1_0: K = 128..8192, partial bundles; 4-row (K=2048) and 16-row (K=512) bundles = 25 words");
    ok = true;
    for (int64_t K : {256, 2048, 4096, 8192})
        for (int64_t R : {1, 2, 3, 7})
            ok = roundtrip(PackFmt::Q4_K, rnd(static_cast<size_t>(R * K / 256 * 144)), static_cast<size_t>(K / 256 * 144), K, R) && ok;
    check(ok && packed_words(PackFmt::Q4_K, 2048, 1) == 16, "Q4_K: 144 B block = 2 words, 0 pad");
    ok = true;
    for (int64_t K : {256, 1024, 2048, 4096})
        for (int64_t R : {1, 2, 3, 4, 5, 6, 128})
            ok = roundtrip(PackFmt::Q6_K, rnd(static_cast<size_t>(R * K / 256 * 210)), static_cast<size_t>(K / 256 * 210), K, R) && ok;
    check(ok && packed_words(PackFmt::Q6_K, 2048, 3) == 70 && packed_words(PackFmt::Q6_K, 4096, 3) == 140 &&
              packed_words(PackFmt::Q6_K, 2048, 4) == 140,
          "Q6_K: 3-row bundles (K=2048: 70 words, K=4096: 140 words, 0 pad), 1- and 2-row tails");
    ok = true;
    for (int64_t K : {1, 17, 18, 19, 36, 37, 2048, 8192}) {
        ok = roundtrip(PackFmt::F32, rnd(static_cast<size_t>(3 * K * 4)), static_cast<size_t>(K * 4), K, 3) && ok;
        ok = roundtrip(PackFmt::BF16_RAW, rnd(static_cast<size_t>(3 * K * 2)), static_cast<size_t>(K * 2), K, 3) && ok;
    }
    check(ok && packed_words(PackFmt::F32, 2048, 1) == 114 && packed_words(PackFmt::BF16_RAW, 8192, 1) == 228,
          "F32 (18 / word) and BF16_RAW (36 / word) with row-end pads");
    // FOR-32: random bf16 (width 8 blocks), constant exponent (width 0), every width 0..8,
    // zeros / denormals (exp 0) and Inf / NaN (exp 255) in one block
    ok = true;
    for (int64_t K : {32, 64, 256, 2048, 8192})
        for (int64_t R : {1, 2, 17, 18, 35})
            ok = roundtrip(PackFmt::BF16_FOR32, rnd(static_cast<size_t>(R * K * 2)), static_cast<size_t>(K * 2), K, R) && ok;
    std::vector<uint16_t> v(9 * 32);
    for (int k = 0; k <= 8; ++k)
        for (int i = 0; i < 32; ++i) {
            const int range = k ? (1 << k) - 1 : 0;
            const int e = 100 + (range ? (i * 37) % (range + 1) : 0);
            v[static_cast<size_t>(k * 32 + i)] = static_cast<uint16_t>((i & 1) << 15 | (std::min(e, 255) << 7) | (rng() & 0x7F));
        }
    v[8 * 32 + 1] = 0x0000;  // +0
    v[8 * 32 + 2] = 0x8001;  // -denormal
    v[8 * 32 + 3] = 0x7F80;  // +Inf
    v[8 * 32 + 4] = 0xFFC1;  // NaN
    For32Stats st;
    const uint64_t wds = for32_words(v.data(), 32, 32, 9, &st);
    std::vector<uint8_t> vb(v.size() * 2);
    std::memcpy(vb.data(), v.data(), vb.size());
    uint64_t wn = 0;
    ok = roundtrip(PackFmt::BF16_FOR32, vb, 64, 32, 9, &wn) && ok;
    bool widths = true;
    for (int k = 0; k <= 8; ++k) widths = widths && st.width_hist[k] == 1;
    check(ok && widths && wn == wds, "BF16_FOR32: random, widths 0..8 (one block each), +-0 / denormal / Inf / NaN, row directory");
    // corruption is rejected
    std::vector<uint8_t> w;
    const std::vector<uint8_t> src = rnd(2 * 2048);
    pack_rows(PackFmt::BF16_FOR32, src.data(), 2048 * 2, 2048, 1, w);  // one row of 2048 bf16
    std::vector<uint8_t> out(2 * 2048);
    std::vector<uint8_t> bad = w;
    bad.back() ^= 0x80;  // tail pad bit
    bool rej = throws([&] { unpack_rows(PackFmt::BF16_FOR32, bad.data(), bad.size() / 72, 2048, 1, out.data(), 4096); });
    bad = w;
    bad[4] ^= 1;  // directory sentinel
    rej = throws([&] { unpack_rows(PackFmt::BF16_FOR32, bad.data(), bad.size() / 72, 2048, 1, out.data(), 4096); }) && rej;
    bad = w;
    bad[72 + 1] |= 0x0F;  // width_k of block 0 -> 15
    rej = throws([&] { unpack_rows(PackFmt::BF16_FOR32, bad.data(), bad.size() / 72, 2048, 1, out.data(), 4096); }) && rej;
    std::vector<uint8_t> p;
    const std::vector<uint8_t> ps = rnd(4 * 448);
    pack_rows(PackFmt::PTQ1_0, ps.data(), 448, 2048, 4, p);
    p[1792] = 1;  // bundle pad
    std::vector<uint8_t> po(4 * 448);
    rej = throws([&] { unpack_rows(PackFmt::PTQ1_0, p.data(), 25, 2048, 4, po.data(), 448); }) && rej;
    rej = throws([&] { unpack_rows(PackFmt::Q4_K, p.data(), 25, 2048, 4, po.data(), 448); }) && rej;  // wrong word count
    rej = throws([] { check_geometry(PackFmt::PTQ1_0, 384); }) && throws([] { check_geometry(PackFmt::Q6_K, 128); }) && rej;
    check(rej, "corrupted pads / directory / width_k / word counts and illegal geometries are rejected");
}

// ---- 3. exhaustive real-GGUF round trips ------------------------------------------------------
void test_real(const Qwen4Weights& w, const DdrMap& m, ThreadPool& pool) {
    std::printf("[3] exhaustive real-GGUF pack -> unpack round trips\n");
    struct Job {
        const TensorView* t;
        PackFmt f;
    };
    std::vector<Job> jobs;
    for (const Region& r : m.regions) {
        if (r.kind != RegionKind::Trunk && r.kind != RegionKind::LmHead) continue;
        jobs.push_back({r.tensor, r.fmt});
        if (r.type == GgmlType::BF16) jobs.push_back({r.tensor, PackFmt::BF16_RAW});
    }
    for (const Region& r : m.host_only)
        if (r.type == GgmlType::Q4_K || r.type == GgmlType::Q6_K) jobs.push_back({r.tensor, r.type == GgmlType::Q4_K ? PackFmt::Q4_K : PackFmt::Q6_K});
    std::atomic<uint64_t> bytes[kNumPackFmts] = {}, bad{0}, words_total[kNumPackFmts] = {};
    pool.parallel_for(static_cast<int64_t>(jobs.size()), [&](int64_t b, int64_t e, int) {
        std::vector<uint8_t> words, back;
        for (int64_t i = b; i < e; ++i) {
            const Job& j = jobs[static_cast<size_t>(i)];
            const int64_t K = j.t->ne[0], M = j.t->n_dims >= 2 ? j.t->ne[1] : 1;
            const size_t rb = ggml_row_bytes(j.t->type, K);
            words.clear();
            pack_rows(j.f, j.t->as<uint8_t>(), rb, K, M, words);
            back.assign(rb * static_cast<size_t>(M), 0x5A);
            unpack_rows(j.f, words.data(), words.size() / kDdrWordBytes, K, M, back.data(), rb);
            uint64_t nb = 0;
            const uint8_t* s = j.t->as<uint8_t>();
            for (size_t k = 0; k < back.size(); ++k) nb += back[k] != s[k];
            bad += nb;
            bytes[static_cast<int>(j.f)] += back.size();
            words_total[static_cast<int>(j.f)] += words.size() / kDdrWordBytes;
        }
    });
    // every routed expert: slot layout (both channels) and plain PTQ1_0 bundles of gate / up / down
    pool.parallel_for(static_cast<int64_t>(cfg::N_LAYERS) * cfg::N_EXPERTS, [&](int64_t b, int64_t e, int) {
        std::vector<uint8_t> words, g(kExpGuBytes), u(kExpGuBytes), d(kExpDnBytes), back;
        for (int64_t i = b; i < e; ++i) {
            const LayerWeights& lw = w.layers[static_cast<size_t>(i / cfg::N_EXPERTS)];
            const size_t ex = static_cast<size_t>(i % cfg::N_EXPERTS);
            const uint8_t* sg = lw.ffn_gate_exps->as<uint8_t>() + ex * kExpGuBytes;
            const uint8_t* su = lw.ffn_up_exps->as<uint8_t>() + ex * kExpGuBytes;
            const uint8_t* sd = lw.ffn_down_exps->as<uint8_t>() + ex * kExpDnBytes;
            std::memset(g.data(), 0x5A, g.size());
            std::memset(u.data(), 0x5A, u.size());
            std::memset(d.data(), 0x5A, d.size());
            for (int ch = 0; ch < 2; ++ch) {
                words.clear();
                pack_expert(sg, su, sd, ch, words);
                unpack_expert(words.data(), ch, g.data(), u.data(), d.data());
            }
            uint64_t nb = 0;
            for (size_t k = 0; k < kExpGuBytes; ++k) nb += (g[k] != sg[k]) + (u[k] != su[k]);
            for (size_t k = 0; k < kExpDnBytes; ++k) nb += d[k] != sd[k];
            const struct {
                const uint8_t* s;
                int64_t K, M;
            } mats[3] = {{sg, 2048, 512}, {su, 2048, 512}, {sd, 512, 2048}};
            for (const auto& mt : mats) {
                const size_t rb = ggml_row_bytes(GgmlType::PTQ1_0, mt.K);
                words.clear();
                pack_rows(PackFmt::PTQ1_0, mt.s, rb, mt.K, mt.M, words);
                back.assign(rb * static_cast<size_t>(mt.M), 0x5A);
                unpack_rows(PackFmt::PTQ1_0, words.data(), words.size() / kDdrWordBytes, mt.K, mt.M, back.data(), rb);
                for (size_t k = 0; k < back.size(); ++k) nb += back[k] != mt.s[k];
            }
            bad += nb;
            bytes[static_cast<int>(PackFmt::PTQ1_0)] += 2 * (2 * kExpGuBytes + kExpDnBytes);
            words_total[static_cast<int>(PackFmt::PTQ1_0)] += 2 * 2 * kExpSlotWordsPerCh;
        }
    });
    uint64_t total = 0;
    for (int f = 0; f < kNumPackFmts; ++f) {
        total += bytes[f];
        std::printf("    %-10s %10.2f MiB source -> %10.2f MiB packed (%.4f)\n", pack_fmt_name(static_cast<PackFmt>(f)), bytes[f] / 1048576.0,
                    static_cast<double>(words_total[f]) * kDdrWordBytes / 1048576.0,
                    bytes[f] ? static_cast<double>(words_total[f]) * kDdrWordBytes / static_cast<double>(bytes[f]) : 0.0);
    }
    check(bad == 0 && total > 0, "all 6 formats: " + std::to_string(total) + " real GGUF bytes, " + std::to_string(bad.load()) + " bit mismatches");
}

// ---- 4. DDR4 map ------------------------------------------------------------------------------
void test_map(const DdrMap& m, const HotnessData& hot, const fs::path& json_path) {
    std::printf("[4] DDR4 map\n");
    check(verify_ddr_map(m).empty(), "map invariants (bounds, burst alignment, reservations, slot/resident tables): " +
                                         (verify_ddr_map(m).empty() ? std::string("ok") : verify_ddr_map(m)));
    // explicit pairwise interval overlap check over every region and every expert slot
    std::vector<std::pair<uint64_t, uint64_t>> iv;
    for (const Region& r : m.regions)
        if (r.kind != RegionKind::Experts) iv.push_back({r.word_addr, uint64_t{r.word_addr} + r.reserved});
    for (uint32_t s = 0; s < m.n_slots; ++s) iv.push_back({m.expert_base + uint64_t{s} * kExpSlotWordsPerCh, m.expert_base + uint64_t{s + 1} * kExpSlotWordsPerCh});
    std::sort(iv.begin(), iv.end());
    int overlaps = 0;
    for (size_t i = 1; i < iv.size(); ++i) overlaps += iv[i].first < iv[i - 1].second;
    check(overlaps == 0, std::to_string(iv.size()) + " regions / slots, " + std::to_string(overlaps) + " overlaps");
    check(m.used_words[0] <= kDdrWordsPerCh && m.used_words[1] <= kDdrWordsPerCh && iv.back().second <= kDdrWordsPerCh,
          "Ch0 " + std::to_string(m.used_words[0]) + " / Ch1 " + std::to_string(m.used_words[1]) + " words used <= 33,554,432");
    std::printf("    utilization: Ch0 %.4f%% (payload %.4f%%), Ch1 %.4f%% (payload %.4f%%) of %u words\n", 100.0 * m.used_words[0] / kDdrWordsPerCh,
                100.0 * static_cast<double>(m.payload_words[0]) / kDdrWordsPerCh, 100.0 * m.used_words[1] / kDdrWordsPerCh,
                100.0 * static_cast<double>(m.payload_words[1]) / kDdrWordsPerCh, kDdrWordsPerCh);
    const double hp = hit_rate(m.resident, hot.prefill), hd = hit_rate(m.resident, hot.decode), ht = hit_rate(m.resident, hot.total);
    std::printf("    hot experts: %u / 10240 (%.4f%%), hit rate prefill %.6f decode %.6f total %.6f\n", m.n_slots, 100.0 * m.n_slots / 10240.0, hp, hd, ht);
    std::printf("    FOR-32: %.2f MiB BF16 -> %.2f MiB (ratio %.6f)\n", m.bf16_src_bytes / 1048576.0, m.bf16_packed_bytes / 1048576.0,
                static_cast<double>(m.bf16_packed_bytes) / static_cast<double>(m.bf16_src_bytes));
    check(m.n_slots >= 5600 && hd >= 0.89 && ht >= 0.92, "hot-expert residency >= 5600 slots with >= 0.89 decode / 0.92 total hit rate");
    // the reference 55% budget cross-check reproduces the M2b report
    if (hot.ref_global55_experts) {
        std::vector<LE> r = rank_experts(hot.total, &hot.decode);
        r.resize(hot.ref_global55_experts);
        std::vector<std::array<int32_t, cfg::N_EXPERTS>> res(cfg::N_LAYERS);
        for (auto& row : res) row.fill(-1);
        for (const LE& x : r) res[static_cast<size_t>(x.layer)][static_cast<size_t>(x.expert)] = 0;
        check(std::fabs(hit_rate(res, hot.total) - hot.ref_global55_coverage_total) < 5e-9,
              "ranking reproduces hotness budget_55.global_nonuniform coverage (" + std::to_string(hot.ref_global55_coverage_total) + ")");
    }
    check(m.bf16_packed_bytes < m.bf16_src_bytes * 3 / 4, "FOR-32 saves > 25% of the FPGA BF16 bytes (directories and pads included)");
    if (fs::exists(json_path)) {
        const json::Value j = json::parse_file(json_path);
        char h[32];
        std::snprintf(h, sizeof(h), "0x%016llX", static_cast<unsigned long long>(m.hash));
        check(j.get("map_hash") && j.get("map_hash")->str() == h, "runs/fpga-golden/ddr4_map.json has the same map hash " + std::string(h));
    } else {
        check(false, json_path.string() + " exists (run fpga_pack_weights)");
    }
}

// ---- 5. golden replay --------------------------------------------------------------------------
std::vector<uint8_t> read_hex_lines(const fs::path& p, size_t line_bytes) {
    const std::vector<uint8_t> t = read_bin(p);
    std::vector<uint8_t> out;
    size_t i = 0;
    const auto nib = [](uint8_t c) { return c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10; };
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

PackFmt fmt_from(const std::string& s) {
    for (int f = 0; f < kNumPackFmts; ++f)
        if (s == pack_fmt_name(static_cast<PackFmt>(f))) return static_cast<PackFmt>(f);
    throw std::runtime_error("unknown fmt " + s);
}

void test_golden(const Qwen4Weights& w, const DdrMap& m, const fs::path& dir) {
    std::printf("[5] golden vectors: replay from packed Ch0 / Ch1 words\n");
    const fs::path mp = dir / "vectors" / "manifest.json";
    if (!fs::exists(mp)) {
        check(false, mp.string() + " exists (run fpga_export_golden)");
        return;
    }
    const json::Value man = json::parse_file(mp);
    char h[32];
    std::snprintf(h, sizeof(h), "0x%016llX", static_cast<unsigned long long>(m.hash));
    check(man.get("map_hash")->str() == h, "manifest built from the same DDR4 map");
    check(std::get<bool>(man.get("oracle_decode_0")->get("pass")->v), "export run: 50/50 engine == oracle decode_0 logits / ffn_moe_out-0");
    bool moe = true;
    for (const json::Value& x : man.get("moe_layer0")->arr()) moe = moe && std::get<bool>(x.get("bit_exact")->v);
    check(moe, "export run: layer-0 MoE expert chain + weighted sum == engine ffn_moe_out-0 (B = 1, 4, 16)");
    int n = 0, bad = 0, bad_exact = 0, bad_map = 0;
    std::map<std::string, int> per_fmt;
    for (const json::Value& v : man.get("vectors")->arr()) {
        ++n;
        const std::string set = v.get("set")->str(), prefix = v.get("prefix")->str(), fmts = v.get("fmt")->str();
        const bool full = set == "full", topk = std::get<bool>(v.get("topk")->v), ffn = std::get<bool>(v.get("fused_ffn")->v);
        const int B = static_cast<int>(v.get("B")->num()), n_total = static_cast<int>(v.get("n_total")->num()), t_off = static_cast<int>(v.get("t_off")->num());
        const int64_t K = static_cast<int64_t>(v.get("K")->num()), R = static_cast<int64_t>(v.get("rows_per_ch")->num());
        const int64_t M_full = static_cast<int64_t>(v.get("M_full")->num());
        const PackFmt f = fmt_from(fmts);
        const GgmlType type = pack_fmt_ggml_type(f);
        const fs::path vd = dir / "vectors" / set;
        std::vector<uint8_t> ch[2], desc_b, act, out_ref, out_exact;
        for (int c = 0; c < 2; ++c) {
            const fs::path p = vd / v.get("weights")->arr()[static_cast<size_t>(c)].str();
            ch[c] = full ? read_bin(p) : read_words_hex(p);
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
        std::memcpy(&d, desc_b.data(), sizeof(d));
        act.resize(static_cast<size_t>(B) * act_row_bytes(static_cast<ActFmt>(d.act_fmt), ffn ? cfg::N_EMBD : K));  // drop hex line pad
        bool ok = d.batch_B == B && d.cols_K == K && d.rows_per_ch == R && d.ch0_word_count * size_t{kDdrWordBytes} == ch[0].size() &&
                  d.ch1_word_count * size_t{kDdrWordBytes} == ch[1].size() && d.op == (topk ? kOpLmHeadQ6k : pack_fmt_op(f));
        // M3 replay from the packed words
        std::vector<float> o;
        if (f == PackFmt::PTQ1_0 && ((d.flags & kFlSlotLayout) || ffn)) {
            std::vector<uint8_t> g(kExpGuBytes, 0), u(kExpGuBytes, 0), dn(kExpDnBytes, 0);
            const int proj = (d.flags & kFlProjMask) >> kFlProjShift;
            for (int c = 0; c < 2; ++c) {
                std::vector<uint8_t> slot(size_t{kExpSlotWordsPerCh} * kDdrWordBytes, 0);
                const size_t off = !ffn && proj == kProjDown ? size_t{kExpGuWordsPerCh} * kDdrWordBytes : 0;
                std::memcpy(slot.data() + off, ch[c].data(), ch[c].size());
                unpack_expert(slot.data(), c, g.data(), u.data(), dn.data());
            }
            o.resize(static_cast<size_t>(B) * static_cast<size_t>(2 * R));
            if (ffn) {
                std::vector<float> x(static_cast<size_t>(B) * cfg::N_EMBD);
                std::memcpy(x.data(), act.data(), x.size() * 4);
                ref_expert_ffn(g.data(), u.data(), dn.data(), x.data(), B, o.data());
            } else {
                const uint8_t* mat = proj == kProjGate ? g.data() : proj == kProjUp ? u.data() : dn.data();
                ref_matmul(GgmlType::PTQ1_0, mat, ggml_row_bytes(GgmlType::PTQ1_0, K), K, 2 * R, 2 * R, act.data(), B, B, 0, o.data());
            }
        } else {
            const size_t rb = ggml_row_bytes(type, K);
            std::vector<float> logits(static_cast<size_t>(B) * static_cast<size_t>(2 * R));
            for (int c = 0; c < 2; ++c) {
                std::vector<uint8_t> rows(rb * static_cast<size_t>(R));
                unpack_rows(f, ch[c].data(), ch[c].size() / kDdrWordBytes, K, R, rows.data(), rb);
                std::vector<float> y(static_cast<size_t>(B) * static_cast<size_t>(R));
                ref_matmul(type, rows.data(), rb, K, R, M_full, act.data(), B, n_total, t_off, y.data());
                for (int t = 0; t < B; ++t)
                    std::memcpy(logits.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * R) + static_cast<size_t>(c * R),
                                y.data() + static_cast<size_t>(t) * static_cast<size_t>(R), static_cast<size_t>(R) * 4);
            }
            if (topk) {
                std::vector<uint8_t> pairs(static_cast<size_t>(B) * d.aux16 * 8);
                for (int t = 0; t < B; ++t)
                    topk_pairs(logits.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * R), 2 * R, d.aux16, d.aux32,
                               pairs.data() + static_cast<size_t>(t) * d.aux16 * 8);
                o.resize(pairs.size() / 4);
                std::memcpy(o.data(), pairs.data(), pairs.size());
            } else {
                o = std::move(logits);
            }
            // full trunk vectors are exactly the map's region words at the map's address
            if (full) {
                const std::string tensor = v.get("tensor")->str();
                for (const Region& r : m.regions)
                    if (r.name == tensor && r.fmt == f) {
                        for (int c = 0; c < 2; ++c) {
                            std::vector<uint8_t> pw;
                            pack_region(r, c, pw);
                            if (pw != ch[c] || (c ? d.ch1_word_addr : d.ch0_word_addr) != r.word_addr) ++bad_map;
                        }
                    }
            }
        }
        if (full && f == PackFmt::PTQ1_0) {  // full expert vectors sit at their real slot address
            const int layer = static_cast<int>(v.get("layer")->num()), ex = static_cast<int>(v.get("expert")->num());
            const int32_t slot = m.resident[static_cast<size_t>(layer)][static_cast<size_t>(ex)];
            const uint32_t base = m.expert_base + static_cast<uint32_t>(slot) * kExpSlotWordsPerCh;
            const int proj = (d.flags & kFlProjMask) >> kFlProjShift;
            if (slot < 0 || d.ch0_word_addr != base + (!ffn && proj == kProjDown ? kExpGuWordsPerCh : 0)) ++bad_map;
        }
        ok = ok && o.size() * 4 == out_ref.size() && std::memcmp(o.data(), out_ref.data(), out_ref.size()) == 0;
        if (!ok) {
            ++bad;
            std::printf("    MISMATCH %s/%s\n", set.c_str(), prefix.c_str());
        }
        // DSP-exact outputs within tolerance (compare as floats; Top-K: values only)
        const double tol = v.get("dsp_tol_rel_l2")->num();
        double num = 0, den = 0;
        const size_t ne = out_ref.size() / 4;
        for (size_t i = 0; i < ne; ++i) {
            if (topk && (i & 1)) continue;
            float a, b;
            std::memcpy(&a, out_exact.data() + 4 * i, 4);
            std::memcpy(&b, out_ref.data() + 4 * i, 4);
            num += (static_cast<double>(a) - b) * (static_cast<double>(a) - b);
            den += static_cast<double>(b) * b;
        }
        if (std::sqrt(num / std::max(den, 1e-300)) > tol) ++bad_exact;
        per_fmt[fmts + (topk ? "+lm_head" : "")]++;
    }
    std::string inv;
    for (const auto& [k, c] : per_fmt) inv += k + ":" + std::to_string(c) + " ";
    std::printf("    inventory: %s\n", inv.c_str());
    check(n > 0 && bad == 0, std::to_string(n) + " vectors (B = 1 / 4 / 16, full + compact) replayed from packed words == M3 out_ref (rel L2 == 0.0)");
    check(bad_map == 0, "full vectors use the frozen map's words and word addresses");
    check(bad_exact == 0, "DSP-exact model within tolerance (1e-3 quantized, 1e-4 BF16 / F32) on every vector");
}

}  // namespace

int main(int argc, char** argv) {
    fs::path model = TRITFABRIC_MODEL_GGUF, golden = TRITFABRIC_GOLDEN_DIR, sv = TRITFABRIC_SV_PKG;
    fs::path hotp = fs::path(TRITFABRIC_ORACLE_ROOT) / "hotness_3domain.json";
    int threads = 6;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 < argc && a == "--model") model = argv[++i];
        else if (i + 1 < argc && a == "--golden") golden = argv[++i];
        else if (i + 1 < argc && a == "--hotness") hotp = argv[++i];
        else if (i + 1 < argc && a == "--sv") sv = argv[++i];
        else if (i + 1 < argc && a == "--threads") threads = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: test_fpga_packer [--model GGUF] [--golden DIR] [--hotness JSON] [--sv PKG] [--threads N]\n");
            return 2;
        }
    }
    try {
        test_abi(sv);
        test_synthetic();
        GgufFile gguf(model);
        const Qwen4Weights w = bind_qwen4_weights(gguf);
        const HotnessData hot = load_hotness(hotp);
        const DdrMap m = plan_ddr_map(w, hot);
        ThreadPoolOptions tpo;
        tpo.n_threads = threads;
        ThreadPool pool(tpo);
        test_real(w, m, pool);
        test_map(m, hot, golden / "ddr4_map.json");
        test_golden(w, m, golden);
    } catch (const std::exception& e) {
        std::printf("  [FAIL] exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("test_fpga_packer: %s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
