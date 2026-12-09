// TritFabric — WP-2.1 frozen host <-> FPGA 1768 ABI (BAR0 registers, 64-byte descriptor,
// 16-byte TXS completion record, 72-byte DDR4 word geometry).
//
// Normative specification: fpga/spec/ddr4_map_and_abi.md. The SystemVerilog mirror is
// fpga/rtl/tf_abi_pkg.sv; both files must change together (ABI version below), and every
// constant here has the same name (kCamelCase -> TF_UPPER_SNAKE) and value there.
//
// Byte order: every multi-byte field is little-endian. A descriptor is 64 bytes = 512 bits =
// two 256-bit Avalon-MM beats (beat 0 = bytes 0..31, beat 1 = bytes 32..63); byte i of the
// descriptor is bits [8i+7 : 8i] of the 512-bit vector. A DDR4 word is 72 bytes = 576 bits;
// byte i of a word is bits [8i+7 : 8i] of the EMIF user data bus (ECC off, all 72 bits data).
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tritfabric::fpga {

// ---- ABI identity -------------------------------------------------------------------------------
inline constexpr uint32_t kAbiVersion = 0x0001'0000u;   // major 1, minor 0 (BAR0 VERSION)
inline constexpr uint32_t kShellId    = 0x5446'0100u;   // "TF\x01\x00" read as LE u32 bytes 00 01 46 54
inline constexpr uint32_t kPcieId     = 0x5043'4945u;   // "PCIE"; Lab KMDF driver 1.1.0.0 checks BAR0 + 0x40
inline constexpr uint32_t kCapDdr4    = 1u << 0;        // Lab contract CAPS bits
inline constexpr uint32_t kCapI2c     = 1u << 1;
inline constexpr uint32_t kCapPr      = 1u << 2;
inline constexpr uint32_t kCapFlash   = 1u << 3;
inline constexpr uint32_t kCapDma     = 1u << 4;
inline constexpr uint32_t kCaps       = kCapDdr4 | kCapDma;  // 0x00000011
inline constexpr uint32_t kCaps2      = 0u;
inline constexpr uint16_t kPcieVendorId = 0x1172;
inline constexpr uint16_t kPcieDeviceId = 0xE003;

// ---- BAR0 register map (64 KiB BAR, 32-bit registers, byte offsets) ------------------------------
namespace reg {
inline constexpr uint32_t kShellId     = 0x000;  // RO  kShellId
inline constexpr uint32_t kCaps        = 0x004;  // RO  kCaps
inline constexpr uint32_t kCaps2       = 0x008;  // RO  0 (reserved)
inline constexpr uint32_t kPortIndex   = 0x00C;  // RO  PCIe hard IP serving this BAR (0 = PCIe #1)
inline constexpr uint32_t kScratch     = 0x010;  // RW  scratch (bring-up / link check)
inline constexpr uint32_t kCounter     = 0x030;  // RO  core-clock cycle counter [31:0]
inline constexpr uint32_t kId          = 0x040;  // RO  kPcieId (driver contract)
inline constexpr uint32_t kTemp        = 0x050;  // RO  die temperature sensor (Lab 03 encoding)
inline constexpr uint32_t kVersion     = 0x060;  // RO  kAbiVersion
inline constexpr uint32_t kClkHz       = 0x064;  // RO  matrix-core clock in Hz
inline constexpr uint32_t kActBufBytes = 0x068;  // RO  on-chip activation buffer bytes
inline constexpr uint32_t kChunkShift  = 0x06C;  // RO  22 (4 MiB host chunks)
inline constexpr uint32_t kChunkCount  = 0x070;  // RO  64
inline constexpr uint32_t kTimeLo      = 0x074;  // RO  64-bit core-cycle time; LO read latches HI
inline constexpr uint32_t kTimeHi      = 0x078;  // RO  latched HI
inline constexpr uint32_t kDoorbell    = 0x080;  // WO  [15:0] new ring tail, [31:28] command (DbCmd)
inline constexpr uint32_t kStatus      = 0x084;  // RO  StatusBits
inline constexpr uint32_t kErrFlags    = 0x088;  // RW1C sticky union of every ErrFlag seen
inline constexpr uint32_t kErrSeq      = 0x08C;  // RO  seq_id of the first failing descriptor
inline constexpr uint32_t kRingBaseLo  = 0x090;  // RW  descriptor ring bus address [31:0] (4 KiB aligned)
inline constexpr uint32_t kRingBaseHi  = 0x094;  // RW  descriptor ring bus address [63:32]
inline constexpr uint32_t kRingSizeLog2= 0x098;  // RW  log2(entries), 4..12 (16..4096 descriptors)
inline constexpr uint32_t kRingCtrl    = 0x09C;  // RW  [0] enable, [1] head write-back enable
inline constexpr uint32_t kRingHead    = 0x0A0;  // RO  consumer index (next descriptor to fetch)
inline constexpr uint32_t kRingTail    = 0x0A4;  // RO  producer index (last doorbell value)
inline constexpr uint32_t kHeadWbLo    = 0x0A8;  // RW  host bus address of the head write-back u32 [31:0]
inline constexpr uint32_t kHeadWbHi    = 0x0AC;  // RW  [63:32]
inline constexpr uint32_t kDescDone    = 0x0B0;  // RO  descriptors completed since reset (wraps)
inline constexpr uint32_t kBusyCycles  = 0x0B4;  // RO  core cycles with a descriptor in flight [31:0]
inline constexpr uint32_t kDdrRdCh0    = 0x0B8;  // RO  DDR words read on Ch0 [31:0] (perf)
inline constexpr uint32_t kDdrRdCh1    = 0x0BC;  // RO  DDR words read on Ch1 [31:0] (perf)
inline constexpr uint32_t kDdrStatus   = 0x200;  // RO  DdrStatusBits
inline constexpr uint32_t kDdrQuiesce  = 0x204;  // RW  [0] quiesce request (drain + block new DDR ops); [1] ack (RO)
inline constexpr uint32_t kDdrInfo     = 0x21C;  // RO  Lab 05 DDR_INFO (0x08551948)
inline constexpr uint32_t kDdrWordsCh  = 0x240;  // RO  kDdrWordsPerCh
inline constexpr uint32_t kDdrWordBytes= 0x244;  // RO  72
inline constexpr uint32_t kDdrClkHz    = 0x248;  // RO  EMIF user clock (266,666,667)
inline constexpr uint32_t kMapHashLo   = 0x250;  // RW  FNV-1a-64 of the loaded DDR map (host bookkeeping)
inline constexpr uint32_t kMapHashHi   = 0x254;  // RW
inline constexpr uint32_t kChunkTable  = 0x1000; // WO  entry i at +8i: LO (+0) then HI (+4, commits), i < 64
inline constexpr uint32_t kChunkTableEntries = 64;
inline constexpr uint32_t kBar0Bytes   = 0x10000;
}  // namespace reg

// DOORBELL [31:28] command; [15:0] is the new tail for kDbTail.
enum DbCmd : uint32_t {
    kDbTail  = 0x0u,  // publish descriptors up to (not including) tail
    kDbReset = 0x1u,  // head = tail = 0, clear sticky errors, drop queued descriptors (idle only)
    kDbAbort = 0x2u,  // finish the in-flight descriptor, then fail the rest with kErrAborted
};
inline constexpr uint32_t kDbCmdShift = 28;
inline constexpr uint32_t doorbell_value(DbCmd cmd, uint32_t tail) {
    return (static_cast<uint32_t>(cmd) << kDbCmdShift) | (tail & 0xFFFFu);
}

// STATUS (BAR0 0x084) bits.
enum StatusBits : uint32_t {
    kStRingEnabled = 1u << 0,
    kStBusy        = 1u << 1,
    kStIdle        = 1u << 2,  // head == tail and no descriptor in flight
    kStError       = 1u << 3,  // ERR_FLAGS != 0
    kStDdrReady    = 1u << 4,  // both EMIF channels calibrated
    kStQuiesced    = 1u << 5,
};

// DDR_STATUS (BAR0 0x200) bits (Lab 05 shell_regs compatible in [3:0]).
enum DdrStatusBits : uint32_t {
    kDdrCh0CalPass = 1u << 0,
    kDdrCh1CalPass = 1u << 1,
    kDdrCh0CalFail = 1u << 2,
    kDdrCh1CalFail = 1u << 3,
    kDdrEccOff     = 1u << 8,  // 72-bit raw data path (always 1 in this ABI)
};

// ---- Host DMA chunks (Lab driver 1.1 PCIE_DMA_CHUNK) ---------------------------------------------
inline constexpr uint32_t kChunkShiftBits = 22;
inline constexpr uint64_t kChunkBytes     = 1ull << kChunkShiftBits;  // 4 MiB
inline constexpr uint32_t kChunkCountMax  = 64;                       // 256 MiB pinned
// A descriptor bus address with bit 63 set is a host-window offset translated through the chunk
// table: entry (off >> 22) mod 64, address = table[entry] + (off & (4 MiB - 1)).
inline constexpr uint64_t kHostWindowBit = 1ull << 63;

// ---- DDR4 geometry (2 x 72-bit raw channels, ECC off) --------------------------------------------
inline constexpr uint32_t kDdrChannels    = 2;      // Ch0 = top, Ch1 = bottom
inline constexpr uint32_t kDdrWordBytes   = 72;     // 576-bit EMIF user word
inline constexpr uint32_t kDdrWordBits    = 576;
inline constexpr uint32_t kDdrAddrBits    = 25;
inline constexpr uint32_t kDdrWordsPerCh  = 1u << kDdrAddrBits;  // 33,554,432
inline constexpr uint64_t kDdrBytesPerCh  = uint64_t{kDdrWordsPerCh} * kDdrWordBytes;  // 2,415,919,104 (2,304 MiB)
inline constexpr uint64_t kDdrBytesTotal  = kDdrBytesPerCh * kDdrChannels;              // 4,831,838,208 (4.50 GiB)
inline constexpr uint32_t kDdrUserClkHz   = 266'666'667;
inline constexpr uint32_t kDdrInfoValue   = 0x0855'1948u;
inline constexpr uint32_t kDdrBurstWords  = 8;      // region alignment in the frozen map
static_assert(kDdrBytesPerCh == 2304ull * 1024 * 1024);
static_assert(kDdrWordBits == 8 * kDdrWordBytes);

// ---- Descriptor ---------------------------------------------------------------------------------
enum Op : uint8_t {
    kOpNop          = 0x00,  // completes immediately (status write only): ring / fence test
    kOpDmaH2dDdr    = 0x01,  // host -> DDR: ch0_word_count words to Ch0 then ch1_word_count words to Ch1
    kOpDmaD2hDdr    = 0x02,  // DDR -> host: same packing, into host_out
    kOpGemmPtq1     = 0x10,  // routed expert (PTQ1_0): single projection or fused FFN (kFlFusedFfn)
    kOpGemmQ4k      = 0x11,
    kOpGemmQ6k      = 0x12,  // 3-row bundles
    kOpGemmBf16For32= 0x13,  // lossless FOR-32 BF16 (row directory + bit stream)
    kOpGemmBf16Raw  = 0x14,  // 36 BF16 per word, rows word-aligned (bring-up fallback)
    kOpGemmF32      = 0x15,  // router (18 FP32 per word, rows word-aligned)
    kOpLmHeadQ6k    = 0x16,  // lm_head slice, optional Top-K filter (kFlTopK)
};

// Activation wire format (descriptor byte 5). Rows are packed back to back (no stride), B rows.
enum ActFmt : uint8_t {
    kActF32  = 0,  // K x f32
    kActQ8_0 = 1,  // K/32 x ggml block_q8_0 (34 B)   — PTQ1_0 (M3 quantize_row_q8_0)
    kActQ8_K = 2,  // K/256 x ggml block_q8_K (292 B) — Q4_K / Q6_K (M3 quantize_row_q8_K)
    kActBf16 = 3,  // K x bf16 (M3 convert_row_bf16, round-to-nearest-even) — BF16 formats
};

// Descriptor flags (u16, descriptor bytes 6..7).
enum Flags : uint16_t {
    kFlFwhtIn      = 1u << 0,   // PTQ1: FWHT-512 + Q8_0 the f32 input on chip (act_fmt = F32)
    kFlFusedFfn    = 1u << 1,   // PTQ1: gate + up + SwiGLU + FWHT-512 + Q8_0 + down in one op
    kFlProjMask    = 3u << 2,   // PTQ1 single projection [3:2]: 0 gate, 1 up, 2 down (PtqProj)
    kFlTopK        = 1u << 4,   // LM_HEAD: return Top-aux16 (value, index) pairs per token
    kFlSlotLayout  = 1u << 5,   // PTQ1: addresses point into a 4800-word expert slot (G/U interleaved + D);
                                //       clear = plain contiguous PTQ1_0 bundles of rows_per_ch x cols_K
    kFlFor32Dir    = 1u << 6,   // FOR-32 region starts with the row directory (always set in v1)
    kFlNoStatus    = 1u << 14,  // do not write the completion record (chained descriptors)
    kFlFence       = 1u << 15,  // start only after every earlier descriptor completed
};
inline constexpr uint32_t kFlProjShift = 2;
enum PtqProj : uint16_t { kProjGate = 0, kProjUp = 1, kProjDown = 2 };

// 64-byte descriptor. Field semantics per op: fpga/spec/ddr4_map_and_abi.md section 3.
struct TfFpgaDesc {
    uint32_t seq_id;               // 0x00 echoed in the completion record
    uint8_t  op;                   // 0x04 Op
    uint8_t  act_fmt;              // 0x05 ActFmt
    uint16_t flags;                // 0x06 Flags
    uint16_t batch_B;              // 0x08 tokens, 1..64
    uint16_t aux16;                // 0x0A PTQ1: expert id (layer << 8 | expert, informational); LM_HEAD: top-K (<= 32)
    uint32_t rows_per_ch;          // 0x0C output rows streamed from EACH channel (M_dev / 2)
    uint32_t cols_K;               // 0x10 inner dimension K
    uint32_t ch0_word_addr;        // 0x14 [24:0] first Ch0 word
    uint32_t ch1_word_addr;        // 0x18 [24:0] first Ch1 word
    uint32_t ch0_word_count;       // 0x1C words read (GEMM / D2H) or written (H2D) on Ch0
    uint32_t ch1_word_count;       // 0x20
    uint32_t aux32;                // 0x24 GEMM: output row stride in bytes (0 = packed); LM_HEAD: vocab index of row 0
    uint64_t host_act_bus_addr;    // 0x28 activations (GEMM) / source (H2D)
    uint64_t host_out_bus_addr;    // 0x30 outputs (GEMM) / destination (D2H)
    uint64_t host_status_bus_addr; // 0x38 16-byte TfFpgaStatus (16-byte aligned)
};
static_assert(sizeof(TfFpgaDesc) == 64);
static_assert(std::is_trivially_copyable_v<TfFpgaDesc> && std::is_standard_layout_v<TfFpgaDesc>);
static_assert(offsetof(TfFpgaDesc, seq_id) == 0x00 && offsetof(TfFpgaDesc, op) == 0x04 &&
              offsetof(TfFpgaDesc, act_fmt) == 0x05 && offsetof(TfFpgaDesc, flags) == 0x06 &&
              offsetof(TfFpgaDesc, batch_B) == 0x08 && offsetof(TfFpgaDesc, aux16) == 0x0A &&
              offsetof(TfFpgaDesc, rows_per_ch) == 0x0C && offsetof(TfFpgaDesc, cols_K) == 0x10 &&
              offsetof(TfFpgaDesc, ch0_word_addr) == 0x14 && offsetof(TfFpgaDesc, ch1_word_addr) == 0x18 &&
              offsetof(TfFpgaDesc, ch0_word_count) == 0x1C && offsetof(TfFpgaDesc, ch1_word_count) == 0x20 &&
              offsetof(TfFpgaDesc, aux32) == 0x24 && offsetof(TfFpgaDesc, host_act_bus_addr) == 0x28 &&
              offsetof(TfFpgaDesc, host_out_bus_addr) == 0x30 && offsetof(TfFpgaDesc, host_status_bus_addr) == 0x38);

// Bit positions of each field in the 512-bit descriptor vector (LSB of the field).
namespace desc_bit {
inline constexpr uint32_t kSeqId = 0, kOp = 32, kActFmt = 40, kFlags = 48, kBatchB = 64, kAux16 = 80,
                          kRowsPerCh = 96, kColsK = 128, kCh0WordAddr = 160, kCh1WordAddr = 192,
                          kCh0WordCount = 224, kCh1WordCount = 256, kAux32 = 288, kHostActBusAddr = 320,
                          kHostOutBusAddr = 384, kHostStatusBusAddr = 448;
static_assert(kSeqId == 8 * offsetof(TfFpgaDesc, seq_id) && kAux16 == 8 * offsetof(TfFpgaDesc, aux16) &&
              kCh1WordCount == 8 * offsetof(TfFpgaDesc, ch1_word_count) &&
              kHostStatusBusAddr == 8 * offsetof(TfFpgaDesc, host_status_bus_addr));
}  // namespace desc_bit

inline constexpr uint32_t kDescBytes      = 64;
inline constexpr uint32_t kDescBeatBytes  = 32;   // 256-bit Avalon-MM beat
inline constexpr uint32_t kMaxBatch       = 64;
inline constexpr uint32_t kMaxTopK        = 32;
inline constexpr uint32_t kRingSizeLog2Min = 4;
inline constexpr uint32_t kRingSizeLog2Max = 12;

// ---- tf_matrix_core v1 shape limits (fpga/rtl/core/tf_matrix_core.sv, S_DEC2..S_DEC4) ----------
// A descriptor that violates them completes with ERR_BAD_SHAPE; the host splits batches / rows.
inline constexpr uint32_t kCoreActDepth      = 512;    // ACT_DEPTH: activation lines per bank (NT * lpt)
inline constexpr uint32_t kCoreFusedActDepth = 256;    // fused FFN: x in lines [0, 256), h in [256, 512)
inline constexpr uint32_t kCoreOutWordsCh    = 32768;  // OUT_WORDS_CH: result words / channel (non-Top-K B * R)
inline constexpr uint32_t kCoreFusedRowStride = 1024;  // fused FFN result-RAM token stride (B * 1024)

// Activation lines per token (lpt, S_DEC2): BF16_RAW ceil(K/72), FOR-32 ceil(K/64), F32 ceil(K/36),
// Q8_0 / Q8_K / on-chip FWHT (PTQ1, Q4_K, Q6_K) K/128.
inline constexpr uint32_t core_lines_per_token(uint8_t op, uint32_t K) {
    return op == kOpGemmBf16Raw ? (K + 71) / 72 : op == kOpGemmBf16For32 ? (K + 63) / 64 : op == kOpGemmF32 ? (K + 35) / 36 : K >> 7;
}

// Largest batch_B (<= kMaxBatch) the core accepts for this shape: NT = ceil(B/4) tiles with
// NT * lpt <= ACT_DEPTH (fused 256), and B * rows_per_ch <= OUT_WORDS_CH for non-Top-K outputs
// (fused: B * 1024). 0 = rejected even at B = 1 (non-Top-K rows_per_ch > 32,768: split the rows).
inline constexpr uint32_t core_max_batch(uint8_t op, uint16_t flags, uint32_t rows_per_ch, uint32_t K) {
    const bool fused = op == kOpGemmPtq1 && (flags & kFlFusedFfn) != 0;
    const bool topk = op == kOpLmHeadQ6k && (flags & kFlTopK) != 0;
    const uint32_t lpt = core_lines_per_token(op, K);
    uint32_t b = kMaxBatch;
    if (lpt) {
        const uint32_t ba = 4 * ((fused ? kCoreFusedActDepth : kCoreActDepth) / lpt);
        b = ba < b ? ba : b;
    }
    if (!topk) {
        const uint32_t r = fused ? kCoreFusedRowStride : rows_per_ch;
        const uint32_t bo = r ? kCoreOutWordsCh / r : b;
        b = bo < b ? bo : b;
    }
    return b;
}

// Weight streamer passes over the descriptor's words (cfg_passes): one per 4-token tile for the
// Top-K lm_head, otherwise ONE (the engines reuse every streamed word for all B tokens).
inline constexpr uint32_t core_weight_passes(uint8_t op, uint16_t flags, uint32_t B) {
    return (op == kOpLmHeadQ6k && (flags & kFlTopK) != 0) ? (B + 3) / 4 : 1u;
}
// The v1 limits of reports/m4-wp22-rtl-fit.md section 6.1 #2.
static_assert(core_max_batch(kOpGemmQ6k, 0, 3072, 2048) == 10);           // attn_qkv_gate rejects B >= 11
static_assert(core_max_batch(kOpGemmQ4k, 0, 2048, 2048) == 16);           // 2,048-row matrices B >= 17
static_assert(core_max_batch(kOpGemmBf16For32, kFlFor32Dir, 1024, 8192) == 16);  // FOR-32 K = 8192
static_assert(core_max_batch(kOpGemmF32, 0, 128, 2048) == 32);            // router B >= 33
static_assert(core_max_batch(kOpGemmPtq1, kFlFwhtIn | kFlFusedFfn | kFlSlotLayout, 1024, 2048) == 32);  // fused FFN
static_assert(core_max_batch(kOpLmHeadQ6k, 0, 62080, 2048) == 0);         // full-logit lm_head: split rows
static_assert(core_max_batch(kOpLmHeadQ6k, kFlTopK, 62080, 2048) == 64);

// ---- Completion record (TXS write into pinned host RAM) ----------------------------------------
// Write order (normative): bytes 4..15 first, then bytes 0..3 (seq_id) in a separate posted write,
// both with Relaxed Ordering = 0, after the op's last output write. PCIe posted-write ordering then
// guarantees that a host observing seq_id also observes the rest of the record and every output byte.
struct TfFpgaStatus {
    uint32_t seq_id;     // 0x0 written LAST (release fence)
    uint32_t cycles_lo;  // 0x4 core cycles from descriptor fetch to last output write
    uint32_t cycles_hi;  // 0x8
    uint32_t err_flags;  // 0xC ErrFlags (0 = success)
};
static_assert(sizeof(TfFpgaStatus) == 16);
static_assert(offsetof(TfFpgaStatus, seq_id) == 0 && offsetof(TfFpgaStatus, cycles_lo) == 4 &&
              offsetof(TfFpgaStatus, cycles_hi) == 8 && offsetof(TfFpgaStatus, err_flags) == 12);

enum ErrFlags : uint32_t {
    kErrBadOp      = 1u << 0,   // unknown op / act_fmt / flag combination
    kErrBadAddr    = 1u << 1,   // word_addr + word_count > 2^25, or addr[31:25] != 0
    kErrBadShape   = 1u << 2,   // batch_B not in 1..64, K / rows not a legal multiple, top-K > 32
    kErrDdrNotReady= 1u << 3,   // EMIF calibration failed / not done
    kErrPcieRead   = 1u << 4,   // completion error / UR / poisoned TLP on a host read
    kErrFor32Decode= 1u << 5,   // width_k > 8, directory mismatch, or stream overran word_count
    kErrTimeout    = 1u << 6,
    kErrAborted    = 1u << 7,   // DOORBELL abort
    kErrQuiesced   = 1u << 8,   // DDR op while DDR_QUIESCE was asserted
    kErrWordCount  = 1u << 9,   // word_count disagrees with the op's geometry
    kErrAny        = 1u << 31,
};

// ---- 72-byte packing geometry (fpga/spec section 4) ---------------------------------------------
inline constexpr uint32_t kQ4kBlockBytes   = 144;  // 2 words, 0 pad
inline constexpr uint32_t kQ6kBlockBytes   = 210;
inline constexpr uint32_t kQ6kBundleRows   = 3;    // 3 rows x 8 blocks (K = 2048) = 70 words, 0 pad
inline constexpr uint32_t kPtq1BlockBytes  = 28;
inline constexpr uint32_t kPtq1BundleBlocks= 64;   // 64 x 28 B = 1792 B -> 25 words (8 B pad)
inline constexpr uint32_t kPtq1BundleWords = 25;
inline constexpr uint32_t kBf16PerWord     = 36;
inline constexpr uint32_t kF32PerWord      = 18;
inline constexpr uint32_t kFor32Block      = 32;   // weights per FOR-32 block
inline constexpr uint32_t kFor32HdrBits    = 12;   // min_exp[7:0] | width_k[11:8]
inline constexpr uint32_t kFor32RawBits    = 256;  // 32 x (sign | mantissa7)
inline constexpr uint32_t kFor32MaxWidth   = 8;
inline constexpr uint32_t kFor32DirPerWord = 18;   // u32 directory entries per word

// Routed expert slot (PTQ1_0 gate/up [2048 -> 512] + down [512 -> 2048]); per channel:
//   [0, 3200)    gate/up bundles interleaved G0 U0 G1 U1 ... G63 U63 (4 rows x 2048 each)
//   [3200, 4800) down bundles D0 .. D63 (16 rows x 512 each)
inline constexpr uint32_t kExpGuBundlesPerCh = 64;   // 256 rows / 4
inline constexpr uint32_t kExpDnBundlesPerCh = 64;   // 1024 rows / 16
inline constexpr uint32_t kExpGuWordsPerCh   = 2 * kExpGuBundlesPerCh * kPtq1BundleWords;  // 3200
inline constexpr uint32_t kExpDnWordsPerCh   = kExpDnBundlesPerCh * kPtq1BundleWords;      // 1600
inline constexpr uint32_t kExpSlotWordsPerCh = kExpGuWordsPerCh + kExpDnWordsPerCh;        // 4800
static_assert(kExpSlotWordsPerCh % kDdrBurstWords == 0);

// Words the core's streamer reads on one channel for a GEMM descriptor (tf_matrix_core S_CHECK
// cfg_words x cfg_passes): an FL_SLOT_LAYOUT gate / up projection reads only its own 25-word
// halves of the interleaved G/U region (1,600 of the 3,200 words), everything else word_count.
inline constexpr uint64_t core_stream_words(const TfFpgaDesc& d, int ch) {
    const bool gu_half = d.op == kOpGemmPtq1 && (d.flags & kFlSlotLayout) != 0 && (d.flags & kFlFusedFfn) == 0 &&
                         ((d.flags & kFlProjMask) >> kFlProjShift) != kProjDown;
    const uint64_t w = gu_half ? kExpGuWordsPerCh / 2 : (ch ? d.ch1_word_count : d.ch0_word_count);
    return w * core_weight_passes(d.op, d.flags, d.batch_B);
}

}  // namespace tritfabric::fpga
