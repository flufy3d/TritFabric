# TritFabric FPGA 1768 — frozen DDR4 map, BAR0 / descriptor ABI and 72-byte packing (WP-2.1)

> Status: **frozen, ABI 1.0** (`VERSION = 0x00010000`), 2026-12-07.
> Mirrors: `host/include/tritfabric/fpga_protocol.hpp` (C++20) and `fpga/rtl/tf_abi_pkg.sv`
> (SystemVerilog). `test_fpga_packer` parses the `.sv` file and checks every shared constant and
> every struct field position against the C++ header, bit for bit.
> Packers / map: `host/src/fpga_packer.cpp`, `host/tools/fpga_pack_weights.cpp`.
> Golden vectors: `host/tools/fpga_export_golden.cpp` → `runs/fpga-golden/` (git-ignored).
> Model: `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B). Hotness:
> `runs/oracle/hotness_3domain.json` (oracle `104431274`). Map hash **`0xBF0CC303C2F06A02`**.

Any change to a value in this document is an ABI change: bump `VERSION`, change both mirror
files in the same commit, rerun `fpga_pack_weights --verify`, `fpga_export_golden` and
`test_fpga_packer`.

---

## 1. Conventions

- **Little-endian everywhere.** Byte *i* of a descriptor, completion record or DDR4 word is bits
  `[8i+7 : 8i]` of the packed vector. SystemVerilog packed structs therefore list fields in
  **reverse** memory order (last C++ field = MSBs).
- **DDR4 word** = 72 bytes = 576 bits = one EMIF user beat at 266.667 MHz, ECC off (all 72 bits
  are data). Word addresses are 25-bit (`0 .. 33,554,431`) per channel.
- **Bit streams** (FOR-32) are LSB-first: stream bit *p* is bit `p % 576` of word `p / 576`.
- **Descriptor** = 64 bytes = 512 bits = two 256-bit Avalon-MM beats: beat 0 = bytes 0..31
  (`desc[255:0]`), beat 1 = bytes 32..63 (`desc[511:256]`).
- **Hex files** (`$readmemh`): one item per line, most-significant byte first. DDR4 words:
  144 hex digits (byte 71 first) → `logic [575:0]`. Descriptor: 128 digits → `logic [511:0]`.
  Activations: 32 bytes per line (256-bit DMA beat). Outputs: one 32-bit word per line.
  Verified in Questa 2024.1: `$readmemh` of a golden `_desc.hex` cast to `tf_fpga_desc_t`
  yields exactly the manifest's fields, and word byte 0 / 71 match the `.bin` image.

## 2. BAR0 register map (64 KiB, 32-bit registers)

Compatible with the Lab KMDF driver 1.1.0.0 and the `fpga1768` host contract
(`0x000` SHELL_ID, `0x004` CAPS, `0x008` CAPS2, `0x040` ID, `0x050` TEMP, `0x1000` chunk table
with the Lab 07 semantics, `0x200`/`0x204`/`0x21C` Lab 05 DDR shell registers).

| Offset | Name | Access | Value / meaning |
|---|---|---|---|
| `0x000` | `SHELL_ID` | RO | `0x54460100` (`"TF\x01\x00"`) |
| `0x004` | `CAPS` | RO | `0x00000011` (bit 0 DDR4, bit 4 DMA) |
| `0x008` | `CAPS2` | RO | `0` |
| `0x00C` | `PORT_INDEX` | RO | PCIe hard IP serving this BAR (0 = PCIe #1) |
| `0x010` | `SCRATCH` | RW | bring-up / link check |
| `0x030` | `COUNTER` | RO | core-clock cycle counter `[31:0]` |
| `0x040` | `ID` | RO | `0x50434945` (`"PCIE"`, **required by driver 1.1.0.0**) |
| `0x050` | `TEMP` | RO | die temperature sensor (Lab 03 encoding) |
| `0x060` | `VERSION` | RO | `0x00010000` (ABI 1.0) |
| `0x064` | `CLK_HZ` | RO | matrix-core clock (Hz) |
| `0x068` | `ACT_BUF_BYTES` | RO | on-chip activation buffer bytes |
| `0x06C` / `0x070` | `CHUNK_SHIFT` / `CHUNK_COUNT` | RO | `22` (4 MiB) / `64` |
| `0x074` / `0x078` | `TIME_LO` / `TIME_HI` | RO | 64-bit core cycles; reading LO latches HI |
| `0x080` | `DOORBELL` | WO | `[15:0]` new ring tail, `[31:28]` command: `0` TAIL, `1` RESET (idle only: head = tail = 0, clear errors), `2` ABORT (finish in-flight, fail the rest with `ERR_ABORTED`) |
| `0x084` | `STATUS` | RO | `[0]` ring enabled, `[1]` busy, `[2]` idle, `[3]` error, `[4]` DDR ready, `[5]` quiesced |
| `0x088` | `ERR_FLAGS` | RW1C | sticky union of every completion `err_flags` |
| `0x08C` | `ERR_SEQ` | RO | `seq_id` of the first failing descriptor |
| `0x090` / `0x094` | `RING_BASE_LO` / `_HI` | RW | descriptor ring bus address (4 KiB aligned, inside one 4 MiB chunk) |
| `0x098` | `RING_SIZE_LOG2` | RW | `4..12` (16..4096 descriptors, ≤ 256 KiB) |
| `0x09C` | `RING_CTRL` | RW | `[0]` enable, `[1]` head write-back enable |
| `0x0A0` | `RING_HEAD` | RO | consumer index (next descriptor to fetch) |
| `0x0A4` | `RING_TAIL` | RO | last doorbell tail |
| `0x0A8` / `0x0AC` | `HEAD_WB_LO` / `_HI` | RW | host bus address of a `u32` the FPGA updates with `RING_HEAD` after each descriptor |
| `0x0B0` | `DESC_DONE` | RO | descriptors completed (wraps) |
| `0x0B4` | `BUSY_CYCLES` | RO | cycles with a descriptor in flight `[31:0]` |
| `0x0B8` / `0x0BC` | `DDR_RD_CH0` / `_CH1` | RO | DDR words read per channel `[31:0]` (perf) |
| `0x200` | `DDR_STATUS` | RO | `[0]` Ch0 cal pass, `[1]` Ch1 cal pass, `[2]`/`[3]` cal fail, `[8]` ECC off (always 1) |
| `0x204` | `DDR_QUIESCE` | RW | `[0]` request (drain, block new DDR ops), `[1]` ack (RO) |
| `0x21C` | `DDR_INFO` | RO | `0x08551948` (Lab 05) |
| `0x240` | `DDR_WORDS_CH` | RO | `33,554,432` |
| `0x244` | `DDR_WORD_BYTES` | RO | `72` |
| `0x248` | `DDR_CLK_HZ` | RO | `266,666,667` |
| `0x250` / `0x254` | `MAP_HASH_LO` / `_HI` | RW | host writes the loaded map hash (bookkeeping) |
| `0x1000 + 8i` | `CHUNK_TABLE[i]`, `i < 64` | WO | host bus address of 4 MiB chunk *i*: write LO (`+0`) then HI (`+4`, commits) |

**Host window.** A descriptor bus address with bit 63 set is a window offset `off`: the FPGA uses
`CHUNK_TABLE[(off >> 22) mod 64] + (off & 0x3FFFFF)`. Addresses with bit 63 clear are used
verbatim (driver 1.1 chunks are physically contiguous and above 4 GiB, so the usual case is a
direct 64-bit bus address inside one chunk).

## 3. Descriptor ring, 64-byte descriptor, completion record

### 3.1 Flow (zero MMIO reads on the hot path)

1. Host writes descriptors into the pinned ring (`RING_BASE`, power-of-two entries).
2. Host writes `DOORBELL = tail` once per batch (measured **2.70 µs** per `WRITE32`).
3. FPGA fetches descriptors `head .. tail-1` (two 256-bit beats each), streams weights from both
   EMIF channels in lockstep, DMA-reads activations from `host_act_bus_addr`, writes outputs to
   `host_out_bus_addr`, then the 16-byte completion record to `host_status_bus_addr`.
4. Host polls the completion record's `seq_id` in pinned RAM.

Descriptors execute in ring order; `FL_FENCE` additionally waits for every earlier descriptor to
complete. `FL_NO_STATUS` suppresses the record (e.g. the first 7 of 8 chained expert ops of a
layer; the last one carries the record and, being ordered after them, implies their outputs).

### 3.2 `TfFpgaDesc` (64 B)

| Byte | Bits | Field | Meaning |
|---|---|---|---|
| `0x00` | `[31:0]` | `seq_id` u32 | echoed in the completion record |
| `0x04` | `[39:32]` | `op` u8 | opcode (3.3) |
| `0x05` | `[47:40]` | `act_fmt` u8 | activation wire format (3.4) |
| `0x06` | `[63:48]` | `flags` u16 | 3.5 |
| `0x08` | `[79:64]` | `batch_B` u16 | tokens, `1..64` |
| `0x0A` | `[95:80]` | `aux16` u16 | PTQ1: `layer << 8 \| expert` (informational); LM_HEAD: Top-K `k ≤ 32` |
| `0x0C` | `[127:96]` | `rows_per_ch` u32 | output rows streamed from **each** channel (`M_dev / 2`) |
| `0x10` | `[159:128]` | `cols_K` u32 | inner dimension K |
| `0x14` | `[191:160]` | `ch0_word_addr` u32 | first Ch0 word, `[24:0]` (bits `[31:25]` must be 0) |
| `0x18` | `[223:192]` | `ch1_word_addr` u32 | first Ch1 word |
| `0x1C` | `[255:224]` | `ch0_word_count` u32 | words read (GEMM / D2H) or written (H2D) on Ch0 |
| `0x20` | `[287:256]` | `ch1_word_count` u32 | same for Ch1 |
| `0x24` | `[319:288]` | `aux32` u32 | GEMM: output row stride in bytes (`0` = packed `4·2·rows_per_ch`); LM_HEAD: index added to Top-K indices (vocab id of local row 0) |
| `0x28` | `[383:320]` | `host_act_bus_addr` u64 | activations (GEMM) / source (H2D) |
| `0x30` | `[447:384]` | `host_out_bus_addr` u64 | outputs (GEMM) / destination (D2H) |
| `0x38` | `[511:448]` | `host_status_bus_addr` u64 | 16-byte-aligned `TfFpgaStatus` |

### 3.3 Opcodes

| `op` | Name | Weights / semantics |
|---|---|---|
| `0x00` | `OP_NOP` | no work; completion record only (ring / fence test) |
| `0x01` | `OP_DMA_H2D_DDR` | host buffer bytes `[0, 72·c0)` → Ch0 words `[a0, a0+c0)`, then `[72·c0, 72·(c0+c1))` → Ch1 `[a1, a1+c1)`. Startup weight load (4.50 GiB at the measured 7.105 GB/s ≈ 0.68 s). |
| `0x02` | `OP_DMA_D2H_DDR` | the reverse, into `host_out_bus_addr` (load verification) |
| `0x10` | `OP_GEMM_PTQ1` | routed expert. `FL_FUSED_FFN`: gate + up + SwiGLU + FWHT-512 + Q8_0 + down over one 4800-word expert slot (`FL_SLOT_LAYOUT` required, `act_fmt = F32` with `FL_FWHT_IN`, `cols_K = 2048`, `rows_per_ch = 1024`, out = B × 2048). Single projection: `FL_PROJ` = gate / up / down; with `FL_SLOT_LAYOUT` the address is the slot's G/U region (gate, up: 3200 words, bundle stride 50) or D region (down: 1600 words); without it, plain contiguous PTQ1_0 bundles. |
| `0x11` | `OP_GEMM_Q4K` | Q4_K rows |
| `0x12` | `OP_GEMM_Q6K` | Q6_K 3-row bundles |
| `0x13` | `OP_GEMM_BF16_FOR32` | lossless FOR-32 BF16 (`FL_FOR32_DIR` set) |
| `0x14` | `OP_GEMM_BF16_RAW` | raw BF16 (bring-up fallback) |
| `0x15` | `OP_GEMM_F32` | F32 (router) |
| `0x16` | `OP_LM_HEAD_Q6K` | Q6_K lm_head slice; `FL_TOPK`: out = per token `aux16` pairs `{f32 value, u32 aux32 + local_row}`, value descending, ties → lower index |

GEMM output (no Top-K): `B` rows of `2·rows_per_ch` f32 — Ch0 rows first, then Ch1 rows — i.e.
device rows in ascending order. Row *t* starts at `host_out + t·(aux32 ? aux32 : 8·rows_per_ch)`.

### 3.4 Activation wire formats (`act_fmt`)

`B` rows back to back, each exactly the M3 engine's `vec_dot` activation, so the FPGA's integer
sub-block products are bit-identical to the host's:

| `act_fmt` | Name | Row bytes | Used by |
|---|---|---|---|
| 0 | `ACT_F32` | `4K` | F32 router; PTQ1 fused FFN (`FL_FWHT_IN`) |
| 1 | `ACT_Q8_0` | `34·K/32` (ggml `block_q8_0`) | PTQ1 single projections (host did FWHT-512 + `quantize_row_q8_0`) |
| 2 | `ACT_Q8_K` | `292·K/256` (ggml `block_q8_K`: f32 d, 256 × i8, 16 × i16 bsums) | Q4_K, Q6_K, LM_HEAD |
| 3 | `ACT_BF16` | `2K` (RNE, `convert_row_bf16`) | BF16_FOR32, BF16_RAW |

PCIe payload at `K = 2048`: Q8_K 2,336 B/token, Q8_0 2,176 B/token, f32 8 KiB/token — within
the 4–8 KiB per sync budget.

### 3.5 Flags

| Bit | Name | Meaning |
|---|---|---|
| 0 | `FL_FWHT_IN` | PTQ1: FWHT-512 + Q8_0 the f32 input on chip |
| 1 | `FL_FUSED_FFN` | PTQ1: full expert FFN in one op |
| 3:2 | `FL_PROJ` | PTQ1 single projection: 0 gate, 1 up, 2 down |
| 4 | `FL_TOPK` | LM_HEAD Top-K filter |
| 5 | `FL_SLOT_LAYOUT` | PTQ1 addresses point into a 4800-word expert slot |
| 6 | `FL_FOR32_DIR` | FOR-32 region starts with its row directory (always 1 in ABI 1.0) |
| 14 | `FL_NO_STATUS` | do not write the completion record |
| 15 | `FL_FENCE` | wait for every earlier descriptor to complete |

### 3.6 `TfFpgaStatus` (16 B, TXS write into pinned host RAM)

| Byte | Field | Meaning |
|---|---|---|
| `0x0` | `seq_id` | **written last** |
| `0x4` | `cycles_lo` | core cycles from descriptor fetch to last output write |
| `0x8` | `cycles_hi` | |
| `0xC` | `err_flags` | 0 = success; bit 0 bad op, 1 bad address (addr + count > 2²⁵ or addr[31:25] ≠ 0), 2 bad shape (B ∉ 1..64, illegal K / rows, k > 32), 3 DDR not ready, 4 PCIe read error, 5 FOR-32 decode error, 6 timeout, 7 aborted, 8 quiesced, 9 word count ≠ geometry, 31 any |

**Ordering rule (normative).** After the op's last output write the FPGA issues one posted write
of record bytes `4..15`, then a separate posted write of bytes `0..3` (`seq_id`), all with
Relaxed Ordering = 0. PCIe posted-write ordering then guarantees that a host which observes the
new `seq_id` also observes the rest of the record and every output byte. The host initializes
`seq_id` to a value no live descriptor uses (e.g. `0xFFFFFFFF`).

## 4. 72-byte DDR4 packing formats

All formats are verified pack → unpack bit-exact on the real GGUF (16.93 GB of round trips,
0 mismatches) and on synthetic edge cases. Pads are zero and unpackers reject non-zero pads.

| Format | Unit | Words | Padding |
|---|---|---|---|
| `Q4_K` | 144 B block, rows back to back | **exactly 2 / block** (K = 2048: 16 / row, K = 4096: 32 / row) | **0%** |
| `Q6_K` | 3-row bundle, block-major / row-minor (`blk(r0,0) blk(r1,0) blk(r2,0) blk(r0,1) …`), 630 B per block column | K = 2048: 5,040 B = **70**; K = 4096: 10,080 B = **140** | **0%**; a tail bundle zero-fills its missing rows (1 or 2 zero rows; lm_head: 62,080 rows/ch → 20,694 bundles, 0.0032%) |
| `PTQ1_0` | bundle of 64 blocks (28 B) = 1,792 B, block-major / row-minor, `8192 / K` rows: **4 rows at K = 2048**, **16 rows at K = 512** | **25** (1,800 B) | 8 B = **0.44%** |
| `BF16_FOR32` | row directory + LSB-first bit stream of 32-weight blocks | data dependent | see 4.1 |
| `BF16_RAW` | 36 BF16 per word, each row zero-padded to a word | `⌈K/36⌉` / row (K = 8192: 228) | row-end pad (K = 256: 12.5%) |
| `F32` | 18 FP32 per word, each row zero-padded to a word | `⌈K/18⌉` / row (K = 2048: 114) | 0.19% at K = 2048 |

Why 4- / 16-row PTQ1_0 bundles: one fixed 25-word unit for both expert shapes, power-of-two row
groups that divide 256 / 1024 rows per channel, and a constant activation reuse of 64 blocks per
bundle. (A 9-row bundle would be exactly 56 words at K = 2048 but does not divide 256 rows; the
0.44% pad costs ~25 expert slots.)

### 4.1 FOR-32 lossless BF16 (`hc_*`, indexer, `ssm_beta_alpha`, `output_hc_*`)

Per channel slice of R rows:

```
words [0, D)          row directory, D = ceil((R + 1) / 18):
                      u32 entry r (word r / 18, bytes 4·(r % 18) ..) = bit offset of row r in the stream;
                      entry R = total stream bits (sentinel); unused entries 0
words [D, D + S)      bit stream, S = ceil(total_bits / 576), zero pad to the word end
block (32 weights):   bits [0, 8)        min_exp
                      bits [8, 12)       width_k (0..8) = bit_width(max_exp - min_exp)
                      bits [12, 268)     32 × raw[i] = {sign, mantissa[6:0]} (8 b each)
                      bits [268, 268+32k) 32 × delta[i] (k b each), exp[i] = min_exp + delta[i]
bf16[i] = {raw[i][7], exp[i][7:0], raw[i][6:0]}
```

Rows are packed back to back (no row padding), so the K = 256 `hc_*_up` rows (8 blocks,
~3.1 kbit per row) cost no per-row waste. The decoder needs no table: the header gives `width_k`, the
raw bytes sit at a fixed offset, and the block length is `268 + 32·k` bits (≤ 524 < 576, one
block per cycle from a ≥ 2-word window). The directory lets parallel lanes start at any row.

Measured on every FPGA BF16 slice of the frozen map (212 matrices, 342.75 MiB):

| Quantity | Value |
|---|---|
| Stream only (headers + raw + deltas) | **0.735583** (matches M2b's 0.7353 FOR-32 audit) |
| **Packed incl. directories and word pads** | **0.739506 → 26.05% saving** (342.75 → 253.47 MiB) |
| Exponent bits / element | 3.7693 |
| Block widths (5,615,616 blocks) | k=2: 14,953 · k=3: 3,383,235 · k=4: 2,205,489 · k=5: 11,939 |

## 5. Host vs FPGA tensor split

Every FPGA-resident trunk matrix of shape `K × M` (`M` output rows) is split by rows:
**Host rows `[0, M/2)`**, **FPGA rows `[M/2, M)`**, of which **Ch0** holds `[M/2, 3M/4)` and
**Ch1** holds `[3M/4, M)` (all M are multiples of 4, so both channels stream identical row
counts in lockstep). This is the engine's M5 seam (`AcceleratorBackend::plan_rows`, host-first
split); the B = 1 export run proves a 50/50 engine reproduces the oracle's decode_0 logits with
0 / 248,320 bit differences.

| Tensor class (per layer) | Format on FPGA | K × M | Layers | FPGA half (src → packed) |
|---|---|---|---:|---|
| `hc_attn_down_inject`, `hc_ffn_down_inject` | BF16_FOR32 | 8192 × 260 | 40 + 40 | 162.50 → 119.28 MiB |
| `hc_attn_up`, `hc_ffn_up` | BF16_FOR32 | 256 × 8192 | 40 + 40 | 160.00 → 119.21 MiB |
| `attn_qkv_gate` (GDN) | Q6_K (20) / Q4_K (10) | 2048 × 12288 | 30 | 245.81 → 245.81 MiB |
| `ssm_out` (GDN) | Q4_K | 4096 × 2048 | 30 | 67.50 MiB |
| `ssm_beta_alpha` (GDN) | BF16_FOR32 | 2048 × 64 | 30 | 3.75 → 2.78 MiB |
| `attn_q` / `attn_k` / `attn_v` / `attn_output` (QSA) | Q4_K (`attn_v`: Q4_K / Q6_K) | 2048 × 8192 / 512 / 512, 4096 × 2048 | 10 | 73.90 → 73.92 MiB |
| `indexer.q_proj` / `indexer.k_proj` (QSA) | BF16_FOR32 | 2048 × 512 / 128 | 10 | 12.50 → 9.22 MiB |
| `ffn_gate_inp` (router) | F32 | 2048 × 256 | 40 | 40.00 → 40.08 MiB |
| `ple_key` / `ple_value` (layer 1) | Q4_K | 2048 × 8192 / 2048 | 1 | 5.62 MiB |
| `output_hc_down` / `output_hc_up` | BF16_FOR32 | 8192 × 256 / 256 × 8192 | 1 | 4.00 → 2.97 MiB |
| **`output.weight` (lm_head)** | Q6_K (`OP_LM_HEAD_Q6K`) | 2048 × 248320 | 1 | 198.93 → 198.93 MiB (vocab 124,160..248,319) |
| **Routed experts** | PTQ1_0 slots | gate/up 2048 × 512, down 512 × 2048 | 40 | **5,645 hottest whole experts** (3.618 GiB src → 3.634 GiB) |

**Host only (never on the FPGA):** the shared expert `ffn_gate_shexp` / `ffn_up_shexp` (Q4_K
2048 × 512) and `ffn_down_shexp` (Q4_K / Q6_K 512 × 2048) plus its gate `ffn_gate_inp_shexp`
(F32, 1 row) — 160 matrices, 72.97 MiB — so the host runs **shared expert + cold-miss experts**
concurrently while the FPGA runs the hot hits; the host half of every split matrix; all GDN /
QSA / KV / FlashAttention / PLE state and lookups (`token_embd`, `per_layer_token_embd`), every
norm vector; and all 10,240 routed experts in host RAM (misses).

FPGA trunk + lm_head stream per token (every word of every split region is read once per
decode step): **928.34 MB** (6,447,208 Ch0 + 6,446,363 Ch1 words), ≈ 25.4 ms at the measured
36.50 GB/s (*estimate*, before RTL), plus the hot experts actually routed.

## 6. Frozen 4.50 GiB DDR4 map

Both channels use the **same word addresses** for every region (region size = the larger of the
two channels' word counts, rounded up to 8 words); descriptors still carry both addresses and
both exact counts.

| Words (both channels) | Content |
|---|---|
| `0 .. 7` | header: bytes 0..7 `"TFDDR4MP"`, 8..11 ABI version, 12..15 channel index |
| `8 .. 5,001,031` | 354 trunk regions in layer order (per layer: `hc_attn_down_inject`, `hc_attn_up`, `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`, `indexer.q_proj`, `indexer.k_proj`, `attn_output`, `ple_key`, `ple_value`, `hc_ffn_down_inject`, `hc_ffn_up`, `ffn_gate_inp`, as present), then `output_hc_down`, `output_hc_up` |
| `5,001,032 .. 6,449,615` | lm_head (1,448,580 words / channel + 4 alignment) |
| `6,449,616 .. 33,545,615` | **5,645 expert slots × 4,800 words**, ordered by (layer, expert); slot *s* at `6,449,616 + 4800·s` |
| `33,545,616 .. 33,546,239` | free (624 words) |
| `33,546,240 .. 33,554,431` | scratch (8,192 words: bring-up, compact golden vectors) |

Expert slot, per channel: words `[0, 3200)` = gate / up bundles interleaved `G0 U0 G1 U1 … G63 U63`
(Ch*c* holds gate / up rows `[256c, 256c+256)`, 4 rows per bundle); words `[3200, 4800)` = down
bundles `D0 … D63` (Ch*c* holds down rows `[1024c, 1024c+1024)`, 16 rows per bundle). The fused
op computes hidden `[0,256)` on Ch0 and `[256,512)` on Ch1, exchanges them for the FWHT-512, and
each channel produces half of the 2048 outputs.

| Utilization (of 33,554,432 words / channel) | Ch0 | Ch1 |
|---|---:|---:|
| Used (highest word + 1, incl. alignment) | 33,545,616 (**99.9737%**) | 33,545,616 (**99.9737%**) |
| Exact packed payload | 33,543,216 (**99.9666%**) | 33,542,371 (**99.9641%**) |

Byte totals: trunk 775.59 → 686.40 MiB, lm_head 198.93 MiB, experts 3.634 GiB,
grand total **4.4984 GiB of 4.50 GiB**.

### 6.1 Hot-expert residency

Ranking: global over all (layer, expert) pairs by `counts.total` (prefill + decode invocations,
14,665 + 384 tokens across prose / code / QA), ties by `counts.decode`, then layer, expert. The
ranking reproduces the M2b report's 55% global budget exactly (5,632 experts → coverage
0.92886529). Resident experts per layer range 101 (layer 6) .. 195 (layer 0).

| Hot experts | **5,645 / 10,240 = 55.127%** |
|---|---|
| Hit rate, prefill (in-sample) | **0.930037** |
| Hit rate, decode (in-sample) | **0.905713** |
| Hit rate, total (in-sample) | 0.929416 |

Leave-one-out (hot set ranked from the other two prompts, same 5,645 slots, evaluated on the
held-out prompt):

| Held out | Prefill | Decode | Total |
|---|---:|---:|---:|
| `hot_prose.txt` | 0.847983 | 0.869214 | 0.848399 |
| `hot_code.txt` | 0.577948 | 0.811987 | 0.584454 |
| `hot_qa.txt` | 0.718772 | 0.882275 | 0.724130 |

Decode hit rates stay at 0.81–0.87 under domain shift; prefill under the unseen-code shift
drops to 0.58 (the host computes the misses concurrently; no weight ever crosses PCIe).

## 7. Golden vectors (`runs/fpga-golden/vectors/`)

Produced by `fpga_export_golden` from real GGUF weights and real activations of the oracle
`short` prompt, captured on the engine's M5 seam by a backend that owns the frozen FPGA half of
every trunk / lm_head matrix and computes it with the M3 reference kernels:

- **B = 1**: prefill 18 tokens, then decode_0 (token 279). The 50/50 engine's logits equal the
  oracle's `decode_0/result_output.bin` bit for bit (rel L2 0, argmax 81726), as do
  `hc_mixed-0_1` and `ffn_moe_out-0`.
- **B = 4**, **B = 16**: one ubatch of the first 4 / 16 prompt tokens (`n_total = B`).

Cases (each at B = 1, 4, 16, as a **full** and a **compact** set → **78 vectors**):

| Case | Tensor | Format / op | Full device half | Compact |
|---|---|---|---|---|
| `ptq1_gate_l0`, `ptq1_up_l0` | layer-0 expert (first resident of token 0's top-8: e40 at B=1, e38 at B=4/16) | PTQ1_0, `FL_SLOT_LAYOUT`, act Q8_0 | 256 rows/ch, 3,200 words, real slot address | 16 rows/ch plain bundles (100 words) |
| `ptq1_down_l0` | same expert | PTQ1_0, act Q8_0 | 1,024 rows/ch, 1,600 words | 16 rows/ch (25 words) |
| `ptq1_ffn_l0` | same expert | PTQ1_0 fused FFN (`FWHT_IN \| FUSED \| SLOT`), act F32 | full slot (4,800 words) | same slot at word 0 |
| `q4k_attn_q_l3` | `blk.3.attn_q` | Q4_K, K = 2048 | 2,048 rows/ch (32,768 words) | 16 rows/ch |
| `q4k_ssm_out_l0` | `blk.0.ssm_out` | Q4_K, K = 4096 | 512 rows/ch | 16 rows/ch |
| `q6k_qkv_gate_l0` | `blk.0.attn_qkv_gate` | Q6_K, K = 2048 | 3,072 rows/ch (71,680 words) | 16 rows/ch (tail bundle) |
| `q6k_attn_v_l3` | `blk.3.attn_v` | Q6_K, 128 rows/ch (2-row tail bundle) | 3,010 words | 16 rows/ch |
| `bf16for32_hc_attn_down_l0` | `blk.0.hc_attn_down_inject` | BF16_FOR32, K = 8192 | 65 rows/ch (10,949 / 10,966 words) | 16 rows/ch |
| `bf16for32_idx_q_l3` | `blk.3.indexer.q_proj` | BF16_FOR32, K = 2048 | 128 rows/ch | 16 rows/ch |
| `bf16raw_hc_attn_down_l0` | `blk.0.hc_attn_down_inject` | BF16_RAW (standalone, word 0) | 65 rows/ch (14,820 words) | 16 rows/ch |
| `f32_router_l3` | `blk.3.ffn_gate_inp` | F32 | 64 rows/ch | 16 rows/ch |
| `lm_head_q6k` | `output.weight` | `OP_LM_HEAD_Q6K` + Top-K | 62,080 rows/ch, Top-32 (indices = vocab ids) | 16 rows/ch, Top-8 (local indices) |

Files: compact `<case>_B<n>_{ch0,ch1,act,out_ref,out_exact,desc}.hex` (+ lm_head
`_logits_ref.hex`); full `<case>[_e<E>]_ch{0,1}.bin` (weights, shared by every B; the trunk ones
are byte-identical to the map region) and `<case>_B<n>_{desc,act,act_f32,out_ref,out_exact}.bin`
(+ `_logits_ref.bin`, fused-FFN `_dbg_{xr,g,u,h}.bin` intermediates). Golden descriptors use the
symbolic bus addresses act `0x1_0000_0000`, out `0x1_0100_0000`, status `0x1_0200_0000`.
`manifest.json` lists every vector (descriptor fields, n_total / t_off, row ranges, checks).

- **`out_ref` = M3** (bit-exact): every vector is rebuilt from its packed Ch0 / Ch1 words and
  recomputed with the M3 kernels — by the exporter and again from disk by `test_fpga_packer` —
  with **rel L2 = 0.0** (bitwise) for all 78.
- **`out_exact` = DSP model**: integer sub-block dot products of the same quantized operands,
  scaled and accumulated in double, rounded once — the target of a fixed-point / FP32 DSP
  pipeline. Measured rel L2 vs M3: Q4_K ≤ 7.9e-7, Q6_K ≤ 5.2e-7, PTQ1_0 (incl. fused FFN)
  ≤ 1.4e-7, BF16 ≤ 2.2e-7, F32 ≤ 1.0e-7 (gates: 1e-3 quantized, 1e-4 BF16 / F32); lm_head
  Top-K index sets identical (672 / 672 full, 168 / 168 compact).
- Layer-0 MoE with true routing: every (token, slot) expert through the M3 chain + the
  router-weighted sum reproduces the engine's `ffn_moe_out-0` bit for bit at B = 1, 4, 16; FPGA
  hits under the frozen residency: 8 / 8, 32 / 32, 117 / 128.

## 8. Reproduce

```
cmake --build --preset release                         # 0 warnings (clang-cl 23.1.7 /W4)
host/build/release/fpga_pack_weights --verify          # map + 4.57 GiB pack/unpack, 0 mismatches
host/build/release/fpga_export_golden                  # 78 vectors, oracle decode_0 parity
host/build/release/test_fpga_packer                    # ABI vs .sv, edge cases, 16.93 GB round trips, map, replay
vlog -sv fpga/rtl/tf_abi_pkg.sv                        # Questa 2024.1: 0 errors, 0 warnings
```

`fpga_pack_weights --images DIR` writes the two 2,304 MiB channel images the startup H2D load
streams. CTest: `fpga_pack_weights`, `fpga_export_golden`, `fpga_packer` (in that order).
