# TritFabric matrix core (WP-2.2a)

One descriptor-driven, dual-format streaming matrix core for the Microsoft 1768 (Arria 10
`10AXF40AA`), specialized for `AitherZeal-35B-v2-PTQ1_0-MoTE` (ADR 0006). Pure synthesizable
SystemVerilog-2012; the frozen ABI is `fpga/spec/ddr4_map_and_abi.md` / `fpga/rtl/tf_abi_pkg.sv`.
Verification: `fpga/sim/run_sim.ps1` (Questa Sim-64 2024.1), synthesizability:
`fpga/sim/quartus_syn_check.ps1` (Quartus Prime Pro 25.1).

## Files

| File | Module(s) | Role |
|---|---|---|
| `tf_core_pkg.sv` | package `tf_core_pkg` | geometry, activation-line layouts, fp16/bf16/fp32 field helpers, `f16_to_f32`, `f32_to_f16_rne`, `f32_rne_int8`, PTQ1 trit decode, Q4_K scale/min, Q8_0 line scales, Gray code |
| `tf_prims.sv` | `tf_sync`, `tf_sdp_ram`, `tf_sdp_ram_dc`, `tf_fifo_reg` | synchronizer, M20K/MLAB inference templates (1- and 2-clock), shallow FWFT FIFO |
| `fp32_assist_unit.sv` | `tf_fx_round_f32`, `tf_fp32_add`, `tf_fp32_fma`, `tf_fp32_div`, `tf_delay(_v)`, `tf_silu_mul`, `tf_q8_0_quant`, `tf_topk_filter`, `fp32_assist_unit` | IEEE-754 binary32 RNE units with subnormals, bit-exact `ggml_v_silu`, `quantize_row_q8_0`, lm_head Top-K, fused-FFN assist datapath |
| `fwht512_unit.sv` | `fwht512_unit`, `tf_fwht_vec_stage`, `tf_fwht_sdf_stage` | streaming 9-stage Sylvester FWHT-512, 4 elements / cycle, bit-exact to M3 |
| `ddr_burst_streamer.sv` | `ddr_burst_streamer`, `tf_ddr_chan_stream`, `tf_cdc_bus` | 2 x Avalon-MM burst-1 read masters (EMIF clocks) + dual-clock 4-bank rings |
| `for32_bf16_unpacker.sv` | `for32_bf16_unpacker` | FOR-32 directory check + bit-stream walker, 1 block (32 bf16) / cycle |
| `ternary_ptq1_core.sv` | `ternary_ptq1_core` | PTQ1_0 x Q8_0 engine, 4 blocks x 4 tokens / cycle (one per channel) |
| `dsp_quant_core.sv` | `dsp_quant_core` | Q4_K / Q6_K integer engine + BF16_RAW / BF16_FOR32 / F32 lanes (one per channel) |
| `tf_act_loader.sv` | `tf_act_loader` | 256-bit activation beats -> engine-native lines, per-token exponent anchors |
| `tf_matrix_core.sv` | `tf_matrix_core` | top: descriptor FSM + validation, activation banks, result RAMs, Top-K tiles, SwiGLU feeder, out stream, cycle counter, error flags |

## Top-level interface (`tf_matrix_core`)

| Group | Signals | Notes |
|---|---|---|
| clock / reset | `clk`, `rst_n` | core clock (200 MHz target), synchronous reset |
| descriptor | `desc_valid`, `desc[511:0]`, `desc_ready` | `TfFpgaDesc` (beat 0 = `desc[255:0]`); accepted only when idle |
| activations | `act_wr_valid`, `act_wr_data[255:0]`, `act_wr_ready` | wire format of spec 3.4, `B` rows back to back (byte 0 = `[7:0]`) |
| results | `out_rd_valid`, `out_rd_ready`, `out_rd_data[255:0]`, `out_rd_nwords[3:0]`, `out_rd_last` | host order: per token Ch0 rows then Ch1 rows (Top-K: `k` (value, index) pairs); a beat never straddles a (token, channel) segment; word 0 in `[31:0]` |
| completion | `done`, `done_seq`, `err_flags`, `cycles`, `busy`, `cycle_counter[63:0]` | `cycles` = descriptor accept -> last result beat; `err_flags` = spec 3.6 bits (bit 31 = any) |
| DDR Ch0 / Ch1 | `chX_clk`, `chX_rst_n`, `chX_addr[24:0]`, `chX_read`, `chX_ready`, `chX_rdata[575:0]`, `chX_rvalid`, `chX_rd_words` | the Lab 05 `ddr_port` persona port (EMIF user clock, burst 1); `chX_rd_words` = perf counter in the channel clock |

DMA ops (H2D / D2H), the ring fetch and the completion record write belong to the WP-2.2b shell
(`ERR_BAD_OP` here); `OP_NOP` completes immediately.

## Dataflow

```
 act_wr --> tf_act_loader --+--> act banks (2 copies x 4 token banks x 512 x 1200 b)
                            '--> (FWHT_IN) fp32_assist_unit: FWHT-512 -> Q8_0 -> lines
 Ch0 Avalon (266.67 MHz) --> ring0 (4 x 512 x 576 b) --4 words/cycle--> PTQ1 | DSP engine 0 --> result RAM 0
 Ch1 Avalon (266.67 MHz) --> ring1                    --4 words/cycle--> PTQ1 | DSP engine 1 --> result RAM 1
 fused FFN:  results (g, u interleaved) --> SwiGLU --> FWHT-512 --> Q8_0 --> lines --> down pass
 lm_head:    both channels --> tf_topk_filter (4 tile lists) --> result RAM 0
 result RAMs --> out_rd stream
```

* **Rings = prefetch FIFO + chunk replay buffer.** Each channel writes every word it reads, in
  order, into a dual-clock ring; free-running absolute word counters cross domains (written
  count: Gray; release pointer: toggle-handshake bus), requests are credit-limited by ring
  space and `MAX_OUTSTANDING` (64). Engines read any 4 consecutive words per core cycle, so the
  200 MHz core can absorb the full 266.67 MHz x 576 b EMIF stream. A "chunk" (PTQ1 / Q6_K
  bundle, Q4_K / BF16 / F32 / FOR32 row) is released only after its last token tile: for
  `B > 4` (integer engines) or `B > 1` (FP lanes) chunks are replayed from the ring, so every
  DDR byte is read once per descriptor (lm_head + Top-K re-streams per 4-token tile instead,
  so the 4 Top-K lists stay in registers).
* **Ch0 / Ch1 are fully independent** (own clock, ring, engines, result RAM); the only joins are
  the descriptor FSM, the fused-FFN hidden exchange (SwiGLU reads both result RAMs) and Top-K.

## Numeric contract

Every output = exact (or provably near-exact) sum of exact sub-block products, rounded once to
FP32 (RNE) = the WP-2.1 `out_exact` DSP model. All 39 compact golden vectors match `out_exact`
bit for bit and M3 (`out_ref`) within rel L2 <= 7.9e-7.

| Format | Exact integers | Accumulator |
|---|---|---|
| PTQ1_0 x Q8_0 | `isum_s` = 32-element ternary sums (adder trees, no DSP) | `sum_s isum_s * A_s` (A_s = sig(d_x,s) << (ex'_s - ex'_lo), stored in the activation line) `* sig(d_w) << (ex'_lo + ex'_w - 2)` into a 104-bit window, LSB 2^-48: exact for every fp16 scale |
| Q4_K x Q8_K | `I = sum_j sc_j isum_j`, `M = sum_j m_j (bsums[2j] + bsums[2j+1])` | `sig(d) sig(yd) I` and `-sig(dmin) sig(yd) M` into a 136-bit window anchored per token at `Emax_t` (max block exponent of yd): exact unless a block's yd is 2^-32 below the token maximum |
| Q6_K x Q8_K | `S = sum_sb sc_sb isum_sb` (q6 - 32) | `sig(d) sig(yd) S`, same window |
| BF16 / F32 | 8x8 / 24x24 significand products | group of 36 aligned to its max exponent (16 guard bits: truncation 2^-64 below the group max) + 384-bit carry-save window anchored at the token's max activation exponent |

The fused-FFN steps are binary32 replicas of the M3 code (same ops, same order, RNE, subnormals):
`fwht512.cpp` (scale `0x3D3504F3`, passes len 1..256), `quantize_row_q8_0` AVX2 (`d = amax/127`
-> fp16 RNE, `id = 127/amax`, `rint(x*id)` + saturation), `ggml_v_silu` / `ggml_v_expf` (FMA
polynomial incl. the |n| > 126 / 192 paths) and `* u`. Verified against x86 vectors (same
SSE/AVX2/FMA/F16C instructions) and against the M3 `dbg_xr` intermediates.

## Activation lines (1200 b, token t in bank t % 4, line = base + (t / 4) * LPT + n)

| Format | Line n | LPT |
|---|---|---|
| Q8_0 (PTQ1) | qs[128n + e] at `[8e +: 8]`; `A_s` (41 b signed) at `[1024 + 41s +: 41]`; `ex'_lo` at `[1188 +: 5]` | K / 128 |
| Q8_K | block n / 2, half n % 2: qs at `[1023:0]`, d (f32) at `[1055:1024]`, 8 bsums at `[1056 +: 128]` | K / 128 |
| BF16 (BF16_RAW) | 72 bf16 = weight words 2n, 2n + 1 | ceil(K / 72) |
| BF16 (FOR32) | 64 bf16 = FOR-32 blocks 2n, 2n + 1 | ceil(K / 64) |
| F32 | 36 f32 = weight words 2n, 2n + 1 | ceil(K / 36) |

Fused FFN: x lines at base 0 (16 / token), h lines at base 256 (4 / token). Per-token anchors
(`Emax`) live in a 64 x 8-bit register file written by the loader.

## Throughput (per channel, 200 MHz core, EMIF 266.67 MHz x 72 B = 19.2 GB/s / channel)

| Format | Engine rate (B = 1) | Words / core cycle | vs EMIF peak (1.333 w/c) | B > 1 |
|---|---|---|---|---|
| PTQ1_0 | 4 blocks (112 B) x 4 tokens / cycle | 1.5625 | DDR-bound (117 %) | 4 tokens per pass (bundle replay) |
| Q4_K | 128 elements x 4 tokens / cycle | 1.0 | 75 % | 4 tokens per pass |
| Q6_K / lm_head | 128 elements x 4 tokens / cycle | 1.458 | DDR-bound (109 %) | 4 tokens per pass |
| BF16_RAW | 36 lanes x 1 token | 1.0 | 75 % | token-serial (row replay) |
| BF16_FOR32 | 1 block (32 bf16, avg 389 b) / cycle | ~0.68 | ~51 % | token-serial |
| F32 | 36 lanes x 1 token | 2.0 | DDR-bound | token-serial |

Measured (compact vectors, TB EMIF model with 15 % random `ready` stalls): stream-phase EMIF
utilization 81-85 % (the stall model caps it at 85 %); with `+STALL=0`: 98.7-99.5 % on the large
B = 1 cases (fused FFN 99.5 %, BF16_RAW 99.35 %, FOR32 99.0 %, F32 98.7 %): the streamer
saturates the channel. Compact regions (<= 4,800 words) fit the 2,048-word ring, so their
steady-state engine limits (table above) only show on full-size regions.

## Resources (Quartus Prime Pro 25.1 synthesis, 10AXF40AA: 427,200 ALMs, 1,518 DSPs, 2,713 M20Ks)

`pwsh fpga/sim/quartus_syn_check.ps1 -Full` (standalone core, virtual pins): **successful,
0 errors**; 35 warnings, all benign: 8 x 276027 (dual-clock ring RAM read-during-write
undefined: a ring word is never read before the Gray-synchronized write count covers it),
25 x 276020 (pass-through logic added for small register arrays / FIFOs inferred as RAM),
13024 + 13410 (`err_flags[3,4,6..8,10..30]` stuck at 0: DDR-not-ready, PCIe, timeout, abort
and quiesce are raised by the WP-2.2b shell, not by the core).

| | Synthesis |
|---|---:|
| Logic (ALMs, estimate) | **251,418 (59 %)** |
| Registers | 222,302 |
| DSP blocks (post-merging estimate) | **539 (36 %)** |
| Block memory bits | 9,718,128 (~17.5 % of 55.6 Mbit, ~520 M20K) |

| Block | ALUTs | Registers | DSP | Memory bits |
|---|---:|---:|---:|---:|
| `ternary_ptq1_core` (per channel) | 72,824 | 35,447 | 178 | 13,456 |
| `dsp_quant_core` incl. FOR-32 (per channel) | 77,727 | 45,237 | 132 | 136,032 |
| `fp32_assist_unit` (FWHT + SiLU + Q8_0) | 53,650 | 33,686 | 20 | 71,356 |
| `tf_act_loader` | 14,588 | 5,438 | 3 | 0 |
| `tf_topk_filter` | 12,539 | 12,485 | 0 | 256 |
| `ddr_burst_streamer` (2 rings) | 5,757 | 6,695 | 0 | 2,359,296 |
| activation banks (2 x 4 x 512 x 1200 b) | 0 | 0 | 0 | 4,886,528 |
| result RAMs (2 x 8 x 4096 x 32 b) | 0 | 0 | 0 | 2,097,152 |

The 7b x 8b K-quant MAC products and the BF16 8x8 significand products carry
`multstyle = "logic"` (without it Quartus put them in DSP blocks: 1,471 DSPs, 97 %).

## Timing notes for WP-2.2b (200 MHz core / 266.67 MHz EMIF)

* Arithmetic pipelines are registered at every stage (FMA 5, add 4, div 30, SiLU 84,
  normalize/round 2); the 24x24 significand products are DSP-registered. Wide carry paths
  (104-, 136-bit accumulator adds) are single-cycle: split into 2 carry-pipelined halves if they
  fail (the 384-bit FP window already uses carry-save + a 4 x 96-bit resolver).
* Single-cycle loops to watch: FOR-32 walker (`p <- p + 268 + 32k(p)`: 576-bit nibble select +
  10-bit add; the planned 2-block/cycle version precomputes len2[q] for every nibble position
  so the loop is one 144:1 select + add), Q6_K 12-way block extraction (1680-bit mux, register
  before / after), PTQ1 9-way group mux, Top-K 32-entry insertion compare.
* `tf_fx_round_f32 #(W = 384)` (FP rows) has a 384-bit LZC + 409-bit select in 2 stages; it is
  used at most once per row (>= 8 cycles): a multicycle constraint or a third stage is cheap.
* Constant divisions (`/ 576`, `/ 72`, `/ 36`, `/ 18`) appear only in per-row / per-descriptor
  setup paths (FOR-32 pass start, validation): multicycle or one register stage each.
* CDC: per-channel `chX_clk` domains only touch the ring write port, the Gray write counter,
  the start toggle (quasi-static config) and the release-pointer handshake (`tf_cdc_bus`);
  set_max_skew / false-path constraints for `tf_sync` chains (SYNCHRONIZER_IDENTIFICATION
  attribute) and the quasi-static `cfg_*` buses.
* The EMIF tile prefers a register next to the I/O column: `chX_read` / `chX_addr` are
  registered here; keep the Lab 05 `ddr_port` capture + FIFO stage in front of the EMIF.

## Verification (Questa Sim-64 2024.1, `pwsh fpga/sim/run_sim.ps1`)

* `vlog -sv -lint`: 0 errors, 0 warnings (RTL + testbenches); vsim: 0 errors, 0 warnings.
* `tb_fp32_units` vs x86 vectors from `fpga/sim/ref/fp32_ref_gen.cpp` (same SSE / AVX2 / FMA /
  F16C instructions as M3, incl. specials, subnormals, cancellation, ties): fp16 <-> fp32
  65,536 x 2, add / sub 100,338, FMA / mul 101,000, div 100,121, `ggml_v_silu(g) * u` 25,024,
  `quantize_row_q8_0` 1,562 blocks, FWHT-512 vs M3 `dbg_xr` 64 blocks: **0 mismatches**.
* `tb_matrix_core`: all 39 compact WP-2.1 vectors (13 cases x B = 1, 4, 16; EMIF model with
  24-cycle latency, 15 % random `ready` stalls, random act / out back-pressure): **39 / 39 PASS**,
  every output word bit-identical to `out_exact`, rel L2 vs M3 `out_ref` 5.0e-8 .. 7.9e-7
  (fused FFN 7.98e-8 .. 8.74e-8), lm_head Top-K indices 168 / 168.
* Quartus Prime Pro 25.1 on 10AXF40AA: Analysis & Elaboration 0 errors, 0 warnings
  (`pwsh fpga/sim/quartus_syn_check.ps1`); full synthesis successful, 0 errors (`-Full`, see
  Resources).

## Known v1 limits (documented, validated as BAD_SHAPE)

* PTQ1 K in {512, 1024, 2048}; Q4_K / Q6_K K <= 4096 (multiple of 256); FOR-32 R <= 4095;
  activation rows 32-byte aligned; activation lines <= 512 per bank (B x LPT / 4);
  non-Top-K outputs B x rows_per_ch <= 32,768 words per channel (larger ops: split or stream).
* Q4_K and BF16_RAW run at 1 word / cycle / channel, FOR-32 at 1 block / cycle (see table):
  2x MAC array (Q4_K) and the 2-block FOR-32 walker are the WP-2.2b throughput items.
