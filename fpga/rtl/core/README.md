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
(WP-2.2b P1 replaced both: the K-quant products are explicit 2-product `m18x18_sumof2` DSP
blocks, 512 in total, and the BF16 products share the F32 DSPs; see "P1" below.)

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
  2x MAC array (Q4_K) and the 2-block FOR-32 walker are the WP-2.2b throughput items (evaluated
  and deferred in WP-2.2b, see `reports/m4-wp22-rtl-fit.md`).

## WP-2.2b changes (bug fix + timing closure; numerics unchanged)

All changes keep every output bit-identical: 39 / 39 golden vectors bit-exact to `out_exact`
after each step, plus the full-shell testbench (104 checks, 44 golden descriptors).

* **Bug fix:** `NT` (4-token tiles) was 4 bits: for B = 61..64 it wrapped to 0, so the
  activation-line `BAD_SHAPE` check was skipped and an `OP_LM_HEAD_Q6K` Top-K descriptor would
  have programmed 0 streamer passes. Found by the full-shell testbench (B = 64, K = 8192 F32
  descriptor accepted with err 0); now 5 bits (`tile` compare widened).
* **No dividers.** Quartus maps `/` and `%` by non-power-of-two constants to single-cycle
  `lpm_divide` carry arrays (26 instances, 30-100 ns). Replacements, all exact over the full
  operand range (checked exhaustively):
  * `tf_matrix_core`: decode states `S_DEC0..S_DEC4` (5 cycles per descriptor) compute the
    derived configuration into registers: `rpb` is a power of two (shift);
    `ceil(630 kb / 72) = (35 kb + 3) >> 2`; `x / 72`, `x / 36`, `x / 18` (x < 2^17) and
    `x / 3` (x < 2^26) as `floor(x * m / 2^k)` with m = 116509 (k = 23 / 22 / 21) and
    m = 44739243 (k = 27), each product register-to-register; `lmode`, `lpt`, the expected word
    count, `NT * lpt`, `B * R` and the validation result `verr` are registered.
  * `tf_act_loader`: units per row of the BF16 / F32 formats = the core's `lpt`
    (`ceil(2K / 144) = ceil(K / 72)`, `ceil(2K / 128) = ceil(K / 64)`, `ceil(4K / 144) = ceil(K / 36)`);
    row bytes and `B *` row bytes are registered from the quasi-static mode / K.
  * `dsp_quant_core`: Q6_K bundles `ceil(R / 3)` come from the core (`rows3` port); the Q6_K
    span is `q6_off >= 7 ? 4 : 3` and the 6-byte offset a 12-entry select.
  * `for32_bf16_unpacker`: one shared registered product `floor(y * 14913081 / 2^k)`
    (y / 9 for k = 27: `x / 576 = (x >> 6) / 9`; y / 18 for k = 28), state `S_INIT` and 7
    directory phases per row pass; `row_start % 576` from the quotient's low bits.
* **Pipelining** (latency only; every stage carries its valid / metadata):
  * `tf_fx_round_f32_p4` (new, 4 stages: segment leading-one / OR summaries, segment select,
    32-bit-granular window select + whole-segment sticky, fine shift + partial sticky + round)
    replaces the 2-stage `tf_fx_round_f32` for the wide accumulators (PTQ1 W = 104 x 8, Q-K
    W = 136 x 2, FP W = 384 x 2) and inside the FP32 units (W = 77 / 28 / 27);
    `run_sim.ps1 -FxRound`: 400,000 random vectors per width (136, 384), 0 mismatches against
    `tf_fx_round_f32`; the FP32 units still match the x86 vectors (`-FpUnits`).
  * FP32 assist units: add 4 -> 8, FMA 5 -> 10, div 30 -> 33 cycles (input registers, order /
    align, add / magnitude and leading-zero / normalize split into separate stages). The SiLU,
    FWHT and Q8_0 schedules use `FP_LAT_ADD / FMA / DIV` from `tf_core_pkg`.
  * Q8_0 quantizer: the beat `max |x|` is a registered tree; `f32_to_f16_rne` (scale) and
    `f32_rne_int8` (quants) are split into 2 register stages with narrow arithmetic
    (`*_a` / `*_b` in `tf_core_pkg`; `-FxRound` checks `f == b(a(x))` for 571,904 values).
  * Q8_0 line scales (`q80_line_scales`: min of 4 exponents, 4 shifts, 41-bit negates) are
    inserted 2 stages after the line register in `tf_act_loader` and in the assist line packer.
  * |acc| before rounding: two's-complement negate in carry-pipelined segments (PTQ1 2 x 52,
    Q-K 2 x 68 after a lane-select register, FP 4 x 96).
  * Q-K path: 7b x 8b products registered (c4a) before the balanced sums of 8 (c4b); group sums
    (c5a), scale products (c5b) and the half-integer sums (c5c) in separate stages; the term
    sign is applied to the 29-bit X (k1) instead of negating the 64-bit product (k2).
  * FP path: the group exponent max is a 2-stage tree (was a 36-deep compare chain); align and
    sign in separate stages; balanced 6-input sums; the token-window placement amount is
    computed one stage early and the 384-bit placement is a 32-bit-granular shift then a 0..31
    shift (`sext456(x) << (sh + 72)`, bits [72 +: 384]).
  * PTQ1: the 8-element ternary sums are balanced trees (were 8-deep add / sub chains); the
    signed weight-scale significand is registered before the 57 x 13 product.
  * `tf_act_loader`: the per-token exponent anchor (max over a unit's 36..72 elements, was a
    compare chain) is a 4-stage tree on the registered line image + running max; `busy`
    covers it. The unit-extraction control uses two registered differences (`ahead` =
    rcvd - us, `rem` = row_end - us) instead of 32-bit adds / compares on every cycle.
  * `tf_topk_filter`: insertion requests (list, value, index, order key) are registered before
    the compare / shift loop; `ins_busy` keeps the tile FSM waiting until the last one lands.
  * FOR-32 walker: the width nibble is a 144:1 select by `p[9:2]` (positions are nibble aligned;
    a misaligned row start is now a decode error) and the next position for each of the 16
    nibble values is precomputed from `p`, so the loop is two selects.
  * `ddr_burst_streamer` (EMIF clock): the request credit is registered from registered
    counters with a margin of 2 (ring / outstanding limits effectively 2 lower).
  * Result RAMs: write and read requests are registered (read latency 3, output-stream /
    SwiGLU delay lines + 1); the output token base is kept incrementally (no `t * len`
    multiply); the result-RAM row stride / segment length are decode registers.
  * DSP-engine ring base: a register (`dq_rb`, Top-K tiles: `op_base + tile_acc` with
    `tile_acc += words` per tile) instead of `op_base + tile * words`; the FOR-32 unpacker
    registers its ring base / word count / first data word at start.
* **Physical structure** (full-chip fit iterations 3 / 4; the first full fits failed on routing
  distance and inferred memories, not on logic depth - see `reports/m4-wp22-rtl-fit.md` section 5):
  * *No inferred small memories.* Arrays that are indexed by a variable were inferred as M20K /
    MLAB blocks with an unregistered ~2 ns read at fixed column locations (the PTQ1 accumulators
    `acc` / `dbank`: 4 deep x 1664 b = 85 M20Ks inside the accumulate loop). They are now
    `(* ramstyle = "logic" *)` registers: `tf_fifo_reg`, PTQ1 `acc` / `dbank`, Q-K `qacc`, the
    Top-K lists, the Q8_0 block queue, the short FWHT stage memories, the per-engine `emax`
    copies; the shell project sets `AUTO_SHIFT_REGISTER_RECOGNITION OFF` (delay lines stay in
    flip-flops). The activation banks and the ring banks use their M20K output registers
    (`tf_sdp_ram` / `tf_sdp_ram_dc` `OREG = 1`, read latency 2).
  * *Hop registers* (`tf_pipe`: plain flip-flops, `dont_merge`, never a shift-register RAM) on
    every bus between an engine and the core / ring / activation banks, one set per engine:
    command + start (`HOP_CMD` = 2), window request (2), window data (2), activation request (3),
    activation data (1), results (1), `avail` (2), status (1), local resets (2), activation line
    writes (1 + 2 per channel), loader command (1). Latencies are constants of `tf_core_pkg`:
    the window arrives `WIN_LAT` = 7 cycles after the request (was 2) and the activation lines
    one cycle earlier; the engines' issue-metadata delay lines, the FOR-32 block delay and the
    unpacker's response tracking are derived from `WIN_LAT`.
  * *FOR-32 unpacker:* window requests overlap (the word buffer is 12 deep, was 8, so the
    walker is not starved by the longer window latency: 5,229 instead of 7,474 cycles on
    `bf16for32_hc_attn_down_l0` B = 1); a word crossing is applied to the buffer one cycle late
    while the walker already reads one word further (both candidate width nibbles are selected
    in parallel); data requests are tested against registered state only (`left`, `dnext`,
    `droom`).
  * *Issue tests:* `avail - (base + offset + span) >= 0` is a short compare against a registered
    `room = avail - base` that follows the chunk / bundle base (PTQ1 and Q-K / FP sequencers).
  * *DSP input registers* have a ~1.2 ns setup time: no adder ends in one. PTQ1: the slot sums
    and V are registered in ALMs first (stages c5b / c7b); Q-K: group sums, then pair sums
    (c5p / c5a); the `tt * lpt`, `bn * rpb`, `tt * nb` address products are shifts or ALM
    multipliers; the FP 24 x 24 products have their own operand and result registers, and the
    exponent of a non-zero product is taken from the operands (a product is zero iff a factor
    is zero) instead of a 48-bit zero test.
  * *Exponent anchors:* each DSP engine has its own `emax` copy; the token is presented one
    stage ahead and the lookup is registered.
  * *PTQ1 ternary sums:* `-y = ~y + 1`, so the 8 terms of an octet are `y / ~y / 0` plus the
    count of negated terms: two levels of 3-input adders (35.8k instead of 41.4k ALMs per
    engine stand-alone).
  * *Top-K filter:* request capture, order key, compare (A) and shift / insert (B) are separate
    stages; A compares against the list as it will be after the insertion that is in B during
    the same cycle (forwarding), so insertions still land one per cycle in order.
  * *Rounder (`tf_fx_round_f32_p4`) stage 4:* `mant + 1` is selected by the round decision and
    the exponent candidates / overflow tests come registered from stage 3 (same result;
    `-FxRound` equivalence).
  * *Loader:* the 72 element exponents are registered (e0) before the max tree.
  * The matrix-core clock of the WP-2.2b shell is 175 MHz (`gen_qsys.ps1 -CoreMHz 175`); the
    throughput figures above are quoted for 200 MHz and scale with the clock where the core,
    not the EMIF stream, is the limit.
  * Stand-alone place & route at 175 MHz (registered wrapper, virtual pins, 10AXF40AA):
    `ternary_ptq1_core` +0.573 ns, `dsp_quant_core` +0.101 ns, `tf_topk_filter` +0.379 ns
    worst setup slack.
* **Iteration 5 (engine loops; latency only, numerics unchanged):**
  * Q-K / FP sequencer: `offset + span` of the current issue is a register (`need_q`, loaded
    with the value of the state the sequencer moves to: one add of a small increment per format)
    and the unit / tile / chunk limits (`kb - 1`, `3 kb - 1`, `kw - 1`, `kw - 2`, `n_tok - 1`,
    tiles - 1, chunks - 1) are registered, so the issue loop is one compare of two registers
    (simulation asserts `need_q == offset + span` on every issue).
  * FP path: the 64-bit alignment shift is a 16-bit-granular shift (`f3c`, zero for d >= 64)
    and a 0..15 shift (`f3a`), +1 cycle; the 6-input group / token sums use 3-input adders.
  * Top-K: "better" = `{key, ~index}` greater, one 64-bit compare per list entry.
  * FOR-32 unpacker: window responses land in a register first (`wd_q`, the 2,304-bit window has
    fanout 1 into it; response tracking at `WIN_LAT + 1`); the decode stage captures the three
    head words every cycle and applies a pending pop itself; the width nibble `kk` of the block at
    `p` is a register, loaded once per pass from `p + 8` and then from 9 candidates at
    `p + 276 + 32 v` selected in parallel (loop `kk -> p / pop` and `p -> kk`); the end-of-row
    check uses `p + 576 * pop` in the cycle after the last block. FOR-32 descriptors take
    0.6-2.2 % more cycles (one cycle per pass and window latency + 1).
* **P1 (WP-2.2b): K-quant products in DSP blocks, BF16 products on the F32 DSPs** (decision of
  the architect / project lead, 2026-12-08; numerics unchanged):
  * The 4 x 128 K-quant 7b x 8b products per channel (were 512 ALM multipliers,
    `multstyle = "logic"`) are 256 Arria 10 DSP blocks per channel in `m18x18_sumof2` mode:
    `tf_dsp_sumof2` instantiates the `twentynm_mac` atom explicitly (input registers = the c4
    operands `wq` / activation bytes of `a3`, output register = c4a, latency 2), so the fabric
    registers `wq4`, the activation bytes of `a4` and the 512 product registers are gone; the
    DSP adds each element pair, and the group sums of 16 products (8 DSP results, two levels of
    3-input adders) follow in one stage (c5p; the separate sums-of-8 stage c4b is gone).
  * The BF16 8 x 8 significand products (36 ALM multipliers per channel) use the lane's F32
    24 x 24 DSP product: the operand registers hold the F32 significands or the zero-extended
    BF16 ones (the formats are exclusive) and the BF16 product is the low 16 bits; no new DSPs.
  * Simulation uses Intel's model of the same atom: `run_sim.ps1` / `run_shell_sim.ps1` compile
    `eda/sim_lib/twentynm_atoms.v` + `mentor/twentynm_atoms_ncrypt.v` once into
    `fpga/sim/build/twentynm_ver` and link it (`vsim -L twentynm_ver`); `tb_dsp_sumof2`
    (`-FpUnits`) checks the atom against the exact signed sum: all 32,768 operand pairs of
    each multiplier, the K-quant ranges at the extremes and 1,000,000 random sets, 0 mismatches.
    Quartus requires `az_width = bz_width = 0` (no pre-adder) with every unused port
    unconnected; Intel's simulation model returns X for zero-width `az` / `bz`, so the
    simulation build ties 1-bit `az` / `bz` to 0 instead (`ifdef SYNTHESIS`; same multiplier,
    adder and register configuration).
  * Full-chip synthesis (shell + core + IP): ALM estimate 330,680 (77 %, was 345,934 / 81 %),
    485,632 registers (was 504,666), DSP blocks 1,017 / 1,518 (67 %, was 505); per channel the
    DSP engine dropped from 100.8k to 76.9k ALUTs.
* **P2 (WP-2.2b; latency only, numerics unchanged):** the P1 full-chip fit reached 164.5 MHz
  (`clk_core` 175 MHz: WNS -0.366 ns, 85 endpoints), and every failing path sat on a DSP
  boundary. Synthesis packs up to two registers in front of an inferred multiply into the DSP
  (input + pipeline register), so a register copy in front of a DSP does not keep logic out of
  its input register; the fixes put a logic level or an ALM stage between them instead:
  * *DSP operands from flip-flops (c4 / c4i):* the c3 decode (`mode`, `m3.h`, `blk3` -> `wq`,
    two logic levels) ended in the atoms' input registers (44 endpoints). The decoded weights and
    the activation lines are fabric registers again (`wq4`, `a4`: stage c4) and the atoms' input
    registers are a stage of their own (c4i, metadata `m4i`).
  * *Group sums (c4b / c5p):* one level of 3-input adders on the DSP pair sums is registered
    (`pp5`: 3 + 3 + 2 pair sums per group of 16 products) and the group sum `g5p` is one more
    3-input adder. In P1, three adder levels ran from the DSP output registers to `g5p`, which
    synthesis had packed into the input register of a Q6_K scale-product DSP 24 columns away
    (29 endpoints, the worst path).
  * *PTQ1 slot sums:* `isum` is two registered half sums (`ih5b`) plus one adder into `isum6`
    (the DSP input register of the c6 product). The plain copy `isum5b -> isum6` had been packed
    into the DSP, so the whole 4-input sum ended in its input register (10 endpoints).
  * *Loader:* the unit-position compares use `ahead[8:0]` (`ahead <= 352` while a unit is due).
  * *Activation write hop `u_aw`:* 3 stages (was 2; one 1,212-bit hop of channel 1 was a 5.7 ns
    route). An engine reads a line at least 4 cycles after it is written (loader busy /
    `as_lines` -> FSM -> command hop -> issue -> request hop).
  * Q-K pipeline +2 cycles (c4i, c4b). Full-chip synthesis: ALM estimate 339,013 (79 %),
    505,865 registers (+20.2k), DSP blocks 1,017.
