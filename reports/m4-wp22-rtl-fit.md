# M4 WP-2.2b — Flat Arria 10 shell: PCIe Gen3 x8 DMA + 2 × DDR4-2133 EMIF + `tf_matrix_core`, full-shell Questa simulation, Quartus 25.1 fit & timing

> Status: **Complete: all clocks meet setup and hold, `clk_core` 175 MHz (final build P2)** (2026-12-07 to 12-09). Base commit `b59c026` (WP-2.2a core `8c1b251` + WP-3.1a
> host). No board access: nothing was programmed, flashed or rebooted; `tf_shell.sof` is left for
> supervised JTAG bring-up.
> Tools: Quartus Prime Pro **25.1.0 Build 129 Patch 0.36 SC**, Questa Sim-64 **2024.1**.

## 1. Summary

| Deliverable | Result |
|---|---|
| Throughput polish (FOR-32 ×2 / Q4_K ×2) | **Not included** — full-design synthesis was already at **68 % ALMs** (291,069 / 427,200) without it; doubling would land at ~76–85 % (§2). WP-2.2a core architecture kept; one bug fix plus latency-only timing changes (§3.4). |
| Shell RTL (`fpga/rtl/shell/`) | `tf_pcie_poll_ring`, `tf_pcie_dma_engine`, `tf_ddr_port`, `tf_core_link`, `tf_ddr_gearbox`, `tf_shell_prims`, `tf_shell` (§3, timing structure §3.6) |
| Full-shell Questa simulation | **104 / 104 checks PASS**, **44 / 44 golden cases bit-exact** to the DSP model (39 WP-2.1 compact vectors + 3 strided-output + 2 B = 64), rel L2 vs M3 ≤ 7.9e-7, Top-K index sets exact; `vlog -lint` 0 / 0, vsim 0 errors / 0 warnings (§4) |
| Core regression after the fix + timing changes | `run_sim.ps1 -Golden`: **39 / 39 PASS** (bit-exact); `-FpUnits`: FP32 units 0 mismatches vs x86 (add 100,338, FMA 101,000, div 100,121, SiLU 25,024, Q8_0 1,562 blocks, FWHT 64 blocks); `-FxRound`: pipelined rounding / conversions 1,371,904 vectors, 0 mismatches |
| Quartus project (`fpga/shell/`) | `make_qsys.tcl`, `gen_qsys.ps1`, `tf_shell.qpf/.qsf/.sdc`, `tf_shell_fit.sdc`, `build.ps1`, `sta_report.tcl`, `sta_fail.tcl` (§5) |
| Fit / timing | **Timing requirements met on every clock** (final build P2, §5.3): `clk_core` 175 MHz setup +0.490 ns (Fmax 191.4 MHz), PCIe `CORE_CLK_OUT` 256 MHz +0.057 ns, EMIF top / bottom +0.220 / +0.415 ns; worst hold +0.014 ns, recovery / removal / pulse width positive, no failing endpoint in any corner. 280,661 ALMs (66 %), 470,711 registers, 637 M20K (23 %), 1,017 DSP (67 %). Five full builds (it1–it3, P1, P2; §5.2) |
| `tf_shell.sof` | `fpga/shell/output_files/tf_shell.sof`, 36,930,035 bytes, SHA-256 `BBB61CDD93FE55F5F638F7180A9E9801DDFA9B8923BCB3D5596B02FD1717EB4F`, built from the working-tree RTL; not programmed (supervised JTAG bring-up, §6.2) |
| Power (`quartus_pow`, estimate) | **27.2 W** total on-chip at a fixed junction temperature of 85 °C: core dynamic 9.0 W, static 9.5 W, I/O 6.2 W, transceivers 2.5 W (vectorless, default toggle rates, confidence low; with the default cooling assumption the analyzer stops because Tj would exceed 100 °C, §5.5) |

## 2. Throughput-polish check (deliverable 1)

Decision: **keep the proven WP-2.2a `tf_matrix_core`** (as allowed by the task when the ALM / timing
budget is threatened). Data:

| Item | Value |
|---|---|
| Full-design synthesis estimate (core + shell + Platform Designer IP) | **291,069 ALMs (68 %)**, 262,666 registers, 541 DSPs (36 %) |
| of which `tf_matrix_core` | 432,958 ALUTs (93.6 % of all ALUTs), 663 DSPs pre-merge |
| Platform Designer IP (PCIe HIP soft logic, EMIF, bridges) / shell RTL | 16,789 / ~13,600 ALUTs |
| `dsp_quant_core` per channel (WP-2.2a synthesis) | 548 logic multipliers = 25,328 ALUTs, FOR-32 unpacker 12,079 ALUTs, own alignment / accumulation logic ~37,000 ALUTs |
| FOR-32 2 blocks / cycle (2-block walker + 2× BF16 lanes, both channels) | ≈ +54K ALUTs ≈ **+35K ALMs (+8 %)** (estimate) |
| Q4_K 2 words / cycle (2× 512 7b×8b logic MACs + adder trees, both channels) | ≈ +62K ALUTs ≈ **+40K ALMs (+9 %)** (estimate) |
| Resulting estimate | ~76 % (FOR-32), ~77 % (Q4_K), ~85 % (both) — above the ~70 % comfort line |
| Routing pressure already without it | standalone core fit (exploratory, 200 MHz): router peak demand **186 %** long high-speed wires (X72–79, Y91–97), 96 % short wires |

What the polish would buy (decode, FPGA half of trunk + `lm_head` of the frozen map, 2 channels,
EMIF peak 38.4 GB/s, lab-measured sustained 36.5 GB/s; **estimates**):

| Format (FPGA half) | MB / token | Engine rate @ 200 MHz | Time now | ×2 engine |
|---|---:|---|---:|---:|
| BF16_FOR32 (`hc_*`, indexer, `ssm_beta_alpha`, `output_hc_*`) | 265.8 | 0.675 w/c/ch → 19.4 GB/s | 13.7 ms | 7.3 ms (DDR-bound) |
| Q4_K | ~220 | 1.0 w/c/ch → 28.8 GB/s | 7.6 ms | 6.0 ms (DDR-bound) |
| Q6_K (incl. `lm_head`) | ~400 | DDR-bound | 11.0 ms | 11.0 ms |
| F32 (router) | 42 | DDR-bound | 1.2 ms | 1.2 ms |
| **Total** | **928** | | **33.5 ms** | **25.4 ms** |

So FOR-32 ×2 is worth ~6.4 ms/token and Q4_K ×2 ~1.6 ms/token (estimates) — a real M5 item
(the host's 50 % side streams its half in ~24 ms), recommended as a follow-up WP on top of a
timing-closed shell, with the measured post-fit utilization of this build as its budget.
Gate G4 (sustained DDR4 ≥ 30 GB/s) does not need it: PTQ1_0 (1.56 w/c), Q6_K / `lm_head`
(1.46 w/c) and F32 (2.0 w/c) exceed the 1.333 w/c EMIF word rate at 200 MHz (and still at
175 MHz: PTQ1_0 1.02×, Q6_K 0.96×, F32 1.31× of the EMIF rate).

## 3. Shell design

### 3.1 Structure and clocks

| File (`fpga/rtl/shell/`) | Clock(s) | Role |
|---|---|---|
| `tf_shell.sv` | all | board top: `tf_shell_sys` (PCIe HIP + 2 EMIF + IOPLL + temp sensor + 32 KiB scratch RAM), power-on pulses, PCIe / datapath reset distribution, temperature word, LEDs |
| `tf_pcie_poll_ring.sv` | PCIe | BAR0 register file (frozen map + debug words at `0x0C0..0x0D0`), doorbell, descriptor prefetch (8-deep FIFO), H2D request tags / beat router, serial executor, completion records, head write-back |
| `tf_pcie_dma_engine.sv` | PCIe | external descriptor controller: H2D landing ring (64 KiB), D2H packer + staging (64 KiB), `dma_rd_master` / `dma_wr_master` slaves, TXS writer, chunk-table window |
| `tf_ddr_port.sv` (×2) | EMIF user + PCIe | Lab 05 boundary (capture → 4-entry register FIFO → output register driving the EMIF), core / DMA ownership mux, DMA command (16) / return (32) MLAB async FIFOs, write-accept Gray counter |
| `tf_core_link.sv` | PCIe + core | descriptor toggle hand-off, activation FIFO + feeder (drops the beats of a descriptor the core rejects), result FIFO with an in-band DONE record, Gray-coded core time base |
| `tf_ddr_gearbox.sv` | PCIe | 256-bit beat ↔ 576-bit word (64-bit lanes, 1 beat / cycle, 4-deep output FIFO so no ready → shift-network path) |
| `tf_shell_prims.sv` | — | `tf_cdc_sync`, `tf_cdc_word`, `tf_cdc_count`, `tf_afifo` (SRU `sru_afifo` discipline), `tf_sfifo` |

| Clock | Source | Constraint |
|---|---|---|
| `clk_pcie` (`wys~CORE_CLK_OUT`) | HIP `coreclkout_hip` = 2.5 × refclk | refclk `clk_pcie1` constrained at **102.4 MHz (9.765 ns)** → derived core clock **256 MHz (3.906 ns)**: the ASUS X99-E reference is ~102.0 MHz (07_dma measured 255.02 MHz) |
| `clk_core` | IOPLL from `clk_100` | **175 MHz** (bottom of the task's 175–200 MHz range, §5.2; `gen_qsys.ps1 -CoreMHz 175`, mirrored into `CORE_CLK_HZ` / BAR0 `CLK_HZ` = 175,000,000) |
| EMIF top / bottom user clocks | EMIF IP | 266.667 MHz (IP SDC) |
| `clk_100` | AP20 | 10 ns |

### 3.2 Descriptor execution

* `DOORBELL = tail` (wrapped index, as `host/src/fpga/fpga_transport.cpp:225`); the prefetcher reads
  up to 8 descriptors per H2D request; `RING_HEAD` = fetch index (slots below it are reusable);
  head write-back writes it after each completed descriptor.
* One descriptor at a time, in ring order (`FL_FENCE` holds trivially):
  `OP_NOP` → record only; `OP_DMA_H2D_DDR` → landing ring → 256→576 gearbox → Ch0 words then
  Ch1 words, complete when every write is **accepted by the EMIF** (so a following GEMM on the
  same in-order command path reads the new data); `OP_DMA_D2H_DDR` → both channels' reads →
  576→256 gearbox → D2H; `OP_GEMM_*` / `OP_LM_HEAD_Q6K` → descriptor + activation beat count to
  the core, activations straight into `act_wr`, results to the D2H packer (row `t` at
  `out + t·stride`, packed rows merged into one transfer), in-band DONE record closes the op.
* Then the 16-byte `TfFpgaStatus` via TXS (dwords 1, 2, 3, then `seq_id`), unless `FL_NO_STATUS`.
* Shell checks: DDR ready / quiesce; DMA word ranges; host alignment (H2D sources and activations
  32 B, D2H destinations / strides 4 B, status 16 B) → `ERR_BAD_ADDR` (a misaligned status address
  gets no record). `DOORBELL` ABORT: in-flight descriptor finishes, the rest get `ERR_ABORTED`.
  `DOORBELL` RESET: `tail ← 0` at once, fetching / execution stop, and the reset completes
  (queued descriptors dropped, head ← 0, errors / halt / abort cleared) as soon as nothing is in
  flight — also after a halt or with descriptors still queued. `RING_CTRL[0] = 0` stops fetching
  **and** dequeuing (the in-flight descriptor completes). A descriptor whose own fetch fails (read
  status done = 0) halts the ring with `ERR_PCIE_READ` (its status address is not trustworthy).

### 3.3 Hard-IP usage

* Read DMA (H2D): descriptors ≤ 4 KiB, **never crossing a 4 KiB host page** (so never a 4 MiB
  window chunk) or the landing-ring end, always 32-byte granular (the envelope 07_dma proved).
  Beats land at their Avalon address in any order; a descriptor becomes visible to the in-order
  consumer when its status (matched by ID through a done bitmap, any order) is back; 32 live IDs.
* Write DMA (D2H): one descriptor per row × 4 KiB host page. The packer keeps staging byte S ≡ host
  byte D (mod 4096), so src ≡ dst (mod 32) — the mover never realigns, unaligned heads / tails use
  its native `SEND_HEAD` / `SEND_TAIL` byte enables (`altpcieav_dma_wr_readmem_2.sv`). Staging
  beats are released in order on write status ("after the last TLP").
* readyLatency-3 issue rule, statuses registered once, TXS single-dword writes, `seq_id` last:
  exactly as `07_dma/dma_engine.sv`.

### 3.4 Core changes (bug fix + timing closure; numerics unchanged)

The WP-2.2a core had only been simulated and synthesized; its first place & route in the shell
(§5.2) showed that several stages were far beyond a 5 ns cycle (constant dividers mapped to
`lpm_divide` carry arrays, 36- / 72-deep compare chains, 384-bit normalize / round in two
stages). Every change below is latency only — the arithmetic is the same, and after each step
the 39 golden vectors stayed **bit-identical to `out_exact`** and the FP32 units matched the x86
reference vectors (details: `fpga/rtl/core/README.md`, "WP-2.2b changes").

| Area | Change |
|---|---|
| Bug fix | `NT` (4-token tiles) 4 → 5 bits: B = 61..64 wrapped to 0 (activation-line `BAD_SHAPE` check skipped, `OP_LM_HEAD_Q6K` Top-K would program 0 passes). Found by the shell TB. |
| Dividers (26 × `lpm_divide`) | decode states `S_DEC0..4` (5 cycles / descriptor) with registered reciprocal products (`/72 /36 /18`: m = 116509, k = 23 / 22 / 21; `/3`: m = 44739243, k = 27; checked for every operand value), identity `ceil(630 kb / 72) = (35 kb + 3) >> 2`; FOR-32 `/576`, `/18` through one shared registered product (m = 14913081, k = 27 / 28); loader units per row = `lpt` |
| Wide normalize / round | new `tf_fx_round_f32_p4` (4 stages, segment leading-one / sticky summaries) for W = 104 (PTQ1), 136 (Q-K), 384 (FP), 77 (FMA), 28 (add), 27 (div); equivalence test `run_sim.ps1 -FxRound`: 800,000 vectors, 0 mismatches |
| Magnitudes | two's-complement negates carry-pipelined (2 × 52, 2 × 68, 4 × 96 bits) |
| Reductions | balanced trees instead of chains: PTQ1 8-term ternary sums, FP group exponent max (36 → 2-stage tree), loader exponent anchor (72-deep chain → 4-stage tree on the registered line), Q8_0 max abs(x), 6-input FP sums |
| MAC paths | K-quant 7b × 8b products registered before their sums; group sums, scale products and half-integer sums in separate stages; term sign applied to the 29-bit operand (not the 64-bit product); PTQ1 signed scale significand registered before the 57 × 13 product |
| FP window | placement amount one stage early, 384-bit placement as a 32-bit-granular + 0..31 shift |
| FP32 assist units | add 4 → 8, FMA 5 → 10, div 30 → 33 cycles (input registers, split order / align / add / negate, 4-stage rounding); SiLU / FWHT / Q8_0 schedules derive from `FP_LAT_*` in `tf_core_pkg` |
| Q8_0 line scales | `q80_line_scales` (min of 4 exponents, 4 shifts, 41-bit negates) moved out of the loader's extraction cycle and the assist line packer into 2 registered stages |
| Q8_0 quantizer | per-beat max abs(x) as a registered tree; `f32_rne_int8` / `f32_to_f16_rne` (written with 32-bit `int` arithmetic: ~15 ns) split into 2 stages with narrow arithmetic; `-FxRound` checks `f(x) == b(a(x))` for 571,904 values per function |
| Loader control | `us + U <= rcvd`, `352 - (rcvd - us)` and `row_end - us` replaced by two registered differences (`ahead`, `rem`) |
| Top-K | insertion requests registered before the compare / shift loop (`ins_busy` holds the tile FSM) |
| FOR-32 walker | nibble-aligned 144:1 width select + 16 precomputed next positions (loop = two selects); misaligned row start = decode error |
| Result RAMs / output | registered write and read requests; output token base kept incrementally (no `t × len` multiply) |
| DSP ring base | register `dq_rb` (Top-K tiles: `op_base + tile_acc`, `tile_acc += words`) instead of `op_base + tile × words` feeding the FOR-32 unpacker's address adders; the unpacker registers base / count at start |
| Streamer (EMIF clock) | request credit registered from registered counters (margin 2 entries) |
| Physical structure (it3, §5.2) | hop registers `tf_pipe` (`dont_merge`) on every bus between the big blocks, latencies in `tf_core_pkg` (window `WIN_LAT` = 7, activation 6, command 2, results 1, local resets 2); M20K output registers on the ring and activation banks; small variable-indexed arrays in registers (`ramstyle "logic"`); `AUTO_SHIFT_REGISTER_RECOGNITION OFF` |
| Engine stages (it4) | PTQ1 ternary sums as `~y` + negated-term count with 3-input adders, slot / V sums registered before the DSP inputs; DSP engine: Q-K group sums one adder level per stage, FP operand / product registers, exponent of a non-zero product from the operands, registered `emax` lookup; FOR-32 word buffer 12 deep with the pop applied one cycle late; Top-K compare and shift / insert in separate stages with forwarding; loader exponents registered before the max tree |
| Engine loops (it5) | DSP-engine issue test from two registers (`need_q` = offset + span of the next state, registered limits); FP alignment as a 16-bit-granular + 0..15 shift; Top-K "better" as one 64-bit compare `{key, ~index}`; FOR-32: landing register for the 2,304-bit window, three-word decode capture, registered width nibble with 9 parallel next-block candidates (FOR-32 descriptors +0.6–2.2 % cycles) |
| **P1: DSP blocks** (architect decision, 2026-12-08) | the 1,024 K-quant 7b × 8b products (were ALM multipliers) are 512 explicit `twentynm_mac` blocks in `m18x18_sumof2` mode (`tf_dsp_sumof2`: operands in the DSP input registers, the element-pair sum in the DSP, output register; the separate sums-of-8 stage removed); the 72 BF16 8 × 8 significand products use the lanes' F32 24 × 24 DSPs (zero-extended operands, exclusive formats). Simulation links Intel's `twentynm_mac` model (`tb_dsp_sumof2`: 1,066,309 operand sets, 0 mismatches) |
| **P2: DSP boundaries** (after the P1 fit, 2026-12-08) | DSP operands from fabric flip-flops: decoded weights `wq4` and activation lines `a4` registered (c4), the atoms' input registers a stage of their own (c4i); K-quant group sums as one registered level of 3-input adders on the pair sums (`pp5`) plus one adder into `g5p`; PTQ1 slot sums as two registered half sums plus one adder into the DSP input register `isum6`; loader position compares on `ahead[8:0]`; activation-write hop `u_aw` 3 stages (Q-K pipeline +2 cycles; why: §5.2) |

### 3.5 Clock-domain crossings and SDC

Every crossing uses one of: `tf_cdc_sync` (first stage `tfcdc_s0`), `tf_cdc_word`
(`tfcdc_hold → tfcdc_bdata`), `tf_afifo` (`tfaf_mem → tfaf_rdata`), `tf_cdc_count` (Gray), or the
core streamer's own structures (`u_st`, `u_wg`, `u_rel`, quasi-static `cfg_*`). `tf_shell.sdc` cuts
exactly those register sets (no clock-group blanket cuts, so any unintended crossing would show
up as a violation) and reports a critical warning if a pattern matches nothing. The core's
`tf_delay` pipelines also use registers named `s[...]`, so the core's synchronizers are matched by
instance path, never by a bare `s[0]` pattern.

### 3.6 Shell timing structure (PCIe core clock 3.906 ns, EMIF user clocks 3.752 ns)

The first full fit (§5.2) showed the shell's PCIe-domain paths failing by up to 3.6 ns, mostly
through small FIFOs that Quartus had mapped to M20K / MLAB (≈ 2 ns unregistered read in front of
the consumer), two 7 × 32-bit products in the executor, and 1–2 ns interconnect hops between the
executor (next to the hard IP) and the per-channel DDR ports (next to their EMIF banks). Changes:

* `tf_sfifo` storage in registers (`ramstyle "logic"`, ~12K registers in total).
* `tf_rslice` 2-entry register slices on every long hop: DDR command and return (PCIe side of each
  `tf_ddr_port`), activation input and result output (PCIe side of `tf_core_link`); local reset
  copies in the ports and the link.
* Executor: `B × act_rb` / `B × row_dw` as 2-step partial products (new state `E_DEC3`); BAR0
  writes registered once before the decode (a read issued right after still sees the write).
* D2H packer: a page-closed segment's next host address is the next 4 KiB page (staging ≡ host
  mod 4096) instead of an add chain; 256→576 gearbox keeps `left != 0` registered; the 64 KiB
  landing / staging rings get a third read register (their M20Ks span many columns).
* `fpga/shell/tf_shell_fit.sdc`: fitter-only setup over-constraint (PCIe +0.3 ns, EMIF user
  +0.2 ns, `clk_core` +0.2 ns), read after the IP SDC files; sign-off STA uses the real
  constraints. (Intel's own AVMM DMA logic also missed 3.906 ns by 1.0 ns in the first fit: a
  3,436-fanout read enable routed across ~37 columns.)

## 4. Full-shell Questa simulation

### 4.1 Testbench (`fpga/sim/tb_shell.sv`, `fpga/sim/run_shell_sim.ps1`)

The DUT is the real board top `tf_shell` (resets, temperature, LEDs, register file, ring, DMA
engine, core link, `tf_matrix_core`, both `tf_ddr_port`s). The generated Platform Designer system
is replaced by a behavioral `tf_shell_sys` with the **same 135 ports** (names, widths and directions
checked against the generated `tf_shell_sys.v`):

* clocks: PCIe core 256 MHz, `clk_core` 175 MHz (DUT `CORE_CLK_HZ` = 175,000,000 as in the build), EMIF top / bottom 266.667 MHz (independent
  phases); PCIe application reset, IOPLL lock, EMIF calibration sequencing.
* BAR0 master on `regs_br_m0` + 32 KiB scratch model; TXS slave (random `waitrequest`).
* read mover: readyLatency 3, 6-deep FIFO, `ready = count < 3` (violation = failure), shuffled
  1..16-beat bursts with gaps, status after the last write, **every 4th descriptor pair completes
  in swapped order**, 32-byte-granularity and 4 KiB-page checks, poison ranges (status done = 0).
* write mover: same sink rules, the real mover's read pattern (unaligned 1-beat head at the
  unaligned address, 16-beat bursts, remainder burst, 1-beat dword tail), dword-exact host writes,
  ≤ 2 live descriptors, checks src ≡ dst (mod 32) and 4 KiB pages.
* two EMIF models: 576-bit burst-1 Avalon slaves, 10 % random `waitrequest_n`, 22–30-cycle in-order
  read latency, ≤ 64 outstanding, all-ones byte-enable check.

### 4.2 Results (`run_shell_sim.ps1` on the final P2 RTL, 6 min 8 s alongside the core regression, **104 / 104 checks PASS**, vsim 0 errors / 0 warnings)

| Test | Checks | Result |
|---|---|---|
| T1 BAR0 contract | `SHELL_ID 0x54460100`, `CAPS 0x11`, `CAPS2 0`, `PORT_INDEX 0`, `ID 0x50434945`, `VERSION 0x00010000`, `CLK_HZ 175000000`, `ACT_BUF_BYTES 307200`, `CHUNK_SHIFT 22`, `CHUNK_COUNT 64`, `DDR_INFO 0x08551948`, `DDR_WORDS_CH 2^25`, `DDR_WORD_BYTES 72`, `DDR_CLK_HZ 266666667`, `DDR_STATUS 0x103`, `STATUS` (DDR ready, idle), `SCRATCH`, `MAP_HASH`, scratch RAM `0x8000 / 0xFFFC`, time base, `TEMP` code latched | 21 / 21 |
| T2 `OP_NOP` doorbell → TXS record | seq / err / **cycles = 4** core cycles, head write-back = tail, `RING_HEAD`, `DESC_DONE`, window-mode (bit 63) status address via the chunk table | 8 / 8 |
| T3 `OP_DMA_H2D_DDR` → `OP_DMA_D2H_DDR` loopback | 8 cases on both channels: (c0, c1) = (1, 0), (0, 1), (5, 3), (7, 11), (100, 37) at the **top of DDR** (word 2^25 − 100), (513, 1029), (63, 65) through the **host window crossing chunk 63 → 0 and 4 → 5**, (2049, 2050); dword-offset destinations (`+4`, `+8`, `+0xC`, `0x3F9C` crossing a page); guard dwords around every destination; DDR contents per channel checked; `FL_NO_STATUS` on alternating H2D ops | 8 / 8, 0 bad words |
| T4 golden vectors (one doorbell: `OP_DMA_H2D_DDR` weights to relocated odd word addresses, then the GEMM) | 39 compact WP-2.1 vectors + 3 strided outputs (`aux32` = row + 36 / + 4 / + 4108 B) + 2 B = 64 (LM_HEAD Top-K, Q4_K) | **44 / 44**, every word bit-exact to `out_exact` |
| T5 error paths | bad op → `0x80000001`; DDR range overflow / misaligned H2D source → `0x80000002`; core `BAD_SHAPE` (B = 0) and `BAD_OP` (act_fmt) in one batch; `ERR_SEQ`, sticky `ERR_FLAGS` union `0x80000007`, W1C; a B = 64, K = 8192 F32 descriptor rejected by the core after the shell fetched **2 MiB of activations (65,536 beats dropped)** | 10 / 10 |
| T6 ring wrap | 16-entry ring, batches of 5 / 9 / 11 / 15 NOPs (`FL_NO_STATUS` except the last), `DESC_DONE` +40 | 5 / 5 |
| T7 robustness | ring disabled mid-batch: in-flight op completes, 2 prefetched NOPs never run; RESET with queued descriptors; descriptor-fetch read error → halt, no record, `ERR_FLAGS 0x80000010`; RESET recovers; H2D source read error → record `0x80000010` | 8 / 8 |

Golden vectors through the shell (cycles = core cycles of the whole descriptor incl. activation
fetch and output write; core = the matrix core's own count; simulation models, not hardware):

| case | B | format | rel L2 vs M3 | bit-exact vs DSP model | Top-K | cycles | core |
|---|---:|---|---:|---:|---:|---:|---:|
| `ptq1_gate_l0` | 1 | PTQ1_0 | 1.30e-07 | 32/32 | 0/0 | 309 | 284 |
| `ptq1_up_l0` | 1 | PTQ1_0 | 1.14e-07 | 32/32 | 0/0 | 310 | 284 |
| `ptq1_down_l0` | 1 | PTQ1_0 | 6.64e-08 | 32/32 | 0/0 | 167 | 141 |
| `ptq1_ffn_l0` | 1 | PTQ1_0 FFN | 7.98e-08 | 2048/2048 | 0/0 | 5558 | 5449 |
| `q4k_attn_q_l3` | 1 | Q4_K | 1.26e-07 | 32/32 | 0/0 | 532 | 505 |
| `q4k_ssm_out_l0` | 1 | Q4_K | 7.90e-07 | 32/32 | 0/0 | 919 | 894 |
| `q6k_qkv_gate_l0` | 1 | Q6_K | 7.71e-08 | 32/32 | 0/0 | 567 | 542 |
| `q6k_attn_v_l3` | 1 | Q6_K | 1.56e-07 | 32/32 | 0/0 | 568 | 542 |
| `bf16for32_hc_attn_down_l0` | 1 | BF16_FOR32 | 1.04e-07 | 32/32 | 0/0 | 5344 | 5319 |
| `bf16for32_idx_q_l3` | 1 | BF16_FOR32 | 4.97e-08 | 32/32 | 0/0 | 1752 | 1726 |
| `bf16raw_hc_attn_down_l0` | 1 | BF16_RAW | 1.04e-07 | 32/32 | 0/0 | 4500 | 4474 |
| `f32_router_l3` | 1 | F32 | 5.87e-08 | 32/32 | 0/0 | 1554 | 1528 |
| `lm_head_q6k` | 1 | LM_HEAD TopK | 5.34e-07 | 16/16 | 8/8 | 596 | 570 |
| `ptq1_gate_l0` | 4 | PTQ1_0 | 1.28e-07 | 128/128 | 0/0 | 634 | 602 |
| `ptq1_up_l0` | 4 | PTQ1_0 | 1.12e-07 | 128/128 | 0/0 | 633 | 600 |
| `ptq1_down_l0` | 4 | PTQ1_0 | 9.07e-08 | 128/128 | 0/0 | 298 | 265 |
| `ptq1_ffn_l0` | 4 | PTQ1_0 FFN | 8.57e-08 | 8192/8192 | 0/0 | 9477 | 9369 |
| `q4k_attn_q_l3` | 4 | Q4_K | 2.78e-07 | 128/128 | 0/0 | 839 | 807 |
| `q4k_ssm_out_l0` | 4 | Q4_K | 5.47e-07 | 128/128 | 0/0 | 1476 | 1443 |
| `q6k_qkv_gate_l0` | 4 | Q6_K | 9.18e-08 | 128/128 | 0/0 | 896 | 864 |
| `q6k_attn_v_l3` | 4 | Q6_K | 1.28e-07 | 128/128 | 0/0 | 897 | 864 |
| `bf16for32_hc_attn_down_l0` | 4 | BF16_FOR32 | 1.92e-07 | 128/128 | 0/0 | 20543 | 20511 |
| `bf16for32_idx_q_l3` | 4 | BF16_FOR32 | 1.16e-07 | 128/128 | 0/0 | 6233 | 6200 |
| `bf16raw_hc_attn_down_l0` | 4 | BF16_RAW | 1.92e-07 | 128/128 | 0/0 | 17343 | 17311 |
| `f32_router_l3` | 4 | F32 | 9.93e-08 | 128/128 | 0/0 | 5149 | 5117 |
| `lm_head_q6k` | 4 | LM_HEAD TopK | 2.55e-07 | 64/64 | 32/32 | 909 | 881 |
| `ptq1_gate_l0` | 16 | PTQ1_0 | 1.15e-07 | 512/512 | 0/0 | 1919 | 1854 |
| `ptq1_up_l0` | 16 | PTQ1_0 | 1.36e-07 | 512/512 | 0/0 | 1919 | 1854 |
| `ptq1_down_l0` | 16 | PTQ1_0 | 8.85e-08 | 512/512 | 0/0 | 731 | 666 |
| `ptq1_ffn_l0` | 16 | PTQ1_0 FFN | 8.74e-08 | 32768/32768 | 0/0 | 34825 | 34716 |
| `q4k_attn_q_l3` | 16 | Q4_K | 1.86e-07 | 512/512 | 0/0 | 2795 | 2729 |
| `q4k_ssm_out_l0` | 16 | Q4_K | 5.52e-07 | 512/512 | 0/0 | 5287 | 5222 |
| `q6k_qkv_gate_l0` | 16 | Q6_K | 6.15e-08 | 512/512 | 0/0 | 2919 | 2854 |
| `q6k_attn_v_l3` | 16 | Q6_K | 6.56e-08 | 512/512 | 0/0 | 2929 | 2863 |
| `bf16for32_hc_attn_down_l0` | 16 | BF16_FOR32 | 2.06e-07 | 512/512 | 0/0 | 81109 | 81044 |
| `bf16for32_idx_q_l3` | 16 | BF16_FOR32 | 9.82e-08 | 512/512 | 0/0 | 24178 | 24113 |
| `bf16raw_hc_attn_down_l0` | 16 | BF16_RAW | 2.06e-07 | 512/512 | 0/0 | 68708 | 68643 |
| `f32_router_l3` | 16 | F32 | 9.50e-08 | 512/512 | 0/0 | 19904 | 19839 |
| `lm_head_q6k` | 16 | LM_HEAD TopK | 7.84e-08 | 256/256 | 128/128 | 3222 | 3179 |
| `f32_router_l3` | 4 | F32 | 9.93e-08 | 128/128 | 0/0 | 5144 | 5118 |
| `q4k_attn_q_l3` | 16 | Q4_K | 1.86e-07 | 512/512 | 0/0 | 2744 | 2720 |
| `ptq1_ffn_l0` | 4 | PTQ1_0 FFN | 8.57e-08 | 8192/8192 | 0/0 | 9585 | 9477 |
| `lm_head_q6k` | 64 | LM_HEAD TopK | 7.84e-08 | 1024/1024 | 512/512 | 12447 | 12338 |
| `q4k_attn_q_l3` | 64 | Q4_K | 1.86e-07 | 2048/2048 | 0/0 | 10416 | 10306 |

(The last five rows: strided `f32_router_l3` B4 / `q4k_attn_q_l3` B16 / `ptq1_ffn_l0` B4, then the
two B = 64 cases built by repeating the B = 16 activation rows 4×.) Shell overhead per descriptor
in simulation is 24–110 core cycles (activation fetch, output D2H, TXS) on top of the core's own
count; on hardware the PCIe read round trip (~1 µs) dominates — `OP_NOP` is there to measure it.

Model totals for one full run: 3,439 read descriptors (12.85 MB), 229 write descriptors
(0.68 MB), 619 TXS writes, 624 BAR0 accesses, EMIF0 65,506 reads / 63,946 writes, EMIF1 65,973 /
58,513 — no readyLatency, FIFO-overflow, alignment, page-crossing, byte-enable or burst violation.

### 4.3 Bugs found by the shell simulation (all fixed)

| Bug | Where | Symptom → fix |
|---|---|---|
| `NT` 4 bits (B = 61..64 → 0) | WP-2.2a core | B = 64 over-size descriptor accepted with err 0 / LM_HEAD Top-K would hang → 5 bits (§3.4) |
| registered prefetch size one cycle stale across a RESET | `tf_pcie_poll_ring` | after RESET with pending descriptors the first fetch used the pre-reset count → stale ring slots executed → `pf_ok` guard |
| coarse PCIe-side time base (handshake snapshot every ~8 cycles) | `tf_core_link` | NOP measured 0 cycles → Gray-coded core-cycle counter crossing (±1 count, every PCIe cycle) |
| ring disable did not stop execution; RESET needed a fully drained ring | `tf_pcie_poll_ring` | found by auditing the WP-3.1a host code (`close()` frees buffers; `open()` sends one unverified RESET) → §3.2 semantics |
| last DDR word lost (`busy` dropped on the last input beat) | `tf_gb_256to576` | caught in review before simulation |
| TB-only: static queues in the write-mover model, host-address collision of a guard dword with the head write-back | `tb_shell.sv` | fixed; no RTL impact |

## 5. Quartus Prime Pro 25.1 build

### 5.1 Project and flow

| File (`fpga/shell/`) | Content |
|---|---|
| `make_qsys.tcl` | `tf_shell_sys`: PCIe HIP (07_dma parameters verbatim: Gen3 x8, Avalon-MM with DMA, `internal_controller_hwtcl 0`, MPS 256, 64-bit TXS, `1172:E003`, 64-bit prefetchable BAR0), `add_emif` ×2 verbatim from 05_ddr4 (DDR4-2133, 72-bit, ECC off), `altera_temp_sense`, IOPLL (`clk_core`), `regs_br` (BAR0 `0x0000-0x7FFF`, 15-bit), 32 KiB scratch RAM at `0x8000` on the PCIe clock; **no `pr_ip`**, no 50 MHz clock |
| `gen_qsys.ps1 -CoreMHz` | `qsys-script` + serial `qsys-generate` (parallel generation hangs on this host); writes `CORE_MHZ` and the QSF `CORE_CLK_HZ` together; keeps `tf_shell_fit.sdc` after the regenerated `IP_FILE` lines; this build: `-CoreMHz 175` |
| `tf_shell.qsf` | board section (configuration scheme + 307 pin / I/O assignments) **copied byte-for-byte** from `sru_shell.qsf` (diff-checked), seed 2, `SUPERIOR PERFORMANCE`, `SYNTHESIS=1` macro, sources, `CORE_CLK_HZ` |
| `tf_shell.sdc` | clocks (§3.1: `clk_pcie1` at 102.4 MHz → `CORE_CLK_OUT` / `pld_clk` 3.906 ns), PERST# / LED false paths, register-name CDC exceptions with an empty-match check (§3.5), temperature-sensor exceptions |
| `tf_shell_fit.sdc` | fitter-only setup over-constraint (PCIe +0.3 ns, EMIF user +0.2 ns, `clk_core` +0.2 ns), read after the IP SDC files; ignored by `quartus_sta` |
| `build.ps1` | `-Stage all / staged / syn / fit / sta / asm / pow`; never programs the board |
| `sta_report.tcl` | per-clock slack in every corner, Fmax, top paths, unconstrained paths, clock transfers, CDC collection sizes |
| `sta_fail.tcl` | census of failing setup (slow corners) / hold (fast corners) endpoints grouped by source → destination hierarchy |

Platform Designer port list: the generated `tf_shell_sys` has 135 ports; names, widths and
directions match `tf_shell.sv` and the simulation model exactly (script-checked).

Quartus 25.1 issue hit on the way: `quartus_fit --plan` (staged flow) aborts with
`Internal Error: PTI pti_tdb_builder.cpp:3070 FOUND ATOM WITH ZERO TIMING ARCS` on the EMIF
periphery↔core transfer registers (`u_ddr1|rv1`, then `u_ddr1|o_cmd[576]`) while committing the
*planned* snapshot's timing netlist (`fit2_fit_plan → write_out_tdb_netlist`). The monolithic
`quartus_fit` (the flow the Lab and SRU shells use; it does not commit intermediate snapshots)
runs through and is used for every result below.

### 5.2 Timing-closure iterations

Every full build is `quartus_syn` → `quartus_fit` (monolithic, seed 2, fitter-only over-constraint
`tf_shell_fit.sdc`) → `quartus_sta` → `quartus_asm` on the whole design; `sta_fail.tcl` then
groups every failing endpoint by source → destination hierarchy (the work list for the next RTL
step). Between full builds (5–6 h each on this 6-core host), single engines were placed and routed
stand-alone (registered wrapper, virtual pins, one 175 MHz clock, ~1 h) to check an RTL change
before spending a full build on it. Every RTL step was re-simulated (§4: `run_sim.ps1` golden /
FP units / rounding, `run_shell_sim.ps1`) before it was built.

| | it1 | it2 | it3 | P1 | **P2 (final)** |
|---|---|---|---|---|---|
| RTL | WP-2.2a core + shell v1 | + §3.4 logic depth, §3.6 shell | + physical structure (hop registers, M20K output registers, logic memories) | + it4 / it5 engine stages and loops + P1 DSP blocks (§3.4) | + P2 DSP-boundary stages (§3.4) |
| `clk_core` (fitter over-constraint) | 200 MHz (none) | 200 MHz (+0.2 ns) | 175 MHz (+0.1 ns) | 175 MHz (+0.2 ns; EMIF +0.2, PCIe +0.3) | as P1 |
| Synthesis ALM estimate | 291,069 (68 %) | — | — | 330,680 (77 %) | 339,013 (79 %) |
| Fit: ALMs / registers | 300,271 (70 %) / 247,810 | 277,664 (65 %) / 337,486 | 304,481 (71 %) / 460,857 | 279,524 (65 %) / 449,377 | **280,661 (66 %) / 470,711** |
| M20K / DSP blocks | 991 / 541 | 947 / 514 | 637 / 512 | 637 / 1,017 | 637 / 1,017 |
| Router peak demand (short / long wires) | 75 % / 165 % | 124 % / **200 %**, congestion warning 16684 | 105 % / 153 % | 104 % / 152 % | 100 % / 150 % |
| Fit time | 3:17:19 | 5:38:33 | 4:57:12 | 4:15:50 | 4:37:11 |
| `clk_core` setup WNS / TNS (ns) | **−85.727** / −1,465,144 | **−4.871** / −185,267 | **−1.118** / −4,653.9 (146.4 MHz) | **−0.366** / −9.105 (164.5 MHz) | **+0.490** / 0 (191.4 MHz) |
| PCIe `CORE_CLK_OUT` setup WNS (ns) | **−3.632** | **−0.368** | **−0.043** | +0.183 | +0.057 |
| EMIF top / bottom user clock setup WNS (ns) | **−0.222** / **−0.226** | **−2.294** / **−0.846** | +0.006 / +0.115 | +0.312 / +0.432 | +0.220 / +0.415 |
| Worst hold slack (ns) | +0.014 | **−0.665** (EMIF PHY); core −0.173, PCIe −0.147, EMIF user −0.391 | +0.013 | +0.014 | +0.014 |

The it1–it3 bitstreams were not kept (they miss timing); P1's is archived with its sources in `runs/wp22b-p1/` (it misses `clk_core`). Two more builds were started and
stopped: **it4** (it3 + engine stages, synthesis 345,934 ALMs / 81 %, 504,666 registers; stopped
during placement when stand-alone fits of its engines showed only +0.10 ns margin) and **it5**
(it4 + engine loops; stopped during synthesis by the project lead in favour of P1).

**it1 → it2.** The failures of the first fit were logic depth (`clk_core` −85.7 ns: 26 constant
`lpm_divide` carry arrays, 36- / 72-deep compare chains, 384-bit normalize / round, 8-deep PTQ1
add chains, `int`-typed `f32_rne_int8`) and, in the PCIe domain, shell FIFOs mapped to M20K /
MLAB, two chained 7 × 32-bit products in the executor and the executor ↔ DDR-port hops. All of
the logic-depth rows of §3.4 and §3.6 went into it2.

**it2 → it3.** With the logic depth gone, it2 was limited by distance: the worst paths had
**0 logic levels and 9.5–9.8 ns of routing** (activation M20Ks of one channel → the PTQ1 engine
of that channel, engine window requests → the ring banks next to the EMIF), and the router ran
out of long wires (200 %, warning 16684) and gave up hold fixes for it. The engines, the ring,
the activation banks and the loader each fill a large part of the device, so no placement makes
those buses short: it3 added the physical-structure row of §3.4 and moved `clk_core` to
**175 MHz** (the bottom of the task's 175–200 MHz range; DDR-bound formats still match or exceed
the EMIF word rate, §2), `gen_qsys.ps1 -CoreMHz 175`, `CORE_CLK_HZ` = 175,000,000.

**it3 → P1.** it3 met the EMIF clocks and hold everywhere; PCIe missed by 0.043 ns (D2H packer
dword count in the staging-address sum, fixed in the DMA engine) and `clk_core` by 1.118 ns in
137 name groups, all inside the engines (FOR-32 word buffer loop, DSP sequencer issue test,
K-quant pair sums, FP-lane products, Top-K insert, PTQ1 sums into the DSP input registers, loader
exponent tree). The engine rows of §3.4 (it4, it5) were checked stand-alone at 175 MHz:

| Block (stand-alone, 175 MHz) | it3 RTL | it4 RTL |
|---|---:|---:|
| `ternary_ptq1_core` | +0.448 ns | **+0.573 ns** (35,826 ALMs) |
| `dsp_quant_core` (incl. FOR-32 unpacker) | −0.524 ns | **+0.101 ns** (66,671 ALMs) |
| `tf_topk_filter` | — | **+0.379 ns** (14,349 ALMs) |

P1 (architect decision) then moved the 1,024 K-quant ALM multipliers into 512 DSP blocks and
the BF16 products onto the F32 DSPs (§3.4). Synthesis resource account (whole design):

| | it4 | P1 |
|---|---:|---:|
| ALM estimate | 345,934 (81 %) | **330,680 (77 %)** |
| Combinational ALUTs | 439,097 | 391,047 |
| Registers | 504,666 | 485,632 |
| DSP blocks (post-merging) | 505 | **1,017 (67 %)** |
| `dsp_quant_core` per channel (ALUTs / registers / DSP) | 100,844 / 79,583 / 134 | 76,920 / 70,068 / 390 |

The 7b × 8b ALM multipliers were ~47 ALUTs each (~48k ALUTs for 1,024), so the ALM estimate fell
by 15k (4 points), not to the 55–62 % the P1 plan expected; the rest of the logic is the PTQ1
engines (2 × 51.5k ALUTs), the FOR-32 unpackers (2 × 37.7k), the FP32 assist units (49.9k), and
~485k registers (hop pipes, pipeline stages, logic memories, delay lines in flip-flops).

**P1 → P2.** P1 took `clk_core` from 146.4 to 164.5 MHz and closed PCIe (+0.183 ns); the only
failure left was `clk_core` at 175 MHz: WNS −0.366 ns, TNS −9.105 ns, 85 endpoints at the slow
100 °C corner (36 at slow 0 °C), no hold / recovery / removal / pulse-width violation. Every failing
endpoint sat on a DSP boundary (`sta_fail.tcl` groups):

| Group | Endpoints (slow 100 °C) | Worst (ns) | Path in P1 | P2 change (§3.4) |
|---|---:|---:|---|---|
| K-quant group sums | 29 | −0.366 | DSP pair-sum output register → 3 adder levels → `g5p`, which synthesis had packed into the input register of a Q6_K scale-product DSP 24 columns away (last hop 1.44 ns) | `pp5`: one registered level of 3-input adders, then one adder into `g5p` |
| K-quant operand decode | 41 + 3 | −0.317 | format bit `mode` (hop-pipe register, fitter-duplicated) or `blk3` → 2 logic levels → the input registers of the 512 `m18x18_sumof2` atoms | weights / activation lines registered in the fabric (`wq4`, `a4`), atom input registers a stage of their own |
| PTQ1 slot sums | 10 | −0.152 | 4-input sum → DSP input register: synthesis had packed the copy chain `isum5b → isum6` into the DSP (input + pipeline register; Fitter "DSP Register Packing Details") | two registered half sums + one adder |
| Loader / activation write | 1 + 1 | −0.023 | 9-level `ahead` compare → `lr_data`; a 0-level 5.7 ns hop of the 1,212-bit activation write pipe | compares on `ahead[8:0]`; `u_aw` 3 stages |

The lesson behind the first and third rows: Quartus packs up to two registers in front of an
inferred multiply into the DSP block (input register, plus a copy retimed into the pipeline
register), so a register copy in front of a DSP does not keep logic out of its input register.
The P2 changes put a logic level or an explicit atom input register between them instead. They are
latency only (Q-K pipeline +2 cycles), passed the full regression (§4) before the build, and cost
+20.2k registers (synthesis 339,013 ALMs estimated, 79 %; DSP blocks unchanged). P2's fitter
packing report shows the intended structure: the K-quant atoms take their operands from fabric
registers and the PTQ1 products take `isum6` from fabric registers (unregistered DSP input); the
K-quant scale-product DSPs still absorb `g5p` / `gq5a` behind one adder level each. P2 met every
clock (§5.3).

### 5.3 Final build (P2): fit and timing sign-off

`build.ps1 -Stage all`, started 2026-12-08 19:13:56 (detached): synthesis 0:13:05, fit 4:37:11,
STA 0:01:57, assembler 0:01:36, then `sta_report.tcl` / `sta_fail.tcl`. The 31 build inputs
(`fpga/rtl/**`, the `fpga/shell` scripts, QSF / SDC / `.qsys`) were hashed at launch and are
identical in the working tree after the build (only `fpga/rtl/core/README.md`, documentation, was
edited since).

| `fit.summary` | |
|---|---|
| Fitter status | Successful, 2026-12-09 00:03:59 (timing and power models Final) |
| Logic utilization | 280,661 / 427,200 ALMs (66 %) |
| Registers | 470,711 |
| Block memory | 11,507,824 / 55,562,240 bits (21 %); 637 / 2,713 RAM blocks (23 %) |
| DSP blocks | 1,017 / 1,518 (67 %) |
| Pins | 307 / 826 (37 %) |
| HSSI RX / TX channels | 8 / 48, 8 / 48 |
| PLLs | 17 / 112 (15 %) |
| Router | peak demand 100 % short / 150 % long wires, no congestion warning (16684); hold fixing added 2.6 % of the available routing delay |

Sign-off `quartus_sta` (real constraints; `tf_shell_fit.sdc` acts in the fitter only), worst slack
in ns over the four corners (slow 900 mV 100 °C / 0 °C, fast 900 mV 100 °C / 0 °C):

| Clock | Requirement | Setup | Hold | Recovery | Removal | Min. pulse width | Fmax |
|---|---|---:|---:|---:|---:|---:|---:|
| `clk_core` (`u_sys\|pll\|pll\|outclk0`) | 175 MHz | **+0.490** | +0.017 | — | — | +2.359 | **191.42 MHz** |
| PCIe `u_sys\|pcie\|wys~CORE_CLK_OUT` | 256 MHz (3.906 ns) | **+0.057** | **+0.014** | +1.032 | +0.169 | +1.366 | 274.8 MHz |
| PCIe `u_sys\|pcie\|pld_clk` | HIP | +1.224 | +0.095 | — | — | +1.759 | — |
| EMIF top user clock | 266.667 MHz | +0.220 | +0.019 | +2.643 | +0.293 | +1.457 | 283.13 MHz |
| EMIF bottom user clock | 266.667 MHz | +0.415 | +0.018 | +1.469 | +0.344 | +1.471 | 301.02 MHz |
| `clk_100` | 100 MHz | +3.921 | +0.018 | — | — | +4.722 | 164.5 MHz |
| **All clocks** (incl. EMIF PHY / VCO / calibration, refclks, transceiver PLLs) | | **+0.057** | **+0.014** | +1.032 | +0.169 | +0.121 | |

(Fmax: `sta_report.tcl`, same-clock paths only.) `sta_fail.tcl` finds no failing setup endpoint in
the slow corners and no failing hold endpoint in the fast corners, and `quartus_sta` reports no
"Timing requirements not met" (332148): **all timing requirements are met.**

**`tf_shell.sof`:** `fpga/shell/output_files/tf_shell.sof`, 36,930,035 bytes, SHA-256
`BBB61CDD93FE55F5F638F7180A9E9801DDFA9B8923BCB3D5596B02FD1717EB4F` (assembled 2026-12-09 00:07:49).
Not programmed. A copy with the reports, logs and the exact build sources is kept in
`runs/wp22b-p2/` (git-ignored); the P1 build (misses `clk_core`) in `runs/wp22b-p1/`.

### 5.4 Build warnings reviewed (P2)

| Tool | Count | Content | Verdict |
|---|---:|---|---|
| `quartus_syn` | 9 (0 errors) | Intel IP: PCIe HIP port widths (24541), unconnected / undriven HIP nets (21610, 16788), DMA IP literal / assignment truncations (13468, 13469 in `altpcieav_*`). Project RTL: 13469 `tf_pcie_dma_engine.sv:258` (`hi_addr + {53'd0, hi_n, 5'd0}` drops the carry out of a 64-bit host-address add); 16753 `tf_core_pkg.sv:274` (in the f32 → f16 rounding loop the j = 10 case shifts the 24-bit significand by 24, result 0 as intended; `-FxRound` checks the function on 571,904 values); 276020 `u_ring\|u_dma\|d_end_rtl_0` (synthesis adds the exact read-during-write pass-through); 276027 ×8 streamer ring banks inferred as dual-clock RAMs (the core reads only below `avail`, the Gray-coded written count, and a channel overwrites only words released through `rel`, so no address is read while it is written) | reviewed, no action |
| `quartus_fit` | 160 (0 errors) | 332049 ×134: the Intel PCIe SDC's `create_generated_clock` targets transceiver nodes this x8 configuration does not have; 332056 ×20: PLL cross check, the PCIe refclk is constrained at 102.4 MHz (§3.1) while the HIP PLLs are configured for 100 MHz; 18708: the PCIe ATX PLL is not in its refclk's bank (board pinout); 18550: EMIF calibration RAM implemented as ROM (IP); 171167: ignored assignments (EMIF-IP "max wires for core-periphery transfer" on tile controllers, `Create pin in top partition` for `clk_100`, LVDS I/O standard on the EMIF refclks from the board section copied from `sru_shell.qsf`); critical 18655 / 17951: 40 unused TX / RX transceiver channels; critical 18326: `clk_100` on the CLKUSR pin AP20 (board, as in SRU / Lab) | reviewed; IP / board references, none from the project RTL; identical set in P1 |
| `quartus_sta` | 162 (0 errors) | 332049 ×134 and 332056 ×20 as in the fitter; 8 critical: the EMIF IP was generated for speed grade E1 and the 10AXF40AA ordering code reports none (the same notice is in the SRU shell's STA report and the Lab 05 build logs, whose identical EMIF configuration calibrates on this card) | reviewed; P1 also had 332148 "timing requirements not met" and 19536 ×2, both gone |
| `quartus_asm` | 0 | — | — |

### 5.5 Power estimate (`quartus_pow`, vectorless)

With the project defaults `quartus_pow` stops with Error 215033: under the default cooling
assumption the computed junction temperature exceeds 100 °C (critical warning 215032). With a
fixed junction temperature of 85 °C instead (`--set=POWER_AUTO_COMPUTE_TJ=OFF
--set=POWER_TJ_VALUE=85 --write_settings_files=off`; the QSF stays unchanged), vectorless
estimation with the default toggle rate and typical device characteristics gives:

| Component | mW |
|---|---:|
| Core dynamic | 9,003 |
| Device static (Tj 85 °C) | 9,544 |
| I/O dynamic / standby | 3,898 / 2,298 |
| Transceiver dynamic / standby | 1,400 / 1,070 |
| **Total on-chip** | **27,214** |

Quartus rates the confidence low (no toggle data from simulation): this is an estimate, not a
measurement. It says the card needs its heat sink and airflow for this design; the die temperature
(`TEMP`, §6.2) at bring-up is the real check.

## 6. Findings for bring-up and for the host (WP-3.1a)

### 6.1 Host (WP-3.1a, committed as `b59c026` during this WP) vs this bitstream

A read-only audit of `host/src/fpga/*` (I did not modify `host/`) found requests the WP-2.2a core
rejects by design (its documented v1 limits) — these will fail on hardware, not in the mock:

| # | Host behavior | Core limit | Effect |
|---|---|---|---|
| 1 | `fpga1768_backend.cpp:335-360` sends `OP_LM_HEAD_Q6K` **without `FL_TOPK`**, 62,080 rows/ch, packed full logits | non-Top-K outputs need B × rows_per_ch ≤ 32,768 words / channel (`tf_matrix_core.sv:194`) | every lm_head op → `ERR_BAD_SHAPE` (even B = 1). Use `FL_TOPK` (k ≤ 32) or split the vocab into ≤ 32,768-row slices |
| 2 | backend sizes B ≤ 64 by buffer only (`:336, 427`) | activation lines ≤ 512 / bank, outputs ≤ 32,768 words / ch | `attn_qkv_gate` (3,072 rows/ch) rejects B ≥ 11, 2,048-row matrices B ≥ 17, FOR-32 K = 8192 B ≥ 17, F32 router B ≥ 33, fused FFN B ≥ 33 → split batches |
| 3 | Gate G4 verifier (`gate_g4.cpp:249, 292-316`) runs the **full** golden set and requires ≥ 30 GB/s per vector when min(c0, c1)·72 ≥ 1 MiB | Q4_K and BF16_RAW stream 1 word/cycle/channel (≤ 25.2 GB/s at 175 MHz, 28.8 GB/s at 200 MHz); B = 16 integer cases take 4 token-tile passes; full `q6k_qkv_gate_l0_B16` is `BAD_SHAPE` | only `q6k_qkv_gate_l0` B1/B4 and `lm_head_q6k` B1/B4 of the 15 gated vectors can reach 30 GB/s. G4's DDR criterion should be measured on DDR-bound ops (B ≤ 4 PTQ1_0 / Q6_K / `lm_head` / F32), or Q4_K / BF16 need the deferred ×2 engines (§2) |
| 4 | `close()` disables the ring then frees the pinned buffers; `open()` writes RESET once, unverified | — | **handled in the shell** (§3.2): disable stops dequeuing, RESET works with queued descriptors and after a halt |

Everything else matches: wrapped tail, 64-byte-aligned activation / output buffers, 16-byte status
slots, Top-K pairs in descending order, `ERR_FLAGS` RW1C, the BAR0 contract the host checks
(`fpga_transport.cpp:54-83`). Note the mock reports `CLK_HZ` = 300 MHz and model cycles; this
bitstream reports 175 MHz and measured cycles (start of execution → last write).

### 6.2 What is new on hardware (not covered by the Lab 07 / SRU runs) — check first at bring-up

1. Read DMA with **4 KiB descriptors at arbitrary page offsets** (Lab 07 used up to 512 KiB
   descriptors from chunk bases): verify the startup weight load still reaches ~7 GB/s.
2. Write DMA with **dword-granular lengths / unaligned destinations** (`SEND_HEAD` / `SEND_TAIL`
   with src ≡ dst mod 32): only odd-size outputs use it (e.g. 520-byte `hc_*_down` rows); the
   Gate G4 loopback (72-byte multiples from 64-byte-aligned buffers) and rows of 8·R bytes with
   R % 4 = 0 stay on the 32-byte-aligned path.
3. `tf_ddr_port` ownership switching and the 576-bit DMA path into the EMIF (the core read path
   is the Lab 05 `ddr_port` structure).
4. Core clock against host time: `TIME_LO/HI` ÷ QPC should give 175 MHz (`CLK_HZ`).

Suggested order: program over JTAG (volatile `.sof`), warm reboot (the 64-bit BAR is assigned at
boot), `check_bar0_contract` (ID / SHELL_ID / CAPS / VERSION / DDR_STATUS `0x103`), LEDs 0/1 on,
fan on and `TEMP`, then `OP_NOP` round trip, H2D→D2H loopback on both channels (odd counts),
one golden vector per format, then the G4 bandwidth runs on DDR-bound ops.

## 7. Reproduce

```powershell
# simulation (Questa 2024.1; golden vectors from host/build/release/fpga_export_golden)
pwsh fpga/sim/run_sim.ps1 -Golden            # matrix core: 39 / 39 bit-exact
pwsh fpga/sim/run_sim.ps1 -FpUnits           # FP32 units vs x86 vectors + -FxRound equivalence
pwsh fpga/sim/run_shell_sim.ps1              # full shell: 104 / 104 checks, 44 / 44 golden cases
# Quartus Prime Pro 25.1 (build only - never programs the board)
pwsh fpga/shell/gen_qsys.ps1 -CoreMHz 175    # qsys-script + qsys-generate (serial), ~9 min (script default: 200)
pwsh fpga/shell/build.ps1 -Stage all         # quartus_syn (~13 min) -> quartus_fit (~4.5 h) -> quartus_sta -> quartus_asm
quartus_sta -t fpga/shell/sta_report.tcl     # per-clock slack / Fmax / transfers -> logs/sta_review.txt
quartus_sta -t fpga/shell/sta_fail.tcl       # failing-endpoint census by hierarchy -> logs/sta_fail.txt
# optional vectorless power estimate (in fpga/shell; build.ps1 -Stage pow uses the auto-computed Tj and stops, §5.5)
quartus_pow tf_shell -c tf_shell --use_vectorless_estimation=on --set=POWER_AUTO_COMPUTE_TJ=OFF --set=POWER_TJ_VALUE=85 --write_settings_files=off
```
A full fit runs longer than the tool harness' 2-hour limit for child processes, so the builds
here were started detached (WMI `Win32_Process.Create` of a one-line `.cmd` that runs
`build.ps1 -Stage all` and both STA scripts). `build.ps1 -Stage staged` (plan / place / route /
finalize) is kept but crashes in `--plan` with the EMIFs (§5.1).
