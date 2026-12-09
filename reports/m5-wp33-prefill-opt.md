# M5 — WP-3.3 host BF16 prefill GEMM (Xbyak 2×6) + interleaved micro-batch Host ∥ FPGA prefill pipeline (live FPGA 1768)

> Status: measured 2026-12-09 on the live board (Microsoft 1768 / Arria 10 10AX115, `tf_shell.sof` @ 175 MHz, SHA-256
> `BBB61CDD93FE55F5…`, configured since G4; this WP did not program, flash or reboot anything and made **0 RTL / 0 ABI 1.0
> changes**). Host: i7-5820K (6C/12T), 32 GiB DDR4-2133, Windows 10 19045, Lab KMDF driver 1.1. Host code: `96a81ce`
> (WP-3.2) + the uncommitted WP-3.3 changes of §1 (not committed, as requested). Toolchain: clang-cl / lld-link /
> llvm-profdata 23.1.7, ThinLTO; timings on `release` unless marked (PGO ≤ 1 % on this engine; the retrained `pgo-use`
> build is spot-checked in §9). Model `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B). Raw logs:
> `runs/m5-wp33/` (git-ignored). Background load: the pm2 `node` service ran throughout (not stopped). Repository disk
> `E:` is a SATA HDD (page-cache warm-up before every timed campaign, as in WP-3.2).

## 0. Result

| Item | Target | Measured | Verdict |
|---|---|---|---|
| **32k cold prefill, Exact** (default, bit-exact host path; 32,449 tok) | WP-3.3: ~4.5–5.5 min; G5: ≤ 3 min | **329.4 s = 5.49 min (98.52 tok/s)**, 3 reps, spread 0.3 %; WP-3.2 432.4 s (7.21 min) → **−23.8 % (1.31×)**; host-only same session 542.9 s (9.05 min) → 1.65× | WP-3.3 goal **met** (upper edge); G5 **FAIL** |
| **32k cold prefill, `--fast-math`** | same | **310.4 s = 5.17 min (104.53 tok/s)**, 3 reps; WP-3.2 406.3 s (6.77 min) → **1.31×**; 1.75× host-only | goal **met**; G5 **FAIL** |
| Lever 1: host BF16 prefill GEMM | high FMA utilization, rel L2 = 0 | 2 × 6 Xbyak tile, llvm-mca **2.0 FMA / cycle (ports 0 / 1 100 %; was 75 %)**; 12 T 225–245 GMAC/s; `hc_gemv` **3.30 → 1.99 ms/tok Exact (−40 %)**, 2.77 → 1.53 fast-math; **rel L2 0.0** everywhere (oracle K order kept) | **PASS** |
| Lever 2: micro-batch Host ∥ FPGA pipeline | FPGA busy ~85–95 % | device busy **82 % at 32k** (WP-3.2: 43 %), host busy 96 %; 85 % at the 4k optimum, 88 % on `hot_code` at the Exact default (device-bound there); ≤ 2 tickets in flight | balanced optimum at 82 % (more device share is slower, §3.3) |
| Bit-exactness | default path rel L2 = 0; pipeline == serial | `test_trunk_xbyak`, `test_layer_oracle` short / ctx4k / ctx8k **rel L2 0.0**; mock: micro-batched == serial == host-only for every logits row; live: micro-batched == serial == `--fpga-mock-dsp` (16 / 16), snapshot decode after a pipelined prefill 32 / 32 | **PASS** |
| 64k cold prefill (64,584 tok) | G5: ≤ 6 min | **677.3 s = 11.29 min (95.36 tok/s)**; WP-3.2 14.4 min → 1.28×; M3 host-only 19.7 min → 1.74× | G5 **FAIL** (host-only floor 5.97 min) |
| 64k `B = 1` decode (WP-3.1b command) | ≥ 20.8 tok/s, no regression | same-session A/B, 4 interleaved runs each: **`release` 20.80 tok/s, `pgo-use` 20.87 tok/s** vs the WP-3.2 code 20.83 (+0.07 ms/tok, within noise); device side identical; a 0.2 ms/tok cost the stage refactor had added was found by this A/B and fixed (§10.8) | **PASS** |
| Gate G5 quality on silicon (32k RULER 7 + NoLiMa 3, through the pipeline) | = M2b host | **10 / 10**, identical verdicts and final answers; teacher-forced ΔNLL **−0.0011** (95 % CI −0.0052 … +0.0031), argmax 96.92 % | **PASS** |
| No per-token weight transfer | weights static per phase | PCIe during the prefill: 2.26 MB/tok up (activations) + 3.33 MB/tok down (partial outputs); weights only in the two phase switches (0.10–0.15 s each) | **PASS** |
| bytes/token (32k, Exact) | recorded | host 32.7 + FPGA DDR4 61.5 + PCIe 5.59 = **99.8 MB/tok** (DDR4 6.1 GB/s = 17 % of G4); fast-math 97.7 MB | recorded |
| Peak host RAM | recorded | 7.4 GiB (32k Exact), 10.3 GiB (32k fast-math: MoE host share 1), 6.7 GiB (64k) — incl. mapped GGUF pages | recorded |
| Die temperature (1 Hz through every prefill) | < 75 °C | 32k peak **67.3 °C** (steady 65.9–67.3), 64k 65.9 °C | **PASS** |
| 0 RTL / 0 ABI 1.0 changes, no programming / flash / reboot, no commit | | none | **PASS** |
| Builds / tests | 0 warnings, CTest green | `release` + retrained `pgo-use` 64 / 64 **0 warnings**; CTest `release` **21 / 21**, `pgo-use` subset **14 / 14** | **PASS** |

## 1. What was built

| Area | Files | Change |
|---|---|---|
| BF16 / F32 batched GEMM kernel | `src/xbyak/bf16_jit.cpp`, `trunk_jit_internal.hpp` | `GemmTbJit`: tinyBLAS-order **2 rows × 6 tokens** register tile (12 YMM accumulators), BF16 widening by `vbroadcasti128` (load port) + `vpshufb` (port 5) instead of `vpmovzxwd` + `vpslld` (port 0, competing with the FMAs), four modes (full / k-block first / middle / last: every lane's FMA chain carried exactly through a per-thread accumulator block), transposed 8-output `vperm2f128` / `vshufps` / `vhaddps` reduction with hsum_float_8's add tree, 8 k-steps per loop iteration |
| GEMM driver + dispatcher | `src/xbyak/trunk_jit.cpp`, `include/tritfabric/xbyak_trunk.hpp`, `src/trunk_gemm.cpp`, `trunk_gemm.hpp` | `gemm_fp_tb()`: per-thread L1 activation panels (6 tokens × kc = 512), packed once per k block and shared by every sub-matrix and row pair, **bf16 rounding fused into the packing** (`kNeedBF16Lazy`: no T × n_in rounding pass), 2 token tiles per L2 pass over a 64 KiB weight sub-block, odd-row tails; the dispatcher cuts wide-K / few-row jobs (HC `down_inject` 260 × 8192, indexer q / k, `beta_alpha`, router) into **token chunks** (each chunk reads its tokens once) and keeps row chunks (16-row aligned, ≤ 256 rows) for the 4-stream HC `up`; `Job::tile_epi` = per-6-token-tile epilogue fed from an L1 scratch tile; `Options::prefill_gemm` (0 = WP-1.3c kernels for A/B), `tb_kc`, `tb_group`, `tb_unroll` |
| HC pre-gating | `src/kernels/norm_rope_hc.cpp`, `kernels.hpp`, `src/engine.cpp` | `hc_pre_gated_strided()` (same arithmetic as `hc_pre_gated_range`, separate gate / xn strides) as the HC up GEMM's per-tile epilogue: the gate matrix is never written |
| Engine: micro-batch pipeline | `src/engine.cpp`, `include/tritfabric/engine.hpp` | per-micro-batch views of the chunk buffers (`Buffers::shifted`), every matmul keeps the whole chunk's ubatch (`n_total` = T, `t_off` = 0 / T0); GDN / QSA / FFN layers split into stages whose device groups have a **begin** (device half submitted and detached as a ticket, host rows computed) and an **end** (ticket joined, epilogues needing every row); `forward_layers_mb()` interleaves two micro-batches (§3); `EngineOptions::prefill_mb` (0 auto / 1 off / 2 on), `prefill_mb_min` (128); `mb_chunks()` counter |
| Routed MoE | `src/moe_ptq1.cpp`, `moe_ptq1.hpp` | `forward_split` = `forward_split_host` (host slots, slot base per micro-batch) + `forward_split_sum` (router-weighted sum after the device join) |
| Accelerator seam + backend | `fpga_device_iface.hpp`, `fpga1768_backend.hpp/.cpp` | `take_ticket()` / `wait_ticket()`: a submitted TP group or hot-expert batch is detached into an in-flight FIFO (the device runs batches in submission order); every synchronous wait, arena flush, map switch, upload and residency check first completes older tickets |
| Pinned arena | `fpga_transport.hpp/.cpp` | the I/O arena is a ring with a fence at the oldest live batch (batches stay valid while later ones are staged); with nothing in flight it behaves exactly like the WP-3.1 bump allocator |
| Prefill map | `fpga_packer.hpp/.cpp`, `fpga_image.cpp`, `fpga_session.hpp/.cpp`, `tools/fpga_pack_weights.cpp` | `SplitConfig::out_frac`: per-role device share of the block-output projections (`ssm_out`, `attn_output`) in the prefill map (manifest round trip, map hash); new measured defaults **per numerics mode** (`FpgaCliOptions::fast_math`, set from the engine's `--fast-math`): **Exact q4k / q6k 0.60, out 0.85, prefill MoE host share 0** (map `0x1917B3C14E45DBED`), **`--fast-math` 0.55 / 0.55, out 0.80, share 1** (`0xED9D2E6AC2A6CFC6`) (WP-3.2: 0.48 / 0.45 class shares, share 4; §3.3); `--fpga-prefill-out-frac F|class`, `--prefill-out-frac` |
| CLI | `src/main.cpp`, `tests/bench_decode_profile.cpp` | `--prefill-mb 0|1|2`, `--prefill-mb-min N`, `--prefill-gemm 0|1`, `--tb-group N`, `--tb-kc N`; the prefill and `--ppl` lines report the micro-batched chunks; the session gets the engine's numerics mode (per-mode prefill defaults) |
| Tests | `tests/test_trunk_xbyak.cpp`, `tests/test_fpga1768_backend.cpp`, `CMakeLists.txt` | `--bench-hc [--hc-T N]`: the `hc_gemv` bucket of one hc_mix, legacy vs WP-3.3 variants interleaved, outputs compared bit for bit; new §8 + CTest **`fpga1768_microbatch`** (`--mb-only`); `--dump-code` lists the new kernels for llvm-mca; a 100 ns `steady_clock` flake in the mock BAR0 `TIME_LO` check fixed |

## 2. Lever 1 — the host BF16 / F32 prefill GEMM

### 2.1 Why `hc_gemv` ran at ~30 % of the FMA peak

`test_trunk_xbyak --bench-hc` times the engine's exact call sequence of ONE hc_mix (real layer-0 weights, 12 threads,
HIGH priority, medians of 9 reps, all variants interleaved in one process; "ms/tok" = × 80 hc_mix calls per token / T;
numbers below from the final quiet run, `runs/m5-wp33/bench_hc_T512.log` / `_T256.log`). It reproduces the engine's
bucket (3.30 vs 3.23 ms/tok Exact, 2.77 vs 2.74 fast-math at T = 512, WP-3.2 32k profile) and splits it:

| Piece (T = 512, WP-1.3c kernels) | ms per hc_mix | ms/tok | Cause |
|---|---:|---:|---|
| bf16 rounding of xn (`trunk::prepare`, 512 × 8192) | 1.11 | 0.17 | a separate 16 MiB → 16 MiB pass before the GEMM |
| `down_inject` GEMM (260 × 8192, 1.09 GMAC) | 7.74 | 1.21 | 141 GMAC/s: 8-row chunks, each streams all 512 tokens' 32 KiB activation rows (≈ 1 B of L3 / DRAM traffic per MAC, 528 MiB per call); 4 × 3 tile, `vpslld` widening on port 0 |
| `up` GEMM (4 streams × 2048 × 256, 1.07 GMAC) | 6.59 | 1.03 | 163 GMAC/s: one sub-GEMM per stream re-reads the activation panel 4×; per-output scalar hsum (3 port-1 adds per 32 FMAs) |
| fused `hc_pre_gated` epilogue, Exact / fast-math | +5.66 / +2.26 | 0.88 / 0.35 | per row chunk over all 512 tokens: xn / gate rows 32 KiB apart alias the same L1 / L2 sets (the same pass run separately: 3.49 / 1.08 ms); Exact = 4.2 M scalar UCRT `expf` per call |

`llvm-mca -mcpu=haswell` on the inner loops (`--dump-code`, `.loop.obj`): the WP-1.3c 4 × 3 loop issues 24 FMAs + 8
`vpslld` per iteration on ports 0 / 1 (16 cycles each: **1.5 FMA / cycle = 75 %** of peak before any memory effect).

### 2.2 The WP-3.3 kernel and driver

* **Register tile 2 rows × 6 tokens** (12 accumulators, + 2 widened weight vectors, 1 activation, 1 shuffle mask = 16 YMM).
  Per 8-element k-step: 2 × (`vbroadcasti128` + `vpshufb`) for the weights, 6 activation loads, 12 FMAs. The BF16 → f32
  widening moved from port 0 to port 5, so the loop is FMA-bound: **llvm-mca (final binary, 8 k-steps per iteration)
  48.1 cycles per 96 FMAs = 2.0 FMA / cycle (ports 0 / 1 at 48 / 48 = 100 %), 3.74 µops / cycle, port 5 at 17 / 48**
  (F32 variant: the same 48 cycles per 96 FMAs; the WP-3.3 build's legacy 4 × 3 loop: 16.1 cycles per 24 FMAs = 75 %).
* **Exact tinyBLAS arithmetic**: every output keeps ONE 8-lane FMA chain over k in steps of 8, continued exactly across
  k blocks through a per-thread accumulator block; the final hsum_float_8 tree runs transposed for 8 outputs at once
  (`vperm2f128` hi + lo, `vshufps` pairs, `vhaddps`) — the same additions lane by lane (the last one with commuted
  operands, identical for every non-NaN value). No K reordering anywhere, so the **default Exact path stays rel L2 = 0**
  and no separate `--fast-math` GEMM variant is needed.
* **Activations**: per 6-token tile and 512-wide k block the activations are packed once into an L1 panel (12 KiB),
  rounded to bf16 on the fly from the f32 input (the separate rounding pass is gone), and shared by every sub-matrix
  and row pair. Wide-K / few-row jobs run as **token chunks** (all host rows per chunk: `down_inject` reads every
  activation once instead of 33×); two tiles share each L2 pass over a 64 KiB weight sub-block; 8 k-steps per loop
  iteration (4: loop overhead; a straight-line 256-wide row: uop-cache misses, −11 % on `up`).
* **HC up + pre-gating fused per tile**: the 4-stream up GEMM hands each 6-token tile of its 16-row-aligned chunk to
  `hc_pre_gated_strided` from an L1 scratch tile; the gate matrix is never written.

| `--bench-hc`, 12 threads, medians of 9 | T = 512: WP-1.3c → WP-3.3 | T = 256: WP-1.3c → WP-3.3 |
|---|---|---|
| prep of xn | 1.11 → 0.002 ms | 0.43 → 0.001 ms |
| `down_inject` | 7.74 ms (141 GMAC/s) → **4.64 ms (235 GMAC/s)** | 3.73 ms (146 GMAC/s) → **2.42 ms (226 GMAC/s)** |
| `up` | 6.59 ms (163 GMAC/s) → **4.38 ms (245 GMAC/s)** | 3.36 ms (160 GMAC/s) → **2.20 ms (244 GMAC/s)** |
| up + pre-gating, Exact / fast-math | 12.25 / 8.85 ms → **8.11 / 5.17 ms** | 5.69 / 4.16 ms → **4.02 / 2.44 ms** |
| **hc_gemv equivalent, Exact / fast-math** | **3.30 / 2.77 ms/tok → 1.99 / 1.53 ms/tok (−40 % / −45 %)** | **3.08 / 2.61 → 2.01 / 1.52 ms/tok (−35 % / −42 %)** |
| loop unroll (k-steps per iteration): 4 · **8 (default)** · 32 (straight-line row) | 2.02 · **1.99** · 2.17 ms/tok Exact | 2.05 · **2.01** · 2.19 |
| outputs (`lo_inj`, `mixed` Exact and fast-math) | bit-identical to WP-1.3c in every variant | bit-identical |

Single-thread the new kernel reaches 34–43 GMAC/s (55–69 % of one core's ~62 GMAC/s at 3.9 GHz, the loop itself is
port-saturated; the rest is per-row-pair setup / reduction and L2 / L3 latency); 12 threads (6 cores + HT) reach
220–245 GMAC/s ≈ 70 % of the ~330 GMAC/s all-core AVX2 peak. In the engine (host-only `hot_code`, 4,476 tokens):
**`hc_gemv` 3.407 → 2.014 ms/tok (−41 %)**, every other bucket unchanged, host-only prefill **55.94 → 60.80 tok/s
(+8.7 %)** (same session, `--prefill-gemm 0` vs default).

What remains of `hc_gemv` in Exact mode is mostly the oracle's sigmoid: 4.2 M scalar UCRT `expf` per 512-token hc_mix
(≈ 0.55 ms/tok on 12 threads), which must stay scalar for bit-exactness (UCRT `expf` is not correctly rounded in 13,243
inputs; a vectorized exp would silently break parity). `--fast-math` replaces it with `v_expf` (`hc_gemv` 1.5 ms/tok).
Router (F32, 256 × 2048) and the shared expert were checked as asked: the router GEMM now runs on the same kernels (token
chunks), but its bucket is dominated by its share of the router + shared gate / up dispatch (Q4_K) and the per-token
softmax / top-8 (0.377 → 0.383 ms/tok, noise); the shared expert's Q4_K GEMMs already run at ~220 GMAC/s — no
low-cost gain there.

## 3. Lever 2 — interleaved micro-batch Host ∥ FPGA pipeline

### 3.1 Design

A prefill chunk of T tokens (T ≥ `prefill_mb_min` = 128, auto mode: only while the backend's map keeps every host-only
stage free of device rows, i.e. on the ADR 0007 prefill map) runs as two micro-batches u0 = rows [0, T0) and u1 = [T0, T)
(T0 = T / 2 rounded down to a multiple of 4). Every device stage is split into **begin** (the device half is submitted and
detached as a backend ticket, then the host computes its own rows) and **end** (ticket joined, epilogues that need every
row: the residual combine of `ssm_out` / `wo`, the MoE weighted sum + shared-expert epilogue). Begins are issued as soon
as their input exists, ends as late as their consumer allows, so the FPGA always has the next group queued:

| Host timeline (GDN layer; QSA: projections / indexer + Top-K + KV + FA / `wo`) | FPGA queue (oldest first) |
|---|---|
| (previous layer) u0 HC attn mixer; **begin** u0 `qkv_gate` + `beta_alpha` | … u1 MoE, u0 qkv |
| u1 HC attn mixer; **begin** u1 qkv | u0 qkv, u1 qkv |
| **end** u0 qkv; u0 gates / conv4 / recurrence / gated norm; **begin** u0 `ssm_out` | u1 qkv, u0 ssm_out |
| **end** u1 qkv; u1 recurrence …; **begin** u1 `ssm_out` | u0 ssm_out, u1 ssm_out |
| **end** u0 `ssm_out` (+ combine); u0 HC ffn mixer + router / shared gate-up / top-8; **begin** u0 MoE (hot experts → device ticket; host: misses + share, shared down) | u1 ssm_out, u0 MoE |
| **end** u1 `ssm_out`; u1 HC ffn mixer + router; **begin** u1 MoE | u0 MoE, u1 MoE |
| **end** u0 MoE (weighted sum, shared epilogue, combine); u0 HC attn mixer + **begin** u0 qkv of the next layer | u1 MoE, u0 qkv' |
| **end** u1 MoE | u0 qkv' |

* **Numerics unchanged by construction**: causal state (conv4 / GDN states, KV + indexer caches incl. pools straddling
  u0 / u1, PLE conv history) is touched only by host stages, always u0 before u1; every matmul keeps the chunk's ubatch
  (`n_total` = T, `t_off` = 0 / T0: Q4_K gemm / gemv split, Q6_K tiled threshold, tinyBLAS rule; device descriptors carry
  the same RefHint), every other operator is per token, MoE host share is decided per token. Layer 1's PLE block runs on
  the whole chunk with nothing in flight; with `crop_before_nextn` the last layer is interleaved up to its token mixer and
  the serial code crops (all-logits chunks run all 40 layers interleaved).
* **Device tickets** (`take_ticket` / `wait_ticket`): ≤ 2 groups in flight (measured `max_inflight` = 2), completed in
  submission order; the pinned I/O arena is a ring fenced at the oldest live batch, so a queued group's activations /
  outputs stay valid while the next one is staged (with nothing in flight it is exactly the WP-3.1 bump allocator).
  Every synchronous path (wait, arena / ring-full flush, phase switch, upload, residency check) completes older tickets
  first. A backend without tickets joins at `take_ticket()` (same results, no overlap).
* A first version without tickets (one group in flight; the other micro-batch's host-only stage ran as a "filler"
  between a group's host half and its wait) reached only 89.9 tok/s on `hot_code`: with one group in flight the device
  idles whenever a pair is host-heavy and the host waits whenever it is device-heavy (§3.2, sweep B).

### 3.2 Re-balancing the prefill map for the pipeline (`hot_code`, 4,476 tokens, 12 T, Exact, `release`)

Same protocol as WP-3.2 (fresh process per point, untimed host-only warm-up first, chunk 512). "busy" = device
completion-record cycles / 175 MHz, "wait" = host blocked in completion polls, per token.

| Point (prefill map, MoE host share K) | tok/s | dev busy | fpga_wait | FPGA DDR4 MB/tok | Notes |
|---|---:|---:|---:|---:|---|
| WP-3.2 serial engine, q4k 0.48 / q6k 0.45, K 4 (reference) | 76.65 | 5.76 | 0.085 | 41.3 | WP-3.2 report §5 |
| host-only, WP-1.3c kernels / **WP-3.3 kernels** | 55.94 / **60.80** | — | — | — | Lever 1 alone, host |
| serial, 0.48 / 0.45, K 4, WP-3.3 kernels | **84.06** | 5.76 | 0.090 | 41.8 | **Lever 1 alone on silicon: +9.7 %** |
| A: filler pipeline (1 group in flight), 0.48 / 0.45, K 4 | 83.72 | 5.82 | 0.006 | 44.3 | host-bound: the device needs more work |
| B: filler, 0.65 / K 2 · 0.75 / K 2 · 0.75 / K 1 · 0.85 / K 1 | 89.87 · 85.95 · 82.97 · 79.65 | 8.2–10.2 | 1.1–3.9 | 64–140 | one group in flight: imbalance per pair |
| B: serial at 0.75 / K 1 (same map) | 65.24 | 9.31 | 6.25 | 120 | the pipeline turns it into 82.97 (+27 %) |
| C: **ticketed pipeline**, 0.48 / 0.45 K 4 · 0.65 K 2 · 0.75 K 2 · 0.75 K 1 · 0.85 K 1 | 83.13 · 95.14 · 91.94 · 91.13 · 85.03 | 5.8–10.2 | 0.0–3.1 | 44–140 | |
| D: ticketed, 0.55 K 0 · 0.60 K 0 · **0.60 K 1** · 0.65 K 1 · 0.70 K 1 · 0.70 K 2 | 96.21 · 94.67 · **97.33** · 95.57 · 93.66 · 94.31 | 8.2–9.0 | 0.4–1.4 | 57–117 | uniform K-quant shares |
| E / F: per-role, q4k / q6k 0.55 + `ssm_out` / `attn_output` 0.80, K 1 (3 runs) | **101.71 · 101.76 · 101.31** | 8.33 | 0.18–0.24 | 58.6 | **4k optimum** (= `--fast-math` default) |
| E / F: 0.50 + out 0.85 / 0.90, K 1 · 0.55 + out 0.85, K 1 · 0.45 + out 0.85, K 1 | 101.41 / 101.38 · 101.74 · 99.08 | 7.8–8.4 | 0.1–0.3 | 51–60 | flat optimum |
| E / F: 0.55 + out 0.80, K 0 · K 2 · 0.60 + out 0.75, K 1 | 99.18 · 99.12 · 99.53 | 7.9–8.6 | 0.1–0.9 | 57–62 | |
| 4k optimum, `--fast-math` | **106.79** | 8.33 | 0.45 | 58.6 | |
| 4k optimum, serial (`--prefill-mb 1`) | 69.94 | 8.24 | 4.27 | 54.4 | the split is tuned for the pipeline |
| G: **Exact default** 0.60 + out 0.85, K 0 (the 32k optimum, §3.3) · same, `--fast-math` | 97.28 · 99.64 | 9.03 | 1.35 · 1.70 | 63.9 | device-bound at 4k (−4 % vs the 4k optimum) |

What the sweep shows: (1) the pipeline only pays once the device gets more work — at the WP-3.2 split it is host-bound
(83.1 vs 84.1 serial); (2) with one group in flight the per-pair imbalance (device-heavy `qkv_gate` phases vs host-heavy
HC / router / MoE-host phases) costs ~20 %; tickets recover most of it (95.1 vs 89.9 at the same point); (3) above
~0.6 uniform K-quant share the `qkv_gate` groups (12288 rows; descriptor batches drop from 8 to 4 tokens, FPGA DDR4 bytes
double, device time per row unchanged) make the host wait, while the block-output projections run under the host-heavy
recurrence / FA stages — giving those a higher share (`out_frac`, a software map split, 0 RTL) is worth another +4 %;
(4) at 4k MoE host share 1 is the optimum (0 overloads the device's expert engine, 2 the host). At the 4k optimum the
device is busy **85 %** of every prefill step on `hot_code` (8.33 of 9.83 ms/tok; WP-3.2: 43–44 %) and the host waits
0.2 ms/tok; at the Exact default chosen for long prompts (§3.3) it is busy **88 %** (9.03 of 10.28 ms/tok) and the
host waits 1.35 ms/tok — at 4k that map is device-bound, at 32k it is the balanced point.

### 3.3 Choosing the defaults at 32k (the long-prompt map; `auto` uses it only for prefills ≥ 4,096 tokens)

At 32k the host-only operators grow (sparse FA over a 32k KV, indexer scores, top-k), so the balance point moves work
from the host to the device. Single runs of the G5 32k text (§5 protocol, `release`, 12 T, HIGH priority), then 3-rep
medians at the two candidate defaults:

| Prefill map (q4k = q6k, out, MoE host share K) | Exact 32k prefill | `--fast-math` 32k prefill | dev busy | fpga_wait | DDR4 MB/tok |
|---|---:|---:|---:|---:|---:|
| 0.55, out 0.80, K 1 (the 4k optimum) | 334.19 s (3-rep median) | **310.43 s (3-rep median)** | 7.83 | 0.08 · 0.14 | 56.8 |
| 0.60, out 0.85, K 1 | 330.20 s | — | 8.21 | 0.28 | 61.3 |
| **0.60, out 0.85, K 0** | 328.79 s; **329.36 s (3-rep median)** | 314.50 s (3-rep median) | 8.30 | 0.41 · 0.69 | 61.5 |
| 0.65, out 0.90, K 1 | 339.17 s | — | 8.60 | 0.85 | 65.3 |

The optimum differs by numerics mode: `--fast-math` makes the host's own operators ~0.6 ms/tok cheaper (vectorized
HC sigmoid, FA softmax), so the device saturates earlier and its optimum keeps more work on the host (−1.3 % vs the
Exact point); in Exact mode the host is the bottleneck and moving work to the device pays (−1.5 % vs the 4k point).
Both measured optima are therefore the defaults, selected by the engine's numerics mode (§1): **Exact 0.60 / out
0.85 / K 0, `--fast-math` 0.55 / out 0.80 / K 1**. Either default is within ~1.5 % of the other mode's optimum. On the
mock (M3 numerics) every split is bit-identical to the host-only engine (§4.2); on silicon the device rows carry the
RTL's DSP arithmetic (exact integer sums + double accumulation, bit-identical to `--fpga-mock-dsp`, §4.3), so a split
change moves which rows use it — quality is checked on the final defaults in §8.

## 4. Correctness

### 4.1 Host kernels and engine (default Exact path: rel L2 = 0)

| Check | Result |
|---|---|
| `test_trunk_xbyak` (activations, synthetic Q4_K / Q6_K / BF16 / F32 shapes incl. odd row counts 7 / 9 / 13 / 21, every real trunk matrix incl. `hc_*_down_inject`, `hc_*_up`, `beta_alpha`, indexer q / k, router, `output_hc_*`, B = 1..64 with embedded ubatches `n_total` > B / `t_off`, fused groups, multi-sub HC up + epilogue, M5 row seam, engine 50 / 50 seam) — every batched BF16 / F32 GEMM now on the WP-3.3 kernels | **0 mismatches, rel L2 0.0 everywhere**, `TRUNK XBYAK PARITY OK` |
| `--bench-hc`: `lo_inj` and `mixed` (Exact and fast-math) of every kernel variant vs the WP-1.3c kernels, T = 96 / 256 / 512 | bit-identical |
| `test_layer_oracle` `short` (834 tensors) / `ctx4k` (220 tensors) / `ctx8k` (220 tensors) vs the llama.cpp oracle dumps (`104431274`) | **rel L2 max 0.0, greedy 64 / 64 · 64 / 64 · 23 / 23** (final `release` binaries, CTest §9) |

### 4.2 Micro-batch pipeline vs serial vs host-only (mock, M3 numerics; CTest `fpga1768_microbatch`)

`test_fpga1768_backend --mb-only`: the real `Fpga1768Backend` (tickets, arena ring, staging, MoE offload) on
`MockFpgaTransport` with M3 numerics (bit-identical to the host kernels), a mixed-split prefill map (q4k 0.6 / q6k 0.55 /
out 0.8: host and device rows in every K-quant group), chunk 202 (u0 / u1 = 100 / 102 tokens: indexer pools straddle the
boundary; the second chunk starts at position 202, not a multiple of the pool size 4):

| Run | Result |
|---|---|
| MoE host share 0 and 2, micro-batched (auto) vs serial (`prefill_mb` 1) vs host-only engine: all 160 logits rows of a 160-token all-logits chunk (all 40 layers interleaved), a 500-token prompt (chunks 202 / 202 micro-batched incl. the cropped last layer, 96 serial) + 8 greedy steps | **every row bit-identical** (rel L2 0, 0 differing floats), tokens identical; 755 tickets, **max 2 in flight**; micro-batched chunks 3 (auto) / 0 (off) |
| 4-chunk pinned pool (12 MiB I/O arena): 36 arena / ring flushes while tickets are outstanding, ring wrap-around under the fence | **bit-identical**; no descriptor error |
| WP-3.2 regression (`fpga1768_phase_switch`, `fpga1768_backend`, `fpga1768_images_split`) on the changed backend | §9 |

### 4.3 Live board: pipeline == serial == RTL DSP model, through prefill → switch → decode

`runs/m5-wp33/post_campaign.sh` [1] (logs and traces `runs/m5-wp33/e2e/`; `release`, 12 T, normal priority — these
are correctness runs, their timings are not representative, §10):

| Run (live 1768 unless marked) | Compared with | Result |
|---|---|---|
| `p1k` (1,380 tokens = chunks 512 / 512 / 356, prefill map forced on at the Exact defaults, **all 3 chunks micro-batched**) → switch → 16 greedy tokens on the decode map | live, serial engine (`--prefill-mb 1`, same map) | **16 / 16 tokens, 16 / 16 logits rows bit-identical** (rel L2 0, max \|d\| 0) |
| same, `--fpga-mock-dsp` (offline mock executing the RTL's DSP numerics in exact integer / double arithmetic: prefill 375.5 s vs 39.1 s live, `fpga_wait` 239 ms/tok — a very different ticket timing) | live micro-batched | **16 / 16 tokens, 16 / 16 rows bit-identical** |
| `hot_code` (4,476 tokens, `auto`: 9 chunks micro-batched) → switch → 32 tokens, snapshot saved after the prefill | a fresh process loading the snapshot and decoding on the decode map only (no prefill map, no tickets) | **32 / 32 tokens and rows bit-identical**: no residual device / arena state after the pipeline and the switch |

Every phase switch of these runs read back 0 mismatching pieces. Together with §4.2 this covers the three claims:
the pipeline does not change a single bit vs the serial engine (mock M3 numerics and live DSP numerics), the live board
equals the RTL numerical model, and nothing leaks from a pipelined prefill into the decode phase.

## 5. Gate G5: 32k cold prefill on the live board

Protocol of WP-3.2 §6: the RULER haystack prefix of the G2b suite (`runs/m2b-quality/ruler32k/prefix.txt`, **32,449
tokens**, `--special`), `--n-ctx 36864`, chunk 512, 12 T, `--priority high`, `--profile`, a fresh process per run, decode
image `runs/fpga-images-rebal` resident, prefill map live-packed from the GGUF (0.2–0.3 s), 1 Hz die temperature
(`--fpga-temp-log`), `release`. **Campaign 1** (`runs/m5-wp33/g5_32k.sh` → `g5/32k/`): H0 host-only (page-cache warm-up
of this text), S1 = Lever 1 alone (serial engine `--prefill-mb 1` at the WP-3.2 split), E1 F1 E2 F2 E3 F3 interleaved at
the 4k optimum (0.55 / out 0.80 / K 1), H1 host-only warm. Then the three single 32k points of §3.3 and **campaign 2**
(`g5_32k_final.sh` → `g5/32k_final/`): E1 F1 E2 F2 E3 F3 interleaved at 0.60 / out 0.85 / K 0. Each mode's default is
its measured optimum, so the headline rows are campaign 2 (Exact) and campaign 1 (`--fast-math`); between the
campaigns the code changed only in which split the CLI picks by default.

### 5.1 Wall time (3 reps each, medians)

| Run | Prefill map | Prefill | tok/s | Incl. both switches | Switch in / out (ms) | Peak RSS | Die temp start → peak (1 Hz) |
|---|---|---:|---:|---:|---|---:|---|
| WP-3.2 Exact, median (reference) | 0.48 / 0.45, K 4, serial | 432.4 s = 7.21 min | 75.04 | 432.6 s | 82 / 133 | 10.6 GiB | peak 58.5 °C |
| WP-3.2 `--fast-math`, median (reference) | same | 406.3 s = 6.77 min | 79.86 | 406.5 s | 92 / 125 | 10.6 GiB | peak 59.2 °C |
| H0 host-only, page-cache warm-up of this text | — | 951.5 s | 34.10 | — | — | — | — |
| **H1 host-only, warm (WP-3.3 kernels)** | — | **542.9 s = 9.05 min** | **59.77** | — | — | — | — |
| S1 Lever 1 alone: serial engine, WP-3.2 split (1 run) | 0.48 / 0.45, K 4 | 393.0 s = 6.55 min | 82.57 | 393.2 s | 131 / 133 | 10,827 MiB | 53.1 → 60.5 °C |
| E1 / E2 / E3 Exact (campaign 2) | **0.60, out 0.85, K 0** | 330.0 / 329.4 / 329.0 s | 98.33 / 98.52 / 98.64 | 330.3 / 329.6 / 329.2 s | 144/126 · 146/125 · 117/134 | 7,562 MiB | 55.8 → 65.9 · 64.6 → 67.3 · 64.6 → 67.3 °C |
| **Exact, median** | | **329.4 s = 5.49 min** | **98.52** | **329.6 s** | 146 / 125 | 7.4 GiB | peak 67.3 °C |
| F1 / F2 / F3 `--fast-math` (campaign 1) | **0.55, out 0.80, K 1** | 310.4 / 311.2 / 310.4 s | 104.53 / 104.27 / 104.54 | 310.7 / 311.4 / 310.6 s | 122/136 · 110/125 · 117/125 | 10,517 MiB | 63.2 → 66.6 · 63.2 → 66.6 · 63.2 → 67.3 °C |
| **`--fast-math`, median** | | **310.4 s = 5.17 min** | **104.53** | **310.7 s** | 122 / 136 | 10.3 GiB | peak 67.3 °C |
| Exact at 0.55 / 0.80 / K 1 (campaign 1, median of 3) | | 334.2 s = 5.57 min | 97.10 | 334.4 s | 102 / 125 | 10,518 MiB | peak 66.6 °C |
| `--fast-math` at 0.60 / 0.85 / K 0 (campaign 2, median of 3) | | 314.5 s = 5.24 min | 103.18 | 314.7 s | 124 / 125 | 7,570 MiB | peak 67.3 °C |

* **32k cold prefill 7.21 → 5.49 min (Exact, −23.8 %, 1.31×) and 6.77 → 5.17 min (`--fast-math`, −23.6 %, 1.31×)** —
  inside the requested 4.5–5.5 min band (Exact at its upper edge). Over host-only: 1.79× / 1.90× vs the WP-3.2 host
  engine (590.8 s), 1.65× / 1.75× vs the WP-3.3 host engine (542.9 s). Rep-to-rep spread ≤ 0.3 %; the two phase
  switches add ~0.26–0.27 s.
* Contribution: Lever 1 alone 432.4 → 393.0 s (−9.1 %, S1: same split, serial engine); Lever 2 (pipeline + re-balanced
  map) 393.0 → 329.4 s (−16.2 %).
* Peak RSS counts the mapped GGUF pages the process touched: at MoE host share 0 the host reads no hot-expert rows
  during the prefill (7.4 GiB vs 10.3 GiB at K 1 and 10.6 GiB in WP-3.2 at K 4).
* Die temperature: with the device busy 82 % of the time (WP-3.2: 43 %) the die settles at 65.9–67.3 °C within ~60 s
  (WP-3.2: 57–59 °C); peak **67.3 °C**, below the 75 °C limit.

### 5.2 Where the time goes (ms/tok; WP-3.2 E1 vs WP-3.3 Exact E2 and `--fast-math` F1)

| Operator bucket | Placement (prefill map) | WP-3.2 E1 | **WP-3.3 Exact** | WP-3.3 fast-math |
|---|---|---:|---:|---:|
| `hc_gemv` (BF16 HC down / inject + up + pre-gated epilogue) | host only | 3.234 | **2.020** | 1.568 |
| `gdn_gemv` (`qkv_gate` + `ssm_out` split, `beta_alpha` BF16 host) | split | 3.105 | **2.412** | 2.421 |
| `moe_ptq1` (hot experts device ∥ misses (+ share) + shared-expert down host) | split | 2.680 | **1.724** | 1.851 |
| `qsa_fa` (GQA-8 sparse FA, Q8_0 KV) | host only | 1.336 | 1.342 | 1.134 |
| `qsa_proj` (`attn_q/k/v` split; indexer q / k host) | split | 0.956 | **0.678** | 0.711 |
| `gdn_recurrence` | host only | 0.816 | 0.807 | 0.725 |
| `router` (F32) | host only | 0.377 | 0.380 | 0.380 |
| `moe_shexp` | host only | 0.321 | 0.310 | 0.309 |
| `hc_misc`, `qsa_indexer`, `qsa_topk`, `ple`, `lm_head` | host (PLE K-quant split) | 0.498 | 0.476 | 0.470 |
| **Total (= wall time per token)** | | **13.324** | **10.149** | **9.569** |
| `fpga_wait` (host blocked on a completion / ticket) | | 0.085 | 0.414 | 0.142 |
| `pcie_sync` (staging + doorbell + copy-out, pool-parallel) | | 0.318 | 0.497 | 0.485 |
| **Device busy** (completion-record cycles / 175 MHz) | | 5.707 (**43 %**) | **8.297 (82 %)** | **7.825 (82 %)** |

With the pipeline a split bucket holds the host's own rows, the staging and the ticket join, while the device runs the
other micro-batch's group. Host busy = wall − `fpga_wait` = 9.74 ms/tok (**96 %**, Exact), device busy **82 %**: both
sides are close to saturated (WP-3.2: device idle 57 % of every step).

| bytes/tok | Host | FPGA DDR4 | PCIe (up + down + ctrl) | Total |
|---|---:|---:|---:|---:|
| WP-3.2 E1 (0.48 / 0.45, K 4) | 33.2 MB | 41.3 MB | 3.87 MB (1.581 + 2.290) | 78.4 MB |
| **WP-3.3 Exact default** (0.60 / 0.85, K 0) | 32.7 MB | 61.5 MB | 5.59 MB (2.257 + 3.334 + 0.002) | **99.8 MB** |
| **WP-3.3 `--fast-math` default** (0.55 / 0.80, K 1) | 35.6 MB | 56.8 MB | 5.37 MB (2.202 + 3.169 + 0.002) | **97.7 MB** |

PCIe up = activations only (Q8_K rows of the K-quant inputs, f32 expert inputs), down = partial outputs: **no weight
byte crosses PCIe during the prefill**; weights move only in the two phase switches (Exact map 519.8 MiB in + 744.2 MiB
back; fast-math map 480.4 + 744.2 MiB). 24.1 descriptors and 0.5 doorbells per token; hot-expert hits on this text
75.3 % (all on the FPGA at K 0; 73.2 % FPGA + 2.1 % host share at K 1). FPGA DDR4 bytes come from descriptor accounting:
over a 32k prefill the 32-bit BAR0 `DDR_RD` counters wrap (the CLI prints "counters n/a: wrapped"); they matched the
accounting exactly in every shorter window (G4, WP-3.1b). **FPGA DDR4 utilization**: 61.5 MB/tok × 98.5 tok/s =
6.1 GB/s = **17 %** of G4's sustained 36.47 GB/s (fast-math 5.9 GB/s, 16 %) — at prefill batch sizes the device is
MAC-bound, not DDR-bound; host DRAM traffic 3.2 GB/s (the host is compute-bound too).

### 5.3 What is left (floor analysis, as in WP-3.2 §6.3)

* **Host-only operators** (`hc_gemv`, FA, recurrence, router, shared expert, misc): WP-3.2 6.58 ms/tok → **5.34 ms/tok
  = 2.89 min at 32k (Exact)**, 4.59 ms/tok = 2.48 min (`--fast-math`). The Exact remainder of `hc_gemv` is mostly the
  oracle's scalar UCRT `expf` in the HC sigmoid (~0.55 ms/tok, must stay scalar); FA (1.34) and the recurrence (0.81)
  are unchanged by this WP.
* **The pipeline is balanced**: at the measured optimum the host is busy 96 % and the device 82 %; moving rows either
  way makes the other side the bottleneck (§3.3). The device's remaining idle time (~1.85 ms/tok) comes from the serial
  parts — the PLE layer (whole chunk, nothing in flight), the start of each chunk (u0's first mixer before the first
  group) and its end (cropped last layer, final joins) — and from per-pair imbalance that two tickets in flight cannot
  absorb.
* **3 minutes** (5.55 ms/tok) would need the host-only operators *and* the split work to fit in the same 5.55 ms: with
  5.34 ms/tok of host-only work left, that means another ~2× on the host side and a ~1.5–2× faster device for K-quant /
  PTQ1_0 (RTL: more MAC lanes or a higher `clk_core`, outside this WP's 0-RTL scope). **G5's prefill clause stays FAIL**
  (32k 5.49 / 5.17 min vs ≤ 3 min); recommend re-baselining it against this measured floor.

## 6. 64k cold prefill

One real run (measured, not an estimate; `post_campaign.sh` [4], `runs/m5-wp33/g5/64k/fpga_64k.log`):
`runs/00-baseline/prompts/p64k.txt` (**64,584 tokens**, the M3 64k text), `--n-ctx 65536`, prefill map `auto` (Exact
defaults), 12 T, `--priority high`, `--profile`, 1 Hz die temperature, then 32 decode tokens after the switch back.
The page cache was warm for this text (`ple` 0.135 ms/tok).

| | M3 host-only (`reports/m3-host-engine-g3.md`, pgo-use) | WP-3.2 (FPGA, release) | **WP-3.3 (FPGA, release)** |
|---|---:|---:|---:|
| Prefill | 1,179.7 s = 19.7 min (54.75 tok/s) | 864.2 s = 14.4 min (74.73 tok/s) | **677.3 s = 11.29 min (95.36 tok/s)**: −21.6 % vs WP-3.2 (1.28×), 1.74× vs M3 |
| Incl. both phase switches | — | 864.4 s | 677.5 s (switch in 99 ms, out 151 ms) |
| Micro-batched chunks | — | — | 126 of 127 (the 72-token tail chunk runs serially, < 128) |
| ms/tok: `hc_gemv` / `gdn_gemv` / `moe_ptq1` / `qsa_fa` / `qsa_proj` / `gdn_recurrence` / `qsa_indexer` | 3.23 / 5.29 / 4.03 / 1.36 / 1.58 / 1.00 / 0.29 | 3.23 / 3.10 / 2.57 / 1.36 / 0.96 / 0.81 / 0.29 | 2.03 / 2.55 / 1.72 / 1.39 / 0.68 / 0.81 / 0.29 |
| `fpga_wait` / `pcie_sync` / device busy | — | 0.085 / 0.315 / 5.65 ms/tok (42 %) | 0.679 / 0.516 / 8.29 ms/tok (**79 %**) |
| bytes/tok | 30 MB (host) | host 28.6 + FPGA DDR4 39.2 + PCIe 3.88 = 71.7 MB | host 29.9 + FPGA DDR4 57.8 + PCIe 5.72 = **93.4 MB** (DDR4 5.5 GB/s = 15 % of G4) |
| Peak RSS | 8.04 GiB (incl. decode) | 9.09 GiB | **6.74 GiB** (6,906 MiB; 7,530 MiB after decode) |
| Die temperature | — | 55.8 → 58.5 °C peak | 59.2 → **65.9 °C** peak (667 samples at 1 Hz) |
| Decode right after the switch back (32 tokens, 64k context, same process) | — | 19.77 tok/s | 12.52 tok/s — first touch of the routed-expert pages, not a decode slowdown (§7.2) |

Gate G5 asks 64k ≤ 6 min: **FAIL** (11.29 min). At 64k the indexer doubles (0.15 → 0.29 ms/tok, linear in context);
the host-only operators sum to 5.54 ms/tok = **5.97 min at 64k on their own** (WP-3.2: 7.3 min) — the 6-minute target
equals the host-only floor, so it stays out of reach for the reason given in §5.3.

## 7. Decode: no regression

### 7.1 64k `B = 1` decode (WP-3.1b command), same-session A/B against the WP-3.2 code

`bench_decode_profile --fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4 --ctx 65536 --steps 32 --reps 3
--warmup 8 --threads 12 --priority high` (rebalanced decode map; median of 96 steps per run). The WP-3.2 code (`96a81ce`)
was built in a temporary git worktree (same preset, same toolchain) and run interleaved with the WP-3.3 binaries in the
same session, because the absolute value moves by ±0.2 % between sessions (pm2 `node` load):

| Run | WP-3.2 code (A) | WP-3.3 `release` (B) | WP-3.3 `pgo-use` (C) |
|---|---:|---:|---:|
| `post_campaign` [5], before the §10.8 fix (1 run) | — | 48.44 ms (20.65 tok/s) | — |
| A/B before the fix, 5 pairs (`runs/m5-wp33/decode_ab/`) | 48.03 ms (20.82) | 48.24 ms (20.73), slower in 5 / 5 pairs | — |
| A/B after the fix, 4 pairs (`decode_ab_fix1/`) | 48.08 ms (20.80) | 48.16 ms (20.77) | — |
| **Final binaries, A / B / C × 4 interleaved** (`final2/`) | **48.01 ms (20.83 tok/s)** | **48.08 ms (20.80 tok/s)** | **47.91 ms (20.87 tok/s)** |
| Final runs (medians) | 48.09 · 47.98 · 47.96 · 48.03 | 48.08 · 48.08 · 48.07 · 48.06 | 47.94 · 47.85 · 48.07 · 47.87 |
| `fpga_wait` / `pcie_sync` / device busy per step | 1.119 / 1.447 / 32.938 ms | 1.102 / 1.462 / 32.938 ms | 1.071 / 1.458 / 32.937 ms |
| bytes/tok | host 1,498.5 + FPGA DDR4 888.5 + PCIe 6.93 = 2,394.0 MB | identical | identical |

**No decode regression**: with the fix the WP-3.3 `release` binary is within +0.07 ms/tok (0.15 %) of the WP-3.2 code
in the same session (per-pair −0.01 … +0.11 ms, both signs), the device side is identical (busy 32.94 ms, 514
descriptors, 889 MB DDR4 per step), and the retrained `pgo-use` binary is the fastest of the three (20.87 tok/s; WP-3.2
report: 20.82 `release` / 20.83 `pgo-use`, WP-3.1b 20.85). Both final binaries meet ≥ 20.8 tok/s.

### 7.2 Decode right after a long prefill (first touch of the expert pages)

The 32 tokens decoded right after the 64k prefill ran at 12.52 tok/s (WP-3.2: 19.77). At the Exact default the
prefill map's MoE host share is 0, so during the prefill the host reads no routed-expert rows; the decode map's host
share (K = 4) and misses then touch them for the first time in the first decode tokens (fresh process: page faults,
hard faults when the GGUF pages were evicted). `runs/m5-wp33/first_touch.sh`: `hot_code` (4,476 tokens, prefill map
`auto`) + 64 decode tokens, three variants, two rounds (`release`, 12 T, HIGH priority):

| Variant | Round 1 (page cache partly cold) | Round 2 (warm) |
|---|---:|---:|
| A: default (prefill MoE host share 0) | 9.91 tok/s | 19.21 tok/s |
| B: default + `--prefault-experts` (touches the 6.56 GiB of expert pages at startup) | 21.49 | **21.55** |
| C: prefill MoE host share 4 (WP-3.2's value) | 7.17 | 21.29 |

With a warm page cache the first-touch cost is ~10 % over the first 64 tokens (A vs B / C); a long-running process pays
it once. `--prefault-experts` (existing flag, WP-3.1b) removes it; the steady-state decode is §7.1.

## 8. Gate G5 quality on silicon through the pipeline: 32k RULER (7 items) + NoLiMa (3 items), teacher-forced ppl

Protocol of WP-3.2 §7 unchanged (`benchmarks/run_m2b_32k_quality.py quality --suites A B` + `compare` against the M2b
host run, seed 42, the G2b prompt files, greedy, ≤ 1,536 generated tokens): each suite's 32k haystack is prefilled once
on the live board (**prefill map `auto` → Exact defaults 0.60 / 0.85 / K 0, 64 of 64 chunks micro-batched**) and
saved as a snapshot after the switch back; every question loads the snapshot in a fresh process and prefills / decodes
on the decode map. `--fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4 --fpga-chunks 32`, 12 T,
`release` (`runs/m5-wp33/quality/`, `quality_compare.md`).

| Item | Kind | M2b host (G2b) | WP-3.2 (FPGA) | **WP-3.3 (FPGA, pipeline)** | Same verdict | Final answer (identical in all three) | Gen tokens host → WP-3.2 → WP-3.3 |
|---|---|---|---|---|---|---|---|
| A-Q1 | RULER multi-needle (4 keys) | 4/4 | 4/4 | **4/4** | yes | `ORBIT-77=VAL-9041-KESTREL; QUARTZ-42=VAL-3188-FALCON; COPPER-19=VAL-6520-OSPREY; BASALT-83=VAL-1479-HERON` | 95 → 95 → 95 |
| A-Q2 | RULER targeted, 15 % depth | 1/1 | 1/1 | **1/1** | yes | `VAL-9041-KESTREL` | 54 → 54 → 54 |
| A-Q3 | RULER targeted, 38 % depth | 1/1 | 1/1 | **1/1** | yes | `VAL-3188-FALCON` | 62 → 61 → 61 |
| A-Q4 | RULER targeted, 82 % depth | 1/1 | 1/1 | **1/1** | yes | `VAL-1479-HERON` | 60 → 60 → 57 |
| B-Q1 | NoLiMa Colosseum → Rome (20 % depth) | 1/1 | 1/1 | **1/1** | yes | `Elena Rossi` | 33 → 33 → 33 |
| B-Q2 | NoLiMa Au → gold (50 % depth) | 1/1 | 1/1 | **1/1** | yes | `Marcus Lind` | 60 → 40 → 46 |
| B-Q3 | NoLiMa after October → November (78 % depth) | 1/1 | 1/1 | **1/1** | yes | `Nadia Okafor` | 42 → 42 → 79 |
| **Total** | RULER 7 items + NoLiMa 3 items | **10/10** | **10/10** | **10/10** | 7/7 | | |

**Gate G5 quality clause: PASS on silicon with the pipeline** — 10/10, the same verdict and the same final answer string
on every item. The length of the short reasoning differs on three items: the prefill map moved rows between host
(M3 arithmetic) and device (the RTL's exact-integer / double DSP arithmetic, bit-identical to `--fpga-mock-dsp`, §4.3),
so the KV state differs in the last bits from WP-3.2's map — the pipeline itself changes nothing (§4.2–4.3). The
haystack prefills ran with a partly cold page cache (§10: the `--fpga-mock-dsp` run of §4.3 had read 4.5 GiB of image
files and evicted GGUF pages): suite A 714.9 s (45.4 tok/s), suite B 436.1 s (74.6 tok/s) with `fpga_wait`,
`pcie_sync` and device busy identical to the warm campaign (0.41 / 0.50 / 8.30 ms/tok) — the extra ~12 ms/tok in suite A
is the cold-PLE fault cost measured in WP-3.2 (11.6 ms/tok), so these are not speed points (§5 is).

Teacher-forced quality of the pipeline numerics (`tritfabric --ppl`, first 2,048 tokens of `ctx4k.txt`, **chunks of 512
→ all 40 layers of every chunk micro-batched, every logits row**, prefill map forced on at the Exact defaults; paired
with a host-only run of the same chunking): mean NLL 1.935380 vs 1.936453, **paired ΔNLL −0.001074 nats (95 % CI
−0.005229 … +0.003082), argmax agreement 96.92 %** (WP-3.2 prefill map, chunks of 64: +0.000318, 96.97 %; the oracle's
own chunk-1 vs chunk-64 arithmetic: 96.87 %) → quality parity. The host-only reference reproduces the WP-3.1b / WP-3.2
host value (1.936453) exactly.

## 9. Builds, tests and PGO

| Item | Result |
|---|---|
| `release` (`--clean-first`, 64 targets, final sources incl. the §10.8 fix) | **0 warnings** (`runs/m5-wp33/build_release_clean.log`) |
| PGO retraining | `pgo-gen` rebuilt from the final sources (0 warnings); training = the WP-3.2 set (host bench 2k / 8k / 64k + prefill 1024, fast-math bench, `short` / `ctx4k` speculation, `hot_code` prefill + decode, live rebalanced bench, live `code` speculation, live 50 / 50 FOR-32 `short`) **plus the WP-3.3 paths on the live board**: `hot_code` prefill through the micro-batch pipeline (Exact and fast-math defaults) → switch → decode, `bench_decode_profile --prefill 4096` on the prefill map, teacher-forced `--ppl` with 512-token chunks (micro-batched); 12 raw profiles → `runs/pgo/tritfabric.profdata` (previous set in `runs/pgo/stale-pre-wp33/`; `runs/m5-wp33/pgo_train.cmd`) |
| `pgo-use` (`--clean-first`, 64 targets) | **0 warnings** (`runs/m5-wp33/build_pgo_use_clean.log`) |
| CTest `release` (all tests) | **21 / 21 pass** (2,865 s, run alongside the PGO training): oracle parity `short` / `ctx4k` / `ctx8k` **rel L2 max 0.0, greedy 64/64 · 64/64 · 23/23**, `trunk_xbyak` (`TRUNK XBYAK PARITY OK`), `ptq1_xbyak`, `qsa_kernels`, snapshot + speculation, CLI, packers / golden export (78 vectors, frozen map hash unchanged), G4 mock, `fpga1768_backend`, `fpga1768_images_split`, `fpga1768_phase_switch` and the new **`fpga1768_microbatch`** (§4.2) (`runs/m5-wp33/ctest_release.log`) |
| CTest `pgo-use` (`-R "fpga\|trunk_xbyak\|qsa_kernels\|ptq1_xbyak\|layer_oracle_short\|cli_"`) | **14 / 14 pass** (579 s, `runs/m5-wp33/ctest_pgo_use.log`) |
| Final-binary confirmation (live, quiet machine, `runs/m5-wp33/final_checks2.sh`; after an untimed warm-up of the text, since CTest's image writes had evicted GGUF pages) | 32k Exact cold prefill **329.9 s `release` / 328.7 s `pgo-use`** (98.37 / 98.72 tok/s; campaign median 329.4 s); `hot_code` prefill Exact 97.48 / 97.26 tok/s `release`, 97.53 `pgo-use`; `--fast-math` 107.12 / 107.19 tok/s (PGO-neutral for the prefill, as in M3); 64k decode §7.1 |

## 10. Issues found and fixed during the WP

1. **`hc_gemv`'s losses were outside the inner loop.** Besides the port-0 widening (75 % FMA bound), the WP-1.3c path
   paid a separate T × 8192 bf16 rounding pass, row-chunked `down_inject` jobs that re-streamed every 32 KiB activation
   row once per 8-row chunk (~1 B of L3 / DRAM traffic per MAC), and a per-chunk pre-gating epilogue over rows 32 KiB
   apart (L1 / L2 set aliasing). Fixed by packing with fused rounding, token-split chunks and the per-tile epilogue
   (§2.2); the K order was never touched (rel L2 0).
2. **Straight-line unrolling hurt.** Fully unrolling a 256-wide row (32 k-steps) overflowed the uop cache (−11 % on
   `up`); 8 k-steps per iteration is the default (`Options::tb_unroll`, part of the JIT key).
3. **One device group in flight is not enough.** The first pipeline (filler stages, synchronous waits) reached 89.9 tok/s
   on `hot_code`; device tickets + an arena ring fenced at the oldest live batch were needed (95.1 at the same point).
4. **Uniform K-quant shares above ~0.6 overload `qkv_gate`** (descriptor batches drop from 8 to 4 tokens, FPGA DDR4
   bytes double); the per-role `out_frac` split for `ssm_out` / `attn_output` fixed the imbalance (+4 %).
5. **The best split depends on the numerics mode and the prompt length** (§3.3): per-mode defaults
   (`FpgaCliOptions::fast_math`); `auto` keeps using the prefill map only for prefills ≥ 4,096 tokens.
6. **Mock `TIME_LO` flake.** `test_fpga1768_backend` asserted that the mock BAR0 `TIME_LO` advances between two reads;
   with the 100 ns `steady_clock` of this host two back-to-back reads can return the same value. The check now polls
   for up to 10 ms.
7. **Normal-priority runs** (the E2E parity runs of §4.3) show 2.0–2.5 ms/tok `pcie_sync` instead of 0.5–0.6: the
   pool-parallel staging / copy-out waits for its slowest thread, and the pm2 `node` service (2 cores) creates
   stragglers. Timed runs use `--priority high` (as in WP-3.1b / WP-3.2); the numerics are unaffected.
8. **A decode cost from the stage refactor.** The first 64k `B = 1` decode run after the campaign read 20.65 tok/s, and an
   interleaved A/B against the WP-3.2 code showed +0.21 ms/tok in every pair, spread over `gdn_gemv` / `qsa_proj`: the
   stage-capable functions reset their `Group` (16 jobs + 16 descriptors, ~6 KB) with `grp = Group{}` on every call,
   so the serial path built it twice and copied it once per device group (~100 groups per token). Only the pipelined
   path resets a stage's group now; the serial path constructs its local group once, as before (§7.1).
9. **Page cache after mock / image runs** (as in WP-3.1b / WP-3.2): the `--fpga-mock-dsp` run holds and reads 4.5 GiB of
   image files and evicts GGUF pages on this 32 GiB / HDD box; the next prefill of a 32k text paid ~12 ms/tok of PLE
   faults (§8). Timed runs follow a warm-up of the same text.

## 11. Conclusions

1. **32k cold prefill on silicon: 7.21 → 5.49 min (Exact, default, bit-exact host path) and 6.77 → 5.17 min
   (`--fast-math`)** — 1.31× over WP-3.2 and 1.65× / 1.75× over the WP-3.3 host-only engine, inside the requested
   4.5–5.5 min band, with 0 RTL / 0 ABI changes and no per-token weight transfer. 64k: 14.4 → 11.29 min.
2. **Lever 1** (host 2 × 6 BF16 / F32 GEMM, fused rounding / packing / epilogue): the loop is at the FMA bound
   (llvm-mca 100 % of ports 0 / 1, was 75 %) and `hc_gemv` is 40 % faster with rel L2 0 on every path — the K order
   is the oracle's, so no `--fast-math`-only variant was needed. Alone it is worth −9 % at 32k (S1).
3. **Lever 2** (u0 / u1 micro-batches, device tickets, ≤ 2 groups in flight, arena ring): bit-identical to the serial
   engine by construction (every matmul keeps the chunk's ubatch, causal state touched only by host stages in u0 → u1
   order) and verified bit for bit on the mock (M3 numerics) and on silicon (live == serial == RTL DSP model). It only
   pays once the device gets more work; with the re-balanced per-role prefill map it is worth −16 % at 32k and the
   device is busy 82 % (WP-3.2: 43 %). The 85–95 % utilization goal was reached only where it is slower (4k, the
   long-prompt map: 88 %); at 32k the host is the bottleneck (busy 96 %), so the wall-time optimum sits at 82 %.
4. **Gate G5's prefill clause (32k ≤ 3 min, 64k ≤ 6 min) remains FAIL.** The host-only operators alone now need
   2.89 min at 32k (Exact; 2.48 min fast-math) and 5.97 min at 64k; the remaining levers are (a) the Exact-mode scalar
   UCRT `expf` in the HC sigmoid (~0.55 ms/tok; vectorizing it breaks oracle parity unless it reproduces UCRT bit for
   bit), (b) sparse FA (1.34 ms/tok) and the GDN recurrence (0.81 ms/tok) at long context, (c) the serial PLE layer and
   chunk boundaries of the pipeline (the device's remaining 18 % idle), and (d) a faster device for K-quant / PTQ1_0
   (RTL, outside the 0-RTL scope). Recommend re-baselining G5's prefill clause to the measured floor (~5.2–5.5 min at 32k
   on this host + 175 MHz device) or scheduling (a)–(c) as a further host WP.
5. Decode and quality are unaffected: Gate G5 quality 10/10 on silicon through the pipeline, teacher-forced ΔNLL CI ∋ 0;
   64k `B = 1` decode within noise of WP-3.2 in a same-session A/B (§7). The decode map, its image and its hash are
   unchanged; the prefill map's MoE host share 0 leaves the expert pages untouched during the prefill, so a fresh
   process pays their first touch in its first decode tokens (`--prefault-experts` removes it, §7.2).

## 12. Reproduce

```bat
:: build (vcvars64 + LLVM on PATH, cwd host\)
cmake --build build\release                     :: 0 warnings
:: Lever 1: kernels, parity and the hc_gemv micro-benchmark (no board)
host\build\release\test_trunk_xbyak.exe --model models\qwen4-ternary\AitherZeal-35B-v2-PTQ1_0-MoTE.gguf
host\build\release\test_trunk_xbyak.exe --model models\qwen4-ternary\AitherZeal-35B-v2-PTQ1_0-MoTE.gguf --bench-hc --hc-T 512
:: Lever 2: micro-batch pipeline vs serial vs host-only on the mock backend (no board)
host\build\release\test_fpga1768_backend.exe --skip-golden --mb-only --n-gen 8
:: live: split sweeps, 32k campaigns, E2E parity + quality + 64k + decode (bash scripts, logs under runs\m5-wp33\)
bash runs/m5-wp33/sweep.sh e_hot runs/m2b-prompts/hot_code.txt 8192 runs/m5-wp33/cfg_e.txt
bash runs/m5-wp33/g5_32k.sh ; bash runs/m5-wp33/g5_32k_final.sh ; bash runs/m5-wp33/post_campaign.sh
bash runs/m5-wp33/first_touch.sh
:: decode A/B against the WP-3.2 code: temporary worktree at 96a81ce, same preset (removed after the measurement)
git worktree add --detach ..\TritFabric-wp32ab 96a81ce
::   (cwd ..\TritFabric-wp32ab\host) cmake --preset release -DTRITFABRIC_BUILD_ORACLE_TOOLS=OFF
::                                    cmake --build build\release --target bench_decode_profile
bash runs/m5-wp33/final_checks2.sh            :: 32k on the final binaries, decode A/B/C x 4, hot_code
git worktree remove --force ..\TritFabric-wp32ab
:: one 32k cold prefill by hand (prefill map auto, per-mode defaults, micro-batch pipeline auto)
host\build\release\tritfabric.exe --fpga --fpga-images runs\fpga-images-rebal --fpga-moe-host-share 4 --fpga-chunks 32 ^
    --prompt-file runs\m2b-quality\ruler32k\prefix.txt --special --n-ctx 36864 --n-gen 0 --threads 12 --priority high --profile
:: A/B switches: --prefill-mb 1 (serial engine), --prefill-gemm 0 (WP-1.3c GEMM kernels),
::               --fpga-prefill-q4k-frac / -q6k-frac / -out-frac F, --fpga-prefill-moe-host-share K
```
