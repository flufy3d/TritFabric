# M5 — WP-3.1b Live heterogeneous inference: Host i7-5820K + FPGA 1768 (`tf_shell.sof` @ 175 MHz)

> Status: measured 2026-12-09 on the live board (Microsoft 1768 / Arria 10 10AX115, `tf_shell.sof`
> already configured from the G4 session; this WP did not program, flash or reboot anything and made
> **0 RTL / ABI 1.0 changes**). Host: i7-5820K (6C/12T), 32 GiB DDR4-2133, Windows 10 19045, Lab KMDF
> driver 1.1. Host code: `00cebc0` + the uncommitted WP-3.1b changes of §1 (not committed, as
> requested). Toolchain: clang-cl / lld-link / llvm-profdata 23.1.7, ThinLTO, **PGO profile retrained**
> for this WP (§9). Final numbers are `pgo-use` binaries unless marked *release (dev)*.
> Bitstream SHA-256 `BBB61CDD93FE55F5…` (same file as `reports/m4-gate-g4-onboard.md`).
> Model `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B, `model_fingerprint` `0x0B914D30BE4A5742`).
> Raw logs / CSVs / traces: `runs/m5-live/` (git-ignored; `final/` = the `pgo-use` campaign).
> Background load: the pm2 `node` service was running throughout (not stopped); 6-thread numbers carry
> HT-sibling stragglers. The repository disk `E:` is a 4 TB SATA **HDD** (relevant for every cold load).

## 0. Result

| Item | Target | Measured | Verdict |
|---|---|---|---|
| 64k `B=1` decode, frozen 50/50 map (12 T) | — | **12.27 tok/s** (81.48 ms/tok) | below host-only (15.37) — FPGA-bound |
| **64k `B=1` decode, software-rebalanced map (12 T)** | G5 ≥ 16 (stretch 20–24) | **20.85 tok/s** (47.97 ms/tok; reps 48.28 / 47.84 / 47.90) | **PASS** (+35.7 % vs host-only, +70 % vs 50/50) |
| 64k `B=1`, rebalanced, 6 T | — | 17.65 tok/s (noisy: reps 55.81 / 48.46 / 59.84) | PASS |
| PCIe sync (staging + doorbell + copy-out) | < 2.0 ms/step | **1.42 ms/step** rebalanced, 1.50 ms/step 50/50 (12 T) | **PASS** |
| `B=4` n-gram speculation at 64k | G5 ≥ 28 tok/s | **30.35 tok/s** on the 64,584-token copy-heavy prefix (100 % acceptance, 4.00 tok/step); 26.95 on `code`; 18.7–19.6 on `ctx4k` / `hot_code` (no drafts worth verifying) | **PASS on the copy-heavy 64k case only** (§7) |
| Speculation lossless | bit-identical | every spec run: 64/64 tokens and 64/64 logits rows **bit-identical** to the FPGA `B=1` run | **PASS** |
| E2E integration correctness | no stitching / index / sync errors | live board == offline mock running the RTL's DSP numerics, **bit-identical** (64/64 rows, both maps) | **PASS** |
| Parity vs host M3 (`rel L2 ≤ 1e-4`, 64/64) | expected by the brief | `short` rebalanced **64/64** greedy, 50/50 37/64; `ctx4k` 24/64 (both maps, near-tie at margin 0.032); first-step `rel L2` 4.9e-2 / 6.6e-2 | **not attainable by construction** (§4.2) |
| Quality vs oracle (teacher-forced, 2,047 positions) | no regression | ΔNLL **+0.0012** nats (95 % CI −0.0031 … +0.0056), argmax agreement **96.82 %**; the oracle's own decode-vs-batch arithmetic: −0.0007 (CI −0.0051 … +0.0038), 96.87 % | **PASS** (parity within the model's numeric noise) |
| Startup DDR4 load | 0.7–1.5 s | **resident 0.06 s** (FPGA ready 0.18 s); image from OS cache **1.15 s**; image cold from HDD ~41 s; live packing cold ~87 s | **PASS** (cache / resident) |
| Die temperature, sustained | < 75 °C | 10.5 min continuous 64k decode: 53.1 → **64.6 °C peak**, plateau 63.9–64.6 °C from minute 5 | **PASS** |
| Builds | 0 warnings | `release` 64/64, `pgo-use` 64/64 (retrained profile): **0 warnings** | **PASS** |
| CTest | all pass | `release` **19/19** (incl. the new `fpga1768_images_split`, 1,811.5 s); `pgo-use` subset **12/12** | **PASS** |

Not in scope here (WP-3.2): the G5 32k cold-prefill gate. §11 shows why the decode maps must not be
used for long prefill (ADR 0007).

## 1. What was built (WP-3.1b deliverables)

| Area | Files | Change |
|---|---|---|
| Split planning | `host/include/tritfabric/fpga_packer.hpp`, `host/src/fpga_packer.cpp` | `SplitConfig`: FPGA row share per weight class — `hc` (HC down/inject, K = 8192), `hc_up` (HC up, K = 256), `q4k`, `q6k`, `lm_head`, `bf16` (indexer / beta_alpha), `f32` (router). All 0.5 = the frozen WP-2.1 map (**map hash unchanged**, `0xBF0CC303C2F06A02`); share 0 keeps a class host-only (no DDR4 reservation); Q6_K device rows are whole 3-row bundles; freed DDR4 becomes expert slots. Region sizing (FOR-32 scans) runs on a thread pool. |
| Image cache | `fpga_image.hpp/.cpp` (new) | `ch0.bin` / `ch1.bin` (words [0, used_words) of each channel), `manifest.json` (format `tritfabric-fpga-image/2`, ABI, model size / mtime / fingerprint, hotness size + XXH64, split, BF16 device format, map hash, XXH64 of every 2 MiB piece + root hash), `ddr4_map.json`. Temporary names, manifest renamed last. XXH64 implemented from the published algorithm, verified against libxxhash 0.8.4 (§10). |
| Pack tool | `host/tools/fpga_pack_weights.cpp` | `--out-dir DIR`, `--hc-fpga-frac` (both HC classes), `--hc-down-fpga-frac`, `--hc-up-fpga-frac`, `--q4k/--q6k/--lm/--bf16/--f32-fpga-frac`, `--bf16-raw`; the frozen `runs/fpga-golden/ddr4_map.json` is only rewritten for the frozen plan. |
| Backend | `fpga1768_backend.hpp/.cpp` | `upload_images()` (one H2D descriptor per piece pair, double-banked staging, parallel reads with fused XXH64 piece checks, adaptive fallback to sequential reads on a disk-bound first bank, sampled DDR4 read-back), `resident_matches()` (BAR0 `MAP_HASH` + read-back of 75 pieces → no upload), `MAP_HASH` cleared before any DDR4 write and set only after a verified load; **deferred doorbell** (`kick()` from the host dispatch); activations staged once per group per wire format; T = 1 MoE stages one input row for all expert descriptors; **MoE host share** (`moe_host_share = K`: per token, the host takes that token's lowest-ranked resident experts while it holds < K of its experts, misses included, ≥ 1 stays on the device — decided per token so verify rows stay bit-identical to `B=1`); per-class telemetry (cycles, DDR words, host half, blocked wait); per-bucket attribution into `ProfileStats` via `set_profile()`. |
| Engine / dispatcher | `engine.cpp`, `trunk_gemm.hpp/.cpp`, `fpga_device_iface.hpp`, `profiler.hpp` | `AcceleratorBackend::kick()`; `trunk::run_pre()` calls the hook on the dispatching thread right after the dispatch is published (the doorbell IOCTL overlaps the other 11 threads' rows); fused host epilogues kept for matrices without device rows (shared expert pair, host-only HC up); `ProfileStats::acc_*` (wait / link ticks, device cycles, descriptors, doorbells, DDR / PCIe bytes per bucket). Host-only numerics unchanged (`rel L2 = 0` vs the release traces). |
| CLI / bench integration | `fpga_session.hpp/.cpp` (new), `src/main.cpp`, `tests/bench_decode_profile.cpp`, `CMakeLists.txt` | `--fpga`, `--fpga-mock`, `--fpga-mock-dsp`, `--fpga-images DIR` (without split flags the image's own split is adopted), `--fpga-hotness`, `--fpga-hc-frac` / `-hc-down-` / `-hc-up-` / `-q4k-` / `-q6k-` / `-lm-` / `-bf16-` / `-f32-frac`, `--fpga-bf16-raw`, `--fpga-moe-host-share K`, `--fpga-reload`, `--fpga-images-strict`, `--fpga-chunks`, `--fpga-verify-every`, `--fpga-temp-log`, `--fpga-no-tp`, `--fpga-no-moe`. Both tools link `tritfabric_fpga1768` and print `fpga_wait`, `pcie_sync`, `dev_busy`, `fpga_descs/tok`, doorbells, `hot_hit%`, PCIe / DDR4 bytes, host + FPGA + PCIe bytes/tok, TEMP start / peak / end, the per-op table with FPGA columns and the per-class balance table. `tritfabric`: `--trace-out/--trace-ref` (token + logits parity), `--ppl` teacher-forced quality (`--ppl-ref` paired ΔNLL + CI), `--prefault-experts`. |
| Tests | `tests/test_fpga1768_backend.cpp`, CTest `fpga1768_images_split` | WP-3.1b variant on the mock: XXH64 vectors, rebalanced map (+414 expert slots, router host-only), image write / read / signature rejection / residency / corrupted-byte and flipped-bit rejection, host share, **logits bit-identical to host-only** (25 checks). |
| G4 tool | `src/fpga/gate_g4.cpp` | clears `MAP_HASH` before loopback / golden vectors overwrite DDR4 words. |

`Engine::host_for32` in FPGA mode packs only the host rows `[host_begin, host_end)`: **509 MiB host-only
→ 255 MiB at 50/50 → 377 MiB rebalanced** (engine log lines, `runs/m5-live/*_short*.log`).

## 2. Startup: pre-packed images and residency

| Path | Measured | Notes |
|---|---:|---|
| `fpga_pack_weights --out-dir` (50/50) | 37–40 s | pack 1.2–1.5 s (GGUF in the page cache), HDD writes 34–36 s; 2 × 2,415,284,352 B, 1,170 pieces / channel |
| Live packing, cold GGUF on the HDD | ~87–90 s | WP-3.1a measurement (mock); dominated by GGUF page-ins |
| Live packing, warm GGUF | 1.61–1.69 s | pack 0.6–0.7 s + DMA + read-back (used for the split probes) |
| Image, cold on the HDD | 40–42 s | ~110–120 MB/s; parallel reads thrash the heads (49.8 s) → adaptive fallback to sequential reads |
| **Image in the OS file cache** | **1.15 s** (4.21 GB/s), FPGA ready 1.32 s | parallel reads + fused XXH64; 1.98 s with single-threaded reads (first live run) |
| **Resident** (`MAP_HASH` match + 75 read-back pieces, 295 MiB) | **0.05–0.06 s**, FPGA ready 0.17–0.24 s | the normal case for every run after the first |
| Stale / mismatching image | clear message + re-pack command; falls back to live packing, `--fpga-images-strict` exits | e.g. `manifest format tritfabric-fpga-image/1 != …/2 (packed by an older fpga_pack_weights: re-pack the image)` |

Images are read with `FILE_FLAG_SEQUENTIAL_SCAN` (low cache priority) on purpose: on this 32 GiB / HDD box
a 4.8 GB image competes with the GGUF pages that decode needs (PLE rows, experts). The first live run,
right after the image had been written and read, spent 28.9 ms/tok in `ple` page faults; the following
runs skipped the upload (residency) and did not. With residency, an image is read once per map.

## 3. Methodology

* Decode throughput: `bench_decode_profile` (real weights, synthetic Q8_0 KV + indexer fill, identical
  replay of 32 steps × 3 reps after 8 warm-up steps, HIGH priority, per-step medians); the FPGA columns
  come from the backend's per-bucket attribution. The bench's random tokens hit the resident experts
  less often (71–73 %) than real text (86–91 %).
* `tritfabric` runs: oracle `short` (18-token prompt) + 64 greedy tokens; `ctx4k` / `code` / `hot_code` /
  `p64k` from TFSS prefix snapshots (host-computed prefixes) + 64 tokens. Timed runs use
  `--prefault-experts` and a warm page cache (each case is run once before timing): a fresh process
  otherwise pays ~0.1 ms per first-used expert in soft faults (real text: MoE host half 10.0 → 4.8 ms
  with the prefault; 19.87 → 22.17 tok/s), and rejected-draft PLE rows fault from the HDD.
* `pcie_sync` = activation staging + doorbell MMIO (critical path) + output copy-out; doorbells rung
  by `kick()` while the other host threads compute are reported separately ("overlapped").
  `fpga_wait` = host blocked in the completion poll after its own half.
* `bytes/tok` = host weight / KV bytes (profiler) + FPGA DDR4 bytes (descriptor `core_stream_words`,
  cross-checked against BAR0 `DDR_RD_CH0/1`: identical in every window ≤ 309 GB) + PCIe payload.

## 4. End-to-end correctness

### 4.1 Integration: live board == RTL DSP model, bit for bit

| Check | Result |
|---|---|
| Host M3 reference (`release` and `pgo-use`) vs llama.cpp oracle `short` | 64/64 tokens; `pgo-use` traces bit-identical to `release` |
| Live 50/50 `short` vs `--fpga-mock-dsp` (offline mock executing every descriptor with the DSP model the RTL is bit-exact to, G4) | **64/64 tokens, 64/64 logits rows bit-identical (`rel L2 = 0`)** |
| Live rebalanced (BF16_RAW, host share 4, final `pgo-use` run) `short` vs `--fpga-mock-dsp` | **64/64 tokens, 64/64 logits rows bit-identical** |
| Live run-to-run (both maps) | bit-identical |
| Rebalanced map + host share on the mock with M3 numerics (CTest) | greedy tokens and logits **bit-identical to the host-only engine** |

The heterogeneous forward therefore has no stitching, row-index, lm_head-slice or synchronization error:
the silicon computes exactly the descriptors the backend issues, and with M3 arithmetic the same
descriptors reproduce the host engine bit for bit.

### 4.2 Parity against host M3 and why `rel L2 ≤ 1e-4` is not attainable

| Case | Greedy vs host M3 | First divergence | First-step `rel L2` (median / max over compared rows) |
|---|---|---|---|
| `short`, frozen 50/50 | 37 / 64 | token 37, host top-2 margin 0.059 | 6.6e-2 (5.1e-2 / 6.7e-2) |
| `short`, rebalanced | **64 / 64** | — | 4.9e-2 (4.6e-2 / 9.4e-2) |
| `ctx4k`, frozen 50/50 | 24 / 64 | token 24, margin 0.032 | 0 (snapshot row) (4.9e-2 / 1.1e-1) |
| `ctx4k`, rebalanced | 24 / 64 | token 24, margin 0.032 (same flip, same token) | 0 (4.8e-2 / 1.2e-1) |

The RTL contract (G4) is bit-exactness to the **DSP model**: exact integer sub-block sums, accumulation in
double, one rounding — not M3's f32 FMA order. Every device matmul is within ~1e-7 relative of M3 (G4
max 7.9e-7). In this quantized MoE model a 1-ulp perturbation flips Q8_K / Q8_0 / BF16 activation
roundings and router top-8 choices downstream, so any change of arithmetic order ends at a few % logits
`rel L2` — including the oracle's own:

**Teacher-forced quality** (`tritfabric --ppl`, first 2,048 tokens of `ctx4k.txt`, chunks of 64, every
position conditioned on the reference text — no divergence cascade):

| Engine | mean NLL (PPL) | paired ΔNLL vs host M3 chunk 64 (95 % CI) | max \|ΔNLL\| | argmax agreement |
|---|---|---|---:|---:|
| host M3, chunk 64 (reference) | 1.936453 (6.9341) | — | — | — |
| host M3, chunk 1 (llama.cpp decode arithmetic; control) | 1.935762 (6.9293) | −0.000691 (−0.005139 … +0.003756) | 0.877 | 96.87 % |
| FPGA rebalanced, host share 4 (final) | 1.937672 (6.9426) | **+0.001218 (−0.003149 … +0.005585)** | 0.803 | **96.82 %** |
| FPGA frozen 50/50 | 1.937306 (6.9400) | +0.000853 (−0.003670 … +0.005375) | 1.128 | 96.19 % |

Every confidence interval contains 0, and the FPGA paths deviate from the oracle by the same amount as
the oracle's decode arithmetic deviates from its batched arithmetic (no position has an identical NLL in
any pair). Conclusion: **quality parity**; bit parity with M3 would require the RTL to reproduce M3's f32
accumulation order (an ABI / RTL change, out of scope).

## 5. Frozen 50/50 map, 64k `B=1` (the baseline the brief asked for)

### 5.1 Throughput (`pgo-use`, 3 reps × 32 steps, medians)

| Config | Threads | 2k ms/tok (tok/s) | 8k | **64k** | 64k rep medians | bytes/tok host + FPGA + PCIe |
|---|---:|---:|---:|---:|---|---|
| host-only (same session) | 12 | 63.60 (15.72) | 63.79 (15.68) | **65.05 (15.37)** | 65.09 / 65.02 / 65.11 | 2,326.5 + 0 + 0 MB |
| **frozen 50/50** | 12 | 80.27 (12.46) | 80.35 (12.45) | **81.48 (12.27)** | 81.47 / 81.45 / 81.50 | 1,241.8 + 1,085.3 + 9.0 MB |
| host-only | 6 | 74.53 (13.42) | 78.92 (12.67) | 79.21 (12.63) | 81.89 / 75.76 / 76.94 | |
| frozen 50/50 | 6 | 84.27 (11.87) | 85.70 (11.67) | 85.92 (11.64) | 80.46 / 86.61 / 85.92 | |

50/50 at 12 T: `fpga_wait` 41.8 ms/tok, `pcie_sync` 1.50 ms/tok (+2.44 ms doorbells overlapped), device
busy 66.9 ms/tok, 583 descriptors and 324 doorbells per token, PCIe 4.10 MB up + 4.87 MB down per token,
FPGA DDR4 1,085.3 MB/tok (= counters). Before the deferred doorbell (first live run) `pcie_sync` was
3.17 ms/tok (319 doorbells × 5.6 µs IOCTL).

### 5.2 Where the time goes (64k, 12 T, per token)

| Device class | device busy | host half | host blocked (`fpga_wait`) | DDR4 MB | device GB/s |
|---|---:|---:|---:|---:|---:|
| `hc` (FOR-32, K = 8192) | 8.80 | 2.88 | 5.85 | 126.6 | 14.38 |
| **`hc_up` (FOR-32, K = 256)** | **27.50** | 2.65 | **24.74** | 126.6 | **4.60** |
| `q4k` | 10.94 | 6.74 | 5.17 | 264.8 | 24.21 |
| `q6k` | 4.15 | 3.67 | 0.53 | 147.1 | 35.46 |
| `lm_head` | 5.83 | 4.86 | 0.97 | 208.6 | 35.77 |
| `bf16` (in q4k / q6k groups) | 1.16 | — | — | 12.6 | 10.88 |
| `f32` router | 1.20 | 1.86 | 0.00 | 42.0 | 35.10 |
| `moe` (fused FFN) | 7.30 | 2.93 | 4.58 | 157.0 | 21.50 |

Per-op (ms/tok, 64k): `hc_gemv` **39.05** (wait 30.58) vs host-only 13.94; `gdn_gemv` 13.12 (wait 3.73);
`moe_ptq1` 8.18 (wait 4.67); `lm_head` 5.90; `qsa_proj` 4.72; `router` 1.28 — `runs/m5-live/final/f5050_12t.log`.

Diagnosis: **the card waits for nothing; the host waits for the card.** DDR4-bound classes (Q6_K,
lm_head, F32) run at 35–36 GB/s as in G4, but at 175 MHz the engine-bound classes are far slower than the
host's ~40 GB/s: Q4_K 24 GB/s, FOR-32 14.4 GB/s at K = 8192 and only **4.6 GB/s at K = 256** (the HC up
projections: 4,096 short rows of 8 FOR-32 blocks each). The fused-FFN MoE runs 7.1 of 8 experts per layer
on the device (32 µs each) while the host computes ~0.9.

## 6. Software rebalance (P2 #1, 0 RTL changes)

### 6.1 Procedure

1. Split the HC class into `hc` (down / inject) and `hc_up` (the device rates differ 3×).
2. From the per-class rates, the balanced FPGA share of a class is `r_dev / (r_dev + r_host)`.
3. **BF16 device format:** BF16_RAW is a software choice (the RAW engine is in the frozen RTL / ABI). It
   streams 36 % more bytes than FOR-32 but the RAW engine is not token-serial on the exponent stream:
   `hc_up` runs at **23.2 GB/s RAW vs 4.6 GB/s FOR-32**, `hc` 22.5 vs 14.4, `bf16` 16.3 vs 10.9.
4. MoE host share K balances the fused-FFN device time against host misses.
5. Live probes and a 7-point sweep at 64k (live packing, 1.6 s per map):

| Config (FPGA shares; RAW unless noted) | 64k ms/tok | tok/s |
|---|---:|---:|
| frozen 50/50 (FOR-32) | 81.60 | 12.26 |
| P1: FOR-32, hc .24, hc_up 0, q4k .38, q6k .47, lm .45, bf16 .2, f32 .6, K 4 (2 × 24 steps) | 50.02 | 19.99 |
| P2: RAW, hc .24, hc_up .25, … f32 .6, K 4 | 48.62 | 20.57 |
| sweep (3 × 32): hc .25 / K 4 | 48.35 | 20.68 |
| sweep: **hc .28 / K 4** | **47.94** | **20.86** |
| sweep: hc .30 / K 4 | 48.35 | 20.68 |
| sweep: hc .35 / K 4 | 48.78 | 20.50 |
| sweep: hc .28 / K 3 | 48.96 | 20.42 |
| sweep: hc .28 / K 5 | 48.28 | 20.71 |
| sweep: hc .28 / K 4 / q4k .42 | 48.78 | 20.50 |

(*release (dev)* binaries; sweep base: RAW, hc_up .25, q4k .38, q6k .47, lm_head .45, bf16 .20, f32 .65.)

**Final map** (`runs/fpga-images-rebal`, map `0x1282743E1491406E`): BF16_RAW, `hc` 0.28, `hc_up` 0.25,
`q4k` 0.38, `q6k` 0.47, `lm_head` 0.45, `bf16` 0.20, `f32` 0.65; runtime `--fpga-moe-host-share 4`.
The device keeps 564.6 MiB of trunk + 179.0 MiB of lm_head (vs 686.4 + 198.9) and gains **215 expert
slots: 5,860 (57.2 %)**, hotness decode hit 91.9 % (50/50: 5,645, 90.6 %).

### 6.2 Throughput (`pgo-use`, 3 reps × 32 steps, medians)

| Config | Threads | 2k | 8k | **64k ms/tok (tok/s)** | 64k rep medians |
|---|---:|---:|---:|---:|---|
| **rebalanced** | 12 | 46.72 (21.40) | 46.84 (21.35) | **47.97 (20.85)** | 48.28 / 47.84 / 47.90 |
| rebalanced | 6 | 51.42 (19.45) | 54.33 (18.40) | 56.66 (17.65) | 55.81 / 48.46 / 59.84 |

The one disturbed 8k repetition (120 ms median) is PLE page faults (178 ms in `ple` on one step,
`fpga_wait` 0.97 ms): the 8-step warm-up does not touch the later steps' PLE rows on a cold page cache.
The step median is unaffected. A clean 6 T repetition (48.5 ms) is as fast as 12 T; the other two carry
the pm2 neighbour.

64k, 12 T: `fpga_wait` **1.00 ms/tok**, **`pcie_sync` 1.42 ms/tok** (stage 0.81 + doorbell 0.22 + copy-out
0.39; +2.61 ms doorbells overlapped), device busy 32.9 ms/tok (69 % of the step), 513 descriptors and 324
doorbells per token, PCIe 3.53 MB up + 3.36 MB down, **bytes/tok 1,498.5 host + 888.5 FPGA DDR4 + 6.9 PCIe
= 2,394.0 MB**, peak working set 4.34 GiB.

| Device class (64k, 12 T) | device busy | host half | `fpga_wait` | DDR4 MB | device GB/s |
|---|---:|---:|---:|---:|---:|
| `hc` (RAW) | 4.26 | 4.18 | 0.17 | 95.7 | 22.46 |
| `hc_up` (RAW) | 4.12 | 4.31 | 0.01 | 95.6 | 23.18 |
| `q4k` | 8.37 | 8.38 | 0.43 | 201.2 | 24.03 |
| `q6k` | 3.90 | 3.84 | 0.09 | 138.3 | 35.44 |
| `lm_head` | 5.25 | 5.35 | 0.00 | 187.7 | 35.77 |
| `f32` router | 1.54 | 1.56 | 0.00 | 54.5 | 35.35 |
| `moe` | 5.05 | 5.00 | 0.30 | 108.7 | 21.52 |

Every class now finishes within ~0.4 ms of its host half. At 6 T the host halves grow (`hc` 5.43,
`hc_up` 5.57, MoE 6.18 ms vs device 4.26 / 4.12 / 5.05; `fpga_wait` 0.69 ms/tok): a 6-thread deployment
would want ~0.05 higher device shares on those classes (or K = 3). Per-op (ms/tok): `hc_gemv` 11.73, `gdn_gemv`
11.12, `moe_ptq1` 5.78, `lm_head` 5.42, `qsa_proj` 3.53, `moe_shexp` 2.37, `router` 0.98, non-matmul floor
(GDN recurrence 2.01, QSA FA 2.55, indexer + Top-K 1.29, HC misc 0.60, PLE 0.33) ≈ 6.8 ms.

Real text (`tritfabric`, 64 greedy tokens, warm, prefaulted): `short` 21.80–22.00 tok/s, `code` 20.81,
`hot_code` 20.00, `ctx4k` 19.93, `p64k` 19.47 tok/s (hot-expert hit 86–91 %, of which 36–41 % of all slots
are computed by the host share).

## 7. `B=4` n-gram speculation on the live board

Rebalanced map, host share 4, 12 T, `--prefault-experts`, 64 tokens from a snapshot, 3 reps each (one
untimed warm-up run per case); every spec run compared with the FPGA `B=1` trace.

| Snapshot (prefix) | `B=1` tok/s [reps] → median | adaptive K ≤ 3 tok/s [reps] → median | speed-up | acceptance | tok/step | verify / `B=1` steps | lossless |
|---|---|---|---:|---:|---:|---|---|
| `p64k` (64,584 tok, copy-heavy) | 19.63 19.43 19.47 → 19.47 | 29.60 30.41 30.35 → **30.35** | **1.56×** | 100 % | 4.00 | 16 / 0 | 64/64, rows bit-identical |
| `code` (542 tok, copy-heavy) | 20.69 20.81 20.97 → 20.81 | 27.27 26.85 26.95 → **26.95** | 1.30× | 81.2 % | 2.67 | 16 / 8 | yes |
| `hot_code` (4,476 tok) | 20.26 19.90 20.00 → 20.00 | 19.68 19.56 19.52 → 19.56 | 0.98× | 0 % | 1.02 | 1 / 62 (18 skipped) | yes |
| `ctx4k` (6,370 tok, prose) | 19.93 19.76 20.20 → 19.93 | 17.93 18.74 18.87 → 18.74 | 0.94× | 27.8 % | 1.10 | 6 / 52 (27 skipped) | yes |

Fixed K = 3 (always verify): `code` 22.55 tok/s with a measured **`B=4` verify cost of 2.69× `B=1`** (M3
host-only: 1.7–2.1×); `p64k` 30.49. On `ctx4k` fixed-K reached 6.4× because rejected drafts' PLE n-gram
rows fault from the HDD (a page-cache effect, not the FPGA).

G5's speculation target (≥ 28 tok/s at 64k) is met on the 64k copy-heavy prefix — the same best-case
text M3 used (host-only 18.64 tok/s there) — and nearly on `code`. On typical text the cost-aware
controller correctly falls back to `B=1`. Why the verify step is relatively expensive on this map: the
BF16 engines are token-serial, so the device's `hc` + `hc_up` share costs ~4× at `B=4`, while Q4_K / Q6_K /
lm_head are nearly free up to one 4-token tile. A speculation-oriented image (BF16 classes ~0.1) is a
WP-3.2 option.

## 8. Thermal

| Run | Start | Peak | End |
|---|---:|---:|---:|
| Whole session (every bench / tritfabric run) | 50.4 °C | 57.1 °C (before the soak) | — |
| **Soak: 12,800 continuous 64k decode steps, 10.5 min** (`runs/m5-live/final/temp_soak.csv`, 617 samples at 1 Hz) | 53.1 °C | **64.6 °C** | 63.9–64.6 °C |

Soak curve (min / max per minute): 0: 53.1/59.8, 1: 59.2/61.9, 2: 61.9/63.2, 3: 62.5/63.9, 4: 63.2/63.9,
5–10: 63.2–64.6 °C — steady state from minute 5, ~10 °C below the 75 °C limit. The soak itself ran at
48.17 ms/tok (20.76 tok/s); all 200 repetition medians lie within 47.8–49.2 ms (no thermal throttling).
This closes the long-soak item left open by G4.

## 9. Builds and tests

| Item | Result |
|---|---|
| `release` (clean, 64 targets) | **0 warnings** |
| PGO retraining | `pgo-gen` clean 64/64, 0 warnings; training = the M3 host-only set (bench 2k/8k/64k + prefill 1024, fast-math bench, `short` / `ctx4k` speculation, `hot_code` prefill + decode) **plus live FPGA runs** (rebalanced bench, FPGA `code` speculation, 50/50 FOR-32 `short`); 8 raw profiles → `runs/pgo/tritfabric.profdata` (old set in `runs/pgo/stale-pre-wp31b/`) |
| `pgo-use` (clean, 64 targets) | **0 warnings** |
| CTest `release` | **19 / 19 pass** (1,811.5 s): oracle parity `short` / `ctx4k` / `ctx8k` (host path still bit-exact after the engine / dispatcher changes), kernels, snapshot + spec, CLI, packers / golden export (frozen map hash unchanged), G4 mock, `fpga1768_backend` (50/50 mock E2E) and the new `fpga1768_images_split` (`runs/m5-live/ctest_release.log`) |
| CTest `pgo-use` (`-R fpga\|trunk_xbyak\|qsa_kernels\|ptq1_xbyak\|layer_oracle_short\|cli_`) | **12 / 12 pass** (159.7 s, `runs/m5-live/ctest_pgo_use.log`) |
| Final shipped configuration, live vs `--fpga-mock-dsp` (`short`) | 64/64 tokens, 64/64 logits rows bit-identical (`runs/m5-live/final/mockdsp_rebal_short.log`) |

## 10. Issues found and fixed during the WP

1. **XXH64 constant typo.** PRIME64_4 was written `…C2B2CA63` instead of `…C2B2AE63`. The < 32-byte test
   vectors passed; the 8-byte tail and the merge rounds did not. Found by the libxxhash reference vectors
   (python-xxhash 4.1.0 / libxxhash 0.8.4 in a project `.venv`). Fixed, image format bumped to `/2`, both
   images re-packed, manifest piece hashes cross-checked against libxxhash.
2. **MoE host share and speculation.** A first version budgeted host experts across the whole batch; a
   token's expert could then run with M3 numerics in a verify batch but with DSP numerics in a `B=1` step,
   breaking spec losslessness. The share is now decided per token from the token's own top-8 (identical to
   the `B=1` rule); every spec run is bit-identical to `B=1`.
3. **Doorbell cost.** The `WRITE32` IOCTL costs 5.6–8 µs under decode load (2.7 µs round trip in a quiet G4
   process). Deferring each trunk group's doorbell to the host dispatch (`trunk::run_pre` → `kick()`)
   moved ~1.6 ms/tok off the critical path (`pcie_sync` 3.17 → 1.50 ms/tok at 50/50).
4. **Page-cache effects (HDD box).** Image reads evicted PLE pages (28.9 ms/tok in `ple` on the first live
   run) → sequential-scan hint + residency; fresh-process expert soft faults → `--prefault-experts`.
5. **Fused epilogues.** In FPGA mode the engine had disabled every fused epilogue; it now keeps them for
   groups without device rows (shared-expert SwiGLU, host-only HC up).
6. **Counter wrap.** BAR0 `DDR_RD` word counters are 32-bit (309 GB); the cross-check is suppressed for
   longer windows (the 10-minute soak).

## 11. Recommendations for WP-3.2 (prefill) and ADR 0007

1. **Do not prefill on a decode map.** `hot_code` (4,476 tokens, chunk 512): host-only **56.3 tok/s**
   (79.5 s) vs FPGA rebalanced **18.9 tok/s** (236.7 s). Teacher-forced chunks of 64: host 49.1 tok/s,
   rebalanced 39.2 (batch-level host share) / 15.9 (final per-token share), 50/50 18.4 tok/s. The BF16
   engines are token-serial (G4: FOR-32 0.93 GB/s at `B=16`), so every BF16 row on the device costs B×
   in prefill. This confirms ADR 0007's premise; recommend promoting it to *accepted*: a prefill map with
   0 % BF16 / F32 / lm_head on the device, 100 % K-quant trunk and the remaining DDR4 for experts,
   switched at phase boundaries via the WP-3.1b image path (a prefill image + the decode image; with the
   residency check only the switch itself costs ~1 s from the page cache).
2. **Disable the MoE host share for prefill chunks** (T larger than the verify batch): per-token sharing
   is only needed for spec losslessness; in prefill it makes the host compute most experts.
3. Speculation-oriented image: lower `hc` / `hc_up` / `bf16` shares (token-serial at `B=4`); measure
   `B=4` verify cost vs `B=1` loss.
4. The doorbell IOCTL still costs ~2.6 ms/tok of tid-0 time (overlapped). A user-mode BAR0 mapping in the
   Lab driver would remove it (driver change, out of scope here).
5. On this HDD box, keep the expert pages and the PLE table cached (`--prefault-experts`; consider
   prefaulting PLE rows of the prompt) — cold page faults, not the FPGA, dominated every slow outlier.

## 12. Reproduce

```bat
:: build (vcvars64 + LLVM on PATH, cwd host\)
cmake --build build\release --clean-first      :: 0 warnings
cmake --build build\pgo-use --clean-first      :: 0 warnings (profile: runs\m5-live\pgo_train.cmd)
:: images (once per map)
host\build\release\fpga_pack_weights.exe --out-dir runs\fpga-images
host\build\release\fpga_pack_weights.exe --out-dir runs\fpga-images-rebal --bf16-raw --hc-down-fpga-frac 0.28 --hc-up-fpga-frac 0.25 ^
    --q4k-fpga-frac 0.38 --q6k-fpga-frac 0.47 --lm-fpga-frac 0.45 --bf16-fpga-frac 0.20 --f32-fpga-frac 0.65
:: 64k decode (frozen / rebalanced)
host\build\pgo-use\bench_decode_profile.exe --fpga --fpga-images runs\fpga-images --ctx 2048,8192,65536 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high
host\build\pgo-use\bench_decode_profile.exe --fpga --fpga-images runs\fpga-images-rebal --fpga-moe-host-share 4 --ctx 2048,8192,65536 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high
:: E2E parity / speculation / quality / soak
bash runs/m5-live/final_parity.sh ; bash runs/m5-live/final_spec.sh
host\build\pgo-use\tritfabric.exe --fpga --fpga-images runs\fpga-images-rebal --fpga-moe-host-share 4 --prompt-file runs\m2b-prompts\ctx4k.txt --ppl --ppl-max 2048 --chunk 64 --n-ctx 4096 --ppl-ref <host.ppl>
host\build\pgo-use\bench_decode_profile.exe --fpga --fpga-images runs\fpga-images-rebal --fpga-moe-host-share 4 --ctx 65536 --steps 64 --reps 200 --warmup 8 --threads 12 --fpga-temp-log temp.csv
```
