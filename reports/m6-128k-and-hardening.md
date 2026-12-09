# M6 — WP-4.0: 128k full Q8 KV on the live FPGA 1768, 128k prefix snapshot, one-click verification and release

> Status: measured 2026-12-09 on the live board (Microsoft 1768 / Arria 10 10AX115, `tf_shell.sof` @ 175 MHz, SHA-256
> `BBB61CDD93FE55F5…`, configured since G4; this WP did not program, flash or reboot anything and made **0 RTL / 0 ABI
> 1.0 changes**). Host: i7-5820K (6C/12T), 32 GiB DDR4-2133, Windows 10 19045, Lab KMDF driver 1.1. Host code: `2e82fed`
> (WP-3.3) + the uncommitted M6 changes of §1 (not committed, as requested). Toolchain: clang-cl / lld-link /
> llvm-profdata 23.1.7, ThinLTO, PGO profile retrained for M6 (`runs/m6/pgo_train.cmd`); **every timing below is the
> `pgo-use` build**, 12 threads, HIGH priority. Model `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B, SHA-256
> `100ba4d5…c637`). Raw logs: `runs/m6/`, `runs/m6-128k/`, `runs/verify/m6-*` (git-ignored). Background load: the pm2
> `node` service ran throughout (~2.3 cores, not stopped). The repository disk `E:` is a SATA HDD.

## 0. Result

| Item | Target | Measured | Verdict |
|---|---|---|---|
| 128k audit of `StateCache` / `Engine` / `bench_decode_profile` / `tritfabric` (n_ctx 131,072 and 132,096) | no limit / overflow / index bug | none found (§2); locked in by new tests: exact Top-K over 32,768 / 33,023 pools, FA up to cell 132,094, `StateCache(132096)` layout and digest, 131,072-token snapshot round trip, CLI append-vs-snapshot bit-identity | **PASS** |
| **128k `B = 1` decode, live FPGA** (3 × 32 steps, per-step medians) | documented | **48.92 ms/tok = 20.44 tok/s** (64k in the same run: 48.05 ms = 20.81 tok/s); **2,416.7 MB/tok** = host 1,520.8 + FPGA DDR4 889.0 + PCIe 6.90; `fpga_wait` 1.06 ms, PCIe sync **1.47 ms/step** | recorded (−1.8 % vs 64k) |
| **128k `B = 1` decode, host-only** | documented | **66.63 ms/tok = 15.01 tok/s** (64k: 15.25), 2,348.8 MB/tok | recorded |
| 64k → 128k operator growth | documented | `qsa_indexer` 0.85 → 1.62 ms (linear in pools scored), `qsa_topk` 0.41 → 0.47, `qsa_fa` 2.57 → 2.61 (QSA reads ~2,049 rows / layer at any length); 5-point curve in §3 | recorded |
| Peak host RAM | ≪ 24 GiB | decode bench 4.96 GiB (FPGA) / 6.07 GiB (host-only); 128k prefill + answer process 10.7 GiB (Exact) / 11.8 GiB (fast-math); the full 128k Q8 KV store is 1.54 GiB (K+V 1.33 GiB + indexer keys 0.21 GiB) | **PASS** |
| FPGA die temperature | < 75 °C | decode benches ≤ 59.8 °C, 128k answers ≤ 62.6 °C (still warm from the prefills); 128k prefill peak **68.0 °C** (Exact) / 67.3 °C (fast-math), 1 Hz | **PASS** |
| **128k cold prefill, live FPGA** (128,063 tokens, ADR 0007 + WP-3.3 pipeline) | documented | **Exact 1,388.8 s = 23.15 min (92.21 tok/s)**, `--fast-math` 1,288.4 s = 21.47 min (99.40 tok/s); 99.7 MB/tok (host 33.4 + DDR4 60.9 + PCIe 5.49); device busy 76 % | recorded |
| **128k prefix snapshot** | save + restore in seconds | `m6_128k.tfss` **1,678.7 MB**, saved in **11.25 s** (HDD-bound), restored in **0.78 s** (median of 3 fresh processes: 756 / 781 / 785 ms) | **PASS** |
| Snapshot bit-identity | answer from the snapshot == direct continuation | Q1: **61 / 61 tokens and logits rows bit-identical**; same snapshot in a 132,096-token vs 131,072-token engine: 66 / 66; second pass == first pass for all 6 answers | **PASS** |
| **128k retrieval + NoLiMa quality** (pre-registered: ≥ 5 / 6, needles ≥ 3 / 4, NoLiMa ≥ 1 / 2) | PASS | **5 / 6**: exact needles **4 / 4** at 5 / 35 / 65 / 95 % depth; NoLiMa **1 / 2** (vegan → cheese at 65 % PASS; Acropolis → Athens at 5 % FAIL — the clue is retrieved and quoted, the latent hop is missed; correct without the 128k filler on both engines; a host-only 128k run writes the identical answer, §6.3) | **PASS** (1 recorded miss) |
| Decode speed of the answers | documented | 19.99–20.66 tok/s warm (2,376–2,393 MB/tok); 6.9–20.2 tok/s on the first pass (cold PLE pages on the HDD) | recorded |
| One-click `scripts/verify_tritfabric.ps1` | `-Mode gate-g4` and `-Mode test` exit 0 | `-Mode gate-g4` **exit 0** (78 / 78 rel L2(exact) = 0, DDR4 ≥ 33.57 GB/s, `lm_head` 36.49 GB/s, `OP_NOP` 2.70 µs); `-Mode test` (core) **exit 0** (19 / 19); `-Mode all -Preset pgo-use` **exit 0** (0 warnings, 19 / 19, G4, 64k 20.85 / 128k 20.46 tok/s, 32k prefill 5.49 min) | **PASS** |
| Builds / tests | 0 warnings, CTest green | `release` and retrained `pgo-use`: 64 / 64 steps, **0 warnings** (clean rebuilds through the script); CTest **24 / 24** (`release`, full, 1,966 s) and core **19 / 19** on both presets | **PASS** |
| Constraints | | full Q8 KV (no eviction / sliding window), f32 GDN state, PCIe carries activations / partial sums only, 0 RTL / ABI 1.0 changes, no JTAG / flash / reboot, no commit | **PASS** |

## 1. What was built

| Area | Files | Change |
|---|---|---|
| CLI: snapshot bit-identity path | `host/src/main.cpp` | `--append-prompt-file F`: after the prompt's prefill and `--snapshot-save`, F is prefilled as a second, separate `forward()` segment, i.e. exactly the calls a new process makes with `--snapshot-load S --prompt-file F`. The prefill block became one per-segment routine (own ADR 0007 map decision, FPGA telemetry and profile; labels `prefill` / `append prefill`, so the M2b / M5 parsers keep matching). `--trace-strict`: exit code 3 unless `--trace-ref` matches token for token and logits row for row (`[trace] verdict:` line). `[tritfabric] memory:` line (peak working set, peak private commit, state incl. the full Q8 KV for `--n-ctx`, workspace, FOR-32 tables); 1 Hz die-temperature summary after long prefills |
| Decode benchmark | `host/tests/bench_decode_profile.cpp` | peak private commit next to the peak working set per context |
| 128k regression tests | `host/tests/test_qsa_kernels.cpp` | section `[4]`: exact Top-K over 32,768 / 33,023 pools (1 / 6 / 12 slices and both replays vs `std::partial_sort`), GQA-8 FA (tiled, 3-phase split, dynamic decode layout) over 2,051 rows of a 132,096-cell cache incl. cells 65,535 / 65,536 / 131,071 / 131,072 / 132,094, `StateCache(132096)` layout (44 slices in bounds and disjoint, linear offsets across 2^16 / 2^17 cells, digest covering the last V cell and pool, `rewind_to`); the FA checks moved into `fa_check_rows()` with the RNG order of `[3]` unchanged |
| | `host/tests/test_snapshot_and_spec.cpp`, `host/CMakeLists.txt` | synthetic snapshot test parameterized by context; `--only snap128k` / CTest **`snapshot_synthetic_128k`** (`long`): 131,072-token round trip (1.7 GB file), foreign-model refusal, refusal by a cache with a smaller `max_ctx` |
| | `host/CMakeLists.txt`, `host/tests/data/append_question.txt` | CTest **`cli_append_direct`** + **`cli_append_from_snapshot`** (`--trace-strict`) |
| 128k quality harness | `benchmarks/run_m6_128k_quality.py` | stdlib-only, seed 6128, resumable stages `build / warmup / prefill / restore / quality / prefill-fast / rep2 / diagnose / rescore / report` (§6) |
| One-click verification | `scripts/verify_tritfabric.ps1` | §7 |
| PGO | `runs/m6/pgo_train.cmd` (local) | the WP-3.3 training set + the M6 append / strict path; profile retrained (15 raw profiles), `pgo-use` rebuilt from scratch |
| Docs | `README.md`, `docs/plan.md`, `docs/dev-plan.md`, `docs/README.md`, `host/README.md`, `benchmarks/README.md`, `scripts/README.md`, `tests/README.md` | release state, end-to-end results M2b → M6, environment, build / program / reproduce |

No engine, kernel, FPGA backend, RTL or ABI change was needed (§2).

## 2. 128k audit: `StateCache` / `Engine` / `bench_decode_profile` / `tritfabric`

Every position-derived index and buffer size was read, then exercised at 131,072 and 132,096:

| Place | Risk at n_ctx ≥ 131,072 | Finding |
|---|---|---|
| `StateCache` K / V / indexer offsets (`kv_off`, `idx_raw`, `idx_pooled`) | 32-bit products (10 layers × 132,096 cells × 16 blocks = 21.1 M blocks, 718 MB per K) | all `size_t` (`static_cast<size_t>(layer) * max_ctx_ + cell`); arena 1,648.4 MiB at 132,096 |
| TFSS save / load | > 2 GiB pieces, 32-bit file offsets | sections are per-layer pieces (≤ 72 MB), `WriteFile` / `ReadFile` loop in ≤ 1 GiB pieces, 64-bit `SetFilePointerEx`; the real 128k file is 1.56 GiB |
| `StateCache::digest` | partial coverage | covers `n_past` cells of every layer (test: flipping the last V cell / last pool changes it) |
| engine score buffer (`T × n_pool_pad_max`) | size / stride | 512 × 33,088 floats = 64.6 MiB at 132,096, `size_t` strides; `hook_mask` = `max_ctx` floats |
| QSA Top-K scratch (`tk_key` / `tk_pool` / `tk_scratch`: `max_pools + 16` per thread; `tk_bits`: `MP / 64 + 2` words; heap `TOPK + 16`) | overflow at ≥ 32,768 pools | sized from `max_pools`: candidates ≤ nv ≤ max_pools, the replay bitset needs `ceil(nv / 64)` ≤ `MP / 64 + 1` words; the 2,048-bin radix histogram covers every valid key |
| QSA decode slices (`min(threads, 64)`), merge, exact replay | `int` pool / row indices | rows < 132,096 and pools < 33,024 fit `int32` by 4 orders of magnitude; exact vs `partial_sort` at 32,768 / 33,023 pools (test) |
| GQA-8 FA (`rows[i] * cell_stride`) | 32-bit offsets | `size_t` products; bit-identical up to cell 132,094 (test) |
| RoPE of queries / keys / pooled keys at positions up to 131,071 | precision | the oracle's f32 recipe (`N_CTX_TRAIN` = 1,048,576) |
| `bench_decode_profile` (`max_ctx = ctx + max(steps, warmup) + 8`, synthetic fill per (layer, 1,024-cell chunk)) | range | a 132,112-cell engine runs clean (§3) |
| `tritfabric` (`--n-ctx` int, prompt + appended + generated ≤ n_ctx check, n-gram drafter capacity = n_ctx, TFTRACE / TFPPL sizes) | range | 128,063-token prompt tokenized by the standalone BPE in one call; checks hold |
| FPGA session / backend | context-dependent state | none (weights only); the 32-bit `DDR_RD` counters wrap after 309 GB, which long windows already report as `n/a: wrapped` (descriptor accounting is used) |

Result: **no upper limit, overflow or index bug** at 131,072 / 132,096. `qsa_kernels` `[4]` (3.6 s): 72 fast-path Top-K
selections (36 legal tie fallbacks) and 48 replays identical to the reference, 8 FA layouts bit-identical, `StateCache(132096)`
44 slices disjoint, K+V 1,370.6 MiB, arena 1,648.4 MiB. `snapshot_synthetic_128k`: 1,716.6 MB file, save 10.5 / 17.9 s,
load 0.62 / 0.81 s, digest round trip, both refusals.

## 3. 128k decode on the live FPGA 1768 and host-only

Commands (`runs/m6/decode/`):

```text
bench_decode_profile --fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4 --ctx 65536,131072 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high
bench_decode_profile --ctx 131072 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high       (host-only; + --ctx 65536, same session)
bench_decode_profile --fpga ... --ctx 65536,81920,98304,114688,131072 ...                            (growth curve)
bench_decode_profile --ctx 132096 --steps 8 --reps 2 --warmup 2 --threads 12 --priority high        (n_ctx >= 131,072 smoke)
```

Protocol (unchanged since WP-1.3a): a real 16-token prefill gives a genuine recurrent state; the 10 QSA layers' Q8_0 K / V,
raw and pooled indexer keys are filled for cells [16, n_kv) with unit-variance activations quantized by the engine's own
Q8_0 quantizer; then 8 unmeasured + 3 × 32 measured greedy steps, every repetition restored to the identical state
(`replay identical` at every context), per-step medians over all 96 steps. `--fpga-moe-host-share 4` is the measured M5
decode configuration (the WP-3.1b / WP-3.3 64k command); the decode map was resident (startup 0.17 s).

### 3.1 Results

| `B = 1` decode | FPGA 64k | **FPGA 128k** | host-only 64k | **host-only 128k** |
|---|---:|---:|---:|---:|
| median ms/tok (rep medians) | 48.05 (49.88 / 47.99 / 47.89) | **48.92** (49.17 / 48.89 / 48.85) | 65.57 (66.71 / 65.37 / 65.51) | **66.63** (67.83 / 66.44 / 66.53) |
| **tok/s** | 20.81 | **20.44** | 15.25 | **15.01** |
| host MB/tok | 1,498.5 | 1,520.8 | 2,326.5 | 2,348.8 |
| FPGA DDR4 MB/tok (descriptor accounting) | 889.0 | 889.0 | — | — |
| PCIe MB/tok (activations up + partial outputs down) | 6.90 | 6.90 | — | — |
| **all bytes/tok** | 2,394.4 MB | **2,416.7 MB** | 2,326.5 MB | **2,348.8 MB** |
| `qsa_indexer` / `qsa_topk` / `qsa_fa` ms | 0.853 / 0.414 / 2.567 | 1.620 / 0.472 / 2.614 | 0.873 / 0.413 / 2.569 | 1.781 / 0.477 / 2.620 |
| pools scored / layer, kv_rows / layer | 16,388, 2,049.5 | 32,772, 2,049.5 | 16,388, 2,049.5 | 32,772, 2,049.5 |
| `fpga_wait` / `pcie_sync` / device busy ms/tok | 1.045 / 1.464 / 32.94 | 1.056 / 1.466 / 32.94 | — | — |
| descriptors / doorbells per token | 514 / 324 | 514 / 324 | — | — |
| hot-expert hit (FPGA / host-shared) | 73.2 % (49.2 / 24.1) | 73.6 % (49.3 / 24.3) | — | — |
| peak working set / peak private commit | 4,109 / 2,167 MiB | 4,960 / 2,168 MiB | 5,408 / 1,507 MiB | 6,213 / 2,299 MiB |
| die temperature over the measured steps | 55.1 → 56.5 °C | 55.8 → 57.8 °C | — | — |

(The FPGA process holds one engine with `max_ctx` 131,112 for both contexts: state 1,636.6 MiB incl. Q8 K+V 1,360.4 MiB;
its private commit also covers the FPGA pinned I/O chunks and the host FOR-32 tables, 376.8 MiB.)

**128k costs +0.87 ms/tok on the FPGA (−1.8 %) and +1.06 ms/tok host-only (−1.6 %).** The trunk, MoE, `lm_head`,
FPGA wait and PCIe sync are context-independent; QSA keeps FlashAttention at ~2,049 selected rows per layer, so only the
indexer scoring grows with the context:

| FPGA growth curve (same session) | 64k | 80k | 96k | 112k | 128k | Δ 64k → 128k |
|---|---:|---:|---:|---:|---:|---:|
| `qsa_indexer` ms | 0.888 | 1.084 | 1.275 | 1.474 | 1.685 | +0.797 (× 1.90) |
| `qsa_topk` ms | 0.410 | 0.432 | 0.443 | 0.458 | 0.471 | +0.061 |
| `qsa_fa` ms | 2.587 | 2.595 | 2.601 | 2.609 | 2.621 | +0.034 |
| total step ms | 48.29 | 48.34 | 48.55 | 48.71 | 48.99 | +0.70 |
| tok/s | 20.71 | 20.69 | 20.60 | 20.53 | 20.41 | −1.4 % |
| host MB/tok (indexer keys 22.3 → 44.6 MB) | 1,498.5 | 1,503.7 | 1,509.6 | 1,515.5 | 1,520.8 | +22.3 |
| `fpga_wait` / `pcie_sync` ms | 1.06 / 1.47 | 1.06 / 1.47 | 1.07 / 1.47 | 1.08 / 1.47 | 1.07 / 1.47 | flat |
| peak working set MiB | 4,109 | 4,420 | 4,652 | 4,883 | 5,089 | KV / indexer pages touched |

The indexer is linear in the pools it scores: +0.0125 ms per 1k tokens of context; at 128k it streams 44.6 MB/tok of
pooled Q8_0 keys in 1.62 ms (27.5 GB/s, 104 GMAC/s of oracle-order 4-head dot products on 12 threads). The exact Top-K
radix select barely moves. The `[A]` run (48.05 / 48.92 ms) and the curve (48.29 / 48.99 ms) agree within 0.5 %. A
132,096-token engine (`max_ctx` 132,112, 33,025 pools scored, state 1,648.6 MiB) runs clean: 68.58 ms/tok over 2 × 8
steps, identical replays.

## 4. 128k cold prefill on the live FPGA 1768 (ADR 0007 prefill map, WP-3.3 micro-batch pipeline)

Command (`run_m6_128k_quality.py prefill`; the decode map is resident, `--fpga-prefill auto` packs the WP-3.3 per-mode
prefill map from the GGUF at startup because the rebal image carries no prefill record):

```text
tritfabric --prompt-file runs/m6-128k/prefix.txt --special --n-ctx 131072 --n-gen 1536 --threads 12 --threads-prefill 12 --profile
           --snapshot-save runs/snapshots/m6_128k.tfss --append-prompt-file runs/m6-128k/Q1.txt --trace-out runs/m6-128k/Q1_direct.trace
           --fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4 --fpga-chunks 32 --fpga-prefill auto --fpga-temp-log ...
```

| 128k prefill (128,063 tokens, 251 chunks of ≤ 512, 250 micro-batched) | Exact (default) | `--fast-math` |
|---|---:|---:|
| untimed page-cache warm-up pass (same text, first) | 1,673.8 s (27.9 min, 76.51 tok/s) | — |
| **prefill wall time** | **1,388.8 s = 23.15 min (92.21 tok/s)** | **1,288.4 s = 21.47 min (99.40 tok/s)** |
| incl. ADR 0007 phase switches (in / out) | 1,389.1 s (144.6 ms / 126.0 ms) | 1,288.7 s (123.3 ms / 126.6 ms) |
| ms/tok (64k WP-3.3: 10.49; 32k: 10.15) | 10.85 | 10.06 |
| device busy / FPGA wait / PCIe sync per token | 8.21 ms (76 %) / 0.43 / 0.49 ms | 7.74 ms (77 %) / 0.15 / 0.46 ms |
| bytes/tok: host + FPGA DDR4 + PCIe (activations / partials only) | 33.4 + 60.9 + 5.49 = **99.7 MB** | 35.9 + 56.1 + 5.28 = 97.3 MB |
| hot-expert hit (FPGA / host-shared) | 73.3 % (73.3 / 0; prefill MoE host share 0) | 73.3 % (71.3 / 2.0; share 1) |
| peak RSS during the prefill / whole process | 9,017 MiB / 10,960 MiB (incl. Q1 decode; commit 4,019 MiB) | 12,068 MiB (commit 3,840 MiB; the host touches expert pages) |
| die temperature, 1 Hz through the prefill | 63.2 → **peak 68.0 °C** (1,365 samples) | 58.5 → peak 67.3 °C (1,268 samples) |

Per-op cost, 64k (WP-3.3 run, Exact) → 128k (this run, Exact), ms/tok:

| op | 64k | 128k | Δ | note |
|---|---:|---:|---:|---|
| `hc_gemv` (host BF16 2 × 6 GEMM) | 2.028 | 2.012 | −0.02 | |
| `gdn_gemv` (device + host rows) | 2.549 | 2.425 | −0.12 | pipeline overlap |
| `gdn_recurrence` | 0.807 | 0.777 | −0.03 | f32 state, context-independent |
| `qsa_proj` | 0.677 | 0.677 | 0 | |
| **`qsa_indexer`** | **0.292** | **0.705** | **+0.41** | batched scoring ∝ average position (8k → 16k pools) |
| `qsa_topk` | 0.035 | 0.061 | +0.03 | 270 exact replays in 1,280,630 selections |
| `qsa_fa` | 1.385 | 1.409 | +0.02 | ~2,033 rows / selection (top-2,048 + tail) |
| `moe_ptq1` | 1.716 | 1.793 | +0.08 | |
| `router` / `moe_shexp` / `ple` / `hc_misc` | 0.385 / 0.312 / 0.135 / 0.164 | 0.382 / 0.308 / 0.137 / 0.159 | 0 | |
| **sum** | **10.49** | **10.85** | **+0.36** | 95.36 → 92.21 tok/s |

128k costs 2.05 × the 64k prefill time (23.15 vs 11.29 min) for 1.98 × the tokens: QSA keeps attention linear in the
context and only the indexer's pooled-key scoring grows with the average position. As in WP-3.3 the critical path is
host-side (BF16 HC GEMM with the oracle's scalar `expf`, GDN recurrence, sparse FA); G5's ≤ 3 / 6 min prefill targets
remain out of reach at 175 MHz (§11). The first (warm-up) pass shows the cost of a cold page cache on the HDD:
+285 s (+20 %), almost all PLE-row faults.

## 5. 128k prefix snapshot (`runs/snapshots/m6_128k.tfss`)

| Item | Measured |
|---|---|
| contents | 128,063 tokens: token ids, Q8_0 K / V of the 10 QSA layers, raw + pooled indexer keys, f32 GDN state (30 layers), conv4 / PLE histories, last logits row (TFSS v1, 4 KiB-aligned sections) |
| file size | **1,678,708,736 B = 1,678.7 MB (1.563 GiB)** |
| save (`--snapshot-save`, right after the prefill) | **11.25 s** (0.15 GB/s: through the OS cache to the `E:` SATA HDD; the synthetic 128k CTest: 10.5–17.9 s) |
| **restore** (fresh process, `--snapshot-load`, `--n-gen 0`, host state only) | **756.0 / 780.7 / 784.9 ms → median 0.78 s (2.15 GB/s)**; the six answer runs: 755–838 ms; one later load after the 12 GiB fast-math run had evicted part of the file: 3.80 s |
| restore from a cold page cache | not measured (needs an OS cache purge); bounded by the HDD at ~110–150 MB/s ≈ 11–15 s |
| **snapshot vs direct continuation** | Q1 appended in the prefill process (after the save) vs Q1 in a fresh process from the snapshot: **61 / 61 tokens and 61 / 61 logits rows bit-identical** |
| **`max_ctx` invariance** | Q4 from the snapshot in a 131,072-token vs a 132,096-token engine: **66 / 66 tokens and logits rows bit-identical** |
| run-to-run determinism on silicon | a second pass of Q1–Q6 from the snapshot: identical answer text for all 6; Q1 / Q4 logits rows bit-identical to the first pass |
| refusals | another model hash, or a cache whose `max_ctx` is below the snapshot's tokens, is refused before any state is touched (CTest `snapshot_synthetic_128k`) |

The restore is a sequential read of the active slices straight into the preallocated state (no parsing, no copy). With
the file in the OS cache a full 128k context is back in under a second instead of a 23-minute prefill.

## 6. 128k multi-depth retrieval + NoLiMa quality (live FPGA, from the snapshot)

### 6.1 Protocol (pre-registered in the harness docstring before any 128k run)

* **Haystack**: `run_m6_128k_quality.py build` (seed 6128) — the G2b generator (`run_m2b_32k_quality.py` `Gen`: varied
  irrelevant technical prose from 10 domains, unique section ids, no repeated section) in the G2b chat framing (system turn
  "Reasoning effort is set to low", `<archive> … </archive>`), calibrated with `llama-tokenize` @ `104431274` to
  **128,063 tokens** (466 sections, 559,015 characters; unique-sentence ratio 0.983, distinct 8-gram ratio 0.755).
* **16 inserts** as standalone paragraphs:
  - 4 exact needles (RULER key → value): `GLACIER-27 → VAL-5307-MAGPIE` at token **6,396 (5.0 %)**, `TUNDRA-64 →
    VAL-8124-CORMORANT` at **44,819 (35.0 %)**, `MESA-39 → VAL-2768-SANDPIPER` at **83,224 (65.0 %)**, `FJORD-58 →
    VAL-4093-KINGFISHER` at **121,581 (94.9 %)**;
  - 2 NoLiMa clues with **zero content-word overlap** with their questions (audited): "Actually, Ingrid Halvorsen lives
    right next to the Acropolis." at **7,015 (5.5 %)** ↔ "Which person mentioned in the archive has been to Athens?";
    "Since last spring, Tomas Ekberg has followed a strictly vegan diet." at **83,800 (65.4 %)** ↔ "Which person mentioned
    in the archive should not be served cheese?";
  - 10 distractors: the 4 keys digit-swapped (`GLACIER-72`, `TUNDRA-46`, `MESA-93`, `FJORD-85`) with other codes, 2 more
    keys, and same-template NoLiMa decoys with different latent answers (Brandenburg Gate, Sagrada Familia; gluten-free,
    pescatarian).
* **Window**: prefix 128,063 + question 50–55 + 1,536 generated ≤ 129,654 ≤ 131,072; the split tokenization (prefix ids +
  question ids == full-prompt ids) holds for all 6 questions; a forbidden-word audit keeps every key, answer and hop word
  out of the filler.
* **Decoding / scoring**: greedy, max 1,536 tokens, stop at EOG; PASS iff the target is inside the last `ANSWER:` line.
* **Gate (G6 quality clause)**: PASS iff ≥ 5 / 6 items, exact needles ≥ 3 / 4, NoLiMa ≥ 1 / 2, no degenerate output.

Each question ran in a fresh process: `--snapshot-load m6_128k.tfss --prompt-file Qk.txt` on the live FPGA (decode map,
`--fpga-prefill off`, `--prefault-experts`).

### 6.2 Results

| Item | Evidence (token, tokens before the question) | Final answer (verbatim) | Verdict | Gen tok | Decode tok/s, pass 1 / pass 2 | bytes/tok host + DDR4 + PCIe |
|---|---|---|---|---:|---:|---:|
| Q1 needle 5 % | 6,396, 121,667 | `VAL-5307-MAGPIE` | **PASS** | 61 | 20.21 / 20.14 | 1,496.1 + 873.2 + 6.79 = 2,376.1 MB |
| Q2 needle 35 % | 44,819, 83,244 | `VAL-8124-CORMORANT` | **PASS** | 64 | 15.27 / 20.40 | 2,377.9 MB |
| Q3 needle 65 % | 83,224, 44,839 | `VAL-2768-SANDPIPER` | **PASS** | 63 | 16.29 / 20.66 | 2,377.3 MB |
| Q4 needle 95 % | 121,581, 6,482 | `VAL-4093-KINGFISHER` | **PASS** | 66 | 18.59 / 19.99 | 2,379.1 MB |
| Q5 NoLiMa Acropolis → Athens | 7,015, 121,048 | `None mentioned in the archive has been to Athens.` | **FAIL** | 106 | 6.85 / 20.34 | 2,392.5 MB |
| Q6 NoLiMa vegan → no cheese | 83,800, 44,263 | `Tomas Ekberg` | **PASS** | 77 | 7.64 / 20.44 | 2,384.0 MB |

**5 / 6 (needles 4 / 4, NoLiMa 1 / 2), no degenerate output → G6 quality clause PASS.** Every needle answer cites the
right section id ("The registry note in Section M6-023-3488 states: the access key GLACIER-27 maps to …"); no near-miss
distractor key was ever returned. Snapshot restores in these runs: 755–838 ms. `fpga_wait` 0.78–1.00 ms, PCIe sync
1.47–1.66 ms per token. The first-pass decode speeds vary because answers with new words fault never-touched PLE n-gram
rows in from the HDD (the known page-cache effect); the second pass, with those pages cached, runs every item at
19.99–20.66 tok/s with identical text (profile: `ple` 0.39–0.42 ms/tok).

### 6.3 Q5: retrieval worked, the latent hop did not (post-hoc diagnosis, not part of the gate)

The 128k answer lists every person the archive mentions **with the right clue** — "Ingrid Halvorsen (Acropolis), Lucia
Ferraro (Sagrada Familia), Tomas Ekberg (vegan), Mikko Laine (pescatarian), Hanna Vogel (gluten-free), and Pieter Janssen
(Brandenburg Gate). None of these are described as having been to Athens." — i.e. QSA retrieved the 5 %-depth clue
121,048 tokens back (and the five other persons' facts across 6–94 % depth); the model then reads "been to Athens"
literally and skips the Acropolis → Athens hop. Controls (`run_m6_128k_quality.py diagnose`, greedy):

| Control | TritFabric | `llama.cpp` oracle `104431274` |
|---|---|---|
| the 16 inserted paragraphs in haystack order **without the 128k filler** (464 tokens), effort low | `Ingrid Halvorsen` ✓ ("The Acropolis is in Athens.") | `Ingrid Halvorsen` ✓ (identical text) |
| same, effort high | `Ingrid Halvorsen` ✓ | `Ingrid Halvorsen` ✓ (identical text) |
| Q6 without the filler, effort low / high | `Tomas Ekberg` ✓ / ✓ | `Tomas Ekberg` ✓ / ✓ |
| Q5 from the FPGA-built 128k snapshot, **host-only decode** (oracle-exact numerics for the question and answer) | `None mentioned …` ✗ (106 tokens, same answer) | — |
| Q5 after a **host-only 128k prefill** (no FPGA anywhere; prefix and Q5 as separate segments, `--append-prompt-file`) | `None mentioned …` ✗ — **the FPGA answer, character for character** (106 tokens) | — |

So the miss is neither a retrieval loss nor an engine / FPGA-numerics effect — the oracle-exact host-only 128k run
writes the very same answer — but the model's latent-association reasoning degrading with 121k tokens of intervening
context at reasoning effort low (the NoLiMa effect), while the same hop at 44k tokens (Q6) and in a short context (both
engines) succeeds. The identical host / FPGA text at 128k is also a direct quality-equivalence check of the FPGA path at
this length (the device rows use the RTL's DSP numerics, not the host's). The host-only 128k prefill took 2,896.5 s
(48.3 min, 44.21 tok/s) right after the full CTest had evicted much of the page cache, so it is not a controlled timing. At 32k (G2b / G5) all three NoLiMa items passed
with the evidence ≤ 26k tokens back.

## 7. One-click build / verify / reproduce: `scripts/verify_tritfabric.ps1`

A parameterized PowerShell script (PowerShell 7 and Windows PowerShell 5.1, ASCII, parser-checked) that needs nothing
pre-configured in the shell:

1. **Toolchain**: finds `vcvars64.bat` (vswhere for VS 2022 / 17.x with the x64 VC tools, then the known install roots
   incl. `E:\Program Files`; `-VsVars` overrides) and imports its environment into the process; prepends LLVM
   (`-LlvmDir`) and CMake / Ninja (`-ToolsDir`); **gates the LLVM version** (`-ExpectLlvm 23.1.7`) and CMake ≥ 3.28.
2. **Modes** (`-Mode build | test | gate-g4 | bench | all`, `-Preset release | pgo-use`):
   - `build`: `cmake --preset` on first use, then `cmake --build build\<preset> --clean-first`; PASS iff exit 0 and
     **0 warnings** (every `warning` line of the compiler / linker log; objects counted);
   - `test`: `ctest -LE long` (`-TestSet core`, 19 tests, ~10 min: everything incl. the FPGA mock, ADR 0007 phase switch,
     WP-3.3 micro-batch, CLI snapshot + M6 append bit-identity, 128k kernel / layout tests) or `full` (all 24);
   - `gate-g4`: board presence check (PCI 1172:E003 status OK; never programs anything), regenerates `runs/fpga-golden`
     if missing, `fpga_gate_g4_verify --live --set all --json`, then gates on the JSON: BAR0 contract, 78 / 78 vectors
     with rel L2(exact) = 0, min DDR4 read over the bandwidth-gated vectors ≥ 30 GB/s, `OP_NOP` median < 10 µs, loopback
     bit-exact; die temperature reported;
   - `bench`: 64k + 128k `B = 1` decode on the live board (the §3 command, CSV kept) with regression guards (64k ≥ 19.5,
     128k ≥ 19.0 tok/s, identical replays), then the G5 32k prefill (`ruler32k`, 32,449 tokens, regenerated with
     `run_m2b_32k_quality.py build` if missing) after an untimed page-cache warm-up pass, gated on ≤ 6.0 min **and** the
     ADR 0007 phase switch having happened; bytes/token, peak RSS, micro-batch count and die temperature land in the table;
   - `all`: build → test → gate-g4 → bench (bench last: `gate-g4` clears `MAP_HASH`, so the next FPGA process re-uploads
     the decode image).
3. **Output**: every native command streams to the console and to a UTF-8 log under `runs\verify\<timestamp>\`; a structured
   PASS / FAIL / INFO table is printed and written as `summary.md` / `summary.json`; exit code 0 = all PASS, 1 = a check
   failed, 2 = environment error.

Runs on the final binaries (summaries under `runs/verify/m6-*/summary.md`):

| Run (19:06–20:13, live board) | Verdict | Checks |
|---|---|---|
| `-Mode gate-g4` (`release`) | **PASS, exit 0** (12 s) | env: LLVM 23.1.7, CMake 4.1.2; BAR0 contract (shell `0x54460100`, 175 MHz, `DDR_STATUS 0x103`); **78 / 78** golden vectors, rel L2(exact) = 0 on 78 / 78; DDR4 read min **33.57 GB/s** over the 4 bandwidth-gated vectors (`lm_head` B1 36.49 GB/s); `OP_NOP` median **2.70 µs** (p99 3.60); loopback Ch0 / Ch1 7.07 / 7.08 GB/s bit-exact; die 53.1 → 53.8 °C |
| `-Mode test` (`release`, core) | **PASS, exit 0** | CTest **19 / 19** in 450 s (incl. `qsa_kernels` with the 128k section, `cli_append_direct` / `cli_append_from_snapshot`, `fpga1768_backend`, `fpga1768_phase_switch`, `fpga1768_microbatch` 298 s) |
| `-Mode all -Preset pgo-use` | **PASS, exit 0** (26 min) | build: 64 / 64 clean, **0 warnings** (42 s); CTest core **19 / 19** (405 s); Gate G4: 78 / 78 exact, 33.57 GB/s min, `lm_head` 36.47 GB/s, `OP_NOP` 2.70 µs; bench: 64k **20.85 tok/s** (47.97 ms), 128k **20.46 tok/s** (48.87 ms), identical replays, fpga_wait 0.99 / 1.00 ms, PCIe sync 1.47 ms; 32k cold prefill (ADR 0007, Exact, after an untimed warm-up pass) **5.49 min** (98.53 tok/s; switches 96 / 126 ms; 64 micro-batched chunks; host 32.7 + DDR4 61.5 + PCIe 5.59 MB/tok; peak RSS 7,563 MiB; die peak 66.6 °C) — identical to WP-3.3 |
| `-Mode test -TestSet full` (`release`) | **PASS, exit 0** (33 min) | CTest **24 / 24** in 1,966 s: the core 19 + oracle `layer_oracle_ctx4k` (383 s) / `ctx8k` (560 s) at rel L2 = 0, `snapshot_and_spec` (428 s, incl. the new smaller-`max_ctx` refusal at 64k), **`snapshot_synthetic_128k`** (59 s), `fpga1768_images_split` (90 s) |

## 8. Memory budget at 128k

| Process | Peak working set | Peak private commit | Composition |
|---|---:|---:|---|
| decode bench, live FPGA, `max_ctx` 131,112 | 4,960 MiB (curve: 5,089) | 2,168 MiB | state 1,636.6 MiB (Q8 K+V 1,360.4 + indexer keys 212.6 + GDN state / conv / PLE / tokens 63.6), FOR-32 376.8 MiB, workspace 17.9 MiB, pinned FPGA chunks; the rest are mapped GGUF pages (host trunk rows, PLE rows, experts) |
| decode bench, host-only | 6,213 MiB | 2,299 MiB | + FOR-32 509.4 MiB (all trunk rows on the host), every expert page touched |
| 128k prefill + Q1 answer, live FPGA, Exact | 9,017 MiB (prefill) / 10,960 MiB (process) | 4,019 MiB | + workspace 354 MiB (512-token chunks: score buffer 64 MiB), RAM trunk images of both DDR4 maps (~1.1 GiB) |
| 128k prefill, `--fast-math` | 12,068 MiB | 3,840 MiB | prefill MoE host share 1: the host touches expert pages |
| answer from the snapshot (`--prefault-experts`) | 10,568–10,697 MiB | — | all 6.56 GiB of expert pages mapped on purpose |

The full Q8 KV store at 131,072 cells is **1,572.5 MiB = 1.54 GiB** (Q8_0 K+V 1,360.0 MiB = 1.33 GiB = 1.43 GB — the
plan's "1.40 GiB" — plus raw and pooled indexer keys 212.5 MiB); the f32 GDN state stays 60 MiB. Every 128k process
stays **below 12 GiB of 32 GiB physical, half the 24 GiB budget**, including the mapped weights.

## 9. End-to-end results, M2b → M6 (same machine, same model)

| Milestone (gate) | Date | What | Measured |
|---|---|---|---|
| M2b (G2b) | 2026-12-07 | Qwen4 baseline, quality screen, hotness, BF16 entropy | `llama.cpp` `104431274` at 32k: prefill 15.3 tok/s (35.5 min), decode 5.0 tok/s (64k not run); 32k RULER 7/7 + NoLiMa 3/3 (multi-hop waiver); hottest 55 % experts cover 89.5–93.0 % of routing; BF16 FOR-32 −26.5 % |
| M3 (G3) | 2026-12-07 | standalone C++20 / Xbyak host engine | 64k `B=1` 14.42 tok/s (12 T), **15.30** with FOR-32 (12-08); rel L2 = 0 vs the oracle; 64k prefill 19.7 min; 64k snapshot restore 0.46 s; peak RAM 8.04 GiB |
| M4 (G4) | 2026-12-09 | FPGA dual-format matrix core + PCIe / DDR4 shell | 175 MHz timing closure; DDR4 read **36.47 GB/s**; 78 / 78 golden vectors rel L2(exact) = 0; `OP_NOP` 2.70 µs |
| M5 (G5) | 2026-12-09 | live heterogeneous decode, ADR 0007 prefill, micro-batch pipeline | 64k `B=1` **20.87 tok/s**, `B=4` lossless speculation **30.35 tok/s**, PCIe sync 1.42 ms/step; cold prefill 32k **5.49 min** (fast-math 5.17), 64k **11.29 min**; 32k quality 10/10 on silicon; thermal soak peak 64.6 °C |
| **M6 (G6)** | 2026-12-09 | 128k, snapshot, one-click verification | 128k `B=1` **20.44 tok/s** live / 15.01 host-only; 128k cold prefill **23.15 min** (fast-math 21.47); 1.68 GB snapshot restored in **0.78 s**, bit-identical to direct continuation; 128k retrieval + NoLiMa **5/6**; `verify_tritfabric.ps1` |

Speedups on this machine: decode **20.87 tok/s at 64k** (Host + FPGA; host engine 15.30) vs `llama.cpp`'s 5.0 tok/s at
half that context (32k) — > 4.2 ×; 32k cold prefill 35.5 → 9.05 (host engine) → **5.49 min** (6.5 ×); 128k decode keeps
98 % of the 64k speed.

## 10. Builds, tests and constraints

- Builds: after the M6 changes the PGO profile was retrained (`runs/m6/pgo_train.cmd`, 13 steps, 15 raw profiles
  merged) and both presets were rebuilt from scratch through `verify_tritfabric.ps1 -Mode build`: **`release` 64 / 64
  steps, 0 warnings (43 s); `pgo-use` 64 / 64, 0 warnings (41 s)** — the retrained profile matches every trained TU.
- Tests: CTest `release` full **24 / 24** (1,966 s; the 21 WP-3.3 tests + `cli_append_direct`, `cli_append_from_snapshot`, `snapshot_synthetic_128k`), core 19 / 19 on `release` (450 s) and `pgo-use` (405 s); the oracle tests (`layer_oracle_short` / `ctx4k` / `ctx8k`) stay rel L2 = 0 and the extended `qsa_kernels` passes in 3.5 s.
- Constraints: full Q8 KV for all 128,063 tokens (no eviction, no sliding window; QSA reads ~2,049 rows per layer but
  keeps every cell), f32 GDN state, PCIe payload 5.3–6.9 MB/tok of activations / partial sums (weights only move in the
  ADR 0007 phase switches, 0.12–0.15 s per long prompt), 0 RTL / ABI 1.0 changes, the board was neither programmed nor
  flashed nor rebooted, nothing was committed.

## 11. Limitations and notes

- **G5 cold-prefill targets** (32k ≤ 3 min, 64k ≤ 6 min) remain unmet (5.49 / 11.29 min; 128k 23.15 min): the
  host-side operator floor (BF16 HC GEMM with the oracle's scalar `expf`, GDN recurrence, sparse FA) is 2.89 / 5.97 min at
  32k / 64k before any device work, and faster device K-quant / PTQ1_0 engines would need RTL. Recommended: re-baseline
  the G5 prefill clause to the measured ~5.2–5.5 min (32k) on this hardware, or schedule an RTL WP (higher clock, wider
  K-quant engines).
- **NoLiMa at 121k tokens of distance** (Q5) fails at reasoning effort low although retrieval works (§6.3); the
  pre-registered gate allowed one NoLiMa miss. Deployments that rely on latent hops over > 100k tokens should raise the
  reasoning effort or restate the question; this is a model property (identical on the oracle in short context).
- The snapshot restore of 0.78 s assumes the file is in the OS cache; from the cold `E:` HDD it is bounded by ~11–15 s
  (an SSD would give ~3 s).
- First-pass decode speed after a fresh process depends on the page cache (PLE rows on the HDD, first-touch expert
  pages); `--prefault-experts` removes the latter, the bench numbers are the steady state.

## Appendix: reproduction

```powershell
pwsh -File scripts\verify_tritfabric.ps1 -Mode all -Preset pgo-use            # build, CTest core, Gate G4, 64k / 128k decode, 32k prefill
host\build\pgo-use\bench_decode_profile.exe --fpga --fpga-images runs\fpga-images-rebal --fpga-moe-host-share 4 --ctx 65536,131072 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high
host\build\pgo-use\bench_decode_profile.exe --ctx 131072 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py build          # prompts + manifest
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py warmup         # untimed page-cache pass
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py prefill        # 128k prefill + m6_128k.tfss + Q1 direct
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py restore        # 3 x --snapshot-load
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py quality        # Q1..Q6 from the snapshot + bit-identity checks
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py prefill-fast
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py report
```
