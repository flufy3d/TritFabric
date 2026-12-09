# M5 — WP-3.2 ADR 0007 phase-level prefill residency on the live FPGA 1768 + Gate G5 (32k cold prefill, RULER / NoLiMa)

> Status: measured 2026-12-09 on the live board (Microsoft 1768 / Arria 10 10AX115, `tf_shell.sof` @ 175 MHz,
> SHA-256 `BBB61CDD93FE55F5…` — configured since G4; this WP did not program, flash or reboot anything and made
> **0 RTL / 0 ABI 1.0 changes**). Host: i7-5820K (6C/12T), 32 GiB DDR4-2133, Windows 10 19045, Lab KMDF driver 1.1.
> Host code: `6050328` (WP-3.1b) + the uncommitted WP-3.2 changes of §1 (not committed, as requested).
> Toolchain: clang-cl / lld-link / llvm-profdata 23.1.7, ThinLTO; measurements on `release` binaries unless
> marked (PGO is ≤ 1 % on this engine, `reports/m3-host-engine-g3.md` §3; the retrained `pgo-use` build is
> spot-checked in §9). Model `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B, fingerprint
> `0x0B914D30BE4A5742`). Raw logs: `runs/m5-prefill/` (git-ignored). Background load: the pm2 `node` service
> ran throughout (not stopped). Repository disk `E:` is a SATA HDD (page-cache effects, §3).

## 0. Result

| Item | Target | Measured | Verdict |
|---|---|---|---|
| ADR 0007 status | review → accepted | **accepted**, implemented, 0 RTL / 0 ABI 1.0 changes | done |
| Phase switch cost | ~0.15 s round trip | **into prefill 370.1 MiB in 0.059–0.110 s (median 0.065 s), back to decode 744.2 MiB in 0.116–0.152 s (median 0.119 s)**, 3.5–6.8 GB/s; incl. sampled read-back and engine re-plan 0.064–0.115 / 0.125–0.165 s (medians 0.085 / 0.131 s, 11 round trips with the default map); ~0.22 s per long prompt (0.05 % of a 32k prefill) | **PASS** |
| No per-token weight transfer | weights static per phase | PCIe during prefill: 1.58 MB/tok up (activations) + 2.29 MB/tok down (partial outputs); weights move only in the two switches | **PASS** |
| Correctness, mock (M3 numerics) | bit-identical | prefill map → switch → decode == host-only engine (64-row chunk + 16 greedy tokens, 0 differing floats); corrupted image / `MAP_HASH` / DDR4-content checks; CTest `fpga1768_phase_switch` | **PASS** |
| Correctness, live vs RTL DSP model | bit-identical | prefill map → switch → decode, live vs `--fpga-mock-dsp`: `short` **64 / 64** tokens + logits rows, `p1k` (3 full 512-token chunks, default map) **16 / 16** — all bit-identical | **PASS** |
| No residual state after the switch | identical decode | `hot_code` 4,476-token prefill on the prefill map → switch → 32 tokens == fresh process decoding the saved snapshot on the decode map only: **32 / 32 tokens and rows bit-identical** | **PASS** |
| **32k cold prefill** (G5: ≤ 3 min) | ≤ 180 s | **432.4 s = 7.21 min Exact (75.04 tok/s), 406.3 s = 6.77 min `--fast-math` (79.86 tok/s)** — 3 reps each, spread ≤ 0.5 %; host-only same session 590.8 s (54.93 tok/s) → **1.37× / 1.45×**; decode map (WP-3.1b) would be 0.34× | **FAIL** (physical floor §6.3: host-only operators alone 3.56 / 3.13 min) |
| 64k cold prefill (G5: ≤ 6 min) | ≤ 360 s | **864.2 s = 14.4 min** (74.73 tok/s), 1 real run; M3 host-only 19.7 min | **FAIL** (host-only floor 7.3 min) |
| **Gate G5 quality on silicon** (32k RULER 7 + NoLiMa 3) | = M2b host | **10 / 10 items, identical verdicts and identical final answers** | **PASS** |
| Teacher-forced quality of the prefill numerics | no regression | ΔNLL **+0.0003** nats (95 % CI −0.0041 … +0.0048), argmax agreement **96.97 %** | **PASS** |
| Die temperature through long prefills | < 75 °C | 1 Hz sampling: 32k runs 51.0 → **59.2 °C** peak, 64k 55.8 → 58.5 °C | **PASS** |
| Host RAM for the trunk images | < 2.5 % | 1,114 MiB (3.4 % of 32 GiB; ADR proposal: < 2 % for 0.49 GiB) — both directions kept resident; peak RSS of a 32k prefill 10.6 GiB (incl. mapped GGUF pages) | **noted** |
| Builds / tests | 0 warnings, CTest pass | `release` and retrained `pgo-use` 64 / 64 targets **0 warnings**; CTest `release` **20 / 20**, `pgo-use` subset **13 / 13** (incl. the new `fpga1768_phase_switch`); 64k decode unchanged (20.82 / 20.83 tok/s vs 20.85) | **PASS** |

## 1. What was built

| Area | Files | Change |
|---|---|---|
| Phase maps | `host/include/tritfabric/fpga_packer.hpp`, `host/src/fpga_packer.cpp` | `plan_phase_maps()`: the decode map and its long-prefill partner (`prefill_split(q4k, q6k)`: K-quant trunk only, every BF16 / F32 / `lm_head` row host-only) planned with **one** hot-expert slot table at `expert_base = max(both trunk ends)`; `place_experts()` refactor, `PlanOptions::min_expert_base`, `DdrMap::trunk_end`, `same_expert_region()`. Defaults `kPrefillQ4kShare = 0.48`, `kPrefillQ6kShare = 0.45` (measured, §5). |
| Phase images | `fpga_image.hpp/.cpp` | Manifest `prefill` record (map hash, split, expert base, piece XXH64s) + `prefill_ch0/1.bin` + `ddr4_map_prefill.json` written by `write_fpga_images(..., prefill)`; `prefill_image_mismatch()`; RAM `TrunkImage` with `read_trunk_image()` (manifest-verified whole pieces) and `pack_trunk_image()` (live from the GGUF); `prefill_switch_words()`. |
| Backend | `fpga1768_backend.hpp/.cpp` | `switch_map()`: `MAP_HASH` cleared → every device region dropped → trunk words streamed from RAM through the two staging banks (pool memcpy of one bank while the other DMAs) → D2H read-back of sampled pieces vs XXH64 → `MAP_HASH` set → map bound; `resident_trunk_matches()` (recover a process that died inside a prefill); per-phase `set_moe_host_share()`; `set_pool()` + deferred, pool-parallel activation staging / MoE row gathers / copy-out for batches ≥ 1 MiB (decode stays single-threaded); **K-quant descriptor batches rounded to multiples of 4 tokens** (the engines take 4 tokens per weight pass; G4: cycles ∝ ⌈B/4⌉). |
| Engine | `engine.hpp/.cpp` | `replan_accel()` / `register_accel_rows()` (re-query every row split after a switch; registry order checked); `find_for32_rows()` (a host slice the construction-time FOR-32 tables do not cover runs the raw BF16 kernels — bit-identical by the FOR-32 contract); `routed_moe_overlap()`: for multi-token chunks with MoE offload the shared-expert down GEMM runs on the host **inside the device's hot-expert window** (before the join); the fused epilogue then runs over the whole row range (element-wise identical). |
| Session / CLI | `fpga_session.hpp/.cpp`, `src/main.cpp`, `tests/bench_decode_profile.cpp` | `--fpga-prefill off\|auto\|on` (`--fpga-prefill-auto`; default `auto` when the image carries a prefill record), `--fpga-prefill-min N` (4096), `--fpga-prefill-q4k-frac` / `-q6k-frac`, `--fpga-prefill-moe-host-share K` (default 4); phase-pair planning, RAM trunk images (decode image read on a helper thread, needed only at the switch back: FPGA ready 0.47 s instead of 6.3 s), crash recovery, `enter(phase)` = switch + MoE share + engine re-plan; `tritfabric` switches around long prefills and `--ppl`, prints the switch costs, the prefill per-class balance and the prefill incl. switches; a 1 Hz die-temperature sampler thread runs through every prefill (live board); `bench_decode_profile --prefill` uses the prefill map. |
| Pack tool | `tools/fpga_pack_weights.cpp`, `fpga_image.cpp` | `--prefill [--prefill-q4k-frac F --prefill-q6k-frac F]` (decode + prefill images in one directory) and `--prefill-only` (`add_prefill_image()`: adds / replaces the prefill image and manifest record in an existing matching decode image directory without rewriting the 4.8 GB decode files — used with NTFS hard links for `runs/fpga-images-adr7`). |
| Tests | `tests/test_fpga1768_backend.cpp`, `CMakeLists.txt` | §6 of the backend test extended (prefill record round trip, file == live-packed trunk images, prefill → decode round trip after which the decode image is resident again); new §7 + CTest **`fpga1768_phase_switch`** (`--phase-only`). |
| Quality runner | `benchmarks/run_m2b_32k_quality.py` | `--out`, `--tf-exe`, `--tf-extra`, `--tf-threads`, `compare` stage (paired per-item table vs the M2b host run). |
| Docs | `docs/decisions/0007-prefill-ddr4-residency.md` (**accepted**), `docs/plan.md`, `experiments/05-integration/README.md`, this report | |

## 2. ADR 0007 as built: maps, images, the switch

### 2.1 The phase pair (WP-3.1b rebalanced decode split + prefill partner)

| | Decode map (unchanged) | Prefill map, default (q4k 0.48 / q6k 0.45) | Prefill map, ADR proposal (1.0 / 1.0) |
|---|---|---|---|
| Map hash | `0x1282743E1491406E` | `0xBE5827879CCD3AAA` | `0x1959C0465AB227A6` (decode partner `0x6140E51C2A3A4647`) |
| Device trunk | 564.6 MiB trunk + 179.0 MiB `lm_head` (all classes, rebalanced) | **368.8 MiB K-quant only** (BF16 / F32 / `lm_head` 0 %) | 785.7 MiB K-quant (102 regions) |
| Trunk end → shared expert base (word) | 5,415,640 → 5,415,640 | 2.7 M → **5,415,640 (decode's own)** | 5,720,968 → 5,720,968 (raised) |
| Resident experts | **5,860** (hotness decode hit 91.9 %) | the same 5,860 slots (prefill hit 93.9 %) | 5,796 in both maps |
| Switch writes (both channels) | back to decode: **744.2 MiB** (whole image pieces up to the expert base) | into prefill: **370.1 MiB** (whole pieces up to its trunk end) | 785.7 MiB each way |

Any prefill K-quant share ≤ 0.94 fits below the decode map's own expert base (checked with `fpga_pack_weights
--prefill`: 0.5 / 0.7 / 0.9 / 0.94 "equals its standalone plan", 0.95 "differs"), so with the measured default the
decode image, its hash and its residency are untouched and the prefill phase shares all 5,860 expert slots.

### 2.2 Switch cost on silicon (all runs of this WP, 0 read-back mismatches)

| Direction | Bytes | H2D time | GB/s | Read-back (sampled pieces) | Total incl. engine re-plan |
|---|---:|---:|---:|---:|---:|
| decode → prefill, 0.48 / 0.45 (default; 11 runs) | 370.1 MiB | 0.059–0.110 s (median 0.065) | 3.5–6.6 | 7 pieces, 5–33 ms | 0.064–0.115 s (median 0.085) |
| decode → prefill, 0.5 / 0.5 | 393.8 MiB | 0.063–0.073 s | 5.7–6.6 | 8 pieces, 6–12 ms | 0.069–0.085 s |
| decode → prefill, 0.9 / 0.9 | 708.8 MiB | 0.110–0.111 s | 6.68–6.74 | 13 pieces, 9–16 ms | 0.120–0.127 s |
| prefill → decode (all runs) | 744.2 MiB | 0.115–0.152 s (median 0.119) | 5.2–6.8 | 13 pieces, 7–16 ms | 0.125–0.165 s (median 0.131) |

A switch is ~0.07–0.13 s each way (WP-2.0 bulk H2D ceiling 7.1 GB/s; the staging memcpy of the next bank runs on
the engine's pool while the current bank's DMA is in flight). PCIe carries weights **only** at these two phase
boundaries per long prompt; inside the prefill the link carries activations and partial outputs (§6.3).

### 2.3 Host RAM

Trunk images held in RAM: prefill 370.1 MiB (live-packed from the GGUF in 0.18–0.21 s warm, or read from a
`--prefill` image directory) + decode 744.2 MiB (whole manifest-verified pieces of `ch0/ch1.bin`, read on a helper
thread: 5.7–6.3 s from the HDD when cold, not on the startup path) = **1,114 MiB (3.4 % of 32 GiB)**. Peak RSS of
the 32k prefill runs: 10.6 GiB (10,819–10,823 MiB; it counts the mapped GGUF pages the process touched; 64k run 9.1 GiB).

## 3. Methodology

* Every timed run is a fresh `tritfabric` process: `--threads 12 --priority high`, chunk 512, `--n-gen 0`, real
  text, prefill timed by the engine (`[tritfabric] prefill: … ms`); the phase switches are reported separately and
  as "prefill incl. ADR 0007 phase switches". The board's decode residency is checked at every start (`MAP_HASH` +
  75 read-back pieces, 0.06 s).
* **Page cache:** the 23.5 GB GGUF does not fit the page cache next to a 10+ GB process; the offline mock tests
  (13.5 GB working set) and image writes evict it and the next live run then page-faults experts / PLE rows from the
  HDD (first E2E `hot_code` run: 13.5 tok/s, peak RSS 10.6 GiB — not a performance number). Every campaign therefore
  starts with an untimed host-only run of the same text (it touches every page the FPGA runs touch).
* FPGA columns: `fpga_wait` = host blocked in completion polls; `pcie_sync` = activation staging + doorbell +
  copy-out; device busy = completion-record cycles / 175 MHz; per-class `host_half` = host time between a group's
  doorbell and its completion poll. `bytes/tok` = host weight / KV bytes (profiler) + FPGA DDR4 bytes
  (`core_stream_words`, equal to the BAR0 `DDR_RD` counters in every window) + PCIe payload.
* Sweeps used `hot_code` (4,476 tokens) because it is the WP-3.1b reference prompt (host-only 56.3 tok/s, decode
  map 18.9 tok/s). `runs/m2b-prompts/ctx8k.txt` turned out to be 14,829 tokens with this tokenizer, so the
  intermediate point is covered by the 32k runs instead.

## 4. Correctness

### 4.1 Offline mock (CTest, M3 numerics — bit-identical to the host-only engine)

`test_fpga1768_backend --phase-only` (CTest `fpga1768_phase_switch`, 53 s) and the extended §6 of
`fpga1768_images_split`:

| Check | Result |
|---|---|
| Phase pair at 1.0 / 1.0: prefill trunk end 5,720,968 > decode's own base 5,415,640 → shared base 5,720,968, 5,796 slots in both, identical slot tables, both maps pass `verify_ddr_map` | OK |
| Prefill map holds only Q4_K / Q6_K regions; whole matrices (Q6_K: whole 3-row bundles) | OK |
| A corrupted RAM image (1 byte of piece 0) is rejected by the switch read-back; `MAP_HASH` stays 0 and no stale device region survives (`device_matrices() == 0`); recovery by rewriting the decode trunk (every piece read back) | OK |
| After the switch: DDR4 == prefill image (every 7th piece compared word for word), lowest expert slot untouched, `MAP_HASH` = prefill map, 102 device matrices | OK |
| 64-token chunk on the prefill map (K-quant 100 % device, MoE share 0): 64 / 64 logits rows bit-identical to host-only; device classes q4k / q6k / MoE only, 0 `hc` / `hc_up` / `lm_head` / `f32` descriptors | OK |
| Prefill on the prefill map → switch → 16 greedy tokens on the decode map (host share 4): 16 / 16 tokens and logits rows bit-identical to host-only | OK |
| Image directory with a prefill record (q4k / q6k 0.5): decode map hash unchanged, manifest record round trip, file trunk image == live packing, wrong map rejected; prefill → decode round trip leaves the decode image resident (294 pieces incl. expert slots read back) | OK |
| WP-3.1b checks unchanged (50/50 map E2E incl. `B = 64` chunk and `B = 4` verify, rebalanced images, residency, host share) | all PASS (0 failures) |

### 4.2 Live board == RTL DSP model through the full phase cycle

| Run | Result |
|---|---|
| `short` (18 tokens), prefill map forced (`--fpga-prefill on`, q4k / q6k 0.9, MoE share 2) → switch back → 64 greedy tokens on the decode map, live vs `--fpga-mock-dsp` | **64 / 64 tokens, 64 / 64 logits rows bit-identical (rel L2 0)** |
| `hot_code` (4,476 tokens, 9 chunks) on the prefill map → switch back → 32 tokens, vs a **fresh process** that loads the snapshot saved after the switch and decodes on the decode map only | **32 / 32 tokens, 32 / 32 logits rows bit-identical** — the switch leaves no residual state and no DDR4 word of the decode map behind |
| `p1k` (1,380 tokens = 3 full-size chunks 512 + 512 + 356) on the default prefill map (q4k 0.48 / q6k 0.45, MoE share 4) → switch back → 16 greedy tokens, live vs `--fpga-mock-dsp` | **16 / 16 tokens, 16 / 16 logits rows bit-identical (rel L2 0)** — K-quant row split, multiple-of-4 batches, MoE share, shared-expert overlap and pool-parallel staging all execute exactly what the DSP model computes |

## 5. Tuning on the live board (`hot_code`, 4,476 tokens, chunk 512, 12 T, Exact, `release`)

| Config (prefill map unless noted) | Prefill tok/s | vs host-only | Notes (per token) |
|---|---:|---:|---|
| host-only (warm-up run / timed run) | 54.63 / **56.13** | — | WP-3.1b: 56.3 |
| decode map (WP-3.1b rebalanced, no switch) | 18.9 | 0.34× | BF16 / F32 device rows token-serial |
| q4k / q6k 0.50, MoE host share 0 | 67.51 | 1.20× | MoE device-bound: host blocked 3.02 ms |
| 0.50, K 3 (and repeat) | 74.38 / 74.84 | 1.33× | MoE dev 2.50 vs host 2.15 ms |
| 0.50, K 4 | 75.68 | 1.35× | MoE dev 2.01 vs host 2.56 ms |
| 0.50, K 5 | 72.84 | 1.30× | MoE host-bound (dev 1.52 vs host 3.06 ms) |
| 0.70, K 3 | 64.16 | 1.14× | q4k dev 4.00 vs host 1.64 ms (host blocked 3.8 ms) |
| 0.90, K 3 | 59.52 | 1.06× | q4k dev 5.12 vs host 0.64 ms (host blocked 6.7 ms) |
| **q4k 0.48 / q6k 0.45, K 4 (default)** | **76.65** | **1.37×** | q4k dev 2.76 / host 2.71, q6k 0.99 / 0.98, MoE 2.01 / 2.54; `fpga_wait` **0.085**, `pcie_sync` 0.32 ms |
| same, chunk 1024 | 76.01 | 1.35× | MoE dev 1.97 (more tokens per expert descriptor) |
| same, chunk 256 | 77.09 | 1.37× | within run-to-run noise of chunk 512 (kept 512) |

What the sweep shows: (1) the device's K-quant throughput (0.164 TMAC/s) is ~0.86× the 12-thread host's, so the
whole-K-quant-on-device direction of the proposal is the slowest (0.9, the highest share timed, is device-bound by
6.7 ms/tok); the row split balances at q4k 0.48 / q6k 0.45. (2) The device's fused-FFN expert rate (~0.25 TMAC/s) equals the host's, so a
per-token MoE host share of 4 of 8 experts is optimal — not the "0 in prefill" WP-3.1b expected. (3) At the optimum
every class finishes within 0.05–0.5 ms of its host half, the host is blocked only 0.085 ms/tok, and the device is
busy 5.76 ms of the 13.05 ms per token (44 %): **the host side is the critical path** (§7).

### 5.1 Host ∥ FPGA overlap as implemented (and verified bit-exact)

| Mechanism | Where | Evidence |
|---|---|---|
| Row-split TP inside every K-quant group: the device computes its rows of `qkv_gate` / `ssm_out` / `attn_q/k/v/output` / `ple_*` while the host computes the rest **and** the group's BF16 / F32 matrices (`beta_alpha`, indexer q / k) | `gdn_gemv`, `qsa_proj`, `ple` | per class device ≈ host half (2.76 / 2.71, 0.99 / 0.98 ms/tok), host blocked 0.085 ms/tok |
| Hit / miss MoE with a per-token host share: device = resident experts beyond the host's 4; host = misses + its share, concurrently | `moe_ptq1` | MoE device 1.96 vs host 2.43 ms/tok (32k) |
| **Cross-operator:** the shared-expert down projection (host GEMM) runs inside the device's hot-expert window, before the MoE join; its epilogue afterwards | `moe_ptq1` / `moe_shexp` | `moe_shexp` bucket 0.56 → 0.32 ms/tok (the down GEMM now runs under the device window; it shortens the step whenever the device side of the MoE window is the longer one); no separate A/B run |
| Deferred doorbell (WP-3.1b): each group's device half starts from the dispatching thread once the host half is published | all device groups | `doorbell` 0.002 ms/tok on the critical path |
| Activation staging / MoE row gathers / copy-out on the pool for prefill-sized batches | link | `pcie_sync` 0.32 ms/tok at 32k |

Every mechanism keeps per-element arithmetic unchanged: with the mock executing M3 numerics, prefill chunks on the
prefill map (incl. the shared-expert overlap path) are bit-identical to the serial host-only engine (§4.1), and the
live board equals the DSP-numerics mock through the same code path (§4.2). **Not implemented:** micro-batch double
buffering across operators (keeping the device busy while the host runs `hc_gemv`, FA, the GDN recurrence and the
router). It needs the forward pass restructured into two interleaved token streams with in-flight device groups;
§6.3 bounds its value (≤ ~30 % at 32k) and shows it cannot reach the 3-minute gate on its own.

Rejected / not needed: the multiple-of-4 batching (§1) is always on (a full-height `qkv_gate` descriptor would
otherwise carry 5 tokens = 2 weight passes); `--fpga-chunks 32` (124 MiB arena) gives 0 arena flushes at chunk 512
and 1024 (64 chunks).

## 6. Gate G5: real 32k cold prefill on the live board

Text: the RULER haystack prefix of the G2b suite (`runs/m2b-quality/ruler32k/prefix.txt`, **32,449 tokens**, chat
framing with control tokens, `--special`), `--n-ctx 36864`, chunk 512, 12 T, HIGH priority, `--profile`, every run
a fresh process; prefill map = the measured defaults (q4k 0.48 / q6k 0.45, MoE host share 4), image
`runs/fpga-images-rebal` (decode map resident), prefill trunk live-packed (0.2 s). Order: H0 (host-only, page-cache
warm-up of this text), E1 F1 E2 F2 E3 F3 interleaved, H1 (host-only, warm). `runs/m5-prefill/g5/32k/`.

### 6.1 Wall time (3 reps each, medians)

| Run | Prefill | tok/s | Prefill incl. both switches | Switch in / out (ms) | Peak RSS | Die temp start → peak (1 Hz) |
|---|---:|---:|---:|---|---:|---|
| H0 host-only, cold page cache (warm-up) | 969.2 s | 33.48 | — | — | — | — |
| **H1 host-only, warm** | **590.8 s (9.85 min)** | **54.93** | — | — | — | — |
| E1 prefill map, Exact | 432.4 s | 75.05 | 432.6 s | 92 / 129 | 10,822 MiB | 51.0 → 57.8 °C |
| E2 | 434.5 s | 74.67 | 434.8 s | 82 / 133 | 10,823 MiB | 57.1 → 58.5 °C |
| E3 | 432.4 s | 75.04 | 432.6 s | 70 / 136 | 10,822 MiB | 57.1 → 58.5 °C |
| **Exact, median** | **432.4 s = 7.21 min** | **75.04** | **432.6 s** | 82 / 133 | 10.6 GiB | peak 58.5 °C |
| F1 prefill map, `--fast-math` | 405.9 s | 79.95 | 406.1 s | 115 / 125 | 10,819 MiB | 56.5 → 58.5 °C |
| F2 | 406.6 s | 79.80 | 406.8 s | 92 / 125 | 10,819 MiB | 57.1 → 59.2 °C |
| F3 | 406.3 s | 79.86 | 406.5 s | 70 / 131 | 10,819 MiB | 57.1 → 59.2 °C |
| **fast-math, median** | **406.3 s = 6.77 min** | **79.86** | **406.5 s** | 92 / 125 | 10.6 GiB | peak 59.2 °C |

Speed-up over the warm host-only engine: **1.37× (Exact)**, **1.45× (fast-math)**; the two phase switches add
0.2 s (0.05 %). Rep-to-rep spread ≤ 0.5 %. Gate G5 asks for **≤ 3 min: FAIL** (7.21 / 6.77 min). H0 shows what a cold
page cache does on this HDD box: 39 % of its time (11.6 ms/tok) was `ple` page faults of this text's PLE rows; in the
warm runs `ple` costs 0.12–0.21 ms/tok.

### 6.2 Where the time goes (per token, Exact, E1; fast-math F1 in brackets)

| Operator bucket | Where it runs (prefill map) | Host-only H1 ms/tok | **FPGA E1 ms/tok** | `fpga_wait` | `pcie_sync` | device busy |
|---|---|---:|---:|---:|---:|---:|
| `hc_gemv` (BF16 HC down/inject + up, pre-gated epilogue) | host only | 3.394 | **3.234** [2.737] | — | — | — |
| `gdn_gemv` (`qkv_gate` + `ssm_out` Q4_K/Q6_K split, `beta_alpha` BF16 host) | split | 5.298 | **3.105** [3.105] | 0.078 | 0.114 | 2.876 |
| `moe_ptq1` (hot experts device ∥ misses + share 4 + shared-expert down host) | split | 4.126 | **2.680** [2.688] | 0.000 | 0.160 | 1.964 |
| `qsa_fa` (GQA-8 sparse FA, Q8_0 KV) | host only | 1.357 | **1.336** [1.122] | — | — | — |
| `qsa_proj` (`attn_q/k/v` split; indexer q/k BF16 host; norms / RoPE / FWHT) | split | 1.590 | **0.956** [0.930] | 0.003 | 0.040 | 0.806 |
| `gdn_recurrence` | host only | 0.909 | **0.816** [0.736] | — | — | — |
| `router` (F32) | host only | 0.379 | 0.377 [0.376] | — | — | — |
| `moe_shexp` (gate/up + combine; down in `moe_ptq1` with the FPGA) | host only | 0.563 | 0.321 [0.320] | — | — | — |
| `hc_misc`, `qsa_indexer`, `qsa_topk`, `ple`, `lm_head` | host (PLE K-quant split) | 0.588 | 0.498 [0.492] | 0.005 | 0.003 | 0.062 |
| **Total** | | **18.205** | **13.324** [12.509] | **0.085** | **0.318** | **5.707** (43 %) |

bytes/tok (E1): **host 33.2 MB + FPGA DDR4 41.3 MB + PCIe 3.87 MB = 78.4 MB** (host-only H1: 34.5 MB host). PCIe up
1.581 MB/tok = activations only (Q8_K rows of the K-quant inputs + f32 expert inputs), down 2.290 MB/tok = partial
outputs; **no weight byte crosses PCIe during the prefill** — the only weight transfers are the two switches
(370.1 + 744.2 MiB per prefill call). Hot-expert hits on this text 75.3 % (FPGA 48.9 %, host share 26.4 %, misses
24.7 %; `hot_code`: 93.9 %). FPGA DDR4 bytes come from descriptor accounting (`core_stream_words`; the 32-bit BAR0
counters wrap in a 1.3 TB window and are not cross-checked here; they matched exactly in every shorter window).

### 6.3 Why 3 minutes is out of reach at 175 MHz (physical-limit analysis)

The prefill map leaves the device only the work it can do efficiently, and on that work it is about as fast as the
host: K-quant 0.164 vs ~0.19 TMAC/s, fused-FFN experts ~0.25 vs ~0.25 TMAC/s. Everything else is host-only by
construction (BF16 / F32 engines are token-serial on the device — ≥ 9× slower than the host; GDN recurrence, QSA
indexer / Top-K / FlashAttention and PLE are host-owned by the project charter):

* **Host-only floor (measured, E1):** 6.58 ms/tok Exact (5.78 with `--fast-math`). At 32,449 tokens that alone is
  **213.5 s = 3.56 min (Exact) / 187.6 s = 3.13 min (fast-math)** — above 3 min even with an infinitely fast FPGA and
  perfect overlap.
* **Ideal cross-operator pipelining with today's device** (the device keeps busy during the host-only operators;
  host-only 6.58 + host share of the split work 6.35 + device 5.71 ms/tok, split evenly): ≥ 9.3 ms/tok → **≥ 5.0 min
  (Exact), ≥ 4.8 min (fast-math)**. Measured today: 13.3 / 12.5 ms/tok (operator-level overlap only; the device is
  idle 57 % of the time while the host runs `hc_gemv`, FA, the recurrence and the router).
* **What 3 minutes would need** (5.55 ms/tok): roughly halving the host-only operators (a ~2–3× faster bit-exact BF16
  `hc_*` GEMM — today 0.10–0.12 TMAC/s, ~30 % of AVX2 FMA peak — and a faster sparse FA) **and** full cross-operator
  pipelining **and** a ~1.5–2× faster device on K-quant / PTQ1_0 (RTL: more MAC lanes or a higher `clk_core`, i.e. an
  RTL change outside this WP's 0-RTL scope).

## 7. Gate G5 quality on silicon: 32k RULER (7 items) + NoLiMa (3 items)

Protocol unchanged from G2b (`benchmarks/run_m2b_32k_quality.py`, seed 42, the G2b prompt files reused byte for byte,
chat framing, reasoning effort low, greedy, ≤ 1,536 generated tokens, score = target inside the last `ANSWER:`
line): per suite the 32k haystack is prefilled once on the live board (**prefill map, auto**: 32,449 / 32,532 tokens
≥ 4,096) and saved as a snapshot after the switch back; every question then loads the snapshot in a fresh process,
prefills its 47–118 question tokens on the decode map (below the auto threshold, no switch) and decodes on the
decode map — so each answer exercises both phases. `--fpga --fpga-images runs/fpga-images-adr7 --fpga-moe-host-share
4 --fpga-chunks 32`, 12 T (`--tf-threads 12`), `release`. Reference: the M2b host run (`runs/m2b-quality/`, G2b).

| Item | Kind | M2b host (G2b) | **FPGA 1768 (WP-3.2)** | Same verdict | Final answer on the FPGA run (identical to the host's) | Gen tokens host → FPGA |
|---|---|---|---|---|---|---|
| A-Q1 | RULER multi-needle (4 keys) | 4/4 | **4/4** | yes | `ORBIT-77=VAL-9041-KESTREL; QUARTZ-42=VAL-3188-FALCON; COPPER-19=VAL-6520-OSPREY; BASALT-83=VAL-1479-HERON` | 95 → 95 |
| A-Q2 | RULER targeted, 15 % depth | 1/1 | **1/1** | yes | `VAL-9041-KESTREL` | 54 → 54 |
| A-Q3 | RULER targeted, 38 % depth | 1/1 | **1/1** | yes | `VAL-3188-FALCON` | 62 → 61 |
| A-Q4 | RULER targeted, 82 % depth | 1/1 | **1/1** | yes | `VAL-1479-HERON` | 60 → 60 |
| B-Q1 | NoLiMa Colosseum → Rome (20 % depth) | 1/1 | **1/1** | yes | `Elena Rossi` | 33 → 33 |
| B-Q2 | NoLiMa Au → gold (50 % depth) | 1/1 | **1/1** | yes | `Marcus Lind` | 60 → 40 |
| B-Q3 | NoLiMa after October → November (78 % depth) | 1/1 | **1/1** | yes | `Nadia Okafor` | 42 → 42 |
| **Total** | RULER 7 items + NoLiMa 3 items | **10/10** | **10/10** | 7/7 | | |

**Gate G5 quality clause: PASS on silicon** — 10/10 items, the same verdict on every item and the same final answer
string on every item; only the length of the short reasoning differs on two items (DSP-model vs M3 arithmetic,
§4.2 of the WP-3.1b report), and every answer ended at EOG. The suite-A haystack prefill (with snapshot save) ran
at **75.13 tok/s (431.9 s)**, a fourth 32k Exact point; suite B (NoLiMa haystack, 32,532 tokens) ran at 59.27 tok/s
(548.9 s) because its PLE rows were not in the page cache (first prefill of that text since G2b; §3). The answer
decodes (33–95 tokens each, fresh processes, no `--prefault-experts`, 32k context) ran at 8–16 tok/s — first-touch
expert faults dominate such short runs; decode throughput is covered by WP-3.1b.

The runner needed one fix for this run: WP-3.1b had changed the CLI's decode line to "GB/token on the host" and
WP-3.2 prints the prefill telemetry before the generated text, so the G2b parser no longer found the answers
(first pass: every item "no ANSWER line"). The models' outputs were fine; the parser was fixed and every item
re-scored from its raw log (`rescore` stage, nothing re-run; the fixed parser reproduces the G2b host scores).

Supplementary teacher-forced check of the prefill-map numerics (`tritfabric --ppl`, first 2,048 tokens of
`ctx4k.txt`, chunks of 64, prefill map forced on, paired with the WP-3.1b host reference): mean NLL 1.936771 vs
1.936453, **paired ΔNLL +0.000318 nats (95 % CI −0.004114 … +0.004750), argmax agreement 96.97 %** (the oracle's own
chunk-1 vs chunk-64 arithmetic: 96.87 %, WP-3.1b decode map 96.82 %) → quality parity. (That run is a quality check,
not a speed point: at chunk 64 the per-token MoE host share tuned for ubatch 512 makes the host stream each expert for
1–2 tokens — MoE host half 12.6 ms/tok — so it ran at 11.4 tok/s; `auto` would not switch a 2,048-token call.)

## 8. 64k cold prefill

One real run (measured, not an estimate): `runs/00-baseline/prompts/p64k.txt` (**64,584 tokens**, the M3 64k text),
`--n-ctx 65536`, prefill map auto (defaults), Exact, 12 T, then 32 decode tokens after the switch back
(`runs/m5-prefill/g5/64k/fpga_64k.log`).

| | M3 host-only (`reports/m3-host-engine-g3.md`, pgo-use) | **FPGA 1768, prefill map (WP-3.2, release)** |
|---|---:|---:|
| Prefill | 1,179.7 s = 19.7 min (54.75 tok/s) | **864.2 s = 14.4 min (74.73 tok/s)**, 1.37× |
| incl. both phase switches | — | 864.4 s (switch in 85 ms, out 139 ms) |
| ms/tok: `hc_gemv` / `gdn_gemv` / `moe_ptq1` / `qsa_fa` / `qsa_proj` / `gdn_recurrence` / `qsa_indexer` | 3.23 / 5.29 / 4.03 / 1.36 / 1.58 / 1.00 / 0.29 | 3.23 / 3.10 / 2.57 / 1.36 / 0.96 / 0.81 / 0.29 |
| `fpga_wait` / `pcie_sync` / device busy | — | 0.085 / 0.315 / 5.65 ms/tok (42 %) |
| bytes/tok | 30 MB (host) | host 28.6 + FPGA DDR4 39.2 + PCIe 3.88 = 71.7 MB |
| Peak RSS | 8.04 GiB (incl. decode) | 9.09 GiB (9,309 MiB; 9,401 MiB after decode) |
| Die temperature | — | 55.8 → **58.5 °C** peak (889 samples at 1 Hz) |
| Decode right after the switch back (32 tokens, 64k context) | — | 19.77 tok/s |

Gate G5 asks 64k ≤ 6 min: **FAIL** (14.4 min). Per token the 64k run costs the same as 32k except the indexer
(0.15 → 0.29 ms/tok, linear in context); the host-only operators sum to 6.76 ms/tok = **7.3 min at 64k** on their
own, so the 6-minute target is beyond reach for the same reason as 32k (§6.3).

## 9. Builds and tests

| Item | Result |
|---|---|
| `release` (`--clean-first`, 64 targets) | **0 warnings** (`runs/m5-prefill/build_release_clean.log`) |
| PGO retraining | `pgo-gen` rebuilt from the final sources; training = the WP-3.1b set (host bench 2k/8k/64k + prefill, fast-math bench, `short` / `ctx4k` speculation, `hot_code` prefill + decode, live rebalanced bench, live `code` speculation, live 50/50 FOR-32 `short`) **plus the ADR 0007 paths on the live board**: `hot_code` prefill on the prefill map → switch → decode, `bench_decode_profile --prefill 4096` on the prefill map, teacher-forced `--ppl` on the prefill map; 11 raw profiles → `runs/pgo/tritfabric.profdata` (previous set in `runs/pgo/stale-pre-wp32/`) |
| `pgo-use` (`--clean-first`, 64 targets) | **0 warnings** (`runs/m5-prefill/build_pgo_use_clean.log`) |
| Decode unchanged (64k `B=1`, rebalanced map, WP-3.1b command, 3 reps × 32 steps) | **48.03 ms/tok = 20.82 tok/s (`release`), 48.02 = 20.83 (`pgo-use`)** vs WP-3.1b 47.97 (20.85): within noise; `fpga_wait` 1.15, `pcie_sync` 1.46 ms/tok, 514 descriptors / token, 889.0 MB FPGA DDR4 / token (unchanged) |
| Prefill map with the final binaries (`hot_code`) | **77.03 tok/s (`release`), 76.95 (`pgo-use`)** — PGO-neutral as in M3 (§0 note) |
| CTest `release` (all tests) | **20 / 20 pass** (1,686.7 s): oracle parity `short` / `ctx4k` / `ctx8k` (host path still bit-exact after the engine changes), kernels, snapshot + speculation, CLI, packers / golden export (frozen map hash unchanged), G4 mock, `fpga1768_backend`, `fpga1768_images_split` (extended §6 + §7) and the new **`fpga1768_phase_switch`** (`runs/m5-prefill/ctest_release.log`) |
| CTest `pgo-use` (`-R "fpga\|trunk_xbyak\|qsa_kernels\|ptq1_xbyak\|layer_oracle_short\|cli_"`) | **13 / 13 pass** (305.9 s, `runs/m5-prefill/ctest_pgo_use.log`) |

## 10. Issues found and fixed during the WP

1. **K-quant descriptor batches of 5–7 tokens.** `core_max_batch` allows `B = ⌊32,768 / R⌋` (5 for a full-height
   `qkv_gate`), but the Q4_K / Q6_K engines take 4 tokens per weight pass (G4: cycles ∝ ⌈B/4⌉), so a 5-token batch
   costs two passes. Prefill batches are now rounded down to multiples of 4 (decode / verify unaffected).
2. **Single-threaded link work at prefill sizes.** Activation quantization into pinned memory, MoE expert-row gathers
   (~8 KiB per device slot) and output copy-out ran on the dispatching thread. They are now deferred to one pass
   before the doorbell / a flush and run on the engine's pool for batches ≥ 1 MiB (`pcie_sync` 0.32 ms/tok at 32k).
3. **FOR-32 tables vs changing host slices.** The host FOR-32 BF16 tables are packed for the decode split; in the
   prefill phase the host owns every BF16 row, so a 1-token tail chunk (`n_total = 1`) would have used rows the table
   does not hold. `find_for32_rows()` now attaches a table only when it covers the host slice (raw BF16 kernel
   otherwise, bit-identical by contract).
4. **Startup cost of the decode trunk image.** Reading 744 MiB of `ch0/ch1.bin` synchronously cost 5.7–6.3 s per
   process on the HDD; it now loads on a helper thread (needed only at the switch back): FPGA ready 0.47 s.
5. **No temperature samples during a prefill.** The CLI sampled BAR0 `TEMP` per decode token only; a 1 Hz sampler
   thread now runs through every prefill (427 samples over a 432 s run).
6. **Quality runner parser** (§7).
7. **Page cache** (§3): the mock tests and image writes evict the GGUF from the page cache on this 32 GiB / HDD box;
   live timing requires a warm-up pass of the same text first.
8. **Mock completion timeout.** The first multi-chunk `--fpga-mock-dsp` replay stopped with `FpgaRing::wait: timeout
   after 10.0 s`: the offline mock executes prefill-sized K-quant descriptors in exact double arithmetic, and on a
   loaded host a 6-descriptor batch exceeded the board's 10 s completion timeout. Mock sessions now use a 1 h timeout
   (the live board keeps 10 s).

## 11. Conclusions and recommendations

1. **ADR 0007 is accepted and works on silicon with zero RTL / ABI changes**: phase-paired maps with one shared
   expert region, 0.06–0.15 s switches (medians 0.065 / 0.119 s), no residual state (§4), quality parity (§7). Prefilling on the decode map
   (WP-3.1b: 0.34× host) becomes **1.37× host (Exact) / 1.45× (fast-math)** at 32k.
2. **The ADR's 100 %-K-quant premise does not hold at 175 MHz**: the device and the 12-thread host run K-quant and
   PTQ1_0 experts at about the same rate, so the balanced split (q4k 0.48 / q6k 0.45, MoE host share 4) is the
   default; the closer the split gets to the proposal's 100 % K-quant, the slower (0.9 / 0.9: 59.5 tok/s, the slowest
   point measured; 1.0 / 1.0 itself was planned and verified on the mock but not timed, being further device-bound).
3. **Gate G5 32k ≤ 3 min (64k ≤ 6 min) is not met and cannot be met by host / device work placement alone**: the
   host-only operators already need 3.56 min (3.13 min with fast-math) at 32k; with ideal cross-operator pipelining
   the current device would still give ≥ 4.8–5.0 min. Closing the gap needs (a) a ~2–3× faster bit-exact host BF16
   `hc_*` GEMM and faster sparse FA, (b) cross-operator / micro-batch pipelining so the device (idle 57 % of every
   step) runs while the host computes `hc_gemv` / FA / recurrence (worth up to ~30 %), and (c) a faster device for
   K-quant / PTQ1_0 (RTL, outside this WP). Recommend re-baselining the G5 prefill gate against this measured floor
   or scheduling (a) + (b) as WP-3.3.
4. The decode-side G5 results of WP-3.1b are unaffected (the decode map, image and hash are unchanged at the default
   prefill shares).

## 12. Reproduce

```bat
:: build (vcvars64 + LLVM on PATH, cwd host\)
cmake --build build\release                     :: 0 warnings
:: paired image directory: hard links to the rebalanced decode image + the prefill phase image only
mkdir runs\fpga-images-adr7 & mklink /H runs\fpga-images-adr7\ch0.bin runs\fpga-images-rebal\ch0.bin & mklink /H runs\fpga-images-adr7\ch1.bin runs\fpga-images-rebal\ch1.bin
copy runs\fpga-images-rebal\manifest.json runs\fpga-images-adr7\ & copy runs\fpga-images-rebal\ddr4_map.json runs\fpga-images-adr7\
host\build\release\fpga_pack_weights.exe --out-dir runs\fpga-images-adr7 --prefill-only --bf16-raw --hc-down-fpga-frac 0.28 --hc-up-fpga-frac 0.25 ^
    --q4k-fpga-frac 0.38 --q6k-fpga-frac 0.47 --lm-fpga-frac 0.45 --bf16-fpga-frac 0.20 --f32-fpga-frac 0.65
:: (or a fresh directory with both images: --out-dir DIR --prefill instead of --prefill-only)
:: mock regression (no board)
host\build\release\test_fpga1768_backend.exe --skip-golden --phase-only --n-gen 16
:: live: E2E parity, sweeps, 32k campaign, quality + ppl + 64k (bash scripts, logs under runs\m5-prefill\)
bash runs/m5-prefill/e2e_parity.sh ; bash runs/m5-prefill/sweep.sh a_hot runs/m2b-prompts/hot_code.txt 8192 runs/m5-prefill/cfg_a.txt
bash runs/m5-prefill/g5_32k.sh ; bash runs/m5-prefill/post_campaign.sh
:: one 32k cold prefill by hand (prefill map auto, defaults)
host\build\release\tritfabric.exe --fpga --fpga-images runs\fpga-images-adr7 --fpga-moe-host-share 4 --fpga-chunks 32 ^
    --prompt-file runs\m2b-quality\ruler32k\prefix.txt --special --n-ctx 36864 --n-gen 0 --threads 12 --priority high --profile
```
