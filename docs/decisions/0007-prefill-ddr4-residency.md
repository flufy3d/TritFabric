# Decision 0007 — Phase-level static DDR4 residency for long Prefill (K-quant Trunk + shared hot MoE)

- **Date:** 2026-12-07 (proposed) · **2026-12-09 (accepted, WP-3.2)**
- **Status:** accepted — implemented and verified on the live FPGA 1768 (`tf_shell.sof` @ 175 MHz, 0 RTL / 0 ABI 1.0 changes); measured results in `reports/m5-prefill-adr0007-g5.md`
- **Extends:** `docs/decisions/0006-qwen4-specialized-engine.md` and the PCIe weight-streaming invariant in `AGENTS.md`.
- **Evidence (proposal):** WP-2.2a matrix-core RTL throughput & synthesis (`fpga/rtl/core/README.md` @ `8c1b251`), WP-2.0 live PCIe bulk DMA measurement (`reports/m4-wp20-hardware-precheck.md`: **7.105 GB/s H2D**), M3 64.6k real prefill profile (`reports/m3-host-engine-g3.md`), and M2b 40-layer expert hotness (`reports/m2b-expert-hotness.md`).
- **Evidence (ratification, silicon):** Gate G4 device rates (`reports/m4-gate-g4-onboard.md`), WP-3.1b live heterogeneous runs (`reports/m5-live-heterogeneous.md`), WP-3.2 phase-switch implementation and runs (`reports/m5-prefill-adr0007-g5.md`).

## Context

`AGENTS.md` enforces the invariant: *"PCIe carries hidden/partial tensors only. Never stream weights per token (including MoE misses and prefill)."*

In the frozen WP-2.1 Decode DDR4 map (`fpga/spec/ddr4_map_and_abi.md`), FPGA 1768's 4.50 GiB DDR4 holds:
- 50% of 40-layer Trunk (~0.70 GiB, incl. FOR-32 BF16 `hc_*`, K-quant GDN/QSA, F32 router);
- 50% of `lm_head` (~0.20 GiB Q6_K);
- 5,645 hottest routed experts (~3.63 GiB PTQ1_0).

During **Decode (`B=1`)** a row split of every class is right because both Host (42.8 GB/s) and FPGA (36.5 GB/s) are memory-bandwidth-bound (WP-3.1b rebalanced it in software: 20.85 tok/s at 64k).

During **long cold Prefill** (`T` = hundreds of tokens per chunk) the work is compute-bound and the two sides are very different per format. The proposal used WP-2.2a RTL estimates; the silicon numbers (G4, 175 MHz, both channels) are:

| Format | Device, measured (G4, 175 MHz) | Host i7-5820K 12 T (M3 prefill) | Prefill placement |
|---|---:|---:|---|
| `PTQ1_0` fused expert FFN | **0.23–0.25 TMAC/s** at `B = 4..16` (5,614 / 9,647 / 34,989 cycles at `B = 1 / 4 / 16`) | ~0.25 TMAC/s (`moe_ptq1` 4.03 ms/tok) | device ≈ host → split (hit/miss + host share) |
| `Q4_K` | **0.164 TMAC/s**, cycles ∝ ⌈B/4⌉ (4 tokens per weight pass) | ~0.19 TMAC/s (`gdn_gemv` 5.29 ms/tok) | device ≈ host → row split |
| `Q6_K` | **0.164 TMAC/s** at `B ≥ 8` (DDR-bound 33.6 GB/s at `B = 4`) | ~0.19 TMAC/s | device ≈ host → row split |
| `BF16_RAW` / `BF16_FOR32` (`hc_*`, indexer, `beta_alpha`) | token-serial: **1.51 / 0.93 GB/s at `B = 16`** (≈ 12 / 7 GMAC/s) | ~0.105 TMAC/s (`hc_gemv` 3.2–3.3 ms/tok) | **≥ 9× slower on the device → host only** |
| `F32` router | token-serial: 2.87 GB/s at `B = 16` | fast on the host | **host only** |
| `lm_head` (Q6_K) | — | used by the last row of a prompt only | **host only** |

WP-3.1b confirmed on silicon that prefilling on the decode map is a net loss: `hot_code` (4,476 tokens, chunk 512) ran at **18.9 tok/s with the FPGA (rebalanced decode map) vs 56.3 tok/s host-only**, because every BF16 / F32 row on the device costs `B×` per token in a prefill chunk.

## Decision

1. **A one-time phase-level static DDR4 map switch** before and after long cold prefill calls (default `N ≥ 4,096` tokens; `--fpga-prefill auto|on|off`) using the existing `OP_DMA_H2D_DDR` bulk path — **zero RTL or ABI 1.0 changes** (descriptors carry explicit DDR4 word addresses).
2. **Prefill map (`plan_phase_maps`, `prefill_split(q4k, q6k)`):**
   - only the **K-quant Trunk** on the device (`attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ple_key/value` of type Q4_K / Q6_K) at a configurable device share per format. The proposal put the whole K-quant trunk on the device (1.0 / 1.0 = 785.7 MiB, still selectable); on silicon the device's K-quant engines are about as fast as the 12-thread host, so the measured optimum is the balanced row split **q4k 0.48 / q6k 0.45 (368.8 MiB), the default** (WP-3.2 sweeps: 76.7 tok/s vs 59.5 at 0.9 / 0.9 on a 4,476-token prompt). Q6_K stripes stay whole 3-row bundles;
   - **every BF16 (`hc_*`, `hc_up`, indexer, `beta_alpha`), F32 router and `lm_head` row on the host** (0 % device);
   - **one shared hot-expert region:** the decode and prefill maps are planned as a pair and place the identical slot table at `expert_base = max(decode trunk end, prefill trunk end)`. When the prefill trunk fits below the decode map's own expert base (K-quant shares ≤ 0.94 with the WP-3.1b rebalanced decode split — the default 0.48 / 0.45 included), the decode map — hash `0x1282743E1491406E`, 5,860 slots, image — is unchanged and the prefill map simply reuses its expert region; at 1.0 / 1.0 the expert base rises to word 5,720,968 and the decode map keeps **5,796 slots** (vs 5,860 standalone; decode hotness hit 91.5 %).
3. **Switch protocol (`Fpga1768Backend::switch_map`):** clear BAR0 `MAP_HASH` → drop every device region → stream the target map's trunk words from a **host-RAM trunk image** through the two pinned staging banks (pool memcpy of the next bank overlaps the current bank's DMA) → D2H read-back of every 16th piece (+ first / last) against the image's piece XXH64 → set `MAP_HASH` → bind the map; the engine then re-plans every matrix's row split (`Qwen4Engine::replan_accel`) and the backend takes the phase's MoE host share. Into prefill the switch writes whole image pieces up to the prefill trunk end; back to decode it rewrites whole pieces up to the expert base, which restores every word the prefill direction touched, so the decode image stays verifiable piece by piece (residency check of the next process).
4. **Trunk images and host RAM:** `fpga_pack_weights --out-dir DIR --prefill [--prefill-q4k-frac F --prefill-q6k-frac F]` writes the paired decode image plus `prefill_ch0/1.bin` (words `[0, expert_base)` of the prefill map) and a manifest `prefill` record (map hash, split, piece XXH64s); with such an image `--fpga-prefill auto` is the default. At startup the session loads the prefill trunk image into host RAM (file, or live packing from the GGUF when no matching image exists, e.g. for share sweeps: 0.2 s warm) and reads the decode trunk prefix (whole decode-image pieces, manifest-verified) on a helper thread — it is only needed at the switch back. Both stay resident: **1,114 MiB at the default shares (370 MiB prefill + 744 MiB decode, 3.4 % of the 32 GiB host)**; 1,453 MiB at 0.9 / 0.9.
5. **Crash safety:** `MAP_HASH` is 0 whenever the DDR4 words match no map; a process that finds the prefill map resident (an earlier run ended inside a prefill) switches back to decode with the trunk words only instead of a full 4.5 GiB upload.
6. **MoE during prefill:** the device computes the resident (hot) experts of every chunk; the host computes the cold misses, the shared expert and a per-phase host share (`--fpga-prefill-moe-host-share K`, **default 4** = measured balance: per token the host takes its misses plus resident experts up to 4 of the 8; WP-3.1b's "no host share in prefill" assumed a much faster device); the shared-expert down projection runs on the host inside the device window (before the MoE join).
7. **Descriptor batching:** prefill descriptors of K-quant matrices carry multiples of 4 tokens (the engines take 4 tokens per weight pass) within `B·R ≤ 32,768` (a full 12,288-row `qkv_gate` takes 4 tokens per descriptor, not 5).
8. **Optional second-priority enhancement (not implemented):** session-hot expert refresh at the switch back to decode (rewrite a bounded set of cold slots with the prefill's hottest experts).

## Invariant Compliance

- **No per-token weight streaming:** weights stay static in FPGA DDR4 throughout every prefill call and throughout decode. The bulk DMA runs only at phase boundaries (once per long prompt), in the same class as the startup load.
- **No RTL / ABI 1.0 churn:** only existing opcodes (`OP_DMA_H2D_DDR`, `OP_DMA_D2H_DDR`, GEMM descriptors with explicit word addresses) and the existing BAR0 `MAP_HASH` scratch registers.
- **Numerics:** unchanged contract. With the mock executing M3 numerics, prefill on the prefill map → switch → decode is bit-identical to the host-only engine (CTest `fpga1768_phase_switch`); on silicon the device rows follow the DSP model (G4), and the live board equals the DSP-numerics mock bit for bit.

## Consequences (measured, WP-3.2 — details and the G5 verdict in `reports/m5-prefill-adr0007-g5.md`)

- **Switch cost on silicon** (default map, 11 prefill round trips): into prefill 370.1 MiB in 0.059–0.110 s (median
  0.065 s), back to decode 744.2 MiB in 0.116–0.152 s (median 0.119 s); with the sampled read-back and the engine
  re-plan 0.085 / 0.131 s (medians) — ~0.22 s per long prompt, 0.05 % of a 32k prefill. Weights cross PCIe only there.
- **Correctness:** live board == DSP-numerics mock through prefill map → switch → decode (64 / 64 logits rows); decode
  after the switch == a fresh decode-map-only process from the saved snapshot (32 / 32 rows); quality on silicon:
  32k RULER 7/7 + NoLiMa 3/3 with answers identical to the host, teacher-forced ΔNLL +0.0003 (CI ∋ 0).
- **Speed:** 32k cold prefill 7.21 min (Exact) / 6.77 min (fast-math) vs 9.85 min host-only (1.37× / 1.45×; prefilling
  on the decode map was 0.34×); 64k 14.4 min vs 19.7 min. The proposal's projection (64k ~5.5–7 min) assumed 0.82
  TMAC/s PTQ1_0 and 0.41 TMAC/s Q4_K on the device; the silicon delivers ~0.25 / 0.164 TMAC/s, i.e. about the
  12-thread host's rate on exactly the work the device can take. The host-only operators (BF16 `hc_*` GEMM, sparse
  FA, GDN recurrence, router / shared expert, PLE) need 3.56 min at 32k on their own, so Gate G5's prefill targets
  (32k ≤ 3 min, 64k ≤ 6 min) are not reachable by DDR4 residency / work placement alone; they need a faster host BF16
  GEMM, cross-operator pipelining (the device is idle 57 % of each step) and a faster device (RTL).
