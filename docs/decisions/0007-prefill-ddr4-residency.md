# Decision 0007 — Phase-level static DDR4 residency for long Prefill (100% K-quant Trunk + hot MoE)

- **Date:** 2026-12-07
- **Status:** proposed (pending M4 Gate G4 hardware measurements and M5 integration)
- **Extends:** `docs/decisions/0006-qwen4-specialized-engine.md` and the PCIe weight-streaming invariant in `AGENTS.md`.
- **Evidence:** WP-2.2a matrix-core RTL throughput & synthesis (`fpga/rtl/core/README.md` @ `8c1b251`), WP-2.0 live PCIe bulk DMA measurement (`reports/m4-wp20-hardware-precheck.md`: **7.105 GB/s H2D**), M3 64.6k real prefill profile (`reports/m3-host-engine-g3.md`), and M2b 40-layer expert hotness (`reports/m2b-expert-hotness.md`).

## Context

`AGENTS.md` enforces the invariant: *"PCIe carries hidden/partial tensors only. Never stream weights per token (including MoE misses and prefill)."*

In the frozen WP-2.1 Decode DDR4 map (`fpga/spec/ddr4_map_and_abi.md`), FPGA 1768's 4.50 GiB DDR4 holds:
- 50% of 40-layer Trunk (~0.70 GiB, incl. FOR-32 BF16 `hc_*`, K-quant GDN/QSA, F32 router);
- 50% of `lm_head` (~0.20 GiB Q6_K);
- 5,645 hottest routed experts (~3.63 GiB PTQ1_0).

During **Decode (`B=1`)**, this 50/50 split is optimal because both Host (42.8 GB/s) and FPGA (36.5 GB/s) are memory-bandwidth-bound.

However, WP-2.2a RTL throughput analysis (`8c1b251`, 200 MHz × 2 channels) reveals a sharp asymmetry during **long cold Prefill (`B >= 8`)**, which is compute-bound:

| Format | WP-2.2a RTL (200 MHz, 2 ch) | i7-5820K 12T (measured 64k prefill) | Prefill fit |
|---|---:|---:|---|
| `PTQ1_0` (MoE) | **0.82 TMAC/s** (`4 tok/pass`) | ~0.25 TMAC/s | Strongly favors FPGA |
| `Q4_K / Q6_K` (GDN/QSA) | **0.205 TMAC/s** (WP-2.2b Q4_K 2× → **0.41**) | ~0.19 TMAC/s | Balanced / favors FPGA |
| `BF16_FOR32` (`hc_*`, indexer, `beta_alpha`) | **0.013 TMAC/s** (token-serial) | **~0.105–0.170 TMAC/s** | **8× slower on FPGA → keep on Host** |
| `F32` (router) | **0.014 TMAC/s** (token-serial) | fast on Host | **Keep on Host** |
| `lm_head` (Q6_K) | 199 MiB | used only on final 1 token | **Not needed during prefill** |

Keeping the Decode 50/50 map during Prefill wastes FPGA DDR4 capacity on `lm_head`, `hc_*`, and `router` (which either aren't used or run 8× slower on FPGA), while leaving 50% of the heavy K-quant Trunk on the CPU.

## Decision

1. **Permit a one-time phase-level static DDR4 map switch** before and after long cold Prefill sessions (`N >= 4,096` tokens) using the existing `OP_DMA_H2D_DDR` bulk DMA path — **zero RTL or ABI 1.0 changes required** (descriptors carry explicit DDR4 word addresses).
2. **Prefill static DDR4 map (4.50 GiB):**
   - **100% of K-quant Trunk** (`attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ple_key/value`): **~785.7 MiB** (adds the Host's 393 MiB K-quant half);
   - **Evict from FPGA during Prefill** (computed exclusively on Host): `hc_*` BF16, `indexer`, `ssm_beta_alpha`, `output_hc_*`, `router` F32, and `lm_head` (**~492 MiB** freed);
   - **Routed experts (`PTQ1_0`)**: net +~100 MiB recovered → expands from 5,645 to **~5,795 resident experts** (~56.6% of all 10,240 experts).
3. **Switch overhead and Host RAM budget:**
   - Entering Prefill writes **~393 MiB** (~**0.06 s** at measured 7.105 GB/s H2D); restoring the Decode map writes **~492 MiB** (~**0.07 s**); total round-trip switch cost **~0.15 s** — negligible compared to a multi-minute 32k/64k cold prefill.
   - Because M3 64k peak RSS is **8.04 GiB** (already including mmap-resident weights) on a 32 GiB host, keeping the ~492 MiB pre-packed Decode/Prefill differential image in Host RAM requires < 2% of free RAM and avoids on-the-fly repacking from GGUF.
4. **Micro-batch sizing & Host ∥ FPGA pipeline:**
   - Prefer `B = 8` or `B = 16` micro-batches during Prefill: DDR4 is already fully amortized (< 40% of 36.5 GB/s even with WP-2.2b Q4_K 2× MAC), while avoiding the `B × rows_per_ch <= 32,768` Result RAM split penalty of `B = 64` (1–2 descriptors per `qkv_gate` instead of 12).
   - Overlap ubatch `k` Host work (`hc_*`, router, shared expert, cold MoE misses, GDN recurrence, QSA FA) with ubatch `k+1` FPGA K-quant/MoE execution and PCIe D2H result writeback (~4.4 MB/tok).
5. **Optional second-priority enhancement (session-hot decode refresh):**
   - When restoring the Decode map after a long cold Prefill, Host may optionally overwrite a bounded set of cold expert slots with the top session-hot experts observed during that Prefill (mitigating cross-domain LOO hit-rate drops from 58.4% back toward the measured 89.25% prefill→decode transfer rate).

## Invariant Compliance

- **No per-token weight streaming:** Weights remain strictly static in FPGA DDR4 throughout the entire Prefill phase and throughout the entire Decode phase. The ~0.15 s bulk DMA occurs strictly at phase boundaries (once per multi-thousand-token prompt), identical in class to the 0.68 s startup weight load.
- **No RTL / ABI 1.0 churn:** Existing `OP_DMA_H2D_DDR` and `TfFpgaDesc` already support arbitrary DDR4 word ranges.
- **No quality change:** All computations remain bit-exact to the M3 / WP-2.1 numerical contract.

## Consequences & Gates

- Combined with WP-2.2b Q4_K 2× MAC and Host Prefill fixes (`gdn_recurrence_rows` row interleaving, Host `hc_*` GEMM tuning, and Pool-Centric `qsa_fa` if validated by `--qsa-overlap`), projected 64k cold Prefill narrows to **~5.5–7 min (estimate)**, aligned with Gate G5 (**32k ≤ 3 min**, **64k ≤ 6 min**).
- Must be ratified against measured G4 FPGA throughput before implementation in M5 (WP-3.2).
