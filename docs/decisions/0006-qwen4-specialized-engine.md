# Decision 0006 — Pivot to specialized Qwen4-35B-A3B engine (custom C++20 host + single FPGA matrix core)

- **Date:** 2026-12-06
- **Status:** accepted
- **Supersedes:** the 27B dense deployment target in `docs/decisions/0001-scope.md`,
  the llama.cpp-as-deployment-runtime decision in `docs/decisions/0002-llama-fork.md`
  (llama.cpp is now the correctness oracle and baseline), and the paused state of
  `docs/decisions/0005-withdraw-10-14-target.md`.
- **Evidence:** `reports/m2-qwen4-port-assessment.md`, 2048/4k/8k per-op and
  per-weight-type CPU profiles (`runs/qwen4-profile/`), 32k prefill/decode
  measurement, and GGUF header tensor audit of
  `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`.

## Context

ADR 0005 paused the Bonsai 2.5 27B dense route after measured replay capped it
at 2.3–3.1 tok/s at 64k due to its 6.0 GB/token weight stream and 303 ms host
non-FFN floor.

We verified and profiled the 3B-active MoE candidate
`AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (Qwen4-35B-A3B ternary, 40 layers = 30 GDN
+ 10 full QSA attention, d=2048, 256 routed experts / 8 active, 1 shared expert,
20B PLE n-gram table):

1. **Active weight traffic is 2.35 GB/token** (excluding lookup-only `PLE`
   13.11 GiB and `token_embd` 273 MiB):
   - 40-layer dense trunk: **1.592 GiB (1.710 GB)** — BF16 (`hc_*` 645 MiB,
     indexer 25 MiB, etc.), Q6_K (`attn_qkv_gate` 492 MiB, `shexp` 28 MiB),
     Q4_K (`ssm_out` 135 MiB, `attn_q/o` 135 MiB, `shexp` 45 MiB), F32 (`router`
     80 MiB).
   - `output.weight` (`lm_head`): **0.389 GiB (0.417 GB)** Q6_K.
   - 8 active routed ternary experts: **0.205 GiB (0.220 GB)** PTQ1_0 (9.4% of
     active bytes).
2. **Measured CPU-only performance (`flufy3d/llama.cpp` @ `104431274`, `-t 6`,
   Q8 KV, `-fa on`):**
   - 2048 warm decode: **8.0 tok/s** (116.7 ms/tok profile wall; `MUL_MAT` 60.7 ms
     at **35.1 GB/s**, `MUL_MAT_ID` PTQ1_0 24.8 ms at only **8.9 GB/s**,
     `GATED_DELTA_NET` **4.01 ms**, ggml gap **13.7 ms**).
   - 4k / 8k QSA sparse decode: **6.1 / 6.4 tok/s** (`162.9 / 155.7 ms/tok`),
     exact needle retrieval at 50% depth (`4182-ALPHA` / `7394-OMEGA`).
   - 32k single run: **15.3 tok/s prefill (35.5 min)**, **5.0 tok/s decode**,
     peak RSS **8.99 GB**, coherent summary.
   - Per-op scaling (`4k → 8k`, extrapolated to 64k):
     - `LIGHTNING_INDEXER` (10 layers): `0.20 → 0.36 ms` → only **~2.6 ms at 64k**.
     - `TOP_K + TOP_K_MASK + GET_ROWS`: `1.38 → 2.09 ms` → **~12.0 ms at 64k**
       (single-threaded `TOP_K` + redundant `pooled` copy).
     - `FLASH_ATTN_EXT` (`kv_rows=0` full mask): `16.47 → 17.44 ms` (+0.97 ms/4k)
       → **~31.0 ms at 64k** (only 21 MiB selected Q8 KV read at 1.3 GB/s due to
       unoptimized masked path).
     - `GATED_DELTA_NET` (30 layers f32): flat **4.37 ms**.

These measurements prove three architectural facts:

- **Host is bandwidth-bound on Trunk (`35.1 GB/s`), compute-bound only on
  PTQ1_0 MoE (`8.9 GB/s`) and unoptimized masked FA.** Splitting Trunk +
  `lm_head` 50/50 across Host (42.8 GB/s) and FPGA 1768 (36.4 GB/s 72-bit raw)
  effectively doubles memory bandwidth to ~70–75 GB/s.
- **No GDN, QSA Indexer, KV, or FlashAttention RTL is needed.** All four stay
  fast on Host (`GATED_DELTA_NET` 4.4 ms, optimized GQA-8 `kv_rows` FA ~3–5 ms,
  parallel QSA indexer/top-k ~5–6 ms).
- **Splitting Trunk 50/50 frees ~3.60 GiB of FPGA DDR4 for 55% of all routed
  experts.** Hot hits run on FPGA while misses + shared experts run
  simultaneously on Host — zero weight streaming over PCIe.

## Decision

1. **Pivot active deployment target to `AitherZeal-35B-v2-PTQ1_0-MoTE`
   (Qwen4-35B-A3B ternary).** The Bonsai 27B route remains archived on
   `backup/route-27b-dense-fpga`.
2. **Build a dedicated, model-specialized host inference engine in `host/`.**
   - Language & toolchain: **C++20**, **Clang/LLVM** with **LTO + PGO**.
   - Compute stack: **AVX2/FMA/F16C/BMI2 SIMD intrinsics** as the primary kernel
     layer, **Xbyak** for dynamically specialized x86 microkernels (fixed Qwen4
     shapes, register-blocked PTQ1_0 / Q4_K / Q6_K / BF16 / GQA-8 sparse FA),
     and **hand-written assembly** strictly reserved for profiling-confirmed
     bottlenecks.
   - **Retain `flufy3d/llama.cpp` (`feat/qsa-sparse-decode`) as the correctness
     verification oracle and performance baseline.** Every layer and end-to-end
     token stream of the custom engine is verified against `llama.cpp`.
3. **Specialize FPGA 1768 RTL to one target model and one hardware core:**
   - **Single dual-format streaming matrix core**: ALM ternary array (`PTQ1_0`
     with hardwired `FWHT-512`) + statically configured fixed-point DSP array
     (`Q4_K`, `Q6_K`, `BF16` with bit-exact lossless exponent unpacking),
     supporting `B = 1..64` weight reuse for decode, speculative verification,
     and chunked prefill.
   - **4.50 GiB DDR4 (72-bit raw, ECC disabled for read-only weights, 36.4 GB/s)**:
     ~0.70 GiB 50% Trunk + ~0.20 GiB 50% `lm_head` + **~3.60 GiB hot routed
     experts (~55% of all 10,240 experts)**.
   - **Zero weight streaming over PCIe:** PCIe carries 4–8 KiB activations and
     partial sums via a user-space polling ring (no per-layer OS interrupts).
   - **Host owns state and control:** Q8 KV cache (64k ≈ 0.70 GiB), f32 GDN
     state (60 MiB), QSA indexer/selection, PLE n-gram lookup, cold expert
     co-execution, and speculative drafting (prompt/suffix n-gram first).
4. **Preserve strict gate discipline:**
   - Complete 32k quality screening (RULER/NoLiMa subset) and expert-hotness
     profiling before committing RTL.
   - Ship and verify the standalone C++20 Host engine first (target: **~9.5–10.5
     tok/s** at 64k CPU-only, bit-parity against `llama.cpp`), which also serves
     as the Host half and numerical oracle for the FPGA integration.
   - Target with FPGA 1768 (estimates): **17.5–19 tok/s** at 64k `B=1`,
     **30–36 tok/s** with `B=4` speculative verification, and **1–3 min** cold
     prefill at 32k/64k.

## Consequences

- Host runtime code now lives directly in `host/` inside TritFabric rather than
  only as patches in `flufy3d/llama.cpp`.
- `flufy3d/llama.cpp` stays minimal and clean as the reference oracle.
- FPGA RTL scope is dramatically narrowed (no GDN, QSA, KV, or FlashAttention
  RTL), reducing Quartus timing-closure and verification risk while targeting
  maximum throughput for both decode and prefill.
- Hard invariants remain intact: inference-only (no training/pruning), full Q8
  KV (no eviction), f32 GDN state, no GPU dependency, and no per-token weight
  streaming over PCIe.
