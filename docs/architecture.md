# Architecture

> Status: locked target design (ADR 0006, 2026-12-06). Model-specialized for
> `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary). Measured host
> numbers are in `reports/m2-qwen4-port-assessment.md`; FPGA numbers are
> estimates until M3/M4 hardware measurements.

## 1. One-page dataflow

```text
token(s) B = 1 (decode) | B = 4..8 (speculative) | B = 32..256 (chunked prefill)
  │
  ├─ host: tokenizer / PLE n-gram lookup (13.11 GiB mmap) / token_embd (273 MiB)
  │        + zero-memory prompt/suffix n-gram drafter (optional)
  │
  ├─ repeat 10x: [3x GDN layer + 1x Full QSA Attention layer] (40 layers total)
  │     ├─ Hyper-Connections (hc_attn_down_inject / up, 645 MiB BF16):
  │     │     50% Host (AVX2) ∥ 50% FPGA (lossless BF16 exponent unpack + DSP)
  │     ├─ Attention or GDN block:
  │     │     ├─ Trunk projections (Q6_K / Q4_K / BF16): 50% Host ∥ 50% FPGA (TP)
  │     │     ├─ GDN layers (30): Host f32 DeltaNet recurrence (60 MiB state, ~4.4 ms)
  │     │     └─ Full-Attn layers (10): Host QSA indexer + parallel Top-512 +
  │     │        compact kv_rows GQA-8 sparse FA over Q8 KV (2048 selected tokens)
  │     ├─ Router (ffn_gate_inp, 80 MiB F32): 50% Host ∥ 50% FPGA → 8 expert IDs
  │     ├─ MoE FFN (8 routed PTQ1_0 experts + 1 shared expert):
  │     │     ├─ FPGA: computes all HIT routed experts (55% resident = 3.60 GiB)
  │     │     │        with hardwired FWHT-512 + ALM ternary core
  │     │     ├─ Host: SIMULTANEOUSLY computes MISS routed experts + shared expert
  │     │     └─ PCIe all-reduce: 4–8 KiB hidden / partial (ZERO weight streaming)
  │     └─ Hyper-Connections (hc_ffn_down_inject / up) + residual
  │
  └─ output.weight (lm_head, 398 MiB Q6_K):
        50% Host (124k vocab) ∥ 50% FPGA (124k vocab) → merge Top-K logits → sample
```

**Core principle:** Host owns **all state, control, GDN, QSA, KV/FA, PLE, and
50% of dense matmuls + cold MoE misses**. FPGA 1768 is a **single specialized
dual-format streaming matrix core** owning **50% of Trunk/`lm_head` + 55% of
hot routed experts**. Weights are static in each DDR; **PCIe carries only
activations and partial sums (4–8 KiB/sync)**.

## 2. Resource & memory split

| Resource | Host (`i7-5820K`, 32 GiB DDR4, 42.8 GB/s) | FPGA 1768 (`10AX115`, 4.50 GiB DDR4 raw, 36.4 GB/s) |
|---|---|---|
| PLE n-gram table | 13.113 GiB Q5_0 (mmap, lookup-only) | none |
| `token_embd` | 272.8 MiB Q4_K (lookup-only) | none |
| 40-layer Trunk | ~0.80 GiB (50% TP shard) | **~0.70 GiB** (50% TP shard, BF16 lossless-packed) |
| `lm_head` (`output.weight`) | ~0.20 GiB (50% vocab) | **~0.20 GiB** (50% vocab) |
| Routed experts (PTQ1_0) | 6.562 GiB full (computes ~2–3 misses/layer) | **~3.60 GiB** (~55% hottest experts resident) |
| Q8_0 KV cache | Full Q8: 64k ≈ **0.70 GiB**, 128k ≈ 1.40 GiB | none |
| QSA Indexer K-cache | 64k ≈ **40 MiB** (10 layers × 16k pools × 128) | none (only ~2.6 ms on CPU) |
| GDN f32 state | **60 MiB** (30 layers × 2 MiB f32) | none (only ~4.4 ms on CPU) |
| Compute | C++20/Clang/AVX2/Xbyak + GDN + QSA + FA | Single dual-format matrix core (`B = 1..64`) |
| Link | PCIe Gen3 x8 (7.1 GB/s H2D/D2H, 13.0 duplex) | Polling ring, 4–8 KiB activations/partials only |

**Why 72-bit raw DDR4 on FPGA:** The board has 2 × 72-bit DDR4-2133 channels
(5 GiB physical, **4.50 GiB reachable**, **36.4 GB/s** measured in lab
`05_ddr4`). Disabling ECC for read-only weights recovers +12.5% capacity
(4.0 → 4.5 GiB, ~760 extra hot experts) and +12.5% real payload bandwidth
(32.4 → 36.4 GB/s).

**Why no GDN / QSA / KV / FA RTL:** 2048/4k/8k profiling proved `GATED_DELTA_NET`
is only **4.37 ms**, `LIGHTNING_INDEXER` scales to **~2.6 ms at 64k**, and QSA
selected KV is only **21.25 MiB/token** (~3–5 ms with a compact `kv_rows` GQA-8
AVX2 kernel). Keeping all stateful and nonlinear operators on Host cuts FPGA
RTL complexity in half with negligible latency cost.

## 3. Model shape & per-token budgets (`AitherZeal-35B-v2-PTQ1_0-MoTE`)

| Item | Value |
|---|---:|
| Layers | 40 = 30 GDN + 10 full QSA attention (3 GDN + 1 QSA × 10) |
| Hidden / HC | `d_model = 2048`, `HC = 4` (8192 stream width), `low_rank = 256` |
| MoE | 256 routed experts, 8 active + 1 shared; `expert_ff = 512`, `FWHT-512` |
| Full attention | 16 Q heads, 2 KV heads (GQA-8), `head_dim = 256` |
| QSA indexer | 4 Q heads / 1 K head, `dim = 128`, `compress_ratio = 4`, `top_k = 2048` |
| GDN | 32 v-heads, 16 k-heads, `state_size = 128`, `inner_size = 4096`, `conv = 4` |
| Vocab | 248,320 |
| Active weight stream (`B=1`) | **2.347 GB/token** (1.710 Trunk + 0.417 `lm_head` + 0.220 MoE) |
| Active MACs (`B=1`, decode) | ~3.03 GMAC/token (~2.03 Trunk/`lm_head` + ~1.00 MoE) |
| 32k / 64k cold prefill MACs | ~86 TMAC / ~175 TMAC |
| 64k Q8 KV (full / QSA read) | ~0.70 GiB resident / **21.25 MiB/token** read |

## 4. Dedicated Host inference engine (`host/`)

Per ADR 0006, TritFabric builds its own **model-specialized C++20 inference
engine** in `host/`. `flufy3d/llama.cpp` (`feat/qsa-sparse-decode`) is kept
strictly as the **correctness verification oracle and baseline**.

### Toolchain & kernel hierarchy

1. **Language & Build**: **C++20**, **Clang/LLVM** (`clang++` + `lld-link`),
   compiled with **LTO** (ThinLTO/FullLTO) and **PGO** (`llvm-profdata` guided
   by 32k/64k decode + prefill profiles).
2. **Primary Kernels — SIMD Intrinsics**: AVX2 / FMA / F16C / BMI2 intrinsics
   tuned specifically for Haswell-E (`i7-5820K`, 6C/12T, 15 MiB L3, 4-ch DDR4):
   - Compact `kv_rows` **GQA-8 sparse FlashAttention** (loads 1 K/V block once
     and scores all 8 Q heads simultaneously in YMM registers; target ~3–5 ms at
     64k vs 31 ms in `llama.cpp`).
   - Parallel **QSA indexer + Top-512** (eliminates single-threaded `TOP_K` and
     redundant `GET_ROWS` kpool copy; target ~5–6 ms at 64k).
   - Exact **f32 GDN DeltaNet** recurrence (~4.0 ms).
   - Fused **Hyper-Connection** (`hc_pre` / `hc_post`), **RMSNorm**, **RoPE**,
     **SwiGLU**, and **FWHT-512** (eliminating intermediate `CPY` tensors).
   - Zero-overhead **static execution loop** with 6-thread physical-core spin
     barriers for decode (and 8–12 threads for prefill GEMM), eliminating the
     ggml graph build/plan/thread-wake gap (<2 ms target).
3. **Dynamic Specialized Kernels — Xbyak**:
   - Runtime JIT-generated x86-64 AVX2 microkernels via **Xbyak** for fixed
     Qwen4 shapes (`K = 2048, 512, 4096, 8192`) and multi-query batching
     (`B = 1, 4, 8, 16, 32`):
     - Register-blocked `PTQ1_0` (5-trit/byte and optional 2-bit/trit hot
       cold-expert cache) with fused `FWHT-512`.
     - `Q6_K`, `Q4_K`, and `BF16` GEMV/GEMM kernels targeting 38–40 GB/s in
       decode and >200 GMAC/s in prefill.
4. **Hand-Written Assembly**:
   - **Strictly profile-gated.** Only introduced when `perf`/VTune/QPC
     profiling proves Clang+Xbyak leaves measurable register spills, port
     imbalance, or decode-stall headroom on a top hotspot.
5. **Oracle & Parity Harness (`tests/`)**:
   - Layer-by-layer tensor dump comparison (`max_abs`, `rel_L2`, cosine) and
     greedy token-stream equivalence against `flufy3d/llama.cpp` at 2048, 8k,
     and 32k/64k.

## 5. Specialized FPGA 1768 design (`fpga/`)

Target silicon: Altera Arria 10 `10AXF40GAA` (10AX115 class) — **427,200 ALMs,
1,518 DSPs, 2,713 M20K (6.8 MiB) + 1.6 MiB MLAB = 8.4 MiB on-chip SRAM**.

Because Arria 10 DSP blocks are statically configured at compile time (FP32 vs
fixed-point), the specialized design partitions the chip cleanly into **one
unified descriptor-driven dual-format matrix core**:

1. **PTQ1_0 Ternary Matrix Engine (ALM-based, ~160–200K ALMs)**:
   - **4,096–6,144 ternary add/sub lanes @ 200 MHz** (~0.8–1.2 TMAC/s peak).
   - Hardwired **9-stage butterfly FWHT-512** on input/output, fused SwiGLU,
     and router-weight accumulation.
   - Supports `B = 1` (decode), `B = 4..8` (speculative verify), and
     `B = 16..64` (chunked prefill weight reuse).
2. **Unified Q4_K / Q6_K / BF16 Matrix Engine (~1,024–1,280 Fixed-Point DSPs)**:
   - Configured in dual 18×18 / packed INT8 mode @ 250 MHz (~0.5–1.0 TMAC/s).
   - Streaming unpackers right at the 2 × 576-bit DDR4 EMIF interfaces:
     - `Q4_K` & `Q6_K` dequantize on the fly into DSP inputs.
     - **Bit-exact lossless BF16 exponent decoder** (reduces `hc_*` BF16 DDR
       traffic by ~25–35% with zero accuracy loss); 8-bit BF16 significands
       multiply exactly in 18×18 fixed-point DSPs via block shared exponent.
3. **Scalar / Accumulation Assist (~128–256 Hard FP32 DSPs)**:
   - Final per-group scale/accumulation, router F32 dot products, partial-sum
     reduction, and `lm_head` Top-K filter (returns only Top-32 logits + indices
     instead of 124k floats).
4. **On-Chip SRAM (~6.2 MiB available M20K after shell)**:
   - Double-buffered weight prefetch FIFOs from both DDR4 channels.
   - Large multi-token activation buffer (`B = 1..64 × 2048`) to keep all lanes
     fed during prefill and speculative verification.
5. **PCIe Polling Ring**:
   - Gen3 x8 (`7.1 GB/s` H2D/D2H, `13.0 GB/s` duplex, ~4 µs per 4 KB measured).
   - Pinned host memory ring + MMIO doorbell + user-space polling (zero OS
     interrupts per layer).
   - ~120 small transfers/token (`4–8 KiB` each ≈ 1.0–1.5 MiB/token total) →
     target **< 1.5 ms/token** sync overhead.
   - Startup one-time weight load (~4.50 GiB at 7.1 GB/s ≈ **~0.65 s**).
6. **Thermal & Power**:
   - Active direct airflow mandatory (board reached 130°C without fan vs 48°C
     with fan in lab tests); on-die temperature sensor telemetry monitored
     during prefill bursts.

### Image input (host-only, optional)

Pictures never touch the FPGA map or the PCIe protocol. The model's vision tower (`mmproj-Qwen4-35B-A3B-*.gguf`, a
27-layer ViT + 2 x 2 merger, 0.45 B parameters) is a separate host library (`host/src/vision/`, `tritfabric_vision`):
image file -> `stb_image` -> Pillow bicubic resize to a multiple of 32 px -> tower -> one 2048-wide embedding row per
32 x 32 pixels. The trunk then runs those rows as **image cells** (`Qwen4Engine::forward_image`): the same 40 layers,
the same host / FPGA row split, the same KV / indexer / GDN state as text cells; only the input embedding (the tower's
row instead of a `token_embd` row) and the rotary position (2-D M-RoPE, `StateCache::ImageSpan`) differ. The n-gram
PLE lookup sees the image token. Hidden / partial tensors on PCIe are unchanged in shape and count.

Cost on the dev box: 2.5 s of tower for a 240-token picture, 14.4 s for 1,000 tokens, plus the trunk prefill of those
tokens (reports/m7-image-input.md). A text-only run loads and executes none of it.

## 6. Precision and numerics

| Item | Format | Notes |
|---|---|---|
| Routed experts | PTQ1_0 (1.75 bpw) + FWHT-512 | Bit-exact unpack on Host & FPGA |
| Trunk (`hc_*`, `indexer`, `beta_alpha`) | BF16 (lossless exponent-packed on FPGA) | Bit-exact vs BF16 |
| Trunk (`attn_qkv_gate`, `lm_head`, etc.) | Q6_K / Q4_K / F32 | Exact dequant parity vs `llama.cpp` |
| PLE n-gram table | Q5_0 | Lookup-only, exact hash parity |
| KV cache | Q8_0 (full retention, no eviction) | Host DRAM |
| GDN state | IEEE-754 f32 (no quantization) | Host DRAM |
| Partial sums on PCIe | f32 / bf16 | Validated against oracle |
| Vision tower (optional `mmproj`) | Q8_0 / F16 weights, f32 activations (Q8_0-quantized per product as ggml does) | Host only; bit-exact vs the oracle's `mtmd` (embeddings and intermediates) |

## 7. What is deliberately NOT here

- No training, fine-tuning, distillation, pruning, or QAT.
- No KV eviction, pure sliding window, or token merging.
- No GDN state quantization.
- **No GDN, QSA Indexer, KV cache, or FlashAttention RTL on FPGA** (all proven
  fast on Host CPU).
- No per-token weight streaming over PCIe (not even for MoE misses or prefill).
- No GPU dependency in the deployment path (3070 optional for dev/measurement
  only).
- No general-purpose multi-model compiler/graph framework in `host/` or `fpga/`
  — everything is specialized exclusively for Qwen4-35B-A3B (`qwen4exp`).
