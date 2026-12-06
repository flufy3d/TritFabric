# TritFabric

**A specialized heterogeneous LLM inference engine (custom C++20/Clang/AVX2/Xbyak host + Arria 10 FPGA 1768) for ultra-long-context ternary MoE inference — without retraining or GPUs.**

> **Status: architecture locked (ADR 0006, 2026-12-06).** Baseline verification
> and per-op/per-type profiling at 2048, 4k, 8k, and 32k are complete on the
> target host (`reports/m2-qwen4-port-assessment.md`). Next up: M2b quality &
> expert-hotness gate, followed by the standalone C++20 host engine (`host/`)
> and specialized FPGA matrix core (`fpga/`).

TritFabric targets a specific, deliberately cheap machine:

- **Host:** Intel i7-5820K (Haswell-E, 2014, 6C/12T, AVX2/FMA/F16C/BMI2), 32 GB
  DDR4-2133 (4-channel, 42.8 GB/s measured). **No GPU dependency.**
- **Accelerator:** Microsoft FPGA 1768 / Catapult v3 "Longs Peak" (Arria 10
  10AX115 class: 427K ALMs, 1,518 DSPs, 8.4 MiB on-chip SRAM), 4.50 GiB DDR4
  (72-bit raw, 36.4 GB/s measured), PCIe Gen3 x8 (7.1 GB/s H2D/D2H, 13.0 GB/s
  duplex).
- **Model:** `AitherZeal-35B-v2-PTQ1_0-MoTE` (**Qwen4-35B-A3B ternary MoE**),
  40 layers (30 GDN + 10 full QSA attention), `d = 2048`, 256 routed experts
  (8 active, PTQ1_0 1.75 bpw, FWHT-512) + 1 shared expert, 20B PLE n-gram table.
  Active weights: **2.347 GB/token** (1.710 GB trunk + 0.417 GB `lm_head` +
  0.220 GB active experts).

*(The earlier Bonsai 2.5 27B dense route reached 2.3–3.1 tok/s in measured
replay and is archived on `backup/route-27b-dense-fpga`; see ADR 0005 & 0006.)*

## Why this design works

Profiling `flufy3d/llama.cpp` at 2048, 4k, 8k, and 32k revealed that on
Qwen4-35B-A3B:

- Host already sustains **35.1 GB/s** on the dense Trunk (`BF16/Q6_K/Q4_K/F32`)
  and runs all 30 layers of f32 GDN in **4.37 ms** and 10 layers of 8k QSA
  indexer in **0.36 ms** (~2.6 ms at 64k).
- Host bottlenecks are **PTQ1_0 MoE experts** (26.5 ms for 220 MB = 8.9 GB/s),
  unoptimized `kv_rows=0` masked FlashAttention (16.5–31 ms for only 21 MiB of
  selected Q8 KV), and `ggml` dispatch overhead.

Therefore, instead of a complex full-model FPGA or a generic framework:

- **`host/` (Standalone C++20 Engine):** Built with **Clang/LLVM (LTO + PGO)**,
  **AVX2 SIMD intrinsics**, **Xbyak** JIT microkernels for fixed Qwen4 shapes,
  and profile-gated hand-written assembly. Owns Q8 KV (64k ≈ 0.70 GiB), f32 GDN
  state (60 MiB), QSA selection, compact `kv_rows` GQA-8 FA, PLE lookup, 50% of
  Trunk/`lm_head`, and cold MoE misses. `flufy3d/llama.cpp` is retained as the
  **correctness oracle and baseline**.
- **`fpga/` (Single Specialized Dual-Format Matrix Core):** Holds **50% Trunk
  (~0.70 GiB, lossless BF16 exponent packed) + 50% `lm_head` (~0.20 GiB) + 55%
  hot routed experts (~3.60 GiB)** in 4.50 GiB DDR4. Uses ALM ternary lanes
  (`PTQ1_0` + hardwired `FWHT-512`) and fixed-point DSPs (`Q4_K/Q6_K/BF16`)
  supporting `B = 1..64` (decode, speculative verify, and chunked prefill).
  **No GDN, QSA, KV, or FlashAttention RTL.**
- **Zero weight streaming over PCIe:** FPGA runs hit experts while Host
  simultaneously runs missed cold experts + shared experts; PCIe transfers only
  4–8 KiB activations/partials via a polling ring.

## Target performance (64k context, Q8 full KV)

| Configuration | 64k Decode (`B=1`) | 64k Decode (`B=4` spec) | 32k / 64k Prefill | Status |
|---|---:|---:|---:|---|
| Baseline `llama.cpp` (`-t 6 -tb 8`) | ~5.3–5.6 tok/s | — | ~30 / ~60 min | Measured (2048/4k/8k/32k) |
| **M3 Custom C++20 Host (`host/`, zero RTL)** | **~9.5–10.5 tok/s** | ~12–15 tok/s | ~15–20 / ~30–40 min | Estimate (replay) |
| **M5 Host + Specialized FPGA 1768** | **~17.5–19 tok/s** | **~30–36 tok/s** | **~1–1.5 / ~2–3 min** | Estimate (replay) |

## Hard constraints

- **Inference only.** No training, distillation, pruning, or QAT.
- **No GPU dependency.** Deployment is strictly CPU + 1768.
- **Full Q8 KV retention.** No pure sliding window or irreversible eviction.
- **f32 GDN state.** No recurrent-state quantization.
- **Zero per-token weight streaming over PCIe.**
- **Quality & host gates before RTL.**

## Repository map

| Path | Contents |
|---|---|
| [`docs/plan.md`](docs/plan.md) | Milestones, gates, risks, fallbacks (source of truth) |
| [`docs/architecture.md`](docs/architecture.md) | Dataflow, 4.5 GiB DDR map, C++20/Xbyak host & FPGA matrix core |
| [`docs/decisions/`](docs/decisions/) | Immutable ADRs (`0001`–`0006`) |
| [`docs/research/`](docs/research/) | Qwen4, QSA, host-kernel, and long-context research notes |
| [`reports/`](reports/) | Measured baselines, profiles, and post-mortems |
| [`configs/`](configs/) | Model (`qwen4-35b-a3b-mote.yaml`) & hardware manifests |
| [`host/`](host/) | Standalone C++20/Clang/AVX2/Xbyak specialized inference engine |
| [`fpga/`](fpga/) | Specialized Arria 10 dual-format matrix core RTL & Quartus project |
| [`experiments/`](experiments/) | Pre-registered experiments |
| [`benchmarks/`](benchmarks/) | Reusable host/end-to-end benchmarks |
| [`tests/`](tests/) | Oracle numerical-parity (`llama.cpp`) and contract tests |
| `models/`, `runs/` | Local weights and outputs (git-ignored) |

## License

Original TritFabric code and docs are MIT-licensed (see [`LICENSE`](LICENSE)).
Qwen4-35B-A3B base model is Apache-2.0. Third-party licenses remain with their
upstream projects (see [`third_party/README.md`](third_party/README.md)).
