# TritFabric — project conventions

## Scope invariants

- **Inference only.** No training, fine-tuning, distillation, pruning, QAT, or
  architecture changes. Using released QSA indexers and draft heads is allowed.
- **Active deployment target is Qwen4-35B-A3B ternary (`AitherZeal-35B-v2-PTQ1_0-MoTE`).**
  Per ADR 0006, both host engine and FPGA RTL are specialized exclusively for
  this target model. (The paused Bonsai 2.5 27B dense route is archived on
  `backup/route-27b-dense-fpga`.) 4B/2B/1B models are draft/ablation references
  only.
- **64k is the primary product target.** 128k is a gated extension.
- **Full Q8 KV, no irreversible eviction or pure sliding window.** Sparse reads
  (QSA) must retain the full KV store.
- **GDN state stays f32.** Do not quantize the recurrent state to int8/int4.
- **Host owns state, control, GDN, QSA, KV/FA, PLE, and 50% TP + cold MoE misses.**
  **FPGA 1768 owns one specialized dual-format streaming matrix core** (50%
  Trunk/`lm_head` + 55% hot routed experts, `B = 1..64` for decode/spec/prefill).
  No GDN, QSA Indexer, KV, or FlashAttention RTL on FPGA.
- **No GPU dependency.** The deployment path is host CPU + 1768. The 3070 is
  optional development/measurement only, never required for prefill or decode.
- **PCIe carries hidden/partial tensors only.** Never stream weights per token
  (including MoE misses and prefill).
- **No RTL before quality/host gates.** Complete M2b quality/hotness screening
  and M3 standalone Host engine verification before committing FPGA RTL.

## Layout

- `docs/plan.md` — milestones, gates, risks, fallbacks. This is the source of truth.
- `docs/architecture.md` — dataflow, memory map, PCIe protocol, host/FPGA blocks.
- `docs/decisions/` — immutable decision records (see `0006-qwen4-specialized-engine.md`).
- `docs/research/` — measurement notes and literature conclusions.
- `reports/` — measured experiment reports and profiles.
- `configs/` — model/hardware/experiment manifests.
- `host/` — TritFabric's own standalone **C++20** specialized inference engine
  (Clang/LLVM + LTO + PGO, AVX2 SIMD intrinsics, Xbyak JIT microkernels,
  profile-gated hand-written assembly); Python only for analysis.
- `fpga/` — specialized Arria 10 RTL, constraints, Quartus build.
- `experiments/NN-name/` — pre-registered question, protocol, results.
- `benchmarks/` — reusable benchmark definitions.
- `tests/` — numerical-parity (against `llama.cpp` oracle) and contract tests.
- `models/` and `runs/` are **git-ignored**; never commit checkpoints, secrets,
  or outputs.

## Environment

- Host: i7-5820K (6C/12T, Haswell-E AVX2/FMA/F16C/BMI2), 32 GB DDR4-2133 4-channel.
- Host engine toolchain: **Clang/LLVM** (`clang++`, `lld-link`, `llvm-profdata`)
  with **C++20**, **LTO**, **PGO**, and **Xbyak**.
- FPGA: Microsoft 1768 / Arria 10 10AX115 class; Quartus Prime Pro 25.1.
- Use the hardware lab shell and board scripts from
  `E:\Projects\MS-FPGA1768-Hardware-Lab`.
- Oracle & baseline engine: `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`,
  `feat/qsa-sparse-decode` @ `104431274`). Retained strictly for correctness
  verification and baseline benchmarking; do not keep a second llama.cpp
  checkout. Pin the exact commit in experiment reports.
- Python analysis uses a project-local venv once created; do not use system Python
  for dependencies (stdlib-only helper scripts are acceptable).

## Measurement discipline

- Every experiment has a pre-registered question, command, seed, and gate.
- Record `bytes/token`, `tok/s`, latency, peak host RAM, FPGA DDR utilization, and
  quality together. A tok/s number without bytes/token is not a result.
- Report medians and at least 3 repetitions for throughput; report paired quality
  deltas with confidence intervals where applicable.
- Label estimates as estimates. Do not promote author-reported numbers to gates
  without reproducing them.
- Quality gates use RULER, NoLiMa, LongBench-v2, and task-specific sets; PPL alone
  is not sufficient because sparse-attention failures can be silent.
- Hand-written assembly is only added after profiling confirms a bottleneck that
  Clang+LTO+PGO+Xbyak does not saturate.

## Commits

- One logical change per commit.
- Prefix: `docs:`, `host:`, `fpga:`, `bench:`, `exp:`, `fix:`.
- Do not commit `models/`, `runs/`, build products, bitstreams, API keys/secrets,
  or large logs.
- Update the relevant experiment README and `docs/plan.md` status when a gate passes
  or fails.
