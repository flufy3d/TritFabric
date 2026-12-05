# TritFabric — project conventions

## Scope invariants

- **Inference only.** No training, fine-tuning, distillation, pruning, QAT, or
  architecture changes. Using released QSA indexers and MTP heads is allowed.
- **Deployment target is 27B.** 4B/2B/1B models are draft/ablation references only.
- **64k is the primary product target.** 128k is gated; 256k is archival/sparse.
- **Full Q8 KV, no irreversible eviction or pure sliding window.** Sparse reads
  must retain the full KV store.
- **GDN state stays f32.** Do not quantize the recurrent state to int8/int4.
- **Host owns attention/KV/GDN/MTP.** FPGA owns FFN shards and ternary GEMV.
- **No GPU dependency.** The deployment path is host CPU + 1768. The 3070 is
  optional development/measurement only, never required for prefill or decode.
- **PCIe carries hidden/partial tensors only.** Never stream weights per token.
- **No RTL before host/QSA/MTP gates.** The first phase is measurement, not logic.

## Layout

- `docs/plan.md` — milestones, gates, risks, fallbacks. This is the source of truth.
- `docs/architecture.md` — dataflow, memory map, PCIe protocol, RTL blocks.
- `docs/decisions/` — immutable decision records.
- `docs/research/` — measurement notes and literature conclusions.
- `configs/` — model/hardware/experiment manifests.
- `host/` — host runtime, based on the maintained `flufy3d/llama.cpp` fork plus
  custom QSA/MTP/FPGA hooks; Python only for analysis.
- `fpga/` — RTL, constraints, Quartus build.
- `experiments/NN-name/` — pre-registered question, protocol, results.
- `benchmarks/` — reusable benchmark definitions.
- `tests/` — contract/numerical parity tests.
- `models/` and `runs/` are **git-ignored**; never commit checkpoints or outputs.

## Environment

- Host: i7-5820K (6C/12T, AVX2), 32 GB DDR4-2133 4-channel.
- FPGA: Microsoft 1768 / Arria 10 10AX115 class; Quartus Prime Pro 25.1.
- Use the hardware lab shell and board scripts from
  `E:\Projects\MS-FPGA1768-Hardware-Lab`.
- Host runtime base: `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`). This is a
  maintained fork shared with other projects: land extensions there as narrow
  commits on a feature branch, verify a CPU build, and push to `origin`; do not
  keep a second engine checkout. Pin the exact commit in experiment reports.
- QSA reference patch: `PrismML-Eng/llama.cpp` (`prism` branch).
- Python analysis uses a project-local venv once created; do not use system Python.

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

## Commits

- One logical change per commit.
- Prefix: `docs:`, `host:`, `fpga:`, `bench:`, `exp:`, `fix:`.
- Do not commit `models/`, `runs/`, build products, bitstreams, or large logs.
- Update the relevant experiment README and `docs/plan.md` status when a gate passes
  or fails.
