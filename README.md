# TritFabric

**A specialized heterogeneous LLM inference engine (custom C++20/Clang/AVX2/Xbyak host + Arria 10 FPGA 1768) for
ultra-long-context ternary MoE inference — without retraining or GPUs.**

> **Status: M0–M6 complete (2026-12-09).** One model on one deliberately cheap machine, measured end to end on silicon:
> `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary MoE) on a 2014 i7-5820K + 32 GB DDR4-2133 + a Microsoft
> FPGA 1768 (Arria 10 10AX115, `tf_shell.sof` @ 175 MHz), full Q8 KV, f32 GDN state, no GPU, no training.
> 64k decode **20.87 tok/s** (`B = 1`) / **30.35 tok/s** (`B = 4` lossless n-gram speculation), 128k decode
> **20.44 tok/s**, cold prefill **5.49 min** (32k) / **11.29 min** (64k) / **23.15 min** (128k); 128k retrieval +
> NoLiMa **5/6** (exact needles 4/4 at 5–95 % depth, NoLiMa 1/2) answered from a **1.68 GB** prefix snapshot restored
> in **0.78 s**, bit-identical to continuing directly. Final report:
> [`reports/m6-128k-and-hardening.md`](reports/m6-128k-and-hardening.md).

## The machine and the model

- **Host:** Intel i7-5820K (Haswell-E, 2014, 6C/12T, AVX2/FMA/F16C/BMI2), 32 GB DDR4-2133 (4-channel, ~43 GB/s
  measured), Windows 10. **No GPU.**
- **Accelerator:** Microsoft FPGA 1768 / Catapult v3 (Arria 10 10AX115: 427K ALMs, 1,518 DSPs, 8.4 MiB on-chip
  SRAM), 4.50 GiB DDR4 (2 x 72-bit raw, ECC off, **36.47 GB/s** measured), PCIe Gen3 x8 (7.1 GB/s each way).
- **Model:** `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary MoE, 23.55 GB GGUF): 40 layers (30 Gated-DeltaNet +
  10 QSA sparse-attention), `d = 2048`, 256 routed experts (8 active, PTQ1_0 1.75 bpw, FWHT-512) + 1 shared expert,
  20B-row PLE n-gram table. Active weights **2.347 GB/token**.

## Measured results (live board, medians of >= 3 reps unless noted)

| Configuration | 64k decode `B=1` | 64k `B=4` spec | 128k decode `B=1` | 32k / 64k / 128k cold prefill | Long-context quality |
|---|---:|---:|---:|---:|---|
| `llama.cpp` oracle / baseline (`104431274`, 6 T) | 5.0 tok/s at 32k (64k not run) | — | — | 35.5 min (32k) | 32k RULER 7/7, NoLiMa 3/3 (G2b) |
| **M3 host-only engine** (C++20 / Xbyak, 12 T) | **15.30 tok/s** (FOR-32; G3 14.42) | — | **15.01 tok/s** (M6) | 9.05 (WP-3.3) / 19.7 (M3) min | bit-exact to the oracle (rel L2 = 0) |
| **M5 / M6 Host + FPGA 1768** (12 T) | **20.87 tok/s** | **30.35 tok/s** | **20.44 tok/s** | **5.49 / 11.29 / 23.15 min** | 32k **10/10** on silicon; 128k **5/6** |

Bytes per decoded token: 64k host 1,498.5 + FPGA DDR4 888.5 + PCIe 6.9 MB; 128k host 1,520.8 + FPGA DDR4 889.0 +
PCIe 6.9 MB (PCIe carries activations / partial sums only). Every 128k process stays <= 11.8 GiB of host RAM including
the mapped weights (budget 24 GiB; the full 128k Q8 KV store is 1.54 GiB). FPGA die <= 68.0 °C.

| Gate | Criterion | Verdict |
|---|---|---|
| G2b (M2b) | 32k retrieval quality, expert hotness, BF16 entropy | ✅ (multi-hop arithmetic waiver recorded) |
| G3 (M3) | 64k host-only `B=1` >= 9 tok/s, bit-exact, RAM <= 24 GB | ✅ 14.42 tok/s (now 15.30) |
| G4 (M4) | DDR4 >= 30 GB/s, golden vectors exact, timing closure | ✅ 36.47 GB/s, 78/78 rel L2(exact) = 0, 175 MHz |
| G5 (M5) | 64k decode >= 16, spec >= 28 tok/s, PCIe < 2 ms/step, quality | ✅ (20.87 / 30.35 / 1.42 ms / 10 of 10); ❌ cold prefill <= 3 / 6 min (5.49 / 11.29 min: host-only operator floor 2.89 / 5.97 min) |
| G6 (M6) | 128k quality + speed documented, snapshot, one-click reproduction | ✅ 128k decode 20.44 tok/s, prefill 23.15 min, quality 5/6 (pre-registered gate), 1.68 GB snapshot restored in 0.78 s and bit-identical to direct continuation, `verify_tritfabric.ps1 -Mode all` PASS |

## Why this design works

- The **host** keeps everything that is state or control: full Q8 KV (1.33 GiB K+V at 128k), f32 GDN state (60 MiB),
  QSA indexer + exact Top-K, compact `kv_rows` GQA-8 sparse FlashAttention, PLE lookups, its share of the trunk /
  `lm_head` rows, cold MoE experts. Xbyak JIT kernels reproduce the `llama.cpp` arithmetic bit for bit.
- The **FPGA** runs one descriptor-driven dual-format matrix core (ALM ternary `PTQ1_0` + FWHT-512, DSP `Q4_K` /
  `Q6_K` / BF16, `B = 1..64`) over weights resident in its DDR4: the rebalanced trunk / `lm_head` row split and
  5,860 hot routed experts for decode, a K-quant prefill map for long prompts (ADR 0007). Weights never cross PCIe
  per token.
- QSA keeps attention reads at ~2,048 selected tokens per layer, so 128k costs little more than 64k: only the
  indexer scoring and the exact Top-K grow with the context.

## Hard constraints

- **Inference only.** No training, distillation, pruning, or QAT.
- **No GPU dependency.** Deployment is strictly CPU + 1768.
- **Full Q8 KV retention.** No pure sliding window or irreversible eviction.
- **f32 GDN state.** No recurrent-state quantization.
- **Zero per-token weight streaming over PCIe.**
- **Quality & host gates before RTL.**

## Environment

| Component | Version / location |
|---|---|
| OS | Windows 10 Pro 19045 x64 |
| Host compiler | LLVM **23.1.7** `clang-cl` / `lld-link` / `llvm-profdata` (`C:\Program Files\LLVM\bin`), ThinLTO + PGO |
| MSVC environment | Visual Studio 2022 (vcvars64; headers / libs / Windows SDK) |
| Build | CMake >= 3.28 (presets v6) + Ninja (`E:\msys64\ucrt64\bin`) |
| JIT | Xbyak v7.46 (`third_party/xbyak`) |
| Python | 3.9 stdlib only (`.venv`), for the benchmark harnesses |
| Oracle / tokenizer pin | `flufy3d/llama.cpp` `feat/qsa-sparse-decode` @ `104431274` (`E:\Projects\llama.cpp\build-tf-qsa`) |
| FPGA toolchain | Quartus Prime Pro 25.1, Questa (simulation) |
| Board support | [`MS-FPGA1768-Hardware-Lab`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab): Lab KMDF PCIe driver 1.1, JTAG programming scripts |
| Model | `models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B, SHA-256 `100ba4d5…c637`) |

## Build, program, reproduce

```powershell
# 1. host engine: release (ThinLTO) with the 0-warning gate, then CTest
pwsh -File scripts\verify_tritfabric.ps1 -Mode build
pwsh -File scripts\verify_tritfabric.ps1 -Mode test            # -TestSet full: every test (~50 min)

# 2. FPGA bitstream (only when the RTL changes; the released one is fpga/shell/output_files/tf_shell.sof,
#    SHA-256 BBB61CDD...17EB4F, 175 MHz)
pwsh -File fpga\shell\gen_qsys.ps1; pwsh -File fpga\shell\build.ps1   # Quartus Prime Pro 25.1 (Platform Designer, then syn/fit/sta/asm, ~3.3 h)
# program it over JTAG (volatile; operator step, ~8.5 min, lost on power cycle) with the Hardware Lab:
#   E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\program.ps1 -Sof <repo>\fpga\shell\output_files\tf_shell.sof
#   then let the host re-enumerate PCI 1172:E003 (Lab docs: PCIe hot update); TritFabric scripts never program or flash

# 3. pre-packed DDR4 images of the rebalanced decode map (once per model / split)
host\build\release\fpga_pack_weights.exe --out-dir runs\fpga-images-rebal --bf16-raw --hc-down-fpga-frac 0.28 `
    --hc-up-fpga-frac 0.25 --q4k-fpga-frac 0.38 --q6k-fpga-frac 0.47 --lm-fpga-frac 0.45 --bf16-fpga-frac 0.20 --f32-fpga-frac 0.65

# 4. one-click verification on the live board: Gate G4 re-check, 64k + 128k decode, 32k ADR 0007 prefill
pwsh -File scripts\verify_tritfabric.ps1 -Mode all -Preset pgo-use

# 5. M6 128k campaign (prompts, warm-up, prefill + snapshot, restores, 6 answers, report)
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py all
```

## Repository map

| Path | Contents |
|---|---|
| [`docs/plan.md`](docs/plan.md) | Milestones, gates, risks, fallbacks, status (source of truth) |
| [`docs/architecture.md`](docs/architecture.md) | Dataflow, 4.5 GiB DDR map, C++20/Xbyak host & FPGA matrix core |
| [`docs/decisions/`](docs/decisions/) | ADRs `0001`–`0007` |
| [`reports/`](reports/) | Measured reports, M1 → M6 |
| [`host/`](host/) | Standalone C++20/Clang/AVX2/Xbyak engine, FPGA 1768 runtime, CLI, tests |
| [`fpga/`](fpga/) | Arria 10 dual-format matrix core RTL, flat PCIe + DDR4 shell, Quartus project, Questa sims |
| [`benchmarks/`](benchmarks/) | Quality harnesses (32k G2b / G5, 128k M6) and micro-benchmarks |
| [`scripts/`](scripts/) | `verify_tritfabric.ps1` (one-click) and helpers |
| [`configs/`](configs/) | Model and hardware manifests |
| `models/`, `runs/` | Local weights and outputs (git-ignored) |

## License

Original TritFabric code and docs are MIT-licensed (see [`LICENSE`](LICENSE)).
Qwen4-35B-A3B base model is Apache-2.0. Third-party licenses remain with their
upstream projects (see [`third_party/README.md`](third_party/README.md)).
