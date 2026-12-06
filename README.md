# TritFabric

**An FPGA-accelerated ternary LLM inference engine with heterogeneous computing, adaptive sparse attention, and ultra-long context support — without retraining.**

> **Status: bootstrap (2026-12-05).** This repository currently contains the project
> charter, architecture, milestone plan, hardware/model manifests, and experiment
> scaffolding. There is no working inference engine yet. The first deliverable is a
> measured 64k-context baseline on the target host, not an RTL claim.

TritFabric targets a specific, deliberately cheap machine:

- **Host:** Intel i7-5820K (Haswell-E, 2014, 6C/12T, AVX2), 32 GB DDR4-2133
  (4-channel). **No GPU dependency.** An RTX 3070 8 GB may be used for
  development/measurement only; it is not part of the deployment path.
- **Accelerator:** Microsoft FPGA 1768 / Catapult v3 "Longs Peak" (Arria 10
  10AX115 class), 4.5 GiB DDR4, 36.4 GB/s sustained, PCIe x8 Gen3.
- **Model:** Bonsai 2.5 27B, a 64-layer hybrid (48 Gated DeltaNet + 16 full
  attention) ternary model, in PTQ1_0 packing with QSA indexers and an MTP draft
  head.

The measured replay estimate is **2.3–3.1 tok/s at 64k, Q8 KV, single user**; the
original 10–14 target was a bandwidth roofline that omitted the host's non-FFN
work and is superseded. 128k is a gated extension; 256k is an archival/sparse
mode, not an interactive promise. See `reports/m2-estimate-postmortem.md`.

## Why this exists

27B-class quality is the practical bar; 4B/2B/1B deployment is not. GPUs that can
hold a 27B model plus a useful KV cache are expensive. TritFabric asks whether an
old 6-core desktop plus a salvage FPGA can deliver a usable 27B long-context
decoder by splitting the work along the memory hierarchy instead of buying a
bigger GPU.

The answer is not "put the model on the FPGA". The 27B weights are larger than the
card's 4.5 GiB DDR. The design is:

- **Host DRAM** holds the model shards, Q8 KV cache, GDN state, QSA indexers, and
  MTP head.
- **Host CPU** runs full attention, QSA indexer/selection, GDN recurrence, and MTP.
- **FPGA DDR + ternary lanes** run the FFN shards, which are about 63% of the
  weights and are regular, bandwidth-bound GEMV work.
- **PCIe** carries only hidden states and partial sums (10 KiB class per layer),
  never per-token weights.

## Non-goals (hard constraints)

- **No training, distillation, pruning, or QAT.** Inference-only. Using released
  QSA indexers is allowed; training new ones is not.
- **No 4B/2B/1B deployment target.** Smaller models may only be draft/ablation
  references.
- **No GPU dependency.** The deployment path is host CPU + 1768. The 3070, if
  present, is a development/prefill measurement tool, never a runtime
  requirement.
- **No pure sliding-window or irreversible KV eviction.** Keep full Q8 KV; use
  query-aware sparse reads instead.
- **No int8 GDN state.** GDN state stays f32; recurrence error is not worth the
  6 ms/token saved.
- **No 7,000-lane vanity array.** 4,000 ternary lanes are sufficient for the
  64k decode target; the bottleneck is DDR, not arithmetic.
- **No RTL before the host/QSA/MTP gates.** The FPGA is phase 3, not phase 1.

## Target architecture

```text
                    ┌──────────────────────── Host CPU / DRAM ────────────────────────┐
                    │  QSA indexers (200 MiB)   Q8 KV cache (64k ≈ 2.1 GiB)            │
                    │  GDN state (151 MiB f32)  MTP head / prompt lookup               │
                    │  full attention + QSA selection + GDN recurrence + sampling      │
                    └───────────────▲───────────────────────────────▲──────────────────┘
                                    │ hidden / partial (10 KiB/layer)│
                              PCIe x8 Gen3 (~7.5 GB/s)               │
                    ┌───────────────▼───────────────────────────────▼──────────────────┐
                    │  1768 FPGA: 4.5 GiB DDR, 36.4 GB/s, ~4,000 ternary lanes         │
                    │  FFN gate/up/down shards, PTQ1_0 5-trit decode, Hadamard/scale    │
                    └──────────────────────────────────────────────────────────────────┘
```

Key model facts:

| Item | Value |
|---|---:|
| Parameters | 27B class |
| Layers | 64 = 48 GDN + 16 full attention |
| Width / FFN | 5120 / 17408 |
| Full attention | 24 Q heads, 4 KV heads, head dim 256 |
| GDN | 48 v-heads, 16 k-heads, head dim 128 |
| Vocab | 248,320 |
| Weights | Q2_0 7.67 GB; PTQ1_0 ≈ 6.0 GB; PTQ1_0 + QSA + MTP 6.00 GiB |
| FFN shard | ≈ 3.8 GB (fits FPGA 4.5 GiB with headroom) |
| 64k Q8 KV | ≈ 2.1 GiB |
| GDN state | 151 MB/seq f32 |

## Milestones

The full plan, gates, and fallbacks are in [`docs/plan.md`](docs/plan.md). Summary:

| Milestone | Deliverable | Gate |
|---|---|---|
| **M0 Bootstrap** | repo, manifests, docs, experiment skeleton | hashes/specs recorded; no engine claims |
| **M1 Baseline** | host STREAM/GEMV/attention microbenchmarks; QSA model on CPU; dense A/B | host ≥40 GB/s; reordered GEMV ≥250 GMAC/s; QSA 64k within 1–2 pp |
| **M2 Host runtime** | maintained llama.cpp fork + PTQ1_0 loader, 2-bit/trit reorder, 4-query GEMV, QSA attention, Q8 KV, GDN f32, MTP/replay | 64k host-only ≥6 tok/s; MTP ≥1.7 token/step |
| **M3 FPGA FFN** | 4,000-lane ternary GEMV, DDR tiling, PTQ decode, single-layer replay | ≥28 GB/s sustained; bit-exact vs host |
| **M4 Integration** | host+FPGA FFN split, PCIe ring, overlap | 64k Q8 + MTP ≥10 tok/s; 12 stretch |
| **M5 Full TP** | split QKV/GDN as well as FFN | ≥14 tok/s; overlap ≥80% |
| **M6 Long context** | 128k QSA; 256k sparse + snapshot/cache | 128k ≥8 tok/s; 256k only with cache |
| **M7 Hardening** | reproducible benchmarks, CI, release docs | one-command reproduction |

## Current measured facts (2026-12-05)

These are lower bounds from the target host with background load, not final numbers:

| Measurement | Value |
|---|---:|
| Host DRAM read, 6/12 threads | 42 GB/s |
| Host ternary GEMV, PTQ1_0 byte decode | 41.7 / 86.6 GMAC/s |
| Host ternary GEMV, 2-bit/trit reordered | 62.3 / 136.8 GMAC/s |
| Host int8 dot peak | 519 / 1,102 GMAC/s |
| Needed for 47 GB/s weight stream | ≈ 210 GMAC/s |

The QSA community model reports (T4 16 GB, 64k Q8 + MTP) 36.63 tok/s decode and
213 tok/s prefill, with 64k PPL +1.155% vs dense and 128k recall-grid
83.75% vs 93.75%. These are author-reported; TritFabric must reproduce them on
its own hardware before using them as gates.

## Repository map

| Path | Contents |
|---|---|
| [`docs/plan.md`](docs/plan.md) | scope, milestones, gates, risks, fallbacks |
| [`docs/architecture.md`](docs/architecture.md) | dataflow, memory map, PCIe/RTL plan |
| [`docs/decisions/`](docs/decisions/) | scope decisions and rationale |
| [`docs/research/`](docs/research/) | QSA, host-kernel, long-context notes |
| [`configs/`](configs/) | model/hardware/experiment manifests |
| [`host/`](host/) | host runtime: maintained llama.cpp fork + custom kernels (planned) |
| [`fpga/`](fpga/) | RTL, constraints, Quartus build (planned) |
| [`experiments/`](experiments/) | pre-registered experiments, one directory per question |
| [`benchmarks/`](benchmarks/) | benchmark definitions and replay instructions |
| [`scripts/`](scripts/) | download/build/run helpers |
| [`tests/`](tests/) | contract and numerical-parity tests |
| `models/` | local model cache (git-ignored) |
| `runs/` | experiment outputs (git-ignored) |

## Quick start (planned; not yet runnable)

```bash
git clone https://github.com/flufy3d/TritFabric.git
cd TritFabric

# 1. Put the QSA model in the local cache (not committed):
#    models/bonsai25-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf
# 2. Port/apply the QSA reference patch into the maintained flufy3d/llama.cpp fork.
# 3. Run the 64k Q8 + MTP baseline on CPU.
# 4. Only then start the host runtime and FPGA work.

# Commands will be added as the experiments land.
```

## Upstream assets

- Base model: [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
- QSA graft: [`sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF`](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF)
- QSA engine patch: `patches/bonsai-qsa-engine.patch` in the QSA model repo
- Board shell: [`flufy3d/MS-FPGA1768-Hardware-Lab`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)
- llama.cpp fork: [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp)
  — maintained by this project; the host runtime may be customized here rather
  than duplicated from scratch.

## License

Original TritFabric code and docs are MIT-licensed (see [`LICENSE`](LICENSE)).
The Bonsai model and QSA indexers are Apache-2.0; the QSA engine patch is MIT.
Third-party licenses remain with their upstream projects. See
[`third_party/README.md`](third_party/README.md).

---

**One sentence:** TritFabric is not trying to beat a 4090. It is trying to prove
that a 2014 desktop plus a salvage FPGA can run a 27B ternary model at 64k
context, **2.3–3.1 tok/s** (measured replay estimate; the original 10–14 was a
bandwidth roofline), without retraining — by keeping state on the host, putting
FFN weights on the card, and using QSA + MTP to make long context affordable.
