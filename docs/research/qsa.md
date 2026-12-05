# QSA graft notes

> Source: [`sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF`](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF)
> Status: author-reported benchmarks; not yet reproduced on TritFabric hardware.

## What it is

- Bonsai 2.5 27B with Qwen Sparse Attention (QSA) added.
- Upstream ternary weights are preserved verbatim.
- Adds 80 FP32 QSA indexer tensors (~200 MiB), one set per full-attention layer
  (layers 3, 7, ..., 63).
- 4-token pooled blocks; `top_k=2048` = 512 blocks + own block.
- Full Q8 KV is still stored; QSA only limits which blocks are read.
- Includes the `blk.64` MTP draft head in the `-mtp` variants.

## Files

| File | Size | Notes |
|---|---:|---|
| `Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf` | 6.00 GiB | default target |
| `Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1.gguf` | 5.78 GiB | no MTP |
| `Ternary-Bonsai-2.5-27B-PQ2_0-QSA-bonsai-v1-mtp.gguf` | 7.17 GiB | PQ2_0 packing |
| `Ternary-Bonsai-2.5-27B-Q2_0-QSA-bonsai-v1-mtp.gguf` | 7.56 GiB | Q2_0 packing |

The PTQ1_0 + MTP variant is the only one that fits the intended FPGA FFN shard
with comfortable headroom.

## Engine requirements

- Stock `llama.cpp` does **not** execute QSA GGUFs.
- Apply `patches/bonsai-qsa-engine.patch` to `PrismML-Eng/llama.cpp` (`prism`
  branch). The patch adds the CUDA/CPU QSA block-sparse kernel, Q8_0
  Hadamard-rotated KV support, and `LLAMA_QSA_DENSE=1` for dense A/B.
- The TritFabric host runtime will need its own QSA implementation; the patch is
  the reference, not a dependency.

## Author-reported evidence

NVIDIA T4 16 GB, 64k, QSA Q8 + MTP:

- decode **36.63 tok/s**, prefill **213.26 tok/s**, peak VRAM 9,457 MiB.
- QSA without MTP: 24.50 tok/s.

Quality (author-reported, dense A/B):

| Test | Dense | QSA v1 |
|---|---:|---:|
| PG-19 64k PPL | 11.7533 | 11.8891 (+1.155%) |
| 64k decoy needle | 8/8 | 8/8 |
| 64k NoLiMa | 8/8 | 8/8 |
| 128k recall-grid | 93.75% | 83.75% |
| 256k needle | 1/1 | 5/5 |
| General parity (ctx=8192) | baseline | 98.4–100% |

## What TritFabric must verify

1. Tensor-level equality of the upstream ternary weights vs the official
   `prism-ml` release.
2. 64k QSA vs dense on RULER/NoLiMa/LongBench and the project's own Chinese/code
   tasks; gate ≤1–2 pp.
3. MTP per-position acceptance at 64k; gate ≥1.7 token/step.
4. QSA indexer cost on the i7-5820K (200 MiB weights, 16 layers).
5. QSA + Q8 KV + MTP peak host RAM (target ≤24 GB).
6. 128k/256k quality; 128k is gated, 256k is archival.

## Why it matters

At 64k, dense attention reads ~2.1 GiB of Q8 KV per token and costs ~12.9 GMAC
per query. QSA reads ~64 MiB and selects 2048 tokens. That turns decode from
KV-bound into weight-bound, which is the only way the old host can target
10–14 tok/s.
