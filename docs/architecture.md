# Architecture

> Status: target design, not implemented. Numbers are budgets; measured values are
> in `docs/research/` and experiment READMEs.

## 1. One-page dataflow

```text
token t
  │
  ├─ host: tokenizer / prompt lookup / MTP draft (optional)
  │
  ├─ for each of 48 GDN layers + 16 full-attention layers:
  │     ├─ host: attention or GDN recurrence
  │     │    ├─ full attention: QSA indexer → top-k blocks → Q8 KV read → attention
  │     │    └─ GDN: f32 state update, O(1) per token
  │     ├─ host + FPGA: FFN tensor parallel
  │     │    ├─ host: FFN shard (host DRAM)
  │     │    ├─ FPGA: FFN shard (FPGA DDR, ternary GEMV)
  │     │    └─ all-reduce: 5120-wide partial (bf16/f32)
  │     └─ host: residual / norm
  │
  └─ host: output head + sampling + DFA/legal mask
```

The host is the control plane and the stateful plane. The FPGA is a stateless FFN
accelerator with its own weight store. Weights never cross PCIe during decode.

## 2. Resource split

| Resource | Host | FPGA |
|---|---|---|
| Weights | attention/GDN/head/indexers + FFN shard | FFN shard ≈3.8 GB |
| KV cache | full Q8, 64k ≈2.1 GiB | none |
| GDN state | f32, 151 MB/seq | none |
| QSA indexers | 200 MiB | none |
| MTP head | host | none |
| Compute | attention, QSA, GDN, MTP, host FFN | ternary FFN GEMV |
| Link | PCIe x8 Gen3 | hidden/partial only |

Why not put KV or GDN state on the FPGA: 64k Q8 KV (2.1 GiB) plus 3.8 GB FFN
weights exceed the 4.5 GiB card DDR; GDN state is updated every token and would
compete with weight streaming at 36.4 GB/s. The host has more DRAM and more
bandwidth for state.

## 3. Model shape and per-token budgets

| Item | Value |
|---|---:|
| Layers | 64 = 48 GDN + 16 full attention |
| d_model / FFN | 5120 / 17408 |
| Full attention | 24 Q heads, 4 KV heads, head dim 256 |
| GDN | 48 v-heads, 16 k-heads, head dim 128, conv 4 |
| Vocab | 248,320 |
| PTQ1_0 weights | ≈6.0 GB |
| FFN shard | ≈3.8 GB |
| 64k Q8 KV | ≈2.1 GiB |
| GDN state | 151 MB/seq f32 |
| QSA indexers | 200 MiB, 16 layers, top_k=2048, block=4 |
| 64k QSA KV read | ≈64 MiB/token (selected tokens only) |
| 64k dense KV read | ≈2.1 GiB/token |

At 64k, QSA changes the decode from KV-bandwidth-bound to weight-bandwidth-bound.
That is necessary but not sufficient: the measured host non-FFN work is ~303 ms
at 64k, so the replay estimate is **2.3–3.1 tok/s**, not 10–14. The original
10–14 was a bandwidth roofline that assumed host attention/GDN overlapped with
the FPGA FFN; it does not. See `reports/m2-estimate-postmortem.md`.

## 4. Host runtime

The host runtime starts from the maintained `flufy3d/llama.cpp` fork. QSA, MTP,
and the FPGA FFN hook are added as narrowly scoped changes; custom AVX2 kernels
are written only where the fork's kernels are insufficient. Python is analysis
only.

1. **Model loader**
   - GGUF reader for PTQ1_0/QSA/MTP tensors.
   - Verify SHA256; skip vision tensors; keep text layers.
   - Optional load-time lossless reorder from 5-trit/byte to 2-bit/trit
     (≈28% more host RAM, faster GEMV).
2. **GEMV/GEMM kernels**
   - 4-query batched GEMV for MTP verification.
   - int8 activations, ternary weights, per-group scales.
   - Hadamard/scale fusion; non-temporal writes for state/KV.
3. **QSA attention**
   - 16 indexers read `attn_norm`.
   - Select 2048 tokens (512 blocks of 4 + own block).
   - Q8 KV read; GQA 4 KV heads shared by 6 Q heads.
   - Dense fallback switch for A/B.
4. **GDN**
   - f32 recurrent state; chunkwise update.
   - Speculative replay: read committed state, compute draft outputs without
     overwriting, apply accepted prefix, discard the rest.
5. **MTP**
   - Official `blk.64` head; draft 3; min-p 0.1.
   - Prompt n-gram lookup as a zero-cost secondary draft.
6. **KV/state cache**
   - Q8 KV, paged by layer/head/block.
   - Prefix snapshot: KV + GDN state + QSA metadata aligned to the same token
     prefix.
7. **Scheduler**
   - One user, one sequence; overlap host attention/GDN with FPGA FFN.
   - 128 PCIe round trips per step; target <3 ms total.

## 5. FPGA design

Planned blocks:

- **Weight loader**: PTQ1_0 5-trit/byte decode; 2-bit/trit internal; per-group
  scale; Hadamard-compatible layout.
- **Ternary GEMV array**: ~4,000 lanes at 150 MHz (≈0.6 TMAC/s). Each lane does
  select/add/sub; no multiplier. The DDR feed is the limit, not the adders.
- **Tile double buffer**: 1–2 MiB tiles; burst-friendly; 2 DDR channels.
- **Activation buffer**: hidden 5120 × bf16/int8; partial sums 5120 × int32.
- **PCIe engine**: pinned host buffers, doorbell, double buffer; 10 KiB
  hidden + 10 KiB partial per layer.
- **Control**: layer descriptor table, start/done, error counters.

Open FPGA questions:

- Exact on-chip RAM: the board is 10AX115 class; M20K 2,713 × 20 Kbit ≈6.8 MiB,
  MLAB ≈1.6 MiB, total ≈8.4 MiB. Verify with `fit.summary`.
- Whether 1–2 MiB tile double buffering plus activations fits after place/route.
- Fmax at 4,000 lanes; if timing fails, reduce lanes or pipeline the adder tree.

## 6. PCIe protocol

Per layer, per token:

```text
host → FPGA: hidden[5120] (bf16/int8) + layer descriptor
FPGA: FFN shard (gate/up/down partial)
FPGA → host: partial[5120] (f32/bf16)
host: add host partial, residual, next layer
```

- 64 layers × 2 transfers × ~10 KiB ≈1.3 MiB/token.
- At 7.5 GB/s, ~0.17 ms/token; protocol/sync target <3 ms/step.
- No weight transfer during decode. Startup loads the FPGA shard once (≈3.8 GB;
  at 7 GB/s ~9 minutes; acceptable).
- Ring buffer with 2–4 slots; doorbell/polling; no per-layer OS interrupt.

## 7. Precision and numerics

| Item | Format |
|---|---|
| Weights | ternary, PTQ1_0 packing, per-group scale |
| Activations | int8 (host/FPGA), with per-token scale |
| Accumulation | int32 |
| FFN partial | f32 or bf16 on PCIe |
| KV | Q8_0 |
| GDN state | f32 |
| Output head | f16/bf16, host |
| MTP | same as target; verify KL |

Quality gates compare against the same model in dense mode (`LLAMA_QSA_DENSE=1`)
and against the official dense GGUF where possible. Sparse-attention failures can
be silent in PPL; retrieval benchmarks are primary.

## 8. What is deliberately not here

- No training, distillation, pruning, or QAT.
- No KV eviction, no pure sliding window, no token merging.
- No GDN state quantization.
- No layer pipeline for a single user (it serializes host and FPGA).
- No 7,000-lane array; 4,000 is enough for the 64k target.
- No per-token weight streaming over PCIe.
- No 64k prefill on CPU+FPGA as an interactive path; the deployment path is
  offline prefix cache. A 3070 may be used for development measurements only.
- No GPU dependency in the deployment runtime.
