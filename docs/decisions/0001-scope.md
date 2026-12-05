# Decision 0001 — Scope and architecture

- **Date:** 2026-12-05
- **Status:** accepted
- **Supersedes:** none

## Context

The prior p-bit block-sampling project was closed: finite-round local Gibbs was
mode-trapped on Bonsai's exact conditional field. The remaining practical path to
27B-class quality is autoregressive inference. GPUs that can hold a 27B model plus
a long KV cache are expensive; the available machine is a 2014 i7-5820K, 32 GB
DDR4-2133, and a salvage Microsoft 1768 FPGA.

The model is Bonsai 2.5 27B: 64 layers, 48 GDN + 16 full attention, ternary
weights, 248k vocab, native 256k context. The community QSA graft adds 200 MiB of
distilled indexers and an MTP head, preserves the upstream ternary weights
verbatim, and provides a patched llama.cpp engine for CPU/CUDA.

## Decisions

1. **Primary target is 64k context, not 256k.** 64k Q8 KV is ~2.1 GiB; 256k is
   ~8.5 GiB and makes prefill a 1.5–2 hour job on CPU+FPGA. 128k is a gated
   extension; 256k is archival/sparse only.
2. **Use PTQ1_0, not Q2_0.** Same ternary weights, ~6.0 GB instead of 7.67 GB.
   Verify tensor equality against the official release before trusting it.
3. **Use the QSA graft.** It is a learned sparse attention with full Q8 KV kept;
   top_k=2048. It removes the 64k attention read/compute bottleneck. It is not
   quality-lossless; 64k PPL +1.155%, 128k recall-grid 83.75% vs 93.75% are
   author-reported and must be reproduced.
4. **Use official MTP + prompt n-gram, not a separate draft model.** MTP shares
   the target hidden state and amortizes weights and KV. GDN rollback uses replay,
   not per-step snapshots.
5. **Host owns attention/KV/GDN/MTP; FPGA owns FFN.** 16 GiB-class state and KV
   cannot live on the 4.5 GiB card; FFN is 63% of weights and regular.
6. **No training, distillation, pruning, or QAT.** Inference-only. Released QSA
   indexers and MTP heads are allowed.
7. **No pure sliding window, no irreversible eviction, no GDN int8.** Keep full
   Q8 KV and f32 state.
8. **No 7,000-lane array.** 4,000 ternary lanes are enough for 64k decode; DDR is
   the limit. Revisit only if measurements prove otherwise.
9. **No RTL before host/QSA/MTP gates.** G1/G2/G3 must pass first.
10. **Private repository; MIT-licensed original code.** Model and QSA patch keep
    their upstream licenses. No model weights are committed.

## Consequences

- The first deliverable is a measured 64k Q8 + MTP baseline on the CPU, not an
  FPGA bitstream. The 3070 is optional for development measurements.
- If QSA quality fails, fall back to dense 64k plus an optimized AVX2 attention
  kernel; target drops to 9–12 tok/s.
- If the host GEMV kernel cannot reach ~250 GMAC/s after reorder/batching, shift
  more weights to the FPGA and consider full tensor parallel earlier.
- 256k is not an interactive promise; it requires snapshot/cache and possibly a
  discrete GPU for prefill.
- The 3070 is an optional development/prefill measurement tool, not a deployment
  dependency. The supported prefill path is offline prefix cache.

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| 4B/2B/1B deployment | Quality bar not met |
| Pure PCIe weight streaming | 7.67 GB/token ÷7.5 GB/s ≈1 tok/s |
| Whole model on FPGA | 6–7.7 GB >4.5 GiB |
| Pure sliding window | Loses exact long-range recall; GDN is lossy |
| H2O/SnapKV eviction | Irreversible; full KV fits host DRAM |
| GDN state int8 | Recurrence error accumulates; only ~6 ms/token saved |
| 7,000 lanes | DDR-bound; more lanes do not help |
| Training/distillation | Out of scope; community QSA/MTP already available |
