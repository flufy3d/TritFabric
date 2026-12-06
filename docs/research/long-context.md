# Long-context notes

> Status: synthesis of the long-context research pass; author-reported QSA
> numbers still need reproduction.

## Decision

- **64k is the product target.**
- **128k is gated** after 64k quality/speed pass.
- **256k is archival/sparse**, not an interactive promise.

## Why dense 256k is not interactive

- 16 full-attention layers × 4 KV heads × 256 dim × 2 (K/V) × 2 B = 64 KiB/token.
- 256k KV = 16 GiB f16 / 8.5 GiB Q8.
- Dense decode reads all of it per token; at 50 GB/s that is ~170 ms before
  weights and state.
- Causal prefill is ~6.8e15 attention MAC + ~7.2e15 linear/FFN MAC; at 2.5
  TMAC/s it is ~90 minutes even before overhead.
- The linear/FFN part alone is ~48 minutes at 2.5 TMAC/s; QSA only fixes the
  attention part.

## Measured baseline (2026-12-06)

The first 64k host-only run (`reports/m1-64k-baseline.md`) does not match the
estimates above; it is the number to plan against:

| Metric | Measured |
|---|---:|
| Prompt eval (65k tokens) | **2.2 tok/s** (~8.2 h) |
| Generation | **1.4 tok/s** |
| Peak working set | **9.09 GB** |
| Effective bytes/token (mask path) | ~8.25 GB |
| Effective bandwidth | ~11.6 GB/s of a 42.8 GB/s ceiling |

The 2.5 TMAC/s prefill assumption is not met by the CPU PTQ1_0 path: the
`vec_dot` has no multi-column reuse (`nrc == 1`), so prefill behaves like decode.
Before long-context work continues, the multi-column kernel has to land; otherwise
128k/256k experiments cost days per arm.

## What works instead

1. **Keep full Q8 KV. Do not evict.**
   - Host DRAM is large enough: 64k 2.1 GiB, 128k 4.3 GiB, 256k 8.5 GiB.
   - Do not use H2O/SnapKV/StreamingLLM as the primary mechanism; eviction is
     irreversible and hurts exact recall.
2. **Query-aware sparse reads.**
   - QSA top_k=2048 (4-token blocks) is the current candidate.
   - Quest-style page min/max is the fallback if QSA quality fails.
   - Always keep sink/recent window plus selected blocks; never pure window.
3. **Head/layer differentiation.**
   - Some heads are retrieval heads; keep larger budgets there.
   - Streaming heads can use sink + window.
   - Do not hard-code "4 sink tokens" before checking Bonsai's attention gate.
4. **MTP-aware selection.**
   - Select pages with the first draft query, reuse for the other draft positions;
     verify the overlap and acceptance.
   - Do not scan metadata in the draft loop.
5. **GDN replay rollback.**
   - Verify without overwriting committed state; apply only the accepted prefix.
   - Keep state f32; no int8.
6. **Prefill is separate.**
   - 64k cold prefill on CPU+FPGA ~25–35 min.
   - Offline prefix cache is the supported path. A 3070 is an optional
     development comparison (~1–3 min), not a runtime dependency.
   - 256k cold prefill ~1.5–2 h; snapshot only.

## Quality gates

- 64k QSA vs dense: RULER/NoLiMa ≤1–2 pp; PPL ≤2%.
- 128k: recall/RULER ≤2–3 pp; if >5 pp, drop to research mode.
- 256k: only if decode ≥8 tok/s and warm cache ≤15 s; quality is secondary to
  the "archival" use case.
- Do not use PPL alone. Sparse attention can preserve PPL while breaking
  multi-needle retrieval.

## Open questions

- Does QSA's 2048-token budget hold on Chinese and code tasks?
- Does QSA quality degrade smoothly from 64k to 128k to 256k?
- How much does the QSA indexer cost on AVX2?
- Does MTP acceptance drop at 128k/256k?
- Is a 128k-only product mode enough, with 256k handled by retrieval?
