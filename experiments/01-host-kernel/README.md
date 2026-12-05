# 01 — Host kernel

**Question:** Can the host reach ~250 GMAC/s on the real ternary matrix shapes
with load-time reorder and 4-query batching?

## Protocol

1. Reorder PTQ1_0 to 2-bit/trit; verify token-for-token parity.
2. Benchmark matrix shapes from FFN/QKV/GDN at 1/2/4/8 queries, 6/12 threads.
3. Measure non-temporal writes for state/KV.
4. Measure QSA indexer + top-k selection at 64k.
5. Measure QSA attention (2048 tokens) vs dense (65536), same Q8 KV.

## Gate

- 4-query GEMV ≥250 GMAC/s.
- No token drift vs reference decode.
- Attention kernel time recorded; if dense >100 ms/step, QSA is mandatory.

## Artifacts

`runs/01-host-kernel/`; update `docs/research/host-kernel.md`.

## Status

- [ ] Reorder implemented
- [ ] 4-query GEMV benchmarked
- [ ] QSA attention benchmarked
- [ ] Gate decision
