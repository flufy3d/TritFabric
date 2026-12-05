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

- [x] Reorder implemented — 2 bits/trit, 2.125 bpw (1360 B/row), lossless:
      2,560 blocks decoded from both layouts, 0 mismatching trits.
- [x] 4-query GEMV benchmarked — FFN M=17408, K=5120, 28 copies (632 MiB
      packed). 12 threads: 262.9 GMAC/s, 17.5 GB/s effective, median of 3.
      6 threads: 166.9 GMAC/s.
- [ ] QSA attention benchmarked — not in this run.
- [x] Gate decision — host G1 gates pass at 12 threads (read 42.8 GB/s,
      4-query 262.9 GMAC/s). See below for caveats.

## Result (2026-12-05)

Harness: `benchmarks/host/` (self-contained, no llama.cpp linkage; PTQ1_0 layout
copied from `flufy3d/llama.cpp` `18e1fa823`). Full tables and machine state in
`docs/research/host-kernel.md` § *Idle measurements (2026-12-05)*.

| Kernel, 12 threads | GMAC/s | Effective GB/s |
|---|---:|---:|
| native 1.75 bpw, 1 query | 77.9 | 17.05 |
| native 1.75 bpw, 4 queries | 145.2 | 7.94 |
| reorder 2.125 bpw, Q8_0 act, 1 query | 98.4 | 26.15 |
| reorder 2.125 bpw, Q8_0 act, 4 queries | 183.9 | 12.21 |
| reorder 2.125 bpw, 128-wide act, 4 queries | **262.9** | 17.46 |

- STREAM read 39.3–43.1 GB/s (6t, varies with background load) / 42.8 GB/s (12t);
  `triad_nt` 40.9 / 41.3 GB/s.
- Parity vs scalar double reference: max abs ≤ 4.9e-07 on every kernel, all PASS.
- The 250 GMAC/s gate needs **12 threads**. At 6 threads (one per physical core)
  the reordered kernel is 167 GMAC/s, i.e. 33 % short.
- The native 1.75 bpw format cannot reach the gate at any query count: even at 4
  queries it is 145 GMAC/s. The load-time reorder is required, not optional.

### Caveats

- The machine was not fully idle (resident `node.exe` agent service, 5–35 % of
  the machine). Workers were pinned one per LP at high priority; the 12-thread
  numbers are reproducible to <1 %, the 6-thread numbers are noisier.
- Query batches stop at 4. Protocol item 2 also asks for 8; not measured yet.
- PCIe 10 KiB round-trip (the third G1 clause, <10 µs) is a separate FPGA-shell
  measurement and is not covered here.
