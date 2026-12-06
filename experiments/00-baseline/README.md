# 00 — Baseline

**Question:** What is the real 64k Q8 + MTP baseline on the target host, before
any custom runtime or RTL?

## Protocol

1. Freeze the model file and QSA patch; record SHA256.
2. Run 3× idle host STREAM read/copy/triad, 6 and 12 threads.
3. Run 3× ternary GEMV: PTQ1_0 byte decode, 2-bit/trit reorder, 1/2/4 queries.
4. Run the patched QSA engine at 64k Q8 + MTP on CPU.
5. Optional: run the same on the 3070 at 32k Q8 and 64k Q4 (8 GB limit), only as
   a development comparison. It is not a gate and not a deployment dependency.
6. Run `LLAMA_QSA_DENSE=1` A/B.
7. Run RULER/NoLiMa/LongBench subset and 64k PPL.
8. Record MTP acceptance by position.

## Gate

- G1: host read ≥40 GB/s; 4-query reordered GEMV ≥250 GMAC/s; PCIe round-trip
  <10 µs.
- G2: QSA 64k within 1–2 pp of dense; MTP ≥1.7 token/step.

## Artifacts

- `runs/00-baseline/` (git-ignored): raw logs, JSON, CSV.
- `docs/research/host-kernel.md` updated with idle numbers.
- `docs/research/qsa.md` updated with reproduced quality.

## Status

- [x] Model downloaded and hashed
- [x] QSA patch applied
- [x] CPU 64k Q8 measured (no MTP; 1.4 tok/s)
- [ ] Optional 3070 comparison measured
- [ ] Quality A/B complete
- [ ] Gate decision recorded

Port details and smoke numbers: `reports/m1-engine-port.md`.
