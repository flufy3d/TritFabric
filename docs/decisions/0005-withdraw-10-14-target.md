# Decision 0005 — Withdraw the 10–14 tok/s target and pause the 27B dense route

- **Date:** 2026-12-06
- **Status:** accepted
- **Supersedes:** the 10–14 / 15–20 targets in `docs/plan.md` §0, gates G5/G6 in
  §12, and the "G5 unchanged" clause of ADR 0004.
- **Evidence:** `reports/m2-estimate-postmortem.md`,
  `reports/m1-cpu-profile.md`, `reports/m1-64k-baseline.md`, and the measured
  board DDR/PCIe numbers in `MS-FPGA1768-Hardware-Lab` (2026-11-19/20).

## Context

The bootstrap target was **10–14 tok/s** at 64k (15–20 stretch). It was a
bandwidth roofline, not a per-layer time model:

```
6.0 GB / (42.8 host + 36.4 FPGA GB/s) = 75.8 ms -> 13.2 tok/s
```

It assumed (a) host attention/GDN compute was free or overlapped with the FPGA
FFN, and (b) the step was `max(host, FPGA)`, not `host + FPGA`.

Measured reality at 64k, no MTP:

| Term | ms |
|---|---:|
| FPGA FFN (3.74 GB / 32.4 GB/s payload + 10 %) | 127 |
| Host attention/GDN compute (GDN proj 121, attn proj 37, FA 37, scan 12, elementwise 16) | ~220 |
| Non-op gap (graph/plan/sampling) | 87 |
| PCIe + step sync | 1 |
| **Step** | **431** |

That is **2.32 tok/s**; MTP draft 1 gives 2.81 (1.52 committed/step), draft 3 is a
net loss (2.24). The host non-FFN work alone is 303 ms, so even a zero-cost FPGA
FFN caps the step at 3.3 tok/s.

The dominant errors were:

1. **Overlap assumption.** Layer L's FFN depends on layer L's attention/GDN;
   layer L+1 depends on layer L's FFN. Batch-1 decode has no cross-layer
   pipeline. The only valid overlap is tensor parallelism inside the FFN.
2. **Host compute omitted.** The host was treated as a weight-stream reader; the
   GDN projections are 22.8 % of MAC and run at ~48 GMAC/s on batch-1 matrices,
   not 145–250.
3. **Kernel rate overstated.** The int8 peak was 3× too high (1,102 vs 369.9
   GMAC/s); the production PTQ1_0 kernel is 106–145 GMAC/s.
4. **Non-op gap omitted.** 87 ms/token (15.5 % of decode) was not in the model.
5. **MTP overestimated.** 1.0–1.6 committed/step measured vs 1.7–2.5 assumed;
   the 15–20 stretch depended on the assumption.

The FPGA DDR and PCIe are **not** the problem: 36.4 GB/s aggregate (32.4
payload), 7.105/7.065/13.031 GB/s, ~4 µs per 4 KB transfer.

## Decision

1. **Withdraw 10–14 and 15–20 tok/s as targets.** The measured replay estimate
   for 27B dense at 64k on this host is **2.3–3.1 tok/s**.
2. **Suspend G5 (10 tok/s) and G6 (14 tok/s).** Do not start M3 RTL on the
   assumption that either is reachable.
3. **Pause the 27B dense route pending a product decision:**
   - (a) accept **~3 tok/s** for 27B dense at 64k, or
   - (b) switch to a **3B-active MoE** or a smaller dense model.
4. **Preserve the route in a backup branch.** All M1/M2 artifacts remain
   reusable: the PTQ1_0/QSA engine port, multi-column kernel, sparse QSA mask
   path, 64k state cache, G1 host benchmarks, and the board DDR/PCIe numbers.
5. **Any future target must use** `sum(host ops) + max(FFN shards)`, not
   `total bytes / total bandwidth`, and host op times must be measured per shape
   (FFN, GDN, attention), not inferred from one kernel bench.

## Consequences

- The 27B dense route is paused, not deleted; it can ship at ~3 tok/s if the
  product accepts that.
- A model pivot reuses the engine/QSA/state work but invalidates the 27B-specific
  weights and quality gates.
- The measured board DDR/PCIe numbers remain the G4 baseline.
- The next decision is product-level, not engineering-level: accept ~3 tok/s or
  change the model.

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Keep 10–14 tok/s | requires a 6× host speedup; no kernel change delivers it |
| Blame the FPGA | FPGA FFN 127 ms is below the host's 303 ms |
| Write RTL anyway | 6–9 weeks to reach 2.3–3.1, not 10 |
| Lower the target to 8–10 | still 3× above the measured ceiling |
| Delete the 27B route | the work is reusable and the route may still ship at ~3 tok/s |
