# Decision 0004 — Revise G3 to a sparse-64k host gate and add an integration replay gate

- **Date:** 2026-12-06
- **Status:** accepted (supersedes the G3 throughput clause in plan §5)
- **Evidence:** `reports/m1-cpu-profile.md`, `reports/m1-64k-baseline.md`,
  `reports/m1-reorder-result.md`; decision memo from GPT-6.2-Astra (2026-12-06).

## Context

The original G3 required **host-only 64k Q8 + MTP ≥6 tok/s**. Measurements on the
target i7-5820K show that this is not reachable with token-identical arithmetic:

- The production PTQ1_0 matmul is **106 GMAC/s** in prefill and **145 GMAC/s** in
  the best 4-query bench, against a measured int8 peak of **369.9 GMAC/s**.
- Prefill spends **89.7 %** of wall in MUL_MAT; decode **78.6 %**.
- A 6 tok/s budget is 166.7 ms per committed token. With MTP draft 3 (2.9
  committed tokens/step) the main model alone needs ~213–291 GMAC/s after
  reserving 10 ms sparse attention, 20 ms other ops and 15 ms non-op time.
  Keeping the measured 74–87 ms/token non-op gap pushes the requirement to
  **517–565 GMAC/s**, above the measured int8 peak.
- The highest-leverage kernel change (better 4-row verify microkernel) is worth
  at most ~13 % wall; GDN fusion ~3 %; lm_head ~2 %. The reorder experiment was
  bit-exact but gave only +5 % prefill and +21 % RAM.

The FPGA path is different: it takes **70.1 %** of the matmul MACs (FFN). The
host keeps GDN projections (22.8 %), attention projections (6.9 %) and the
attention/KV/GDN/MTP state. A host-only gate that ignores the offload therefore
does not protect the integration; a replay gate does.

## Decision

1. **Replace the G3 throughput clause** with:
   - 64k, batch 1, full Q8 KV, **real sparse QSA** (not the dense-mask path),
     MTP draft 3, **host-only ≥2.0 committed tok/s**; median of 3, same engine
     commit, model hash, ~65k prefix, seed 42, single sequence.
   - Keep G3's other clauses: peak RAM ≤24 GB, no OOM, cold prefill recorded,
     warm cache ≤15 s, quality unchanged.
2. **Add a hard pre-M3 integration gate:** replay the exact FFN shard on the host
   timeline (host remaining FFN, attention, GDN, draft, rollback, control) and
   require a predicted **≤100 ms per committed token** with the measured PCIe
   round-trip (<10 µs) and step sync (<3 ms). Board DDR 28 GB/s remains a G4
   assumption until measured.
3. **Do not chase 6 tok/s on the host.** The next host work is the sparse-QSA
   path and the 64k four-arm measurement, not further dense-kernel tuning.
4. G5 (integrated 10 tok/s) is unchanged.

## Consequences

- The 64k host gate now measures the path the product actually uses; the old
  dense-mask 1.4 tok/s number is a reference, not the gate.
- M3 may start only after the replay gate passes; if it does not, the plan falls
  back to more FPGA sharding or a lower target.
- The 87 ms/token non-op gap is a known 15 % tax; fixing it is optional and does
  not by itself justify a scheduler rewrite.

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Keep G3 at 6 tok/s | requires >int8 peak with token-identical math |
| Lower G3 to 2.0 without sparse QSA | measures the wrong path; dense mask is not the product |
| Start M3 on the current numbers | no replay gate; host/FPGA overlap unproven |
| Spend weeks on a 1.2× microkernel | ≤13 % wall, delays the sparse path |
