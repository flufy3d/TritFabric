# Post-mortem — why the 10–14 tok/s estimate was wrong

> Status: post-mortem, 2026-12-06. Uses the measured host profile
> (`reports/m1-cpu-profile.md`), the 64k baseline (`reports/m1-64k-baseline.md`) and
> the measured board DDR/PCIe numbers in `MS-FPGA1768-Hardware-Lab`.
> The original target is **not** reachable on this host with the 27B dense model.

## The original estimate

The bootstrap docs stated **10–14 tok/s** at 64k (15–20 stretch). The arithmetic was
a bandwidth roofline, not a per-layer time model:

- Weights **6.0 GB/token**.
- Host DRAM **42.8 GB/s** + FPGA DDR **36.4 GB/s** = **79.2 GB/s** aggregate.
- `6.0 / 79.2 = 75.8 ms` → **13.2 tok/s**; with 75–105 % efficiency → **10–14**.
- Stretch: MTP 1.7 tokens/step → `6.0 / 1.7 = 3.53 GB/token`;
  `3.53 / 79.2 = 44.6 ms` → 22.4 tok/s; with 70–90 % efficiency → **15–20**.

The model implicitly assumed two things that are false:

1. The host's attention/GDN **compute** is free or fully overlapped with the FPGA FFN.
2. The step is `max(host, FPGA)`, not `host + FPGA`.

## The measured step

At 64k, no MTP, the measured/estimated step is **431 ms**:

| Term | ms | Source |
|---|---:|---|
| FPGA FFN (3.74 GB / 32.4 GB/s payload + 10 %) | **127** | board DDR measured 36.4 GB/s aggregate; 32.4 payload |
| Host attention/GDN compute | **~220** | profile: GDN proj 121, attn proj 37, FA 37, GDN scan 12, elementwise 16 |
| Non-op gap (graph/plan/sampling) | **87** | profile, 15.5 % of decode |
| PCIe + step sync | **1** | 128 × ~4 µs + 2.5 MB / 7 GB/s |
| **Total** | **431** | **2.32 tok/s** |

With MTP draft 1 the host side grows to ~413 ms and commits 1.52 tokens/step:
`(413 + 127 + 1) / 1.52 = 356 ms/token` → **2.81 tok/s**. Draft 3 is a net loss.

## Error table

| Term | Bootstrap model | Measured | Delta |
|---|---:|---:|---:|
| FPGA FFN | 104 ms | 127 ms | +23 |
| Host attention/GDN compute | 0 (assumed overlapped) | ~220 ms | **+220** |
| Non-op gap | 0 | 87 ms | **+87** |
| PCIe/sync | ~0 | 1 ms | +1 |
| **Step** | **104 ms** (max model) | **431 ms** | **+327** |
| **tok/s** | **9.6–13.2** | **2.32** | **4.1–5.7×** |

The balanced roofline (75.8 ms) gives 13.2; the `max(host, FPGA)` model with all FFN
on the FPGA gives 104 ms → 9.6. The stated 10–14 spans those two. The measured
431 ms is 4.1–5.7× worse, and **almost all of the delta is host compute + gap**, not
FPGA or bandwidth.

## Root causes

1. **Overlap assumption (largest).** Layer L's FFN depends on layer L's attention/GDN;
   layer L+1's attention depends on layer L's FFN. For batch 1 there is no cross-layer
   pipeline. The only valid overlap is tensor parallelism *inside* the FFN (host shard
   + FPGA shard). The correct step is `host_non_FFN + max(host_FFN, FPGA_FFN)`, not
   `max(host, FPGA)`.
2. **Host compute omitted.** The host was treated as a 2.2 GB weight-stream reader
   (51 ms). In reality the GDN projections are 22.8 % of MAC and run at ~48 GMAC/s on
   the small batch-1 matrices, not the 145–250 GMAC/s FFN-shape bench. FA, GDN scan and
   elementwise add ~65 ms more.
3. **Kernel rate overstated.** The target was 250 GMAC/s; the production PTQ1_0 kernel
   is **106–145 GMAC/s**. The bootstrap int8 peak of **1,102 GMAC/s was 3× too high**
   (it double-counted the 16 products in `vpmaddwd`); the corrected peak is 369.9.
4. **Non-op gap omitted.** 87 ms/token (15.5 % of decode) is outside every ggml op:
   graph build/plan, sampling, detokenisation, server/SSE.
5. **MTP overestimated.** The plan assumed 1.7–2.5 committed tokens/step. Measured:
   1.0 (off), 1.52 (draft 1), 1.6 (draft 3), and draft 3 costs 2.05× one token, so it is
   a net loss. The 15–20 stretch depended on the 1.7+ assumption and is gone.

## What was right

- **QSA/KV**: estimated 64 MiB/token, measured ~68 MiB/token; QSA does turn 64k decode
  from KV-bound into weight-bound.
- **FPGA DDR**: 36.4 GB/s aggregate measured (32.4 payload); the 28 GB/s gate is 77 %.
- **PCIe**: 7.105 GB/s H2D, 7.065 D2H, 13.031 both; 4 KB transfer ~4 µs, so 10 KiB
  round-trip ~5–6 µs and 128 transfers/step ~0.5 ms. The <10 µs and <3 ms clauses are
  effectively met.
- **Weight sizes**: 6.0 GB total, 3.8 GB FFN.
- **Host weight read**: 42.8 GB/s; the host is compute-bound, not bandwidth-bound.

## Corrected estimate

**2.3–3.1 tok/s at 64k** (no-MTP to draft 1 + gap fix), not 10–14. The bandwidth
roofline is still a valid upper bound on the *memory* side; it is not a system model.

## Lesson

The plan's "measure before RTL" rule worked: the error was caught after two weeks of
measurement, before any RTL. The fix is not a faster kernel; it is a per-layer
dependency model plus measured host op times. Any future target must be
`sum(host ops) + max(FFN shards)`, not `total bytes / total bandwidth`.
