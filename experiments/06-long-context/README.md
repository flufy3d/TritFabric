# 06 — Long context

**Question:** Can 128k be a product mode and 256k an archival mode with QSA +
Q8 KV + snapshot/cache, without retraining?

## Protocol

1. 128k QSA Q8; measure decode, KV read, host RAM, quality.
2. 256k QSA Q8; full KV resident; snapshot KV + GDN state + QSA metadata.
3. Prefill: offline prefix cache is the supported path; 3070 chunked/offload is
   an optional development comparison. Record both if available.
4. Warm cache restore: target ≤15 s.
5. RULER/NoLiMa at depth; multi-update and multi-turn.
6. Compare against 64k; do not let 64k regress.

## Gate

- 128k ≥8 tok/s and quality within 2–3 pp; otherwise research only.
- 256k decode ≥8 tok/s and warm restore ≤15 s; otherwise archive only.
- Cold prefill documented; no interactive promise without GPU/cache.

## Status

- [x] 128k measured (M6 / WP-4.0, 2026-12-09, Qwen4-35B-A3B, live FPGA 1768)
- [ ] 256k measured (not in the M6 scope)
- [x] Snapshot/restore
- [x] Quality at depth (5 / 35 / 65 / 95 %; single 128k haystack, not a full curve)
- [x] Decision (128k)

## Results (M6, `reports/m6-128k-and-hardening.md`, raw data `runs/m6/`, `runs/m6-128k/`)

| Metric | 64k | 128k | Gate |
|---|---:|---:|---|
| `B = 1` decode, Host + FPGA 1768 (pgo-use, 12 T, 3 × 32 steps) | 20.81 tok/s | **20.44 tok/s** (2,416.7 MB/tok) | ≥ 8 tok/s ✓ |
| `B = 1` decode, host-only | 15.25 tok/s | **15.01 tok/s** | ≥ 8 tok/s ✓ |
| QSA reads per layer (FlashAttention rows / indexer pools) | 2,049.5 / 16,388 | 2,049.5 / 32,772 | — |
| full Q8 KV store resident (K+V + indexer keys), peak host RAM | 0.77 GiB | 1.54 GiB, ≤ 11.8 GiB per process | ≤ 24 GiB ✓ |
| cold prefill, Host + FPGA (Exact / fast-math) | 11.29 min (WP-3.3) | **23.15 / 21.47 min** | documented ✓ |
| prefix snapshot (128,063 tokens): size, save, warm restore | 0.88 GB, —, 0.46 s (M3) | **1.68 GB, 11.25 s, 0.78 s**; bit-identical to direct continuation | warm restore ≤ 15 s ✓ |
| retrieval at depth (exact needles) | 32k: 7/7 RULER | **4/4** (5 / 35 / 65 / 95 %) | — |
| NoLiMa (zero lexical overlap) | 32k: 3/3 | **1/2** (65 % pass; 5 % = 121k tokens back: clue retrieved, hop missed) | — |

Decision: **128k is a product mode on this machine** — decode keeps 98 % of the 64k speed (only the QSA indexer grows),
the full Q8 KV store stays resident, and a 128k context is restored from its snapshot in under a second instead of a
23-minute prefill. Latent-association questions over > 100k tokens of distance are the weak spot (a model property,
correct in short context on both engines). 256k remains unmeasured.
