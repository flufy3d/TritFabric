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

- [ ] 128k measured
- [ ] 256k measured
- [ ] Snapshot/restore
- [ ] Quality curves
- [ ] Decision
