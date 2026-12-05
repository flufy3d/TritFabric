# 02 — QSA quality

**Question:** Is QSA at 64k within the quality budget of dense attention, and
what is the 128k/256k degradation curve?

## Protocol

1. Same model, same Q8 KV, same seed: QSA vs `LLAMA_QSA_DENSE=1`.
2. 64k: RULER (multi-key, multi-query, variable tracking), NoLiMa, LongBench-v2
   subset, task-specific Chinese/code set.
3. 128k/256k: same suites, fewer samples; record depth curves.
4. PPL on PG-19, Japanese Wikipedia, code — but never as the primary gate.
5. Record exact-match and answer-consistency, not just multiple-choice score.

## Gate

- 64k: ≤1–2 pp drop on retrieval and aggregate tasks; PPL ≤2%.
- 128k: ≤2–3 pp or drop to research mode.
- 256k: record only; no product promise.

## Status

- [ ] 64k A/B complete
- [ ] 128k A/B complete
- [ ] Failure modes documented
- [ ] Decision
