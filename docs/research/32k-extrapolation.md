# 32k screening and 64k extrapolation

> Status: methodology note, 2026-12-06. Applies to Bonsai 2.5 27B and to the
> Qwen4-35B-A3B ternary candidate. The rule: **32k is for iteration; 64k is the
> gate.** Extrapolated numbers are estimates and must be labelled as such.

## Why 64k runs are expensive

- The current PTQ1_0 prefill path has no weight reuse (`nrc == 1`), so prefill is
  roughly linear in tokens: 64k ≈ 2× 32k. Bonsai measured 4.99 h for 65k.
- The 64k decode itself is not the expensive part once a state exists: the
  2.69 GB `p64k.state` loads in seconds. The cost is the one-time prefill.
- Qwen4 ternary has a smaller active model (3B), but the 20B PLE and MoE routing
  may still make a 64k prefill a multi-hour job.

## What can be extrapolated

| Metric | 32k → 64k | Basis |
|---|---|---|
| Decode tok/s | **Yes**, with a +10–20 ms/token correction | weights and the selected 2048 KV cells are context-independent; only the QSA mask scan doubles |
| Prefill tok/s | **Yes**, ~linear for the current engine | no weight reuse; 64k ≈ 2× 32k + attention term |
| Peak RAM | **Yes**, +KV delta (≈1.05 GiB from 32k to 64k) | KV is linear in context |
| Quality (RULER/NoLiMa/LongBench) | **No** | sparse-attention failures can be silent; a 32k pass does not imply 64k |
| MTP acceptance | **Partially** | draft distribution and context change; the gate must measure 64k |

### Decode correction

At 64k the QSA mask path measured 1.410 tok/s; the compact `kv_rows` path saved
the mask scan and reached 1.453 tok/s (+3 %, ≈21 ms/token). At 32k the mask scan
is about half, so:

```
step_64k ≈ step_32k + 10..20 ms
tok/s_64k ≈ 1000 / (1000 / tok/s_32k + 10..20)
```

For Bonsai at 1.56 tok/s (641 ms), the correction is 1.5–3 %. For Qwen4 at
8–11 tok/s (91–125 ms), the correction is 8–18 % — larger, so do not ignore it.

## What must still be measured at 64k

1. **Quality gate.** 32k is screening only. Promote the best 1–2 configs to a
   pre-registered 64k suite (e.g. 4 RULER tasks × 50 samples + a NoLiMa subset)
   with confidence intervals. Do not extrapolate a pass.
2. **MTP acceptance.** Draft acceptance at 32k can differ at 64k; measure the
   gate arm at 64k.
3. **Peak RAM / OOM.** 32k underestimates KV by ~1 GiB; check the 64k peak once.
4. **One 64k speed anchor per model/config.** The 32k sweep ranks configs; the
   64k anchor confirms the winner.

## Practical protocol

### Bonsai (already has a 64k state)

- Use `runs/02-qsa-sparse/p64k.state` (2.69 GB, 64,583 tokens) for all decode
  experiments. No re-prefill.
- Run 32k sweeps for new kernels/MTP settings; confirm the winner with one 64k
  decode (32 tokens, 3 reps) using the state.
- Prefill experiments: measure 32k, fit a line, extrapolate; validate once at 64k
  only if the 32k number changes the decision.

### Qwen4 ternary (no 64k state yet)

1. Run 32k prefill once; save the state (KV + GDN + QSA metadata).
2. Measure 32k decode, MTP/draft acceptance, peak RAM.
3. Extrapolate 64k decode with the +10–20 ms correction; label it **estimate**.
4. Only if the 32k speed and quality clear a pre-registered threshold, run the
   64k prefill and the 64k gate. If the 32k number is already below the gate,
   stop — do not spend the 64k prefill.
5. For quality, 32k is a screen; a 64k pass needs the reduced suite above.

## Reporting rules

- Every extrapolated number carries the 32k anchor, the correction, and the
  label `estimate`.
- A gate can only be closed by a 64k measurement, never by an extrapolation.
- If the 32k and 64k anchors disagree by more than the correction, update the
  correction and re-run the 32k sweep; do not tune the gate to the estimate.
