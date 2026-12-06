# PTQ1_0 2-bit reorder — negative end-to-end result

> Branch `feat/ptq1-reorder` (`9d1258c2`) implements the load-time 2-bit/trit
> reorder and the reordered multi-column kernel. It is bit-exact, but it does not
> improve end-to-end speed on this model/host. **Do not merge it as an
> optimisation.** Keep the branch for reference.

## What was built

- 34 B per 128 weights (32 packed bytes + fp16 scale), byte `b` holding positions
  `{b, b+32, b+64, b+96}`.
- A mutex-guarded repack cache in `ggml-cpu`, repacked cooperatively by the graph
  workers; 6.16 GiB / 400 tensors in 5.5–6.6 s.
- Reordered multi-column AVX2 kernel, 8/4/2/1-column bodies, 16 as 8+8.

## Verification

| Check | Result |
|---|---|
| Reorder losslessness | 2,560 blocks, 0 trit / 0 scale mismatches |
| Kernel parity vs native single-column | max abs 0.0 (bit-identical); vs double ref 4.3e-5 |
| End-to-end determinism | 32 tokens, `--temp 0 --seed 42`: 190/190 chars identical |
| Prefill p1k | 4.1 → **4.3 tok/s** (+5 %) |
| MTP p256 | 2.1 → **2.1 tok/s** (same-binary A/B) |
| Repack cost | 5.5–6.6 s once per load |

## Why it did not help

- Prefill batches **16 tokens** (93 % of mul_mat chunks). The native multi-column
  kernel already amortises the decode 16×, so the reorder only saves the unpack
  and adds 21 % weight bytes.
- Direct single-thread kernel numbers: ncols 4 `21.5 → 24.5`, ncols 16
  `21.1 → 22.8` GMAC/s. The 16-column gain is ~8 %, matching the +5 % end to end.
- The G1 263 GMAC/s figure was the **g128 activation** variant: it folds four
  Q8_0 scales into one and pre-subtracts a query bias. That changes the arithmetic
  and cannot be used without changing tokens, so it was not adopted.

## Decision

- Keep `master` at `78a862107` (native multi-column kernel).
- Branch stays as a reference; merging it would cost 21 % RAM for ~5 % prefill.
- The next lever is not the weight codec. It is whatever consumes the other ~56 %
  of the step (measured prefill 4.3 tok/s vs a ~9.7 tok/s matmul-only budget).
  Per-op profiling is the next task.
