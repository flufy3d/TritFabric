# M1 64k baseline — QSA mask, Q8 KV, host-only

> Status: measured 2026-12-05/06 on the target host. This is the "before" number for M2.
> No sparse-attention kernel was active: the QSA selection materialises a dense mask
> and reads the full KV cache.

## Configuration

| Item | Value |
|---|---|
| Engine | `flufy3d/llama.cpp` master `18e1fa823` (CPU-only AVX2 build) |
| Model | `Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf`, 6,442,564,320 B |
| Context | 65,536 cells; prompt 65,053 tokens (58,032 words × 1.121 tok/word) |
| Attention | QSA mask path: `LLAMA_QSA_DENSE=0`, `LLAMA_QSA_BLOCK_KERNEL=0` |
| KV | `-ctk q8_0 -ctv q8_0`, `-fa on` |
| Threads | 12 (`-t 12 -tb 12`) |
| MTP | off (the 1k probe showed draft 3 is a net loss with the current kernel) |
| Decode | 32 tokens, `--temp 0 --seed 42` |
| Log | `runs/00-baseline/64k-qsa-mask.log` (git-ignored) |
| RAM trace | `runs/00-baseline/64k-ram.csv`, 983 samples at 30 s |

## Results

| Metric | Value |
|---|---:|
| Prompt eval | **2.2 tok/s** |
| Implied prefill wall time | **~8.2 h** |
| Generation | **1.4 tok/s** |
| Peak working set | **9.09 GB** |
| OOM / crash | none |
| 64k Q8 KV resident | ~2.1 GiB (as budgeted) |

## Bytes per token (mask path)

| Component | Bytes/token |
|---|---:|
| Weights (PTQ1_0, one pass) | ~6.0 GB |
| Full Q8 KV read (mask path, 64k) | ~2.1 GB |
| GDN f32 state | ~0.15 GB |
| **Total** | **~8.25 GB/token** |

At 1.4 tok/s that is an effective **~11.6 GB/s** against a measured 42.8 GB/s
read ceiling. The gap is kernel inefficiency, not DRAM: the single-query
PTQ1_0 `vec_dot` runs at 78–111 GMAC/s and the mask path pays dense attention
over all 65k keys.

The plan's QSA target of ~64 MiB/token is **not** reached: the mask path reads the
whole KV cache. A block-sparse CPU kernel is required to turn QSA into a bandwidth
win.

## Gate status

- **G3 (host-only 64k Q8 + MTP ≥6 tok/s): FAIL, 1.4 tok/s.** 4.3× short.
- G3's other clauses: peak RAM ≤24 GB PASS (9.09 GB); no OOM PASS; prefill
  recorded (8.2 h, far above the 25–35 min CPU+FPGA budget); warm cache not yet
  measured.

## What this changes

The measured limit matches the prefill/MTP probe: PTQ1_0 has no multi-column
reuse (`nrc == 1`), so every token and every draft row re-reads the weights. The
next work is a multi-column PTQ1_0 kernel:

1. `nrc == 2` in the native AVX2 `vec_dot` (small, immediate ~2× for MTP/prefill).
2. A 4-column (MTP) and 16–64-column (prefill) tiled path that decodes a weight
   block once and reuses it, using the 2-bit/trit layout measured in G1
   (262.9 GMAC/s at 4 queries).
3. With 2.9 accepted tokens/step and a 4-column kernel at ~263 GMAC/s, the
   arithmetic budget is ~0.41 s/step over 27 GMAC/token, i.e. ~7 tok/s before
   attention; 6 tok/s is plausible only if the sparse KV path is also active.

## Correction and new measurements (2026-12-06)

**The mask path does not read the full 2.1 GiB KV.** The CPU flash-attn kernel
checks `mv == -INFINITY` and `continue`s *before* the K/V load
(`ggml/src/ggml-cpu/ops.cpp:9116`), so the QSA mask path already reads only the
selected cells: about **68.1 MiB/token**, not 2.1 GiB. The 2.1 GiB figure applies
only to `LLAMA_QSA_DENSE=1` full attention, which measured **1,092.6 ms/token** of
FA and **0.485 tok/s** decode. Corrected bytes/token: ~6.0 GB weights +
68 MiB KV + 151 MB GDN ≈ **6.2 GB/token**.

The `kv_rows` compact path (`feat/qsa-sparse-decode`, `6fa965230`) is bit-exact
but saves only the 64k mask scan: **1.453 vs 1.410 tok/s** (+3% at 32 tokens,
+1.8% at 128). It is disabled for MTP because the verify batch has `n_tokens > 1`.

State save/load works: a 2.69 GB state for 64,583 tokens loads and decodes with
identical token IDs; the 64k prefill itself took **4.99 h (3.59 tok/s)** and was
done once.

### 64k MTP draft 3 (same state, 32 tokens, median of 3)

| Arm | committed tok/s | median step | committed/step | peak RAM |
|---|---:|---:|---:|---:|
| MTP off, mask path | **1.557** | 0.6755 s | 1.000 | 8,464 MiB |
| MTP d3, sparse flag | **1.210** | 1.3869 s | 1.600 | 9,378 MiB |
| MTP d3, dense mask | **1.205** | 1.4130 s | 1.600 | 9,370 MiB |

MTP is **22% slower** than no-MTP at 64k. Tokens are identical across all nine
runs (sha256 `2c6fa69f…a5848bed`), so the loss is cost, not quality: the 4-row
verify batch costs ~2.0× one token (native multicol kernel is only 1.86× at four
columns), while only ~1.6 tokens are committed per step. The draft head itself
accepts 100% of the drafts it emits, but it emits only ~1 token per step; the
verify cost therefore cannot be amortised.

Consequences: revised G3 (64k + MTP ≥2.0) **FAILS** at 1.21; the best host-only
64k number is **1.56 tok/s without MTP**. Further kv_rows work is pointless; the
levers are (a) cheaper 4-row verification, (b) drafting more than one token per
step, or (c) a revised gate.
