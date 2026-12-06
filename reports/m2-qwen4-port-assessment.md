# Qwen4 ternary port assessment & per-op profile

> Status: 2026-12-06. Full model verified; 2048, 4k, 8k, and 32k measured on
> CPU-only (`flufy3d/llama.cpp` @ `104431274`); per-op and per-weight-type
> profiles completed at 2048, 4k, and 8k; 4k/8k needle retrieval verified.
> Promoted to active deployment target per ADR 0006.

## What is verified

- Reassembled `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`: **23,550,832,512 B**,
  SHA-256 `100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637`,
  matching release tag `aitherzeal-35b-v2-ptq1-mote`.
- GGUF v3, **882 tensors**, 76 metadata, architecture **`qwen4exp`**;
  **21.923 GiB** tensor payload.
- Exact per-group active byte audit (from GGUF header):

| Group | Type | Total | Active / token | Role |
|---|---|---:|---:|---|
| `per_layer_token_embd` | Q5_0 | 13.113 GiB | ~few KB | Lookup-only PLE n-gram table (host mmap) |
| `token_embd` | Q4_K | 272.81 MiB | ~1 KB | Lookup-only embedding (host RAM) |
| `blk.*.hc_{attn,ffn}_*` | BF16 | 645.00 MiB | 676 MB | 40×4 Hyper-Connections `(8192, 260)` / `(256, 8192)` |
| `blk.*.attn_qkv_gate` | Q6_K | 491.62 MiB | 515 MB | 30 GDN layers |
| `blk.*.ssm_out` / `attn_q` / `attn_output` / `shexp` / `indexer` / `router` / misc | Q4_K / Q6_K / BF16 / F32 | 493.8 MiB | 519 MB | Remaining 40-layer trunk (`router` 80 MiB F32) |
| **`output.weight` (`lm_head`)** | Q6_K | **397.85 MiB** | **417 MB** | Final vocab projection (248,320) |
| **`blk.*.ffn_{gate,up,down}_exps`** | **PTQ1_0** | **6.562 GiB** | **220 MB** | 256 routed experts/layer, 8 active (688 KiB/expert) |
| **Active weight stream total** | — | **~8.54 GiB** | **2.347 GB** | Trunk 1.710 GB + `lm_head` 0.417 GB + MoE 0.220 GB |

- Dynamic state sizes (exact from GGUF config):
  - **GDN f32 state**: 30 layers × 32 v-heads × 128 × 128 × 4 B = **60.0 MiB**
    (2.0 MiB/layer; 64 KiB/head).
  - **64k Q8_0 KV cache**: 10 full-attn layers × 2 KV heads × 256 × 2 × 65,536 ×
    34/32 B = **~0.70 GiB**; QSA selected 2,048 tokens = **21.25 MiB/token**.
  - **64k QSA Indexer K-cache**: 10 layers × 16,384 pools (4× compress) × 128 ×
    2 B = **40.0 MiB** (4.0 MiB/layer).
- **No MTP / nextn tensors** in this GGUF.

## Engine fixes (`flufy3d/llama.cpp`, `feat/qsa-sparse-decode` @ `104431274`)

1. Duplicate GGUF keys warn and keep first value (`4b09149db`).
2. `tokenizer.ggml.pre = qwen4` mapped to `LLM_VOCAB_PRE_TYPE_QWEN35` (`467a51cce`).
3. Implicit Sylvester FWHT-512 registered on `ffn_{gate,up,down}_exps` across
   all 40 layers when `prism.hadamard.version` is absent (`104431274`).

## Measured: 2048, 4k, 8k, and 32k (CPU-only baseline)

Host only, Q8_0 KV, `-fa on`, `--temp 0` (`n = 1` exploratory runs; 3-rep
medians required before closing formal gates):

| Metric | 2048 cold | 2048 warm (`-t 6`) | 4k (`-t 6 -tb 8`) | 8k (`-t 6 -tb 8`) | 32k (`-t 6`) |
|---|---:|---:|---:|---:|---:|
| Prompt tokens | 6 | ~20 | ~4,100 | ~8,200 | 32,550 |
| Prefill | 16.5 tok/s | 14.4–19.5 tok/s | **18.0 tok/s** | **17.6 tok/s** | **15.3 tok/s** (35.5 min) |
| Decode | 6.3 tok/s | **8.0 tok/s** | **6.1 tok/s** | **6.4 tok/s** | **5.0 tok/s** (200 ms) |
| Peak RSS | 5.10 GB | ~5.1 GB | — | — | **8.99 GB** |
| Output / Retrieval | Paris | Coherent | **Exact needle `4182-ALPHA`** | **Exact needle `7394-OMEGA`** | Coherent summary |

Thread sweep at 2048 (`n=64`, warm page cache): `-t 6` **8.0 tok/s** (13.7 ms
gap), `-t 8` **7.2–8.0 tok/s** (gap grows to 34.3 ms due to HT barrier jitter),
`-t 10` **7.7 tok/s** (gap ~47 ms), `-t 12` **5.9 tok/s**. Using `-tb 8` for
prefill and `-t 6` for decode gives the best baseline speed.

## Measured per-op & per-weight-type decode profile

Diagnostic builds with `GGML_CPU_PROFILE=1` (and `LLAMA_QSA_FA_TIMING=1` at
4k/8k), `-t 6`, pure decode (`ms/token`):

### A. 2048 warm decode (`116.67 ms/tok` profile wall, `8.00 tok/s` reported)

| Category | `ms/tok` | % wall | Active bytes | Effective BW |
|---|---:|---:|---:|---:|
| **`MUL_MAT` (Trunk + `lm_head`)** | **60.67** | **52.0%** | **~2.13 GB** | **35.1 GB/s (82% host DDR!)** |
| ├ `bf16` (`hc_*`, `indexer`, `beta_alpha`) | 21.15 | 18.1% | 719 MB | 34.0 GB/s |
| ├ `q6_K` (`attn_qkv_gate`, `lm_head`, `shexp`) | 19.07 | 16.3% | ~969 MB | *(incl. repack)* |
| ├ `q4_K` (`ssm_out`, `attn_q/o`, `shexp`) | 17.88 | 15.3% | ~348 MB | *(incl. repack)* |
| └ `f32` (`router` + small) | 2.65 | 2.3% | 84 MB | 31.7 GB/s |
| **`MUL_MAT_ID` (`ptq1_0`, 8 routed experts)** | **24.81** | **21.3%** | **220 MB** | **8.9 GB/s (compute-bound!)** |
| `GATED_DELTA_NET` (30 layers f32) | **4.01** | 3.4% | 120 MB | Fast — keep on Host |
| `DSV4_HC_POST + PRE` (160 calls) | 5.47 | 4.7% | — | Lightweight |
| `FLASH_ATTN_EXT` (~100 tok prompt) | 0.59 | 0.5% | — | Dense window |
| Other ops (`CPY/UNARY/ADD/MUL/NORM/etc.`) | 7.40 | 6.3% | — | Lightweight |
| `ggml` unaccounted gap (`-t 6`) | **13.73** | **11.8%** | — | Not 54 ms |
| **Total** | **116.67** | **100%** | **~2.35 GB** | — |

### B. QSA sparse scaling (`4k → 8k → 64k` extrapolation, `-t 6`)

| Op (`ms/tok`) | 2048 (~100 tok) | **4k (4,352 KV)** | **8k (8,448 KV)** | **Slope / +4k** | **64k estimate** |
|---|---:|---:|---:|---:|---:|
| `MUL_MAT` (Trunk + `lm_head`) | 60.67 | 66.36 | 66.39 | 0.00 | **66.4 ms** |
| `MUL_MAT_ID` (MoE `PTQ1_0`) | 24.81 | 26.21 | 26.51 | 0.00 | **26.5 ms** |
| **`FLASH_ATTN_EXT` (`kv_rows=0`)** | 0.59 | **16.47** | **17.44** | **+0.97** | **~31.0 ms** |
| `GATED_DELTA_NET` (30 layers f32) | 4.01 | 4.35 | 4.37 | 0.00 | **4.4 ms** |
| `DSV4_HC_POST + PRE` | 5.47 | 6.11 | 6.15 | 0.00 | **6.2 ms** |
| `LIGHTNING_INDEXER` (10 layers) | 0.02 | **0.20** | **0.36** | **+0.16** | **~2.6 ms** |
| `TOP_K` + `TOP_K_MASK` (10 layers) | 0.06 | **0.87** | **1.18** | **+0.31** | **~5.5 ms** |
| `GET_ROWS` (kpool gather) | 0.15 | **0.51** | **0.91** | **+0.40** | **~6.5 ms** |
| Other elementwise | 7.17 | 8.31 | 8.17 | 0.00 | **8.2 ms** |
| **Summed ops** | **102.95** | **129.39** | **131.48** | **+1.84** | **~157.3 ms** |

## Correction of earlier `138 ms` host-floor misattribution

An earlier revision of this note subtracted `61.6 ms` (ideal weight read) from
`200 ms` (32k single run) and called the remaining `138 ms` an irreducible
"host floor", concluding FPGA would only reach 7.2 tok/s. **The per-op profile
disproves this:**

1. `138 ms` double-counted CPU matmul compute time (`MUL_MAT_ID` PTQ1_0 took
   24.8–26.5 ms for only 220 MB, and Trunk took 66.4 ms). When matmuls move to
   or split across FPGA, that CPU matmul time disappears.
2. The real non-matmul Host work + ggml gap at 2048 is only **31.2 ms** (17.5 ms
   ops + 13.7 ms gap), not 138 ms.
3. The sparse-context jump (`117 → 156–163 ms` at 4k/8k) is **NOT** the QSA
   indexer (`LIGHTNING_INDEXER` is only 0.36 ms at 8k → ~2.6 ms at 64k). It is
   `FLASH_ATTN_EXT` running with **`kv_rows=0`** (`16.5–17.4 ms` to read only
   21.25 MiB of selected Q8 KV = 1.3 GB/s, plus +0.97 ms/4k full-mask scan).
4. `GATED_DELTA_NET` (4.37 ms), `LIGHTNING_INDEXER` (~2.6 ms @ 64k), and
   optimized compact `kv_rows` GQA-8 FA (~3–5 ms @ 64k) are all fast on CPU.
   **None of them require FPGA RTL.**

## Updated speed model (64k replay estimates, ADR 0006)

| Architecture | 64k Decode (`B=1`) | 64k Decode (`B=4` spec, 2.0–2.5×) | 32k / 64k Prefill |
|---|---:|---:|---:|
| Baseline `llama.cpp` (`-t 6 -tb 8`) | ~5.3–5.6 tok/s (~180 ms, est.) | — | ~30 min / ~60 min |
| **Custom C++20 Host engine (Clang LTO+PGO, AVX2/Xbyak, compact `kv_rows` GQA-8 FA, zero ggml gap)** | **~9.5–10.5 tok/s** (~95–105 ms, est.) | ~12–15 tok/s (est.) | ~15–20 min / ~30–40 min |
| **Custom Host + Specialized FPGA 1768 (50/50 TP Trunk/`lm_head`, 55% hot experts co-exec, `B=1..64` matrix core)** | **~17.5–19 tok/s** (~53–57 ms, est.) | **~30–36 tok/s** (~65–72 ms / 2.25, est.) | **~1–1.5 min / ~2–3 min** |

## Next steps

1. Run formal 32k quality screening (RULER / NoLiMa subset) and collect 40-layer
   expert-activation frequency histograms (verify 55% hot-expert hit rate).
2. Build and verify the standalone C++20/Clang/AVX2/Xbyak Host engine in `host/`
   with `flufy3d/llama.cpp` as the numerical oracle and baseline.
3. Measure BF16 exponent lossless compression ratio on `hc_*` weights and PCIe
   polling ring latency on 1768 before finalizing the single dual-format FPGA
   matrix core RTL.
