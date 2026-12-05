# Host kernel and DRAM measurements

> Status: first-pass measurements on the target i7-5820K with background load.
> Re-measure idle before using as gates.

## Machine

- Intel i7-5820K, Haswell-E, 2014, 6C/12T, 3.3 GHz, 15 MB L3.
- AVX2/FMA3, **no AVX-512, no VNNI, no AMX**.
- 4 × 8 GB DDR4-2133 (configured 2176), four channels, 32 GB.
- RTX 3070 8 GB: optional development/measurement only; not a deployment
  dependency and not required for prefill.

## Measured (with background load)

| Measurement | 6 threads | 12 threads |
|---|---:|---:|
| DRAM read | — | 42 GB/s |
| Write, non-temporal | — | 44.8 GB/s |
| Write, ordinary | — | 19.0 GB/s |
| int8 dot peak (`vpmaddubsw`+`vpmaddwd`) | 519 GMAC/s | 1,102 GMAC/s |
| Ternary row dot, PTQ1_0 byte decode | 41.7 GMAC/s | 86.6 GMAC/s |
| Ternary row dot, 2-bit/trit reordered | 62.3 GMAC/s | 136.8 GMAC/s |

Clock held 3.3–3.5 GHz; no thermal downclock observed.

## Why it matters

To follow a 47 GB/s weight stream, a single-query host kernel needs about
**210 GMAC/s**. The first-pass PTQ byte decoder is 1.5–5× short. The plan is:

1. **Load-time lossless reorder** from 5-trit/byte to 2-bit/trit. Costs ~28%
   more host RAM (≈2.5 GB → 3.2 GB) but removes expensive variable-length
   decoding.
2. **4-query batched GEMV** for MTP verification. Decode weights once, reuse
   across draft positions.
3. **12 threads**; the measured 6→12 scaling was ~2× for the ternary kernel.
4. Non-temporal writes for state/KV to avoid write-allocate traffic.

Target: **≥250 GMAC/s on 4-query batches**, with token-for-token parity against
the reference decoder.

## Attention kernel

The context subagent estimated 64k dense attention at ~52–86 ms/query if the
host sustains 150–250 GMAC/s. A quick PyTorch check (not a deployment kernel)
was much slower:

| 64k, 24 heads, head dim 256, 4 queries | Per layer | 16 layers |
|---|---:|---:|
| naive matmul + softmax | 225 ms | 3.6 s |
| `scaled_dot_product_attention` (CPU) | 109 ms | 1.74 s |

This is why the project does not rely on a generic PyTorch/CPU attention path.
Either QSA reduces the selected tokens to 2048, or a hand-written AVX2 GQA
attention kernel is required.

## Next measurements

- Idle STREAM read/copy/triad, 6/12 threads.
- Real matrix-shape GEMV at 1/2/4/8 queries.
- QSA indexer + top-k selection time at 64k.
- 64k QSA attention vs dense, same Q8 KV.
- PCIe 10 KiB round-trip latency (FPGA shell).
