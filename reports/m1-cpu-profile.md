# CPU per-op profile — prefill, decode, MTP

> Branch `feat/cpu-profile` (`7e87956a`), not merged. Diagnostic only. Engine master
> at the time: `78a862107` (multi-column PTQ1_0). 12 threads, Q8 KV, `-fa on`.

## Method

- QPC timing around `ggml_compute_forward`, accumulated per `ggml_op` in per-thread
  slots, merged and printed at exit (`GGML_CPU_PROFILE=1`).
- `ms` is the slowest-thread slice sum (comparable to wall); `%acc` is the share of
  summed op time; `%wall` is the share of wall time.
- Profile overhead: prefill +0.37 %, decode −2.0 % / +4.7 % (MTP noise), within the
  3 % sanity target.

## A. Prefill, p1k (1,380 tokens)

Wall 353.9 s; explained 340.1 s (96.1 %); gap 13.8 s (3.9 %).

| op | count | ms | %wall |
|---|---:|---:|---:|
| MUL_MAT | 5,949 | 317,360 | **89.67** |
| FLASH_ATTN_EXT | 112 | 14,502 | 4.10 |
| GATED_DELTA_NET | 336 | 4,369 | 1.23 |
| SSM_CONV | 336 | 753 | 0.21 |
| MUL | 2,586 | 693 | 0.20 |
| RMS_NORM | 2,471 | 526 | 0.15 |
| GLU | 448 | 400 | 0.11 |
| UNARY | 1,456 | 385 | 0.11 |

- Matmul **89.7 %** of wall. Effective rate **106.4 GMAC/s**, not 263.
  (263 was the g128 activation variant; the production 4-query kernel benches at
  145.2.)
- Attention total ≈10.3 % (FA 4.1 % + projection MACs 6.2 %).
- Elementwise/norm group: 0.66 %.

## B. Decode 32 tokens, no MTP

Pure decode (prompt-only run subtracted): wall 17.94 s; explained 15.16 s
(84.5 %); **gap 2.79 s = 87 ms/token (15.5 %)**.

| op | count | ms | %wall |
|---|---:|---:|---:|
| MUL_MAT | 26,381 | 14,108 | **78.62** |
| GATED_DELTA_NET | 1,488 | 309 | 1.72 |
| FLASH_ATTN_EXT | 496 | 172 | 0.96 |
| MUL | 11,470 | 164 | 0.91 |
| UNARY | 6,448 | 93 | 0.52 |
| ADD | 6,944 | 68 | 0.38 |
| CPY | 2,976 | 67 | 0.37 |
| GLU | 1,984 | 59 | 0.33 |
| RMS_NORM | 10,943 | 38 | 0.21 |

- Matmul 78.6 %; attention ≈6.1 %; elementwise/norm 2.4 %.
- **87 ms/token is outside every ggml op** — graph build/plan/launch, sampling,
  detokenisation, in-process server/SSE. Prefill has only a 3.9 % gap.

## C. Decode 32 tokens, MTP draft 3

Pure decode wall 16.97 s; explained 14.59 s (86.0 %); gap 2.38 s = 74 ms/token
(14.0 %).

| op | count | ms | %wall |
|---|---:|---:|---:|
| MUL_MAT | 9,843 | 13,686 | **80.63** |
| GATED_DELTA_NET | 528 | 300 | 1.77 |
| FLASH_ATTN_EXT | 228 | 226 | 1.33 |
| CONT | 1,685 | 162 | 0.95 |
| TOP_K | 213 | 25 | 0.15 |
| GET_ROWS | 3,474 | 12 | 0.07 |

- MTP cuts MUL_MAT calls by 63 % (26,381 → 9,843) but wall only by 5.4 %
  (17.94 → 16.97 s): the 4-row verify still pays per-row MACs, and draft /
  attention / CONT add back.
- Gap 74 ms/token remains.

## MAC split (derived, not separately timed)

| Group | Share of main matmul MAC |
|---|---:|
| FFN | **70.1 %** |
| GDN projections | **22.8 %** |
| attention projections | 6.9 % |
| indexer | 0.2 % |

`lm_head` is 1.271 GMAC/token, 4.95 % of decode matmul MAC ≈ **3.9 % of decode
wall** — larger than attention core (0.96 %) or GDN scan (1.72 %) individually.

## Implications

1. The bottleneck is **matmul throughput**, not elementwise work. Host-only
   6 tok/s needs the effective matmul rate roughly doubled or tripled plus a cut
   in the 87 ms/token gap; the measured int8 peak is 370 GMAC/s, so there is
   headroom but not a free 3×.
2. Prefill upper bounds: at 263 GMAC/s ≈8.4 tok/s; at the production 145 ≈5.1;
   measured 4.1 with 106 effective.
3. FFN is 70 % of matmul MACs — exactly what the FPGA shard is meant to take.
   GDN projections (22.8 %) stay on the host.
4. The 87 ms/token gap is a separate, non-kernel target: graph/scheduler/sampling.
   It is 15 % of decode and would cap any host-side improvement.
