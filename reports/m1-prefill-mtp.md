# M1 prefill and MTP probe — 2026-12-05

> Status: measured at short context. These numbers explain why the 64k baseline is an
> overnight job and why MTP is currently a net loss on CPU.

## Prefill

| Prompt | Words | Estimated tokens | Prompt eval | Implied 64k cold prefill |
|---|---:|---:|---:|---:|
| `p1k.txt` | 1,240 | ~1,390 | **2.4 tok/s** | **~7.6 h** |

The 64k prompt (`p64k.txt`, 58,032 words) tokenizes to about 65.0k tokens
(`llama-tokenize`, scale 1.121 tokens/word). The host-only prefill path is not
batched for PTQ1_0: it runs at roughly decode speed, so 65k tokens cost hours, not
the 25–35 min the plan budgets for the CPU+FPGA path.

This is consistent with the PTQ1_0 kernel: `ggml_vec_dot_ptq1_0_q8_0` asserts
`nrc == 1`, and ggml's matmul supports at most `nrc == 2`. For a batch of N tokens
the weights are read about N times, so prefill is weight-traffic bound with no
reuse. A tiled PTQ1_0 GEMM is the real unlock.

## MTP at 1k context

Same prompt (`p256.txt`, ~278 tokens), 32 generated tokens, 12 threads, Q8 KV:

| Arm | Generation | Change |
|---|---:|---|
| no speculative decoding | **1.8 tok/s** | baseline |
| `--spec-type draft-mtp --spec-draft-n-max 3` | **1.3 tok/s** | **−28 %** |

MTP is slower with the current kernel. Verifying four draft rows executes the
PTQ1_0 path four times because `nrc == 1`, so each speculative step reads the
weights four times. With an inferred acceptance of about 2.9 tokens/step
(throughput ratio 0.72 × 4), the acceptance itself is healthy; the cost model is
what fails.

Implication: the 4-query PTQ1_0 kernel is not an optimisation for later; it is the
difference between 1.3 and roughly 5 tok/s. The G1 4-query kernel (262.9 GMAC/s,
2-bit reorder) is the reference design to integrate.

## Consequence for the 64k run

`runs/00-baseline/64k-qsa-mask.log` is the single QSA-mask, Q8 KV, no-MTP arm at
65k context. It is expected to take ~7.6 h of prefill and then record decode
throughput and peak RAM. Dense A/B quality runs are deferred until the prefill path
has weight reuse; at 2.4 tok/s they would cost another 7.6 h per arm.
