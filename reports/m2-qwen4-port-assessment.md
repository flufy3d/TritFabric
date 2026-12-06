# Qwen4 ternary port assessment

> Status: 2026-12-06. Full model verified. The CPU engine loads it and produces
> coherent text at 2048 and at 32k. 32k measured: 15.3 tok/s prefill, 5.0 tok/s
> decode, 8.99 GB peak RSS. The 64k numbers are extrapolations.
> All speed numbers are host-only; the FPGA path is still an estimate.

## What is verified

- `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf.part00` SHA-256
  `6d980ef8d077e4be2fc8955aaaa49a63b5070dc70567f443d1080479521d6e1a` matches the
  release `SHA256SUMS.txt` and `MANIFEST.json`.
- The 13 parts verify individually and the reassembled file is
  **23,550,832,512 B** with SHA-256
  `100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637`, matching
  the release tag `aitherzeal-35b-v2-ptq1-mote`.
- GGUF v3, **882 tensors**, 76 metadata, architecture **`qwen4exp`**.
- Tensor table total **21.923 GiB** (23.54 GB):

| Type | GiB | What |
|---|---:|---|
| Q5_0 | 13.113 | `per_layer_token_embd.weight` (128 × 160,003,584), the 20B PLE n-gram table |
| PTQ1_0 | 6.562 | `blk.N.ffn_{up,gate,down}_exps.weight` (2048 × 512 × 256), 256 routed experts/layer |
| Q4_K | 0.815 | `token_embd` 272.8 MiB + shared experts / other |
| Q6_K | 0.679 | `output.weight` 397.9 MiB + other |
| BF16 | 0.669 | attention/GDN/HC tensors |
| F32 | 0.085 | norms/router |

- **No MTP / nextn tensors** in this GGUF. The native Qwen4 MTP head is a
  separate file; AitherZeal v2 does not ship it.
- Config cross-check against `Qwen/Qwen4-35B-A3B` `text_config`: 40 layers
  (30 GDN + 10 full attention), hidden 2048, 16 Q / 2 KV heads, head_dim 256,
  256 experts / 8 active, expert FF 512, shared expert 512, HC count 4 / low
  rank 256, QSA indexer 4 heads × 128 with top-2048 and compress ratio 4,
  PLE n-gram 3 with 8 heads per n-gram, `output_gate_type = sigmoid`.

## Engine fixes needed to run

The fork (`feat/qsa-sparse-decode`, pin **`104431274`**) already had the whole
`qwen4exp` graph. Three narrow fixes were needed:

1. **Duplicate GGUF keys.** The release writes `prism.hadamard.block_size`,
   `awzeal.ptq1.group_size` and `awzeal.quant.policy` twice. `gguf.cpp` now warns
   and keeps the first value instead of rejecting the file (`4b09149db`).
2. **`tokenizer.ggml.pre = qwen4`.** The official Qwen4 `tokenizer.json` uses the
   same regex as `qwen35`; map the name to `LLM_VOCAB_PRE_TYPE_QWEN35`
   (`467a51cce`).
3. **Implicit Hadamard folding.** The file only carries
   `prism.hadamard.block_size = 512`; it has no `version`, `transform` or
   `weight_names`. The routed experts are folded with an identity-sign
   normalized Sylvester Hadamard: `awzeal_qwen4_gguf.cu` runs FWHT-512 on the
   MoE input before gate/up and on the SwiGLU output before down, while the
   shared expert and the trunk stay unrotated. `load_hparams_hadamard` now
   registers exactly `ffn_{gate,up,down}_exps` for all 40 layers when the
   version key is absent (`104431274`). Without this the model loads but emits
   the prompt back as garbage.

## Format compatibility

- PTQ1_0 block is 28 B: 24 B `qs` (5 trits/byte), 2 B `qh` (4 trits/byte),
  2 B fp16 scale, matching awzeal's 7 × `uint32` block (`w6` low half = `qh`,
  high half = `d`).
- The trit order matches awzeal's `trits4_dp4a`: `qs[0..15]` covers elements
  `m + 16k` (k = 0..4), `qs[16..23]` covers `80 + m + 8k`, and `qh` covers
  `120..127` as `[qh0 p1, qh1 p1, qh0 p3, qh1 p3, qh0 p9, qh1 p9, qh0 p27,
  qh1 p27]`.
- The PLE hash is the reference: awzeal's
  `python/awzeal_qwen4_engine.py::_ple_hash_rows` says it is an "exact match to
  `llm_graph_input_qwen4exp_ple::set_input` in `qwen4exp.cpp`".

## Measured: 2048 and 32k

Host only, Q8_0 KV, `-fa on`, 6 threads, `--temp 0`.

| Metric | 2048 ctx | 32k ctx |
|---|---:|---:|
| Context | 2048 | 32,550-token prompt, `-c 32768` |
| Prefill | 16.5 tok/s (6-token prompt, not meaningful) | **15.3 tok/s** (≈ 35.5 min) |
| Decode | **6.3 tok/s** (159 ms/token) | **5.0 tok/s** (200 ms/token) |
| Peak RSS | 5.10 GB | **8.99 GB** |
| Output | `The capital of France is Paris.` | correct summary of the repeated filler |

These are single runs (n = 1). The 32k decode is over 64 generated tokens; the
AGENTS rule asks for 3 reps and medians before a number is promoted to a gate.

The 32k output is coherent and task-aware:

```
[Start thinking]
The user has repeated the same paragraph many times. I should summarize the key points concisely.
[End thinking]
Long-context inference is primarily a memory-bandwidth problem: the model must read active
weights for every token, and the KV cache must be scanned or indexed. Sparse attention turns
the scan into a selection, ...
```

The 2048 context stays inside the QSA dense window (`pos < 2052`), so the 32k number is the
first one that includes the sparse indexer scan. The delta is **41 ms/token** at 32k.

## What this does to the FPGA case

The measured 200 ms/token at 32k moves 2.636 GB of active weights, so the **effective**
weight bandwidth is only **13.2 GB/s**, against a host DDR practical 42.8 GB/s. The host is
not bandwidth-bound; it is compute/gap-bound.

| Component | Measured / derived | Note |
|---|---:|---|
| Active weights at 42.8 GB/s | 61.6 ms | trunk 2.416 GB + experts 0.220 GB |
| Host compute + gap | ≈ 138 ms | 200 − 61.6; GDN, QSA scan, scheduler gap |
| QSA sparse scan at 32k | 41 ms | 32k decode − 2048 decode |
| 64k decode (estimate) | 4.1–4.5 tok/s | 159 + ~82 ms scan, +10–20 ms other |

If the FPGA absorbs the trunk + experts at 32.4 GB/s it needs 81.4 ms, which is **less** than
the 138 ms host compute/gap. The step then becomes `max(81.4 + misses, 138)` ≈ 138 ms →
**7.2 tok/s**, or 219 ms → 4.6 tok/s if the host work and the FPGA work are serial. The
10–12 tok/s row in the earlier model assumed a 55–87 ms host floor, which the measurement
does not support for Qwen4.

Consequence: the FPGA is worth **≈ 1.4×** (5.0 → 7.2 tok/s) unless the host kernels and the
scheduler gap are reduced first. The gap is ~54 ms scaled from Bonsai and is the cheapest
target: removing it would give ~7 tok/s with no RTL.

## Work plan

1. ~~Rebuild the CPU-only `llama-cli`~~ — done, `build-tf-qsa`, pin `104431274`.
2. ~~Download and verify the full model~~ — done, SHA-256 matches.
3. ~~Smoke the model~~ — done; coherent at 2048.
4. ~~32k prefill + decode~~ — done; 15.3 / 5.0 tok/s, 8.99 GB.
5. **Quality**: 2048 and 32k coherence are not a quality gate. Run RULER/NoLiMa at 32k
   as a screen; promote to 64k only if the screen passes.
6. **Host profile at 32k**: separate the 138 ms compute/gap into GDN, QSA, PLE, matmul and
   scheduler, to see whether 7 tok/s is reachable without RTL.
7. **FPGA expert cache**: 6.56 GiB of experts > 4.5 GiB board DDR. The board can hold the
   2.25 GiB trunk + ~2.25 GiB of hot experts (≈34 % of experts); misses stream over PCIe at
   7.1 GB/s. The hot-expert cache and miss path are new RTL.
8. **Draft**: the file has no MTP. Use suffix/ngram (0 MiB) first; the native 2B MTP is a
   separate 0.44–1.12 GB file and may be a net loss at 1.75 bpw.

## Measured vs estimated

| Architecture | tok/s |
|---|---:|
| Host-only, 2048 ctx | **6.3 (measured)** |
| Host-only, 32k ctx | **5.0 (measured)** |
| Host-only, 64k ctx | 4.1–4.5 (estimate) |
| Host trunk + FPGA experts, overlapped | 7.2 (estimate) |
| FPGA trunk + experts, serial with host | 4.6 (estimate) |
| Pure FPGA DDR roofline | 12–14 (not reachable: host floor) |
| + cheap 7-token drafter (not in this release) | 13–25 (estimate, unverified) |

The old 5–7 host-only estimate held at 32k. The old 10–12 FPGA estimate does **not**: it
assumed the host floor was 55–87 ms, and the measurement puts it near 138 ms.
