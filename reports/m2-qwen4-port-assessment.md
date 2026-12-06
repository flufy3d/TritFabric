# Qwen4 ternary port assessment

> Status: 2026-12-06. Part00 verified; full model download in progress. The
> speed numbers are estimates from `docs/research/qwen4-ternary.md`, not measured.

## What is verified

- `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf.part00` SHA-256
  `6d980ef8d077e4be2fc8955aaaa49a63b5070dc70567f443d1080479521d6e1a` matches the
  release `SHA256SUMS.txt` and `MANIFEST.json`.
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

## The fork already has the graph

`flufy3d/llama.cpp` (current tree, `feat/qsa-sparse-decode`, based on master
`999892713`) already contains:

- `src/models/qwen4exp.cpp` — Qwen4 MoE, Gated DeltaNet, QSA indexer, hyper-
  connections, PLE, shared experts.
- `LLM_ARCH_QWEN4EXP` in `src/llama-arch.cpp` / `src/llama-model.cpp`.
- `build_moe_ffn(... ffn_up_exps, ffn_gate_exps, ffn_down_exps ...)`.
- `ggml_compute_forward_mul_mat_id` on the CPU; it calls the type's `vec_dot`.
- PTQ1_0 type traits and the AVX2 `vec_dot` from the Bonsai port.

**Consequence:** the Qwen4 graph does not need to be ported. The missing piece is
the PTQ1_0 expert path in `mul_mat_id`:

- `mul_mat_id` calls `vec_dot(..., nrc=1)` per expert row. For **decode** (one
  token) this is exactly what the PTQ1_0 kernel supports, so the model may load
  and run as-is.
- For **prefill** (many tokens) `mul_mat_id` does not use the PTQ1_0 multi-column
  kernel, so prefill re-reads weights per token. Slow, but not a correctness
  blocker.
- The expert tensor is 3D `(2048, 512, 256)`; `mul_mat_id` selects the expert
  slice by id. The row size/stride comes from the type traits; PTQ1_0's block
  size (128) and row size must match the tensor's `nb01`.

## Work plan

1. **Rebuild** the CPU-only `llama-cli` from the current fork; the existing
   `build-tf-qsa` binary may predate `qwen4exp`.
2. **Download** parts 01–12 (21.6 GB), concatenate, verify the reassembled
   SHA-256 `100ba4d5…c637`. In progress.
3. **32k smoke** (`-c 32768 -n 8`, Q8 KV, `-fa on`): load, token sanity, peak
   RAM, tok/s. If it runs, the PTQ1_0 expert path is correct.
4. **If it fails**, isolate:
   - `ffn_gate_inp` router type (Q4_K/F32) and shape;
   - `mul_mat_id` expert stride vs `nb01`;
   - PTQ1_0 `vec_dot` `nrc==1` assert;
   - compare with a standard Q4_K Qwen4 GGUF to separate graph bugs from PTQ1_0.
5. **32k decode + 64k extrapolation** per `docs/research/32k-extrapolation.md`
   (+10–20 ms/token correction; quality needs a 64k anchor).
6. **FPGA expert cache**: 6.56 GiB of experts > 4.5 GiB board DDR. The board can
   hold the 2.25 GiB trunk + ~2.25 GiB of hot experts (≈34 % of experts); misses
   stream over PCIe at 7.1 GB/s. The hot-expert cache and miss path are new RTL.
7. **Draft**: the file has no MTP. Use suffix/ngram (0 MiB) first; the native 2B
   MTP is a separate 0.44–1.12 GB file and may be a net loss at 1.75 bpw.

## Estimated speed (unchanged)

| Architecture | tok/s |
|---|---:|
| Host-only | 5–7 |
| Host trunk + FPGA experts | 6–8 |
| FPGA trunk + hot experts, host scan/gap overlapped | 10–12 |
| Pure FPGA DDR roofline | 12–14 |
| + cheap 7-token drafter (not in this release) | 13–25 |

All estimates; the 32k smoke is the next real number.
