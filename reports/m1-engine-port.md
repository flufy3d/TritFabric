# M1 engine port — PTQ1_0 + QSA in the maintained fork

> Status: **merged to master and pushed, CPU path verified** (2026-12-05).
> CUDA QSA kernels are deferred until a CUDA toolkit build can be checked on this host.

## Pins

| Item | Value |
|---|---|
| Engine | `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`) |
| Branch | `feat/bonsai-qsa-ptq1` (merged) |
| master commit | `18e1fa823` — pushed to `origin/master` |
| Base before port | `04134d65f` |
| Model | `Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf` |
| Model SHA256 | `c800d52b78c1eeda904ca8a7b25e2f31c4f51733b60dd306db672773f12b7b68` |
| QSA patch | `patches/bonsai-qsa-engine.patch`, SHA256 `1a564f20…b4917` |
| Build tree | `E:\Projects\llama.cpp\build-tf-qsa` (CPU-only, AVX2, Release) |

## Commits on master

| Commit | Change |
|---|---|
| `f3e0c0079` | ggml: Q2_0_g128 (type 142) core |
| `70c6aa43a` | ggml: rename to PQ2_0 |
| `387a2fed5` | ggml: PTQ1_0 (type 143), CPU codec, ftype plumbing, tests |
| `577b26e6b` | qwen35: QSA indexer path from the Bonsai patch |
| `0613c7585` | build: element-map test + MSVC peg-parser workaround |
| `e21bb4289` | qwen35: skip MTP lm_head when the draft context requests no outputs |
| `a58650303` | ggml: x86 AVX2/AVX-512 PTQ1_0 vec_dot |
| `18e1fa823` | cuda: defer QSA kernel until a toolkit build is verified |

The QSA engine patch is MIT (author: sahenjp community graft); attribution and the
byte-identical patch are kept in `patches/`.

## Verification performed

| Check | Result |
|---|---|
| CPU-only Release build (MSVC 14.36, `/arch:AVX2`) | exit 0 |
| `test-ptq1_0-element-map` | 2,560,000 positions / 20,000 blocks, **0 mismatches** |
| 946-tensor GGUF load | OK; a non-patched build fails `expected 946, got 866` |
| 4k dense, 6 threads, Q8 KV | **1.8 tok/s** generation |
| 512 QSA mask path (`LLAMA_QSA_DENSE=0`, `LLAMA_QSA_BLOCK_KERNEL=0`) | **1.4 tok/s**, loads and runs |
| Non-Bonsai regression (stories15M q4_0) | **369.9 tok/s**, normal output |

The pre-kernel port ran at 0.1 tok/s because the cherry-pick lost the x86 SIMD
`vec_dot`; `a58650303` restored it. The 1.8 tok/s figure is the reference class
(Prism build measured 1.6 tok/s under the same 4k smoke).

## What is not done

- **CPU sparse attention is mask-based**: the QSA selection materializes a dense
  mask and reads the full KV cache. Correctness path only; no KV bandwidth saving
  yet. `LLAMA_QSA_BLOCK_KERNEL` has no effect on CPU.
- **No 4-query / 2-bit-trit kernel** yet. G1's 250 GMAC/s target and MTP's 4-row
  verification still need the TritFabric host kernel.
- **CUDA QSA kernel deferred**: the host has no CUDA toolkit (`nvcc` absent), so the
  patch's `ggml-cuda/qsa-attn.*` files were removed from the merge to avoid
  breaking other projects' CUDA builds. They remain in the vendored patch.
- **No 64k run** yet; no quality numbers yet.

## Next

1. G1 host microbenchmarks: STREAM, int8 dot, PTQ1_0 1/2/4-query GEMV, 2-bit/trit
   reorder. Gate: read ≥40 GB/s, 4-query reordered ≥250 GMAC/s.
2. 64k dense and QSA-mask baseline; record bytes/token, tok/s, peak RAM, MTP
   acceptance.
3. Implement the CPU block-sparse QSA attention (selected 2048 tokens, full Q8 KV
   retained) to convert the mask path into a real bandwidth win.
