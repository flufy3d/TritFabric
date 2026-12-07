# Host inference engine

> Status: architecture locked (ADR 0006, 2026-12-06); implementation pending
> user approval of the M3 development plan.

TritFabric builds its own **model-specialized C++20 inference engine** in
`host/` targeting `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary).
`flufy3d/llama.cpp` (`feat/qsa-sparse-decode` @ `104431274`) is retained
strictly as the **correctness verification oracle and baseline**.

## Toolchain & kernel hierarchy

- **Language:** C++20.
- **Compiler:** Clang/LLVM (`clang++`, `lld-link`, `llvm-profdata`) with
  **LTO** and **PGO**.
- **Primary compute:** AVX2 / FMA / F16C / BMI2 **SIMD intrinsics** tuned for
  Haswell-E (`i7-5820K`, 6C/12T).
- **Dynamic specialized microkernels:** **Xbyak** JIT codegen for fixed Qwen4
  matrix shapes and multi-token batching (`B = 1, 4, 8, 16, 32`).
- **Hand-written assembly:** strictly profile-gated — only added when profiling
  confirms a bottleneck left behind by Clang + LTO + PGO + Xbyak.

## Profiling & benchmarks (WP-1.3a)

- `include/tritfabric/profiler.hpp` — built-in QPC per-op profiler: pass a
  `ProfileStats*` to `Qwen4Engine::forward()` (nullptr = disabled). Buckets:
  `ple, hc_gemv, hc_misc, gdn_gemv, gdn_recurrence, qsa_proj, qsa_indexer,
  qsa_topk, qsa_fa, router, moe_ptq1, moe_shexp, lm_head` plus `total_step`;
  scopes never nest, so `total_step - sum(buckets)` is the unaccounted gap.
  Every bucket also accumulates its compulsory bytes (weights, KV rows,
  indexer keys, GDN state) for bytes/token and GB/s.
- `bench_decode_profile` — real weights, synthetic Q8_0 KV + indexer fill to
  `--ctx 2048,8192,16384,32768,65536`, 3 reps x 32 greedy decode steps replayed
  from an identical recurrent-state snapshot; prints per-step medians of every
  bucket, ms/token, tok/s and bytes/token (`--csv` for raw per-step data).
- `bench_qsa_kernels` — model-free micro-benchmark of the 64k indexer, Top-K
  (fast path and exact replay) and the three GQA-8 FA phases (cold or warm data).
- `test_qsa_kernels` (ctest `qsa_kernels`) — every optimized QSA kernel is
  checked bit for bit against the oracle-literal reference kernels.

## Scope

- Zero-copy GGUF loader (PLE Q5_0 mmap, TP-friendly weight layout).
- Static zero-allocation forward loop (6-thread physical-core spin barrier for
  decode; 8–12 threads for prefill GEMM).
- Compact `kv_rows` **GQA-8 sparse FlashAttention** over full Q8_0 KV (target
  ~3–5 ms at 64k).
- Parallel **QSA indexer + Top-512** selection (target ~5–6 ms at 64k).
- Exact **f32 GDN DeltaNet** recurrence (60 MiB state, ~4.0 ms) + Conv4.
- Fused **Hyper-Connections**, **RMSNorm**, **RoPE**, **SwiGLU**, **FWHT-512**,
  and **PLE** n-gram lookup.
- Prompt/suffix n-gram zero-memory speculative verification + prefix snapshot.
- User-space polling **PCIe ring** for 50/50 heterogeneous TP and Hit/Miss
  parallel MoE with FPGA 1768 (zero weight streaming over PCIe).
