# Host inference engine

> Status (2026-12-09, M6): implemented and verified. M3 host-only engine (Gate G3 passed, bit-exact to the
> `llama.cpp` oracle), M5 live heterogeneous Host + FPGA 1768 runtime (`src/fpga/`), ADR 0007 phase-level prefill,
> WP-3.3 micro-batch Host ∥ FPGA prefill pipeline, M6 128k Q8 KV contexts and snapshot bit-identity. Build / test /
> reproduce in one step with [`scripts/verify_tritfabric.ps1`](../scripts/verify_tritfabric.ps1); results in
> [`reports/`](../reports).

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
  scopes never nest, so `total_step - sum(buckets)` is the unaccounted gap. Since WP-1.3c the
  fused epilogues are counted in the dispatch that runs them (HC pre-gating in `hc_gemv`, the
  residual combine in `gdn_gemv` / `qsa_proj` / `moe_shexp`; router + shared gate/up split by bytes).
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

## Routed experts: Xbyak PTQ1_0 microkernels (WP-1.3b)

- `include/tritfabric/xbyak_ptq1.hpp`, `src/xbyak/ptq1_jit.cpp` — Haswell
  AVX2/FMA JIT kernels for `PTQ1_0 x Q8_0`, bit-identical to
  `ggml_vec_dot_ptq1_0_q8_0` (same exact integer quad sums, same per-lane FMA
  sequence, same `hsum_float_8` order). A 4-row register tile interleaves the
  rows per qword so every trit plane needs a single power of 3 (`x3` = two
  `vpaddb`), and a dead-zone sign trick (`vpabsb`, `vpsubusb`, 2 x `vpsignb`)
  replaces the oracle's `vpmullw` + `vpshufb` + compare decode.
  `gemv` (B = 1) decodes and dots in one pass with software prefetch that runs
  across calls (`pf_next`); `gemm` (B >= 2) decodes a tile once into L1 sign
  vectors and streams token pairs over it, folding the fp16 weight-scale
  significand into `vpmaddwd` and its exponent into the activation scale.
  Activations are packed int8 quants + f32 scales (`quantize_act`).
- `include/tritfabric/moe_ptq1.hpp`, `src/moe_ptq1.cpp` — the routed-expert MoE:
  decode (T = 1) is one pool dispatch per layer (gate+up+SwiGLU items, per-expert
  FWHT/Q8_0 by the finishing thread, down items that also apply the router
  weights); prefill/batches group tokens by expert so each expert is decoded once.
- `src/kernels/fwht512.cpp` — in-register two-pass FWHT (n = 64..512),
  bit-identical to the pass-by-pass reference (`fwht_inplace_ref`).
- `test_ptq1_xbyak` (ctest `ptq1_xbyak`) — bit parity of every kernel variant
  vs `kern::dot_ptq1_0_q8_0` (synthetic edge cases + real `blk.0` experts,
  B = 1..64), of the whole MoE layer vs the WP-1.2 path, and of the FWHT;
  `--bench` adds micro-benchmarks, `--sweep` the prefetch-option sweep,
  `--dump-code DIR` writes the generated loops for `llvm-mca -mcpu=haswell`.

## Trunk: Xbyak BF16 / F32 / Q4_K / Q6_K + fused projection groups (WP-1.3c)

- `include/tritfabric/xbyak_trunk.hpp`, `src/xbyak/{bf16_jit,q4k_q6k_jit,trunk_jit}.cpp` —
  Haswell JIT kernels bit-identical to `kern::matmul_rows` for the oracle path of the ubatch
  (`n_total`): `vec_dot_bf16` / `vec_dot_f32` / Q4_K repack gemv / `vec_dot_q6_K` at B = 1 and
  tinyBLAS / Q4_K repack gemm+gemv split / Q6_K tiled (n >= 8) for batches.
  - `gemv` (B = 1): 4-row tiles for Q4_K / Q6_K sharing every activation load (Q4_K transposes
    the 4 rows' 6-bit scale headers and advances the 8 scalar `acc`/`accm` chains of the oracle
    with ONE `vfmadd231ps` per block); 2-row tiles for BF16 / F32 (the oracle's four 8-lane chains
    per row need 8 YMM accumulators). BF16 weights widen with `vpunpck{l,h}wd` against zero
    (no shift uop) on "lane-paired" activations. A software prefetch stream (4 KiB, `prefetcht1`,
    swept) runs ahead of each tile and into the caller's next chunk.
  - `gemm` (B >= 2): BF16 / F32 4 rows x 3 tokens = 12 FMA accumulators; Q4_K / Q6_K 4 rows x 2
    tokens with one float lane per output and `vphaddd`-tree integer reductions.
  - Activations are quantized once per group by exact vectorized ports of
    `quantize_row_q8_K` (NaN / Inf / ties included) and `ggml_cpu_fp32_to_bf16`.
- `include/tritfabric/trunk_gemm.hpp`, `src/trunk_gemm.cpp` — fused projection groups: every
  projection reading the same input runs in ONE pool dispatch (GDN qkv_gate + beta_alpha;
  QSA idx_k + idx_q + wq + wk + wv; router + shared gate + shared gate/up), threads claim chunks
  dynamically (B = 1: "guided" shrinking chunks, small-chunk claim-ahead so the prefetch
  stream crosses chunk boundaries), and per-chunk epilogues run as soon as a chunk's rows are
  final: HC pre-gating after the HC up GEMV, the residual combine after every block output
  projection, SwiGLU after the shared-expert gate/up, `moe + shexp * gate` after the shared down.
  Each job carries `[row_begin, row_end)` — the M5 tensor-parallel seam.
- `include/tritfabric/fpga_device_iface.hpp` — `accel::AcceleratorBackend` (WP-2.1 descriptor
  fields, `plan_rows` / `submit` / `wait`) and the default `NullCpuBackend`, which the engine drops
  to a nullptr (zero hot-path cost). With a device backend each matrix's host rows shrink to the
  backend's split and the epilogues run after `wait()`.
- `kern::gdn_decode` (`src/kernels/gdn_f32.cpp`) — the whole decode GDN token mixer in one
  dispatch: 16 q/k items (conv4 + SiLU + L2 + gates, published by flags), 64 half-head items that
  read and write each state row ONCE (scale, k-dot, delta update, q-dot), finisher-run gated norm
  and the Q8_K activation of `ssm_out`.
- `src/kernels/norm_rope_hc.cpp` — exact vectorized HC helpers (`rms_scale_rows`: the 4 streams'
  sequential double sums as 4 lanes of one chain; `hc_pre_gated_range` with scalar UCRT `expf`,
  oracle-identical, the rest vectorized) and `topk_desc` (router top-8 == the oracle's
  `std::sort`, with a `std::sort` fallback on ties / NaN).
- `test_trunk_xbyak` (ctest `trunk_xbyak`) — bit parity of every kernel / activation format /
  group / epilogue / TP split / hc helper / `gdn_decode` / top-k against the WP-1.2 reference, and
  an engine whose mock backend owns 50% of every trunk matrix (computed by the reference) vs the
  plain engine. `--bench` (DRAM ceiling, hot loops, B = 4/16/32 GMAC/s, GDN, cold 40-layer trunk
  families), `--sweep` (scheduling / prefetch), `--dump-code DIR` (`.loop.obj` COFF wrappers for
  `llvm-objdump -d` -> `llvm-mca -mcpu=haswell`).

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
- **Image input**: the model's vision tower as a separate library (below).

## Vision tower (`tritfabric_vision`)

`src/vision/` turns a picture into the embedding rows the trunk reads in place of token embeddings. It is the
`qwen3vl_merger` projector of the model (`mmproj-Qwen4-35B-A3B-{Q8_0,F16}.gguf`: a 27-layer ViT, D = 1152, 16 heads,
patch 16, learned position embeddings + 2-D RoPE, then a 2 x 2 merger 4608 -> 2048), bit-exact to the oracle's `mtmd`
library on its CPU backend:

- `image_io.cpp` — `stb_image` (vendored, the oracle's decoder) and the Pillow fixed-point bicubic resize.
- `vision_kernels.cpp` — the tower's operators with the arithmetic of the ggml-cpu kernels the oracle dispatches:
  Q8_0 x Q8_0 and F16 x F32 tinyBLAS products (activations quantized as ggml does), the F16 im2col patch conv,
  layer norm, the F16-table GELU, vision RoPE, tiled flash attention with K / V rounded to F16. Each output element
  is one fixed chain of operations; tiling and threading are free. Measured single-thread rates on cache-resident
  data (i7-5820K): 10.7 - 11.1 (Q8_0) and 6.7 - 9.2 (F16) multiply-accumulates per cycle (`test_vision --kbench`).
- `vision_tower.cpp` — loader (`VisionTower`, mmap, nothing read before the first encode) and the forward pass.

The engine side is `Qwen4Engine::forward_image(embd, nx, ny, id)`: the image's `nx * ny` cells are ordinary cells of
the sequence (KV, indexer pools, GDN, causal order) whose inputs are the tower's rows, whose token history entry is
the PLE image token, and whose rotary position is 2-D (`StateCache::ImageSpan`, `pos_of`): one sequence position for
the whole picture plus its row / column, the picture taking `max(nx, ny)` positions, as in llama.cpp's M-RoPE embd
batch. A text-only run has no span, and every position lookup returns the cell index it always was. Snapshots store
the spans in an optional last section (a text-only TFSS file is byte-for-byte what it was).

Tests: `test_vision` (ctest `vision_unit`: preprocessing, every kernel against a plain reference, image spans, snapshot
round trip; `vision_tower_*`: embeddings and 55 intermediate tensors against oracle dumps, bit for bit) and
`test_layer_oracle` on the same dumps (`vision_trunk_*`: the image batch, the text after it, greedy tokens). The dumps
come from `oracle_dumper --mode oracle --mmproj <gguf> --image <file> --vit-dump` with a prompt holding one
`<__media__>` marker (`tests/data/vision_prompt.txt`, `vision_test.{png,jpg}`; the pictures are generated by
`tools/gen_vision_test_image.py`).

## CLI (`tritfabric`)

```text
tritfabric [--model <gguf>] (--prompt <str> | --prompt-file <path> | --tokens-file <json>)
           [--n-ctx 8192] [--n-gen 64] [--threads 6] [--threads-prefill N] [--chunk 512] [--special] [--no-stop]
           [--snapshot-save <path>] [--snapshot-load <path>] [--append-prompt-file <path>]
           [--spec-ngram [K]] [--spec-fixed] [--profile] [--fast-math] [--priority high|normal] [--quiet]
           [--trace-out <file>] [--trace-ref <file>] [--trace-strict] [--ppl ...] [--prefault-experts]
           [--fpga | --fpga-mock | --fpga-mock-dsp] [--fpga-images DIR] [--fpga-prefill off|auto|on] ...
```

- Flow: map the GGUF, tokenize (standalone BPE == oracle), optional `--snapshot-load` (TFSS: the active slice of the
  Q8_0 KV, indexer keys, f32 GDN state / conv, PLE history, last logits), prefill, optional `--snapshot-save`, optional
  M6 `--append-prompt-file` (a second prefill segment after the snapshot point: exactly the `forward()` calls of a new
  process running `--snapshot-load` + that file), greedy decode (`B = 1` or lossless n-gram `B = K + 1`).
- Every run prints tok/s with bytes/token, peak RSS and (M6) `[tritfabric] memory:` peak working set + peak private
  commit (state incl. the full Q8 KV for `--n-ctx`, workspace, host FOR-32 tables).
- Parity: `--trace-out` writes the tokens + every logits row (TFTRACE1), `--trace-ref` compares (greedy agreement,
  per-row rel L2, bit-identical rows), `--trace-strict` turns any difference into exit code 3.
- FPGA (M5, `src/fpga/`): `--fpga` (live board through the Lab KMDF driver 1.1) or `--fpga-mock[-dsp]`;
  `--fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4` is the measured decode configuration;
  `--fpga-prefill auto` adds the ADR 0007 prefill map for prompts >= 4,096 tokens (per-numerics-mode WP-3.3 split).

## Server (`tritfabric_server`)

`src/server/` is the OpenAI-compatible HTTP server (reference: [`docs/server.md`](../docs/server.md); start it with
[`scripts/start_server.ps1`](../scripts/start_server.ps1)). It links the same engine and FPGA runtime as the CLI,
plus the vision tower for image requests (its only third-party code is the vendored `stb_image`):

- `http.{hpp,cpp}` — Winsock HTTP/1.1: keep-alive, `Content-Length` bodies, chunked responses for Server-Sent
  Events, client-disconnect detection.
- `json.hpp` — JSON reader / writer that keeps object key order and number text (tool schemas render exactly as
  sent, identical requests give identical tokens).
- `chat_template.{hpp,cpp}` — the GGUF's Qwen4 chat template in C++, rendered straight to token ids (control tokens
  as ids, message text encoded without special-token parsing), and the streaming parser that splits generated
  tokens into `reasoning_content`, `content` and XML-style `<tool_call>` blocks (argument types from the tool
  schema).
- `prefix_cache.{hpp,cpp}` — TFSS prefix snapshots on disk under a byte budget, least recently used evicted first.
- `vision_service.{hpp,cpp}` — image content parts (`--mmproj`): `data:` URL -> file bytes, identity (XXH64) and token
  grid at render time; the vision tower and a small embedding cache only when the prefill has to compute the image.
- `server_main.cpp` — options, the session (live state / RAM recurrent checkpoints / disk snapshots, ADR 0007
  phase switch around prefills), temperature / top-k / top-p sampling with lossless n-gram speculation (a draft is
  kept when the token sampled from its own `B = 1`-numerics row equals it), and the API handlers.

`test_server_chat` (ctest `server_chat`) covers everything except the socket and the engine. The server sources are
outside the PGO training set, like the tools.

## Build, PGO and verification

```powershell
pwsh -File scripts\verify_tritfabric.ps1 -Mode build                 # release (ThinLTO), 0-warning gate
pwsh -File scripts\verify_tritfabric.ps1 -Mode build -Preset pgo-use # needs runs\pgo\tritfabric.profdata
pwsh -File scripts\verify_tritfabric.ps1 -Mode test                  # CTest core (-TestSet full: everything)
```

PGO: build the `pgo-gen` preset, run the training workload (`runs/m6/pgo_train.cmd`: host benches, CLI prefill /
decode / speculation / snapshots, live FPGA decode, ADR 0007 prefill map, micro-batch pipeline, M6 append path), merge
with `llvm-profdata merge -output=runs/pgo/tritfabric.profdata runs/pgo/*.profraw`, then rebuild `pgo-use` from scratch.
The profile must be retrained after any change to the core library, `main.cpp` or `bench_decode_profile.cpp`
(otherwise `-Wprofile-instr-out-of-date` breaks the 0-warning build). PGO is worth <= 1 % on this engine (the hot
loops are Xbyak JIT code and the trunk is DRAM-bound).
