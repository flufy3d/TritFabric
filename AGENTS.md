# TritFabric — project conventions

## Architecture invariants

- **Inference only.** No training, fine-tuning, distillation, pruning, or QAT.
- **Target model:** `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary MoE),
  specialized end-to-end across host C++20 engine and FPGA 1768 RTL (ADR 0006).
- **Long context:** 64k primary, 128k supported; **full Q8 KV** retained with
  QSA sparse reads (no irreversible eviction or pure sliding window); **f32 GDN
  recurrent state**.
- **Heterogeneous split:** Host owns state, control, GDN, QSA, KV/FA, PLE,
  rebalanced Trunk/`lm_head` slices, and cold MoE experts. FPGA 1768 owns one
  dual-format streaming matrix core (`PTQ1_0` + `Q4_K`/`Q6_K`/`BF16`, `B=1..64`)
  over DDR4-resident weights (ADR 0006 / ADR 0007).
- **No GPU dependency.** Deployment is strictly CPU + FPGA 1768.
- **Image input is host-only and optional.** The model's vision tower (`mmproj-Qwen4-35B-A3B-*.gguf`) runs on the
  host (`host/src/vision/`, library `tritfabric_vision`), bit-exact to the oracle's `mtmd`; its embeddings enter the
  trunk as image cells (`Qwen4Engine::forward_image`, 2-D M-RoPE positions in `StateCache::ImageSpan`). A text-only
  run must not load, allocate or execute any of it, and core edits for it stay PGO-neutral (new branches in new
  functions).
- **PCIe carries hidden/partial tensors only.** Never stream weights per token.
- **Default numerics are bit-exact** (`rel L2 = 0` against the `llama.cpp`
  oracle on host; bit-exact to the DSP reference model on FPGA). Opt-in
  `--fast-math` must never become the default.

## Layout

- `docs/architecture.md` — dataflow, 4.5 GiB DDR4 map, PCIe protocol, host/FPGA blocks.
- `docs/decisions/` — active architecture decision records (`0006`, `0007`).
- `docs/server.md` — `tritfabric_server` (OpenAI-compatible API in `host/src/server/`): endpoints, reasoning efforts, image input, prefix cache, tuning.
- `reports/` — measured milestone reports (`m2b`–`m7`).
- `configs/` — hardware and model manifests.
- `host/` — standalone C++20 inference engine (`clang-cl` + ThinLTO + PGO + AVX2 + Xbyak), incl. the vision tower (`src/vision/`).
- `third_party/` — vendored headers: Xbyak, `stb_image` (the oracle's image decoder).
- `fpga/` — Arria 10 dual-format matrix core RTL, flat PCIe+DDR4 shell, Quartus project, Questa sims.
- `benchmarks/` — long-context quality harnesses (32k / 128k) and analysis scripts.
- `scripts/` — one-click server (`start_server.ps1`), one-click verification (`verify_tritfabric.ps1`) and utilities.
- `tests/` — CTest suite documentation (executables in `host/tests/`).
- `models/` and `runs/` are **git-ignored**; never commit checkpoints, secrets,
  build outputs, bitstreams, or logs.

## Environment

- Host: i7-5820K (6C/12T Haswell-E AVX2/FMA/F16C/BMI2), 32 GB DDR4-2133 4-channel.
- Toolchain: LLVM 23.1.7 (`clang-cl`, `lld-link`, `llvm-profdata`), CMake/Ninja, Xbyak v7.46.
- FPGA: Microsoft FPGA 1768 (Arria 10 10AX115), Quartus Prime Pro 25.1, Questa;
  driver and JTAG scripts from `E:\Projects\MS-FPGA1768-Hardware-Lab`.
- Reference oracle: `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`, `feat/qsa-sparse-decode` @ `104431274`).

## Build, test, and commits

- Zero compiler/linker warnings under `clang-cl /W4` (`scripts/verify_tritfabric.ps1 -Mode build`).
- Report `bytes/token`, `tok/s` (3-rep median), peak RAM, FPGA DDR4 bytes, and die temp together.
- One logical change per commit; prefixes: `docs:`, `host:`, `fpga:`, `bench:`, `fix:`, `chore:`.
