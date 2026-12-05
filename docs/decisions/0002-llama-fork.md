# Decision 0002 — Use the maintained llama.cpp fork as the host runtime base

- **Date:** 2026-12-05
- **Status:** accepted

## Context

`E:\Projects\llama.cpp` (`flufy3d/llama.cpp`) is a project-maintained fork with
the `backbone_llama` CUDA engine and Bonsai/Qwen3.5 support. The QSA community
graft ships a patch against `PrismML-Eng/llama.cpp` (`prism` branch) that adds a
CPU/CUDA QSA kernel and Q8 Hadamard-rotated KV support. Writing a complete host
runtime from scratch would duplicate GGUF loading, tokenization, sampling, MTP,
and CPU kernels that already exist.

## Decision

1. **Host runtime base = `flufy3d/llama.cpp`.** Customize it rather than fork a
   second engine from zero.
2. Keep TritFabric changes as **small, clearly marked patches/commits**:
   - QSA indexer/attention support (port from the PrismML patch);
   - MTP/GDN replay if not already present;
   - FPGA FFN hook (host↔FPGA ring, layer callback);
   - 2-bit/trit load-time reorder and 4-query GEMV if the fork's kernels are
     insufficient.
3. Pin the exact fork commit in every experiment report. Do not float on
   `master`.
4. Keep upstream mergeability: no broad refactors in the same change as a
   performance optimization.
5. The QSA reference patch remains third-party; record its SHA and license.
6. The custom `host/` tree in this repo holds only TritFabric-specific kernels,
   hooks, and tests; the fork itself is a sibling checkout, not vendored.

## Consequences

- M1/M2 can start from a working CPU engine instead of a blank C++ project.
- QSA support may require porting the PrismML patch into the maintained fork;
  this is expected work, not a blocker.
- The fork's `backbone_llama` CUDA path is useful for reference/quality checks but
  is not the deployment path; deployment is host CPU + FPGA.
- A future upstream merge may conflict with the QSA/FPGA hooks; keep patches
  narrow and test them.

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Write a new C++ runtime from scratch | duplicates GGUF/tokenizer/sampling/MTP; slower to first measurement |
| Depend on PrismML fork as-is | not the project-maintained fork; no FPGA hooks |
| Use Python runtime for deployment | too slow for 10+ tok/s; analysis only |
| Depend on RTX 3070 | violates the no-GPU-dependency constraint |
