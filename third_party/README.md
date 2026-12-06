# Third-Party Dependencies

Vendored, header-only, license-verified dependencies for TritFabric's standalone C++20 host engine (`host/`).

| Library | Version / Commit | License | Path | Purpose |
|---|---|---|---|---|
| **Xbyak** (`herumi/xbyak`) | `v7.46` (`707a5374562cf6c68843846a996de35f8f5ebc6c`) | BSD-3-Clause | `third_party/xbyak/` | Runtime x86-64 AVX2/FMA/F16C/BMI2 JIT microkernel emitter for specialized Qwen4-35B-A3B kernels (`PTQ1_0`, `Q4_K`, `Q6_K`, `BF16`, GQA-8 FA) |

Notes:
- `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`, `master @ 104431274`) is an external local checkout used strictly as the numerical oracle and baseline benchmark, not vendored here.
