# Scripts

Planned helpers. Nothing here is runnable yet.

| Script | Purpose |
|---|---|
| `download_model.ps1` | download PTQ1_0 QSA MTP GGUF + patch + SHA256SUMS |
| `verify_model.ps1` | SHA256 and tensor manifest check |
| `apply_qsa_patch.ps1` | apply the QSA patch to the PrismML fork |
| `build_cpu.ps1` | build the patched llama.cpp CPU baseline |
| `build_3070.ps1` | build the CUDA baseline |
| `run_64k.ps1` | run 64k Q8 + MTP with the standard flags |
| `bench_stream.ps1` | host STREAM microbenchmark |
| `bench_gemv.ps1` | host GEMV microbenchmark |
| `quartus_build.ps1` | FPGA build (later) |

Rules:

- Scripts write outputs to `runs/` and never commit model files.
- Every script records git commit, model hash, and host state.
- No script downloads weights automatically without a checksum.
