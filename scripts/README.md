# Scripts

| Script | Purpose |
|---|---|
| [`verify_tritfabric.ps1`](verify_tritfabric.ps1) | **M6 one-click build / verify / reproduce** (below) |
| [`fetch-model.ps1`](fetch-model.ps1) | historical M1 download of the archived Bonsai 27B GGUF (pinned revision + SHA-256) |
| [`inspect-gguf-header.py`](inspect-gguf-header.py) | read a GGUF header / tensor table from a (possibly truncated) file, stdlib only |
| [`monitor-ram.ps1`](monitor-ram.ps1) | sample a process's working set to CSV (M1 llama.cpp baselines) |
| [`watch-agent.ps1`](watch-agent.ps1) | poll a local agent session until it is idle |

Rules: scripts write outputs to `runs/` (git-ignored) and never commit model files; every script records the git
commit and its inputs; nothing downloads weights without a checksum; **no script programs, flashes or reboots the
FPGA** (the board must already run `fpga/shell/output_files/tf_shell.sof`).

## `verify_tritfabric.ps1`

```powershell
pwsh -File scripts\verify_tritfabric.ps1 -Mode all                      # build -> test -> gate-g4 -> bench
pwsh -File scripts\verify_tritfabric.ps1 -Mode build [-Preset pgo-use]  # clean rebuild, PASS iff 0 warnings
pwsh -File scripts\verify_tritfabric.ps1 -Mode test [-TestSet full]     # CTest core (default) or every test
pwsh -File scripts\verify_tritfabric.ps1 -Mode gate-g4                  # live Gate G4 re-check
pwsh -File scripts\verify_tritfabric.ps1 -Mode bench -Preset pgo-use    # live 64k / 128k decode + 32k prefill
```

The script imports the VS 2022 x64 environment (`vcvars64.bat`, found with `vswhere` or the known install paths,
override `-VsVars`), prepends LLVM (`-LlvmDir`, default `C:\Program Files\LLVM\bin`, version checked against
`-ExpectLlvm 23.1.7`) and CMake / Ninja (`-ToolsDir`, default `E:\msys64\ucrt64\bin`), then:

| Mode | What runs | PASS criteria |
|---|---|---|
| `build` | `cmake --preset <p>` (first time) + `cmake --build build\<p> --clean-first` (`-Incremental` skips the clean) | exit 0 and 0 compiler / linker warnings |
| `test` | `ctest -LE long` (`core`, ~10 min: toolchain, GGUF / pool, oracle `short`, QSA kernels incl. the 128k section, Xbyak kernels, bench smoke, tokenizer, CLI snapshot + M6 append bit-identity, packers, golden export, G4 mock, FPGA backend mock, ADR 0007 phase switch, WP-3.3 micro-batch) or all tests (`full`, ~50 min: + oracle ctx4k / ctx8k, `snapshot_and_spec`, `fpga1768_images_split`, `snapshot_synthetic_128k`); `-TestRegex` filters further | 100 % passed |
| `gate-g4` | `fpga_gate_g4_verify --live --set all --json` (regenerates `runs/fpga-golden` first if missing) | 78 / 78 golden vectors with rel L2(exact) = 0, every bandwidth-gated vector >= `-MinG4GBps` 30 GB/s, `OP_NOP` median < `-MaxNopUs` 10 us, loopback bit-exact |
| `bench` | `bench_decode_profile --fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4 --ctx 65536,131072 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high`; then the 32k G5 prefill (`runs/m2b-quality/ruler32k/prefix.txt`, regenerated if missing) on the ADR 0007 prefill map after an untimed page-cache warm-up pass (`-NoWarmUp` skips it) | 64k >= `-Min64kTokS` 19.5 tok/s, 128k >= `-Min128kTokS` 19.0 tok/s, identical decode replays, 32k prefill <= `-Max32kPrefillMin` 6.0 min with the ADR 0007 phase switch |
| `all` | the four modes in order (stops after a failed build) | every check |

Logs, `gate_g4.json`, the decode CSV, `summary.md` and `summary.json` go to `runs\verify\<timestamp>\` (`-OutDir`
overrides). Exit code 0 = all PASS, 1 = a check failed, 2 = environment error. `gate-g4` overwrites DDR4 words and
clears `MAP_HASH`, so the next FPGA run re-uploads its pre-packed image (~1 s from the OS file cache, ~41 s from the
HDD); `-Mode all` therefore runs `bench` last. The thresholds are regression guards around the measured M5 / M6
numbers (`reports/m6-128k-and-hardening.md`), not the original G5 targets.
