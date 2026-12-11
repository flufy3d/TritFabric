# Scripts

| Script | Purpose |
|---|---|
| [`start_server.ps1`](start_server.ps1) | **One-click LLM server**: start / `-Status` / `-Stop` / `-Restart` of `tritfabric_server.exe` ([`docs/server.md`](../docs/server.md)) |
| [`verify_tritfabric.ps1`](verify_tritfabric.ps1) | **One-click build / verify / reproduce** (below) |
| [`inspect-gguf-header.py`](inspect-gguf-header.py) | read a GGUF header / tensor table from a (possibly truncated) file, stdlib only |
| [`monitor-ram.ps1`](monitor-ram.ps1) | sample a process's working set to CSV |

Rules: scripts write outputs to `runs/` (git-ignored) and never commit model files; every script records the git
commit and its inputs; nothing downloads weights without a checksum; **no script programs, flashes or reboots the
FPGA** (the board must already run `fpga/shell/output_files/tf_shell.sof`).

## `start_server.ps1`

```powershell
pwsh -File scripts\start_server.ps1                                   # start in the background, wait for /health
pwsh -File scripts\start_server.ps1 -Status                           # PID, endpoint, GET /stats
pwsh -File scripts\start_server.ps1 -Stop                             # graceful stop (parks the conversation on disk)
pwsh -File scripts\start_server.ps1 -Restart -Ctx 131072 -Effort low  # stop, then start with new options
pwsh -File scripts\start_server.ps1 -BindHost 0.0.0.0 -ApiKey <key>   # serve other machines
```

Reads the GGUF from `-Model`, else `$env:TRITFABRIC_MODEL`, else `-ModelDir` (default `C:\TritFabric\models`, meant to
be an SSD), else `models\qwen4-ternary\`, and prints a note when the file sits on a hard disk. Image input is on when a
vision projector (`mmproj-Qwen4-35B-A3B-Q8_0.gguf` or `-F16.gguf`) lies next to the model (`-Mmproj auto`; `off` or a path
override it; `-ImageMaxTokens` caps the tokens per picture, default 1024). Builds `tritfabric_server.exe` when it is missing (`-Preset auto`: `pgo-use` if that build has the server, else
`release`), selects the backend (`-Backend auto`: FPGA 1768 when PCI `1172:E003` is present and
`runs\fpga-images-rebal\manifest.json` exists, else host-only), creates the process detached from the terminal
(WMI, so it outlives the shell and piping the script's output does not block), and polls `/health` for up to
`-StartTimeoutS` seconds. State: `runs\server\server.json` (PID, port), log `runs\server\server-<timestamp>.log`,
prefix snapshots `runs\server-cache\`. Exit code 0 = running / stopped as asked, 1 = the server did not come up,
2 = environment error. Every option is listed in [`docs/server.md`](../docs/server.md#start-stop-status).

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
| `test` | `ctest -LE long` (`core`, ~10 min: toolchain, GGUF / pool, oracle `short`, QSA kernels incl. the 128k section, Xbyak kernels, bench smoke, tokenizer, CLI snapshot + M6 append bit-identity, packers, golden export, G4 mock, FPGA backend mock, ADR 0007 phase switch, WP-3.3 micro-batch, M7 image input: vision unit tests and, when the oracle dumps `runs/oracle/vision_*` exist, tower and trunk parity) or all tests (`full`, ~50 min: + oracle ctx4k / ctx8k, `snapshot_and_spec`, `fpga1768_images_split`, `snapshot_synthetic_128k`); `-TestRegex` filters further | 100 % passed |
| `gate-g4` | `fpga_gate_g4_verify --live --set all --json` (regenerates `runs/fpga-golden` first if missing) | 78 / 78 golden vectors with rel L2(exact) = 0, every bandwidth-gated vector >= `-MinG4GBps` 30 GB/s, `OP_NOP` median < `-MaxNopUs` 10 us, loopback bit-exact |
| `bench` | `bench_decode_profile --fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4 --ctx 65536,131072 --steps 32 --reps 3 --warmup 8 --threads 12 --priority high`; then the 32k G5 prefill (`runs/m2b-quality/ruler32k/prefix.txt`, regenerated if missing) on the ADR 0007 prefill map after an untimed page-cache warm-up pass (`-NoWarmUp` skips it) | 64k >= `-Min64kTokS` 19.5 tok/s, 128k >= `-Min128kTokS` 19.0 tok/s, identical decode replays, 32k prefill <= `-Max32kPrefillMin` 6.0 min with the ADR 0007 phase switch |
| `all` | the four modes in order (stops after a failed build) | every check |

Logs, `gate_g4.json`, the decode CSV, `summary.md` and `summary.json` go to `runs\verify\<timestamp>\` (`-OutDir`
overrides). Exit code 0 = all PASS, 1 = a check failed, 2 = environment error. `gate-g4` overwrites DDR4 words and
clears `MAP_HASH`, so the next FPGA run re-uploads its pre-packed image (~1 s from the OS file cache, ~41 s from the
HDD); `-Mode all` therefore runs `bench` last. The thresholds are regression guards around the measured M5 / M6
numbers (`reports/m6-128k-and-hardening.md`), not the original G5 targets.
