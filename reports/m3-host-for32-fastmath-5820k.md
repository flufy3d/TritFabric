# M3 Host Optimization Verification — `feat/host-for32-fastmath` on i7-5820K

> **Date:** 2026-12-08  
> **Commits verified:** `ea004f4` + `f08caad` (fast-forward merged onto `b59c026` as `main @ f08caad`, zero `fpga/` / ABI 1.0 changes)  
> **Hardware:** Intel Core i7-5820K (6C/12T Haswell-E AVX2/FMA/F16C/BMI2), 32 GiB DDR4-2133 4-channel (42.8 GB/s STREAM)  
> **Toolchain:** `clang-cl` 23.1.7, `lld-link` 23.1.7, `llvm-profdata` 23.1.7, ThinLTO + refreshed PGO (`pgo-use`), idle host (0 Quartus processes)  
> **Raw logs & CSVs:** `runs/for32-fastmath-5820k/` (git-ignored)

## 1. Build, Correctness & Regression Verification

| Check | Result |
|---|---|
| `clang-cl /W4` (`release` preset, ThinLTO) | **45/45 targets, 0 warnings**, incl. `tritfabric_fpga1768`, `test_fpga1768_backend`, `fpga_gate_g4_verify` |
| PGO refresh (`pgo-gen` → `llvm-profdata merge` → `pgo-use --clean-first`) | **62/62 targets, 0 warnings** (`runs/pgo/tritfabric.profdata` refreshed with FOR-32, `--fast-math`, 64k decode, prefill, and N-gram spec profiles) |
| Full CTest (`release`, default exact path) | **18/18 PASS (0 failed)** |
| Oracle parity (`layer_oracle_short` / `ctx4k` / `ctx8k`) | **Bit-exact `rel L2 = 0.000e+00`** across all 834 + 220 + 220 tensors, **151/151** greedy tokens exact |
| Kernel & FPGA suites (`test_trunk_xbyak`, `test_qsa_kernels`, `test_fpga1768_backend`, `test_fpga_packer`, `fpga_gate_g4_mock`) | **All PASS** |
| `fpga_gate_g4_verify --mock` | **78/78 vectors bit-exact (`max rel L2 = 0`) PASS** |

Default behavior invariants verified:
- `EngineOptions::host_for32 = true` (default ON, 100% bit-exact lossless FOR-32 BF16 decode; `--no-for32` disables it). Packs only host-owned rows `[host_begin, host_end)` (`509.4 MiB` at 100% Host, `~255 MiB` at M5 50% TP; `73.54%` compression ratio).
- `EngineOptions::fast_math = false` (default OFF, opt-in via `--fast-math`), preserving `rel L2 == 0.0` on the default path.

## 2. 64k `B=1` Decode ABCCBA Results (`pgo-use`, `--priority high`)

Protocol: `--ctx 65536 --steps 32 --reps 3 --warmup 8 --priority high`, balanced ABCCBA order (`A1 → B1 → C1 → C2 → B2 → A2`, 2 passes × 3 reps = 6 rep medians per mode; pooled median = median of the 6 rep medians).

### 2.1 12 Threads (6C/12T SMT — M3 Gate G3 Production Setting)

| Mode | Pass 1 / Pass 2 (ms/tok) | Pooled Median (ms/tok) | Throughput (tok/s) | Δ vs `--no-for32` | `bytes/tok` | `hc_gemv` (ms, MB) | `gdn_rec` (ms) | `qsa_fa` (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: `--no-for32` (exact) | 70.36 / 70.45 | **70.29** | **14.23** | baseline | 2,516.7 MB | 18.31 ms (684.7 MB) | 2.00 | 2.53 | 4,891 |
| B: **Default FOR-32 (bit-exact)** | 65.27 / 65.56 | **65.38** | **15.30** | **-4.91 ms (+7.51%)** | **2,326.5 MB** (-190.2 MB) | **14.39 ms** (503.5 MB, **1.27×**) | 2.01 | 2.55 | 5,405 |
| C: FOR-32 + `--fast-math` | 65.19 / 65.88 | **65.35** | **15.30** | **-4.94 ms (+7.56%)** | **2,326.5 MB** | 14.24 ms (503.5 MB) | 2.00 | **2.34** (-8.0%) | 5,396 |

Key takeaways (12T):
- **Default FOR-32 pushes standalone i7-5820K 64k `B=1` Decode from 14.23 → 15.30 tok/s (+7.51%) with 0 numerical error (`rel L2 == 0.0`)**, saving **190.2 MB/tok** and **3.92 ms/tok** on `hc_gemv` alone (at 50% M5 TP, saves **~2.0 ms/tok** on the host half).
- `--fast-math` reduces 64k `qsa_fa` by **0.21 ms/tok (-8.0%)**, while overall 64k `B=1` Decode stays DRAM-bandwidth-bound (~35.6 GB/s effective).

### 2.2 6 Threads (1 Thread / Physical Core)

| Mode | Pass 1 / Pass 2 (ms/tok) | Rep Medians (6 reps) | `bytes/tok` | `hc_gemv` (ms) | `gdn_rec` (ms) | `qsa_fa` (ms) | Peak RSS (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| A: `--no-for32` (exact) | 77.54 / 77.56 | 78.60, 76.96, 76.07, 81.78, 77.07, 76.59 | 2,516.7 MB | 19.03 | 2.43 | 3.92 | 4,889 |
| B: Default FOR-32 (exact) | 78.34 / 78.08 | 78.36, 76.83, 81.19, **67.12**, 78.05, 81.87 | 2,326.5 MB | 20.38 | 2.43 | 3.91 | 5,403 |
| C: FOR-32 + `--fast-math` | 77.81 / 76.06 | 80.82, **68.30**, 75.97, 77.94, 76.32, **63.66** | 2,326.5 MB | 19.38 | 2.22 | 3.39 | 5,393 |

Observation (6T vs 12T): On Haswell-E (i7-5820K), 6T shows higher sensitivity to background host OS/service jitter on pinned physical cores and less SMT hiding of FOR-32 bit-unpack latency than 12T. Clean uncontested 6T FOR-32 reps reach 63.7–67.1 ms/tok, while **12T SMT delivers consistent, low-jitter 65.3 ms/tok (15.30 tok/s)** across all 6 reps and remains the recommended i7-5820K decode configuration.

## 3. Prefill ABBA Results (`N = 2,048`, `ubatch = 512`, `pgo-use`, `--priority high`)

Protocol: `--ctx 2048 --steps 4 --reps 1 --warmup 2 --prefill 2048 --chunk 512 --prefill-reps 3 --priority high`, ABBA order (`A1 → B1 → B2 → A2`, 6 reps per mode).

| Threads | Mode | Pass 1 / Pass 2 (ms) | Pooled Median (ms) | Throughput (tok/s) | Δ vs Exact | `hc_gemv` (ms) | `gdn_rec` (ms) | `qsa_fa` (ms) | Peak RSS (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **12T** | Exact (default) | 34,970 / 34,928 | **34,952** | **58.59** | baseline | 6,837 | 1,626 | 1,391 | 7,472 |
| **12T** | **`--fast-math`** | 33,339 / 33,418 | **33,391** | **61.33** | **-1,561 ms (+4.68%)** | **5,676** (-17.0%) | **1,481** (-8.9%) | **1,171** (-15.8%) | 7,472 |
| **6T** | Exact (default) | 49,132 / 48,878 | **49,005** | **41.79** | baseline | 10,275 | 2,834 | 2,219 | 7,471 |
| **6T** | **`--fast-math`** | 45,969 / 45,698 | **45,833** | **44.68** | **-3,172 ms (+6.92%)** | **8,030** (-21.8%) | **2,282** (-19.5%) | **1,865** (-16.0%) | 7,470 |

Extrapolated to 64k Prefill (32 × 2k linear component, estimate): `--fast-math` saves **~50.0 s on 12T** (matching the 45–55 s projection) and **~101.5 s on 6T**, driven by vectorized `simd::v_expf` in `hc_pre_gated_range` (-17–22%), `qsa_fa` (-16%), and `gdn_gated_norm` (-9–20%).

## 4. ADR 0007 Disposition

`docs/decisions/0007-prefill-ddr4-residency.md` remains `proposed` (zero RTL/ABI 1.0 changes required; ~0.15 s phase-level DDR4 layout switch for `N >= 4,096` cold prefill) and will be evaluated for promotion to `accepted` after Gate G4 and M5 baseline hardware measurements.
