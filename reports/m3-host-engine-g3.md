# M3 host engine — WP-1.4 ThinLTO + PGO, static-ASM audit, and Gate G3 final measurement

> Status: measured 2026-12-07 on the target host (i7-5820K, 6C/12T Haswell-E, 32 GB DDR4-2133
> 4-channel). Engine: TritFabric `host/` at `94084cb` (WP-1.5) plus the WP-1.4 PGO build fix in
> `host/CMakeLists.txt`. Logs, CSVs, profiles and snapshots are under `runs/wp14/`, `runs/pgo/`
> and `runs/snapshots/` (git-ignored).
>
> **Result: Gate G3 PASS.** 64k `B=1` decode is 14.42 tok/s with 12 threads and 12.93 tok/s with
> 6 threads (gate >= 9.0). The non-matmul floor is 7.0 ms, the unaccounted gap 0.18 ms, and peak
> RAM 8.0 GiB. Bit-exact parity holds on `short` / `ctx4k` / `ctx8k` and for lossless `B=4`
> speculative decoding. PGO is within noise (<= 0.8%), and **no static `.asm` is warranted**.

## 1. Toolchain, pins and commands

| Item | Value |
|---|---|
| Compiler / linker | `clang-cl` **23.1.7** (`6532c215`), `lld-link` LLD 23.1.7, `llvm-profdata` 23.1.7, `llvm-mca` 23.1.7 |
| Build | CMake 4.1.2 + Ninja 1.13.1, VS 2022 Community `vcvars64.bat` (MSVC ABI / UCRT), C++20 `/W4`, `-march=haswell /clang:-O3 -flto=thin` |
| JIT | Xbyak **v7.46** (`707a5374`, `third_party/xbyak`) |
| Oracle | `flufy3d/llama.cpp` @ **`104431274`** (`master` == `feat/qsa-sparse-decode`), not modified |
| Model | `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (Qwen4-35B-A3B ternary), 882 tensors |
| Background load | pm2 `node` service at ~1.3–2.5 logical CPUs throughout (not stopped). 6-thread numbers carry HT-sibling stragglers. 12-thread runs displace it. |

Every build, `release`, `pgo-gen` and `pgo-use`, completed with **0 warnings**.

```bat
:: environment: vcvars64.bat + "C:\Program Files\LLVM\bin" first in PATH, cwd = host\
cmake --preset pgo-gen  && cmake --build --preset pgo-gen  --clean-first          :: 0 warnings
set LLVM_PROFILE_FILE=E:\Projects\TritFabric\runs\pgo\%m-%p.profraw
build\pgo-gen\bench_decode_profile.exe --ctx 2048,8192,65536 --steps 8 --reps 1 --warmup 2 --prefill 1024 --prefill-reps 1
build\pgo-gen\tritfabric.exe --prompt-file runs\m2b-prompts\short.txt --n-ctx 1024 --spec-ngram 3 --n-gen 64 --no-stop --quiet
build\pgo-gen\tritfabric.exe --snapshot-load runs\snapshots\test_ctx4k.tfss --n-ctx 8192 --spec-ngram 3 --n-gen 64 --no-stop --quiet
build\pgo-gen\tritfabric.exe --prompt-file runs\m2b-prompts\hot_code.txt --n-ctx 8192 --n-gen 32 --no-stop --quiet
llvm-profdata merge -output=E:\Projects\TritFabric\runs\pgo\tritfabric.profdata E:\Projects\TritFabric\runs\pgo\*.profraw
   :: 4 raw profiles -> 1,266 functions, 4,534 blocks
cmake --preset pgo-use  && cmake --build --preset pgo-use  --clean-first          :: 0 warnings
cmake --preset release  && cmake --build --preset release  --clean-first          :: 0 warnings
```

The 4 raw profiles cover tokenizer, prefill (`ubatch 512`), 2k/8k/64k decode, `B=4` verify and
rollback, and snapshot load.

**PGO build fix (`host/CMakeLists.txt`).** The first `pgo-use` build emitted 9 ×
`-Wprofile-instr-out-of-date` ("1 function has mismatched data"). The cause is that the merged
profile holds two `main` records, one each from `bench_decode_profile` and `tritfabric`. Every
untrained test or tool executable has its own `main`, and its hash matches neither record. No
core-library function was affected. The fix adds `-Wno-profile-instr-out-of-date` to exactly the
untrained test and tool targets, and only when `TRITFABRIC_PGO_USE=ON`.
`tritfabric_core`, `bench_decode_profile` and `tritfabric` keep the diagnostic, so a genuinely
stale profile still breaks the zero-warning build. Pre-WP-1.4 PGO data from before this session
(`smoke.profraw`, old `.profdata`) was moved to `runs/pgo/stale-pre-wp14/`.

PGO took effect. Every `pgo-use` executable is smaller than its `release` twin:
`bench_decode_profile` 664,576 vs 779,776 B, and `tritfabric` 789,504 vs 907,776 B (−13 to −15%),
from cold-path size optimization.

## 2. Evolution table: 64k `B=1` decode (median of 3 reps × 32 steps)

Every engine row was **re-measured in this session** with the same `bench_decode_profile`
protocol: real weights, synthetic 64k Q8_0 KV + indexer fill, identical replay, HIGH priority,
per-step medians. Historical commits were built in temporary worktrees with the `release` preset
(0 warnings) and run round-robin with the WP-1.4/1.5 binaries. The "floor" is non-matmul time:
`ple + hc_misc + gdn_recurrence + qsa_indexer + qsa_topk + qsa_fa + gap`.

| Stage | Commit | 64k ms/tok (12 T) | tok/s (12 T) | 64k ms/tok (6 T) | tok/s (6 T) | Matmul GB/s (12 T) | Floor (12 T) | bytes/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` baseline (`-t 6`, Q8 KV, QSA) | `104431274` | — | — | ~180–190 (est.) | **~5.3–5.6 (est.)** | — | — | — |
| ↳ measured 32k / 8k (`n=1`, M2 report) | `104431274` | — | — | 200 / 156 | 5.0 / 6.4 | — | — | — |
| WP-1.2 reference forward | `b04f6c2` | n/a¹ | n/a¹ | n/a¹ | n/a¹ | — | — | — |
| WP-1.3a QSA + GQA-8 sparse FA + QPC profiler | `aabc0f3` | 87.55 | 11.42 | 109.16 | 9.16 | 32.9 | 16.47 | 2,516.7 MB |
| WP-1.3b Xbyak PTQ1_0 + FWHT-512 | `d30ffb9` | 79.08 | 12.65 | 99.25 | 10.08 | 37.3 | 16.46 | 2,516.7 MB |
| WP-1.3c Xbyak trunk + fused HC/GDN + TP seam | `4e1beca` | 69.64 | 14.36 | 76.11 | 13.14 | 37.4 | 7.13 | 2,516.7 MB |
| WP-1.5 snapshot + N-gram spec + CLI (`release`, ThinLTO) | `94084cb` | 69.45 | 14.40 | 75.97 | 13.16 | 37.5 | 7.10 | 2,516.7 MB |
| **WP-1.4 ThinLTO + PGO (`pgo-use`)** | `94084cb`+PGO | **69.34** | **14.42** | 77.33² | 12.93² | 37.5 | **7.03** | 2,516.7 MB |

¹ WP-1.2 predates the QPC profiler and `bench_decode_profile` (both added in WP-1.3a), so it
has no comparable 64k decode measurement. Its oracle runs measured 12.9 tok/s at 2k context
in the ctest harness, but that number is not comparable.
² ABBA-pooled median (§3). This session's single round-robin 6-thread run was 80.05 ms, inside
the 6-thread noise band of 67.5–81.1 ms per-rep medians.

`llama.cpp` 64k is an **estimate** from the M2 report (`reports/m2-qwen4-port-assessment.md`):
an 8k-measured per-op profile extrapolated along the QSA slope. Its measured points are `n=1`
exploratory runs. Against that estimate, the 12-thread host engine is **~2.6× faster** at 64k.

## 3. Paired BEFORE (`release`, ThinLTO) vs AFTER (`pgo-use`, ThinLTO+PGO)

Protocol: ABBA order (pass 1 = `release`→`pgo-use`, pass 2 = `pgo-use`→`release`), each
invocation `--reps 3 --steps 32 --warmup 8`, HIGH priority. The tables give per-pass 3-rep
medians and the pooled median of all 6 rep-medians.

### 3a. Decode, 6 threads (pinned physical cores)

| ctx | `release` p1 / p2 (ms) | `pgo-use` p1 / p2 (ms) | **Pooled `release`** | **Pooled `pgo-use`** | Δ | bytes/tok | Peak WS | Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 74.96 / 78.27 | 78.46 / 75.91 | 77.06 ms (12.98 tok/s) | 78.09 ms (12.81 tok/s) | +1.3% | 2,495.1 MB | 4,142 MiB | 0.15–0.18 ms |
| 8,192 | 77.94 / 74.71 | 74.75 / 77.00 | 75.91 ms (13.17 tok/s) | 75.52 ms (13.24 tok/s) | −0.5% | 2,497.2 MB | 4,258 MiB | 0.16–0.18 ms |
| 32,768 | 79.13 / 76.05 | 75.70 / 78.80 | 78.07 ms (12.81 tok/s) | 77.02 ms (12.98 tok/s) | −1.3% | 2,505.6 MB | 4,599 MiB | 0.16–0.18 ms |
| 65,536 | 76.52 / 80.05 | 79.51 / 76.14 | 77.16 ms (12.96 tok/s) | **77.33 ms (12.93 tok/s)** | +0.2% | 2,516.7 MB | 5,006 MiB | 0.16–0.18 ms |

The 6-thread run-to-run spread (±3 ms, per-rep medians 67.5–81.1 ms) **follows the time slot,
not the binary**. Pass-1 `release` and pass-2 `pgo-use` show the same 2k/64k pattern. That is the
pm2 neighbor landing on HT siblings, so 6-thread deltas below ~4% are noise.

### 3b. Decode at 64k, 12 threads (stable; displaces the neighbor)

| Binary | p1 (3-rep median) | p2 (3-rep median) | **Pooled (6 rep-medians)** | tok/s | GB/s effective | Gap | Peak WS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `release` | 69.94 [71.09 69.89 69.90] | 69.72 [71.00 69.60 69.64] | **69.90 ms** | 14.31 | 36.0 | 0.20 ms | 4,892 MiB |
| `pgo-use` | 69.48 [70.69 69.36 69.25] | 69.35 [70.79 69.20 69.33] | **69.34 ms** | **14.42** | 36.3 | 0.18 ms | 4,892 MiB |

PGO delta at 12 threads is **−0.56 ms (−0.8%)** in the ABBA pair. A third same-session
round-robin gave `release` 69.45 vs `pgo-use` 69.34, i.e. −0.11 ms. Per bucket, the only
consistent PGO wins are in the C++ glue: `qsa_indexer` 0.88 → 0.865 ms and `qsa_topk`
0.43 → 0.41 ms. `moe_ptq1` scatters 8.31–8.89 ms in both binaries. **Conclusion: PGO yields
≤ 1%, at the noise floor.** This is expected. The hot loops are runtime-generated Xbyak code,
which PGO cannot see, and the trunk GEMVs are DRAM-bound (§5).

### 3c. Prefill, 2,048 random tokens (`ubatch 512`, 6 threads, 3 reps after a PLE warm-up)

| Binary | p1 median | p2 median | Pooled | tok/s | Per-rep (ms) |
|---|---:|---:|---:|---:|---|
| `release` | 50,002 ms | 49,943 ms | ~49,970 ms | **40.96 / 41.01** | 49,296 50,002 50,149 / 49,943 49,617 50,666 |
| `pgo-use` | 49,975 ms | 49,870 ms | ~49,920 ms | **40.98 / 41.07** | 50,106 49,975 49,209 / 49,870 49,821 50,262 |

Δ = +0.1%, which is noise. The prefill breakdown is unchanged: `gdn_gemv` 29.5%, `moe_ptq1` 22.4%,
`hc_gemv` 20.6%, `qsa_proj` 9.0%, `gdn_recurrence` 6.9%, `qsa_fa` 4.5%. bytes touched per prefill
token = 21.5 MB (weights are amortized over the ubatch).

### 3d. Real-prompt 64k: prefill, snapshot, decode (`tritfabric.exe`)

`runs/00-baseline/prompts/p64k.txt` tokenizes to 64,584 Qwen4 tokens (`--n-ctx 65536`). That
gives a genuine 64k model state, not synthetic KV.

| Measurement | Value |
|---|---|
| Prefill, `pgo-use`, 12 prefill threads, `ubatch 512` (`n=1`) | 64,584 tok in 1,179.7 s = **54.75 tok/s** (19.7 min), gap 0.02 s |
| Prefill top buckets | `gdn_gemv` 29.0%, `moe_ptq1` 22.1%, `hc_gemv` 17.7%, `qsa_proj` 8.7%, `qsa_fa` 7.5% (1.42 TB of KV rows read at 16.1 GB/s), `gdn_recurrence` 5.4% |
| Snapshot save, `p64k.tfss` (`n=1`, cold first write) | 879.9 MB in 4,557 ms (0.19 GB/s) |
| **Snapshot load at 64k** (median of 6 per binary, warm file cache) | `release` 464.1 / 448.5 ms, `pgo-use` 463.3 / 463.6 ms → **~0.46 s (~1.9 GB/s)** |
| Decode immediately after prefill (6 T, 64 tok, warm) | **13.68 tok/s**, 2.477 GB/tok, gap 0.18 ms/tok |
| **Peak RSS, 64k prefill + decode in one process** | **8,228 MiB (8.04 GiB)** |

Interleaved decode from the 64k snapshot, each run a fresh process, 3 reps of 64 tokens each:

| Binary | `B=1` 6 T (tok/s) | `B=1` 12 T (tok/s) | N-gram K=3 6 T (tok/s) | Acceptance | tok/step | bytes/tok `B=1` / spec | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `release` | 11.26, 11.94, 11.04 → **11.26** | 12.73, 12.81, 12.82 → **12.81** | 15.24, 18.19, 18.14 → **18.14** | 100% | 4.00 | 2.477 / 0.733 GB | 4,976 / 5,044 MiB |
| `pgo-use` | 11.90, 11.10, 11.37 → **11.37** | 12.85, 12.90, 12.88 → **12.88** | 18.64, 19.11, 17.65 → **18.64** | 100% | 4.00 | 2.477 / 0.733 GB | 4,976 / 5,044 MiB |

These cold-process numbers sit ~1–1.5 ms/tok below the bench. A fresh process soft-faults the
mapped weights on the first steps, and the bench excludes that with `--warmup 8`. The
`p64k.txt` prompt is a repeated passage that the model continues verbatim. That makes its 100%
N-gram acceptance real but a best case (copy-heavy text), not a typical-workload figure.

### 3e. `B=1` vs adaptive `B=4` N-gram speculation (`--spec-ngram 3`)

Snapshot-loaded, 128 generated tokens, `--n-ctx 8192`, 6 threads, HIGH priority, 3 reps per
cell, round-robin `release`/`pgo-use`.

| Case (prefix) | Binary | `B=1` tok/s [reps] → median | Spec K≤3 tok/s [reps] → median | Speed-up | Acceptance | tok/step | Measured B=4 cost vs B=1 | bytes/tok `B=1` → spec | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| `code` (542 tok) | `release` | 12.74 12.38 12.35 → **12.38** | 16.25 16.83 16.29 → **16.29** | **1.32×** | 82.5% | 2.72 | 1.71–1.93× | 2.460 → 1.022 GB | 6,321 MiB |
| `code` (542 tok) | `pgo-use` | 12.53 12.70 12.31 → **12.53** | 16.44 16.66 16.09 → **16.44** | **1.31×** | 82.5% | 2.72 | 1.75–2.08× | 2.460 → 1.022 GB | 6,321 MiB |
| `ctx4k` (6,370 tok) | `release` | 9.23 12.04 12.18 → **12.04** | 12.20 11.42 11.82 → **11.82** | 0.98× | 50.0% | 1.24 | 2.18–3.06× | 2.477 → 2.072 GB | 6,333 MiB |
| `ctx4k` (6,370 tok) | `pgo-use` | 12.44 11.95 12.35 → **12.35** | 11.93 11.55 12.01 → **11.93** | 0.97× | 50.0% | 1.24 | 2.39–3.13× | 2.477 → 2.072 GB | 6,333 MiB |

Speculation pays off on repetitive text: `code` gives 1.31–1.32×, and the 64k copy-heavy prompt
1.6×. On the `ctx4k` prose prefix it costs ~2–3% at 50% acceptance. The cost-aware controller
already skips 50 of 98 drafts there, but the measured `B=4` verify cost of 2.2–3.1× `B=1` makes
even a 50%-accepted 3-token draft roughly break-even. That cost comes from the 4 tokens' expert
union reading ~2–3× the MoE bytes. Tightening the per-step accept threshold is WP-3.2 work; it
was not tuned here.

## 4. Full 64k QPC per-op breakdown (`pgo-use`, 12 threads, pass 2, median of 96 steps)

| Op | ms/tok | % | MB/tok | GB/s | % of 42.8 GB/s DRAM ceiling | calls/tok | Class |
|---|---:|---:|---:|---:|---:|---:|---|
| `ple` | 0.407 | 0.6% | 11.80 | 29.0 | — | 3 | floor |
| `hc_gemv` | 18.225 | 26.3% | 684.72 | 37.57 | 87.8% | 162 | matmul (BF16) |
| `hc_misc` | 0.626 | 0.9% | 0.00 | — | — | 243 | floor |
| `gdn_gemv` | 16.273 | 23.5% | 664.93 | 40.86 | 95.5% | 60 | matmul (Q4_K/Q6_K/BF16) |
| `gdn_recurrence` | 2.007 | 2.9% | 131.73 | 65.6³ | (≥ DRAM r+w) | 30 | floor |
| `qsa_proj` | 4.694 | 6.8% | 181.19 | 38.60 | 90.2% | 30 | matmul |
| `qsa_indexer` | 0.864 | 1.2% | 22.29 | 25.8 | — | 30 | floor |
| `qsa_topk` | 0.412 | 0.6% | 0.00 | — | — | 10 | floor |
| `qsa_fa` | 2.533 | 3.7% | 22.30 | 8.80 | 20.6% | 10 | floor |
| `router` | 2.609 | 3.8% | 83.89 | 32.15 | 75.1% | 80 | matmul (F32) |
| `moe_ptq1` | 8.305 | 12.0% | 220.20 | 26.51 | 61.9% | 40 | matmul (PTQ1_0) |
| `moe_shexp` | 2.342 | 3.4% | 76.51 | 32.67 | 76.3% | 80 | matmul |
| `lm_head` | 9.694 | 14.0% | 417.18 | 43.03 | 100.5% | 1 | matmul (Q6_K) |
| **sum(buckets)** | **68.992** | | **2,516.7** | | | | |
| **total_step** | **69.346** (14.42 tok/s) | | | 36.29 effective | 84.8% | | |
| **unaccounted_gap** | **0.184** (0.27%) | | | | | | |
| **Non-matmul floor** (floor rows + gap) | **7.03** | 10.1% | | | | | |
| Matmul (7 buckets) | 62.14 | 89.6% | 2,328.6 | 37.47 | 87.5% | | |

³ GDN state is read and written once per step (60 MiB f32 ×2 directions plus conv/q/k), so its
counted compulsory bytes move at above the read-only ceiling. This bucket is at the memory wall.

At 6 threads, pooled pass-2 64k, the floor is 9.65 ms and the gap 0.156 ms. Most of the extra
6-thread time sits in statically partitioned phases (`moe_ptq1` 11.74, `qsa_fa` 3.83 ms) that
wait on the HT-sibling straggler.

## 5. Profile-gated static-ASM necessity audit

Per `AGENTS.md` and `docs/dev-plan.md` WP-1.4, static `.asm` is admitted only for a Top-1/2
kernel with a clear **> 3 ms** bottleneck caused by register spills or port imbalance that
Clang + ThinLTO + PGO + Xbyak leave behind.

### 5a. GEMV buckets vs the measured 42.8 GB/s sustained read ceiling

| Bucket | Measured | DRAM-bound time (MB / 42.8) | Excess | Where the excess lives |
|---|---:|---:|---:|---|
| `lm_head` | 9.694 ms | 9.747 ms | −0.05 ms | none: at the ceiling |
| `gdn_gemv` | 16.273 | 15.536 | 0.74 | 60 dispatches/token (fused `qkv_gate`+`beta_alpha` group and `ssm_out` × 30 GDN layers): per-dispatch ramp/tail |
| `qsa_proj` | 4.694 | 4.233 | 0.46 | q/k norms, RoPE, FWHT, KV writes are counted inside the bucket |
| `hc_gemv` | 18.225 | 15.998 | 2.23 | 162 dispatches/token; fused pre-gating epilogue with scalar UCRT `expf` (oracle-mandated) |
| `router` | 2.609 | 1.960 | 0.65 | F32 router + softmax / top-8, time split by bytes |
| `moe_shexp` | 2.342 | 1.788 | 0.55 | SwiGLU + residual-combine epilogues |
| **Trunk total** | **53.84** | **49.26** | **4.58 (6.6%)** | spread over 6 buckets and ~400 dispatches/token |

In isolation the JIT GEMV inner loops already run at 93–100% of the ceiling (WP-1.3c cold
40-layer families: 39–43 GB/s; `lm_head` 43.0 GB/s here). The residual 4.6 ms is per-dispatch
ramp-up/tail plus the oracle-exact epilogues. It is a scheduling and overlap problem spread over
hundreds of call sites, not an instruction-selection problem. No single GEMV has more than
2.3 ms of excess, and that excess is not in an inner loop. **No static `.asm` candidate.**

### 5b. Top-2 non-DRAM-saturated buckets

**1. `moe_ptq1`: 8.31 ms, 26.5 GB/s, 3.16 ms over its DRAM bound.**
- *Work:* 40 layers × 8 experts × 3 matrices × 2048×512 = 1.007 GMAC/token at 1.75 bpw.
- *Compute-bound, not DRAM-bound.* The hot (L2-resident) single-thread Xbyak gemv costs 18.7
  TSC-cyc per 128-MAC row-block (`test_ptq1_xbyak --bench`, `pgo-use`): 6.84 MAC/TSC-cycle, which
  is 23.0 GMAC/s/core and 138 GMAC/s on 6 cores. The pure-compute bound is therefore 7.3 ms/token.
  The measured 8.31 ms is 88% of that core peak (fused decode bench: 8.56 ms at 6 T).
- *`llvm-mca -mcpu=haswell` on the JIT loop* (`--dump-code` → COFF wrap → `llvm-objdump` →
  `llvm-mca`): **3.86 uops/cycle out of the 4-wide dispatch limit** (IPC 3.57). Port pressure is
  p0 / p1 / p5 = 107.8 / 116.2 / 116.1 cycles per 116.5-cycle block (≈ 100%), load ports 43 / 43
  (37%), and register dependencies account for only 9% of stalls. The 26 `[rbp]` accesses are the
  deliberate L1 decode-tile scratch (`gemm`-style sign vectors), not spills.
- *Static-ASM ceiling:* a static `.asm` file would contain the same instructions the JIT already
  emits and cannot exceed 4 uops/cycle. The headroom to the compute bound is ≤ 1.0 ms (≤ 1.4% of
  the step), and only a decode scheme with fewer uops per trit could take it, not hand-scheduling.
  In the M5 design 89–90% of these bytes move to the FPGA anyway (§7).

**2. `qsa_fa`: 2.53 ms, 8.8 GB/s, 2.0 ms over its DRAM bound.**
- *Codegen:* `fa_kdots_gqa8` (Clang + PGO, `-FA` listing) reloads **5 loop-invariant Q vectors**
  from the stack per inner iteration (5 × 32-byte reloads). 8 query heads × 32 dims need more than
  16 YMM registers. `fa_vaccum_gqa8` has 0 YMM spills in its loops.
- *`llvm-mca` on that inner loop:* 28 cycles/iteration, 2.64 uops/cycle. Bottlenecks are 67%
  register dependencies and p0/p5 pressure (20.5 / 17.2 cycles from `vpmaddubsw` / `vpmaddwd` /
  `vpermps` / broadcasts). The load ports carry only 8.0 / 8.0 cycles each, ~40% busy. **The 5
  reloads issue on idle load ports, so removing them recovers ≈ 0 cycles.** The p0/p5 work is the
  oracle-exact integer Q8_0 dot, and the softmax must keep scalar UCRT `std::exp(float)` for bit
  parity (memory: 13,243 inputs differ from a vector `expf`).
- *Static-ASM ceiling:* even an impossible DRAM-speed FA would save 2.0 ms (2.9%). A realistic
  spill-free hand schedule saves ≲ 0.2 ms (**estimate**, < 0.3%).

**Also checked:**
- `gdn_recurrence` (2.0 ms) moves its state at above the read ceiling (wall).
  `gdn_recurrence_rows` has 68 YMM spills at loop depth 3, but that is the prefill (T > 1) path,
  not decode.
- `qsa_indexer + qsa_topk` total 1.28 ms (1.8%).

### 5c. Verdict

**No static `.asm` is added in WP-1.4.**
- No bucket has a > 3 ms bottleneck attributable to spills or port imbalance.
- The largest compute-bound kernel (`moe_ptq1`) is Xbyak code already at 3.86/4 uops/cycle.
- The only spills found (FA kdots) land on idle load ports.
- The trunk is at 87.5% of the box's DRAM ceiling, and its excess is spread over ~400 dispatches.

The remaining host levers are structural, not instruction-level: cross-dispatch overlap of trunk
GEMVs, fewer bytes (FOR-32 BF16), and moving bytes to the 1768. Those belong to M4/M5.

## 6. Parity regression on `pgo-use`

`ctest --test-dir host/build/pgo-use --output-on-failure -V` gives **100% passed, 0 failed out of
13** (986 s total).

| Test | Result |
|---|---|
| `toolchain_smoke`, `gguf_and_pool` | PASS |
| `layer_oracle_short` | 834 tensors, **rel L2 max 0.000e+00**, greedy **64/64** |
| `layer_oracle_ctx4k` | 220 tensors, **rel L2 max 0.000e+00**, greedy **64/64** |
| `layer_oracle_ctx8k` | 220 tensors, **rel L2 max 0.000e+00**, greedy **23/23** (the oracle fixture records 23 generated tokens) |
| `qsa_kernels` | optimized QSA / Top-K / GQA-8 FA == reference, bit for bit |
| `ptq1_xbyak` | synthetic + real `blk.0` + full MoE layer, B = 1..64: bit-exact (rel L2 = 0) |
| `trunk_xbyak` | every kernel / group / epilogue bit-exact; 50/50 mock-FPGA TP engine == host-only engine (993,280 logits, 0 mismatches) |
| `bench_decode_profile_smoke`, `tokenizer_parity` (short / ctx4k / ctx8k prompts: 18/18, 6,370/6,370, 14,829/14,829 tokens identical) | PASS |
| `snapshot_and_spec` | for `short` / `ctx4k` / `code`: `B=1` from snapshot 64/64; **spec K=3 tokens 64/64, logits rows 63/63 bit-identical, state digests identical**, including forced rejections |
| `cli_spec_snapshot_save`, `cli_snapshot_load` | PASS |

## 7. Gate G3 checklist

| Clause | Gate | Measured (WP-1.4 `pgo-use`) | Status |
|---|---|---|---|
| 64k `B=1` decode (median, 3 reps) | ≥ 9.0 tok/s | **14.42 tok/s** (12 T, 69.34 ms); **12.93 tok/s** (6 T, ABBA-pooled 77.33 ms); real-state CLI 12.88 (12 T) / 11.37 (6 T, cold process) | **PASS** |
| Non-matmul floor | ≤ 22 ms | **7.03 ms** (12 T); 9.65–10.37 ms (6 T) | **PASS** |
| Unaccounted gap | < 2.0 ms | **0.18 ms** (12 T); 0.16 ms (6 T); 0.02 s over a 19.7-min 64k prefill | **PASS** |
| Peak RAM at 64k | ≤ 24 GiB | **8.04 GiB** (real 64k prefill + decode, one process); 4.78–4.89 GiB (bench / snapshot-load decode) | **PASS** |
| Bit-exact parity | rel L2 == 0.0 | `short` / `ctx4k` / `ctx8k` rel L2 0.0, greedy 64/64, 64/64, 23/23; lossless `B=4` spec 64/64 with bit-identical logits | **PASS** |
| bytes/token at 64k | record | 2,516.7 MB/tok (`B=1`); 0.733–2.07 GB/tok with spec | recorded |
| PGO before/after | record | 12 T −0.8% (−0.56 ms); 6 T ±1.3% noise; prefill +0.1% | recorded |

**Gate G3: PASS.** M3 (standalone host engine verification) is complete. The remaining hard
precondition for RTL is WP-2.0 board measurement.

## 8. Updated M3 + FPGA 1768 replay (**Estimate**)

This model replays the measured WP-1.4 64k buckets (12 T `pgo-use`) under the ADR 0006 split.
It is an **estimate** and does not replace the WP-2.0 board measurements. Inputs:

- **Measured here:** trunk / `lm_head` = 53.84 ms for 2,108.4 MB/tok; routed MoE = 8.31 ms for
  220.2 MB; non-matmul floor 7.03 ms (12 T) / 9.65 ms (6 T).
- **Measured, WP-0.2a:** FOR-32 BF16 lossless saving **26.5%** on `hc_*`, 676.3 → 497.3 MB/tok.
  The FPGA's 50% share saves 89.5 MB.
- **Measured, WP-0.2b:** 55% hot-expert hit rate **89–90% decode / 92–93% prefill**.
- **Assumed (not yet measured):** FPGA DDR4 sustained read 30 / 32 / 34 GB/s (G4 floor / mid /
  WP-2.0 target); PCIe ring sync 1.0–2.0 ms/token (WP-2.0 gate < 2 ms); host-miss MoE at
  measured cost × miss share × 1.25 for per-layer dispatch overhead.

| Scenario | Host 50% TP | FPGA 50% TP (964.6 MB) | TP step | MoE: FPGA hits ∥ host misses | Floor | PCIe | **Step** | **64k `B=1`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Optimistic (34 GB/s, 90.5% hit, 12 T floor) | 26.92 | 28.37 | 28.37 | 5.86 ∥ 0.99 | 7.03 | 1.0 | 42.3 ms | **~23.7 tok/s (est.)** |
| Central (32 GB/s, 89.5% hit, 12 T floor) | 26.92 | 30.14 | 30.14 | 6.16 ∥ 1.09 | 7.03 | 1.5 | 44.8 ms | **~22.3 tok/s (est.)** |
| Conservative (30 GB/s, 89% hit, 6 T floor) | 26.92 | 32.15 | 32.15 | 6.53 ∥ 1.14 | 9.65 | 2.0 | 50.3 ms | **~19.9 tok/s (est.)** |
| Stress: unseen-code domain, 58.4% hit (WP-0.2b leave-one-out), 30 GB/s | 26.92 | 32.15 | 32.15 | 4.29 ∥ 4.32 | 9.65 | 2.0 | ~48.1 ms | **~20.8 tok/s (est.)** |

Every scenario clears the M5 / G5 `B=1` target of **≥ 16 tok/s** with margin. This replaces the
pre-M3 estimate of 17.5–19 tok/s (53–57 ms), which assumed a ~22 ms host floor. The measured
floor is 7–10 ms.

In the 50/50 split, the FPGA half is the critical path once the host trunk runs at its measured
37.5 GB/s. A slightly host-heavier row split, about 52/48, balances the two at 32 GB/s. That
should be finalized against the WP-2.0 measured DDR4 bandwidth.

With speculation, `B=4` verify on the FPGA matrix core amortizes the weight stream as it does on
the host. Applying the measured host acceptance (`code` 2.72 tok/step, prose 1.24 tok/step) is
left to the WP-3.2 replay; no number is claimed here.

## 9. Artifacts (git-ignored)

- `runs/pgo/*.profraw`, `runs/pgo/tritfabric.profdata`: WP-1.4 PGO training set.
- `runs/wp14/decode-t6-{release,pgo-use}-p{1,2}.{log,csv}`, `decode64k-t12-*.log`: ABBA decode
  sweep (per-step CSV).
- `runs/wp14/prefill2048-*.log`, `runs/wp14/spec/*.log`, `runs/wp14/p64k/*.log`,
  `runs/wp14/p64k-prefill-pgo-use.log`: prefill, spec, and real 64k runs.
- `runs/wp14/evo/*.log`: same-session evolution (WP-1.3a / 1.3b / 1.3c / 1.5 / 1.4).
- `runs/wp14/ctest-pgo-use.log`, `runs/wp14/ptq1-bench-pgo-use.log`: parity and MoE
  micro-benchmarks.
- `runs/snapshots/p64k.tfss`: 64,584-token real-state snapshot (880 MB).
