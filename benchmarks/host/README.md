# Host microbenchmarks (G1)

Self-contained C++17 / AVX2 harness for the G1 host-kernel gates:

- STREAM `read` / `copy` / `triad` (+ a non-temporal `triad_nt` control) at 6 and 12 threads.
- int8 dot peak (`vpmaddubsw` + `vpmaddwd`) at three working-set sizes.
- PTQ1_0 GEMV at the real FFN shape `M = 17408, K = 5120` with 1 / 2 / 4 queries,
  in the native 1.75 bpw layout and in a load-time-reordered 2.125 bpw layout.
- Scalar-reference parity for every kernel, and a reorder losslessness check.

It **does not** include or link llama.cpp. The `block_ptq1_0` layout and the
decode rules are copied from `flufy3d/llama.cpp`
`18e1fa823b8bd2ad9459ad382ae080566ff5c106` (`ggml/src/ggml-common.h`,
`ggml/src/ggml-quants.c`, `ggml/src/ggml-cpu/arch/x86/quants.c`) into
`src/ptq.h`, and `--selftest` proves the copied encoder is byte-identical to
the reference encoder.

## Build

MSVC + CMake (the harness uses `/O2 /arch:AVX2`; a debug build would make every
number meaningless, so the binary prints the flag string it was compiled with
and re-checks it at run time).

```bat
call "E:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S benchmarks/host -B benchmarks/host/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build benchmarks/host/build
```

The Visual Studio generator works too:

```bat
cmake -S benchmarks/host -B benchmarks/host/build-vs -G "Visual Studio 17 2022" -A x64
cmake --build benchmarks/host/build-vs --config Release
```

## Run

```bat
benchmarks\host\build\bin\host_bench.exe --out runs\01-host-kernel
```

Options:

| flag | meaning |
|---|---|
| `--out DIR` | output directory for `results.json` / `results.csv` (default `runs/01-host-kernel`) |
| `--reps N` | repetitions per configuration (default 3) |
| `--threads 6,12` | thread counts to sweep (default `6,12`) |
| `--only stream\|int8\|gemv` | run one phase |
| `--quick` | smoke test: 64 MiB STREAM arrays, one matrix copy, 0.05 s int8 reps |
| `--selftest` | encoder/decoder byte-equality checks, exits |

Results land in `runs/01-host-kernel/` (git-ignored). The process also prints a
full machine-state snapshot (idle fraction, top CPU consumers, clock) and the
gate verdicts.

## Protocol

- **Machine state.** Before the run: 2 s system idle sample, a 1 s top-CPU-consumer
  sample, a scan for benchmark-hostile processes (`llama-cli`, `cl`, `msbuild`,
  `python`, `ffmpeg`, ...), and the OS-reported per-core clock
  (`CallNtPowerInformation`). The idle fraction is sampled again after every
  phase and the minimum is recorded. PDH is unavailable on this installation, so
  the clock comes from the power-manager P-state, not from PDH.
- **Interference control.** Worker threads are pinned one per logical processor
  and run at `THREAD_PRIORITY_HIGHEST`, with the process at
  `HIGH_PRIORITY_CLASS`. This is not cosmetic: the resident pm2/opencode service
  on this machine uses 5–35 % of the machine, and unpinned runs showed 30 ms
  scheduler-quantum outliers. The 12-thread configuration claims every LP and is
  therefore fully protected; the 6-thread configuration leaves six sibling LPs
  free, so its numbers are more exposed to background load (this shows up as
  run-to-run spread and is called out where it matters).
- **Timing.** `QueryPerformanceCounter`, measured only between "all threads
  parked" and "last thread finished". Thread creation and wake-up are excluded.
  Workers block on an event between runs rather than spinning, so a fully
  subscribed machine never starves the main thread.
- **Repetitions.** 3 per configuration, median reported. Per-rep values are kept
  in `results.json` and `results.csv`; nothing is best-of.
- **Dead-code elimination.** Read loops accumulate into a `volatile` sink, int8
  loops reduce 8 accumulator chains into a `volatile` sink, and GEMV writes every
  row to a heap buffer that is later checked for parity. No timed loop can be
  optimised away.
- **MAC definition.** One MAC is one (weight, activation) product accumulated
  into the dot product. One `vpmaddubsw` covers 32 of them; the following
  `vpmaddwd` widens the int16 pair sums and is a reduction step, not 16 extra
  MACs. The previous note in `docs/research/host-kernel.md` is ambiguous on this
  point, so all numbers here use the stricter definition.

## Kernels and layouts

### STREAM

Three arrays of 1 GiB each (3 GiB footprint), well above the 15 MB L3. Logical
GB/s follows the usual STREAM convention: `read` moves one array, `copy` two,
`triad` three. `copy`/`triad` with ordinary stores pay write-allocate (RFO), so
their *physical* DRAM traffic is 3× / 4× the logical bytes; `triad_nt` uses
`vmovntpd` and shows what removing the RFO costs.

### int8 dot

Per-thread private weight buffer, 4 KiB activation window, 8 accumulator
chains, 8× unrolled inner body. Three working-set sizes:

- `l1` 8 KiB/thread — issue-rate ceiling,
- `l2` 128 KiB/thread — private L2 resident, still compute-bound,
- `dram` 16 MiB/thread — 1 MAC/byte, so this measures memory bandwidth.

### PTQ1_0 native layout

`block_ptq1_0` = `qs[24]` base-3 packed (5 trits/byte), `qh[2]`, fp16 scale;
28 bytes per 128 weights, 1.75 bpw. The AVX2 inner loop is a port of
`ggml_vec_dot_ptq1_0_q8_0()`: `vpmaddubsw` + `vpmaddwd` against a Q8_0
activation, four 32-value sub-blocks per 128-weight block.

### Reordered layout (2 bits per trit)

Load-time lossless reorder, 2.125 bpw (+21.4 % bytes, 1360 B/row instead of
1120 B/row): 32 bytes of packed trits per 128 weights plus one fp16 scale.
Within a 128-weight group, byte `b` holds the trits at element positions
`{b, b+32, b+64, b+96}` in bit slots `[0:1]`, `[2:3]`, `[4:5]`, `[6:7]`. Slot `s`
therefore unpacks with `(byte >> 2s) & 3` into a *consecutive* 32-element vector
that lines up exactly with one Q8 sub-block, so no shuffle or lane permute is
needed and the unpack costs 7 integer uops per 128 weights.

Two activation quantisations are measured:

- `q8_0`: 32-value groups with an fp16 scale, exactly what the engine feeds
  `ggml_vec_dot_ptq1_0_q8_0`.
- `g128`: one scale per 128 values. The four sub-block int32 results fold with
  three `vpaddd` and are scaled once, which removes four
  `cvt`+`FMA`+`scale` sequences per query per block. This is the optimisation
  that clears the 250 GMAC/s gate and it costs a slightly different (in fact
  wider, so more accurate) activation group.

Trits are unsigned 0..2 in the packed form, so `sum((t-1)*q) = sum(t*q) - sum(q)`.
The second term is row-independent and is precomputed per query per block as
`d_q * sum(q8)`, then subtracted once per 128-block.

### Synthetic weights

The benchmark does not need a checkpoint. Each 128-weight block gets trits drawn
from {0 (50 %), +1 (25 %), −1 (25 %)} and a random fp16 scale, then is packed
with the same base-3 encoder the reference uses. `--selftest` checks that byte
packing against `quantize_row_ptq1_0_ref` and that the decoder reproduces the
trits exactly.

## Parity

For every GEMV kernel, 8 random rows are compared against a scalar
double-precision reference that dequantises the *same* native block and
multiplies by the *same* quantised activation. This isolates kernel bugs from
activation-quantisation error. Pass criterion: `max_abs < 1e-4 * max|dot|` over
the sampled rows (a pure relative metric is meaningless when a random row's dot
lands near zero; the reported `max_rel` normalises by `1e-6 * max|dot|`).

The load-time reorder is also verified directly: 64 random rows × 40 blocks are
decoded from both layouts and the trits compared element by element.

## Results

See `docs/research/host-kernel.md` § *Idle measurements (2026-12-05)* and
`experiments/01-host-kernel/README.md`. Raw artefacts:
`runs/01-host-kernel/results.json`, `results.csv`, `run.log` (git-ignored).
