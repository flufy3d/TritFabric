# M4 — WP-2.3 Gate G4 on-board verification (FPGA 1768, `tf_shell.sof` @ 175 MHz)

> Status: measured 2026-12-09 on the live board (Microsoft 1768 / Arria 10 10AX115, warm-rebooted
> with `tf_shell.sof` already loaded over JTAG by the operator; this WP did not program, flash or
> reboot anything). Host: i7-5820K, Windows 10 19045, Lab KMDF driver 1.1. Host code: `a69d56f`
> (WP-2.2b) + the uncommitted `host/src/fpga/` changes of §2 (release build, clang-cl ThinLTO).
> Raw JSON: `runs/gate-g4/live_all_rep{1,2,3}.json` (git-ignored).
>
> Bitstream: `fpga/shell/output_files/tf_shell.sof`, 36,930,035 bytes, SHA-256
> `BBB61CDD93FE55F5F638F7180A9E9801DDFA9B8923BCB3D5596B02FD1717EB4F` (re-hashed on disk for this
> report; same build as `reports/m4-wp22-rtl-fit.md`).
>
> **Result: Gate G4 PASS (3 / 3 repetitions, `fpga_gate_g4_verify --live --set all` exit 0).**
> DDR4 sustained read **36.47 GB/s** (`lm_head` 198.9 MiB, 95 % of the 38.4 GB/s EMIF peak; gate
> ≥ 30), **78 / 78** golden vectors bit-exact to the RTL DSP model (`relL2(exact) = 0`) in every
> repetition, max `relL2` vs the M3 host reference **7.9e-7** (gate ≤ 1e-3), `OP_NOP` round trip
> **2.70 µs** median (gate < 10 µs), both DDR4 channels 60 MiB loopback bit-exact at **7.07–7.10 GB/s**.

## 1. Gate G4 criteria → result

| Criterion (`docs/plan.md` §M4) | Measured (median of 3 reps) | Result |
|---|---|---|
| 72-bit DDR4 sustained read ≥ 30 GB/s | `lm_head_q6k_B1` **36.47**, `lm_head_q6k_B4` **36.46**, `q6k_qkv_gate_l0_B1` **35.60**, `q6k_qkv_gate_l0_B4` **33.57** GB/s (4 / 4 gated vectors; bytes from the BAR0 `DDR_RD_CH0/1` counters) | **PASS** |
| Single-layer error ≤ 1e-3 (ternary / lossless BF16 bit-exact) | 78 / 78 vectors (39 full + 39 compact) × 3 reps: `relL2(exact) = 0` vs the DSP model (`out_exact`), max `relL2(ref)` 7.9e-7 vs M3, Top-K index sets exact on 6 / 6 `lm_head` vectors | **PASS** |
| Quartus Pro 25.1 timing closure | all clocks meet setup / hold, `clk_core` 175 MHz +0.490 ns (`reports/m4-wp22-rtl-fit.md` §5.3) | **PASS** (WP-2.2b) |
| Die temperature controlled | 50.4–51.7 °C over every repetition (BAR0 `TEMP`, read per vector) | **PASS**, see the caveat in §5 |
| PCIe single-doorbell round trip < 10 µs (M3 carry-over) | `OP_NOP` × 1000: median **2.70 µs**, p99 3.0 µs | **PASS** |

## 2. Host changes that unblocked the run (`reports/m4-wp22-rtl-fit.md` §6.1 #1–#3)

Before this change, rep 0 (`runs/gate-g4/live_full_raw.json`) failed only on host-side contract
issues: 38 / 39 full vectors passed, and `q6k_qkv_gate_l0_B16` returned `ERR_BAD_SHAPE`.

| File | Change |
|---|---|
| `host/include/tritfabric/fpga_protocol.hpp` | One shared model of the core's v1 limits (from `tf_matrix_core.sv` S_DEC2..S_DEC4): `kCoreActDepth = 512`, fused 256, `kCoreOutWordsCh = 32768`, `core_lines_per_token` (exact per-format `lpt`: BF16_RAW ⌈K/72⌉, FOR-32 ⌈K/64⌉, F32 ⌈K/36⌉, else K/128), `core_max_batch` (`NT·lpt ≤ depth`, non-Top-K `B·R ≤ 32768`, fused `B·1024`), `core_weight_passes`, `core_stream_words`. `static_assert`s pin the §6.1 #2 table (qkv_gate B ≤ 10, 2048-row B ≤ 16, FOR-32 K=8192 B ≤ 16, router B ≤ 32, fused FFN B ≤ 32, full-logit `lm_head` 0). |
| `host/src/fpga/fpga1768_backend.cpp` (#1, #2) | `submit()`: tokens per descriptor = min(`core_max_batch`, arena). The full-logit `OP_LM_HEAD_Q6K` (62,080 rows/ch, no `FL_TOPK`) is cut into row slices of ≤ ⌊32768 / B⌋ rows per channel, rounded down to the 3-row Q6_K bundle (only the last slice ends inside a bundle). Each slice gets `ch*_word_addr += (r0/3)·bundle_words` and `ch*_word_count = packed_words(Q6_K, K, rows)`. The wire activations are quantized once per token group, and the Ch0/Ch1 halves are copied back through a new `Copy::src_ld`. The `Engine` interface is unchanged. `submit_moe_hot_experts()`: B ≤ 32 per fused-FFN descriptor. |
| `host/src/fpga/transport_mock.cpp` | Rejects exactly what the silicon rejects (`ERR_BAD_SHAPE` for `NT·lpt` over depth, non-Top-K `B·R > 32768`, fused `B·1024 > 32768`, K > 8192). `DDR_RD_CH*` and the modeled cycles follow `core_stream_words`. |
| `host/src/fpga/gate_g4.cpp` (#3) | A vector over the limits runs as 4-token-aligned sub-batches (`q6k_qkv_gate_l0_B16`: B = 8 + 8, outputs concatenated, cycles summed). Reads `DDR_RD_CH0/1` around every op. Reports matrix GB/s and DDR4 read GB/s separately. Gates only DDR-bound full-size vectors. `--live` also requires `relL2(exact) == 0`. |
| `host/tools/fpga_gate_g4_verify.cpp` | New JSON fields (`n_sub`, `ddr_read_bytes[_expected]`, `ddr_gbps`, `ddr_bound`, temperatures, `clk_hz`). Non-finite numbers are written as `null`; rep 0 had written a bare `inf` that no JSON parser accepts. |
| `host/tests/test_fpga1768_backend.cpp` | Mock contract checks for the new `ERR_BAD_SHAPE` cases. |

### 2.1 Correction to the WP-2.3 brief: DDR reads are not `weight_bytes × ⌈B/4⌉`

The brief assumed that Q4_K / Q6_K / PTQ1_0 re-read the weights ⌈B/4⌉ times and BF16 / F32
re-read them B times. The RTL and the hardware counters both show otherwise:

* `tf_matrix_core.sv` S_CHECK sets `cfg_passes <= topk ? NT : 1` and `dq_ntok <= B` (non-Top-K).
  The streamer reads every word **once**, and the engines reuse it for all B tokens. Only the
  Top-K `lm_head` re-streams, once per 4-token tile.
* Measured: `f32_router_l3_B4` takes 16,338 cycles = 93.4 µs for 1.002 MiB. Counted as 4 passes,
  that would be 45 GB/s, above the 38.4 GB/s EMIF peak, so it is impossible. The counter delta
  shows 1 pass (11.25 GB/s, engine-bound).
* An FL_SLOT_LAYOUT gate / up projection streams only its own 25-word halves (`cfg_words = 1600`
  of the 3,200 descriptor words). The first live run caught this: the counters disagreed with my
  initial `word_count`-based expectation on exactly these 6 vectors. The rep-0 "52 GB/s" for
  `ptq1_gate_l0_B1` was the same over-count; it is really 26.1 GB/s.

So DDR bytes are now measured, not modeled. Each op is bracketed by `DDR_RD_CH0/1` reads (the
`tf_ddr_port` returned-word counters), and the delta equals `core_stream_words` on **78 / 78
vectors in all 3 reps**. B > 4 rates in the table below are therefore engine-bound matrix rates,
not DDR results. The gate applies to `ddr_bound` vectors: Q6_K / LM_HEAD_Q6K / F32 with
B ≤ 4 (one tile per streamed word) and ≥ 1 MiB per channel. Q4_K (1 word/cycle/channel,
≤ 25.2 GB/s at 175 MHz) and BF16_RAW / FOR-32 are reported and not gated.

Supporting, ungated: `lm_head_q6k_B16` (Top-K, 4 passes) streams 795.7 MiB in 22.9 ms at
**36.47 GB/s**, the longest sustained read of the run.

## 3. Measured results (3 repetitions, medians)

### 3.1 Link

| Step | Rep 1 / 2 / 3 | Median |
|---|---|---|
| BAR0 | ID `0x50434945`, SHELL_ID `0x54460100`, CAPS `0x11`, VERSION `0x00010000`, DDR_STATUS `0x103` (Ch0 / Ch1 cal OK), CLK_HZ 175,000,000, 64 chunks × 4 MiB | — |
| `OP_NOP` × 1000 (16 warm-up) median | 2.70 / 3.20 / 2.70 µs | **2.70 µs** |
| `OP_NOP` p99 / min / max | 3.0 / 3.4 / 3.0; min 2.7–3.1; max 5.7–6.2 µs | 3.0 µs |
| Ch0 60 MiB loopback (62,914,320 B) | bit-exact ×3; H2D dev 7.079, D2H dev 7.095 GB/s | H2D **7.08** / D2H **7.10** GB/s (wall 7.07 / 7.08) |
| Ch1 60 MiB loopback | bit-exact ×3; H2D dev 7.082, D2H dev 7.095 GB/s | H2D **7.08** / D2H **7.10** GB/s (wall 7.07 / 7.09) |

### 3.2 Full golden set (39 vectors; each row: median cycles of 3 reps; `relL2` = max over reps)

"Matrix GB/s" = bytes one streamer pass reads × descriptors / device time. "DDR GB/s" = counter bytes /
device time. Device time = completion-record cycles / 175 MHz. Cycle spread across reps ≤ 5.7 % (worst: a
compact vector of a few thousand cycles), ≤ 0.03 % on the gated ones.

| Vector | Op | B | MiB | Cycles | Matrix GB/s | DDR GB/s | relL2 ref | relL2 exact | Class | G4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| q4k_attn_q_l3_B1 | Q4_K | 1 | 4.500 | 33,889 | 24.37 | 24.37 | 7.3e-8 | 0 | engine | – |
| q4k_ssm_out_l0_B1 | Q4_K | 1 | 2.250 | 17,169 | 24.05 | 24.05 | 7.3e-7 | 0 | engine | – |
| **q6k_qkv_gate_l0_B1** | Q6_K | 1 | 9.844 | 50,734 | 35.60 | **35.60** | 6.9e-8 | 0 | DDR | **PASS** |
| q6k_attn_v_l3_B1 | Q6_K | 1 | 0.413 | 2,545 | 29.80 | 29.80 | 1.6e-7 | 0 | DDR (< 1 MiB/ch) | – |
| bf16for32_hc_attn_down_l0_B1 | BF16_FOR32 | 1 | 1.505 | 19,020 | 14.52 | 14.52 | 1.2e-7 | 0 | engine | – |
| bf16for32_idx_q_l3_B1 | BF16_FOR32 | 1 | 0.732 | 11,438 | 11.75 | 11.75 | 7.0e-8 | 0 | engine | – |
| bf16raw_hc_attn_down_l0_B1 | BF16_RAW | 1 | 2.035 | 15,840 | 23.58 | 23.58 | 1.2e-7 | 0 | engine | – |
| f32_router_l3_B1 | F32 | 1 | 1.002 | 5,233 | 35.13 | 35.13 | 4.7e-8 | 0 | DDR (0.5 MiB/ch) | – |
| **lm_head_q6k_B1** (Top-K 32) | LM_HEAD_Q6K | 1 | 198.932 | 1,001,014 | 36.47 | **36.47** | 7.3e-8 | 0 | DDR | **PASS** |
| ptq1_gate_l0_B1 | PTQ1 (slot) | 1 | 0.439 | 1,543 | 26.13 | 26.13 | 1.2e-7 | 0 | engine | – |
| ptq1_up_l0_B1 | PTQ1 (slot) | 1 | 0.439 | 1,542 | 26.15 | 26.15 | 1.1e-7 | 0 | engine | – |
| ptq1_down_l0_B1 | PTQ1 (slot) | 1 | 0.220 | 1,730 | 23.31 | 23.31 | 8.0e-8 | 0 | engine | – |
| ptq1_ffn_l0_B1 | PTQ1 fused | 1 | 0.659 | 5,614 | 21.55 | 21.55 | 8.0e-8 | 0 | engine | – |
| q4k_attn_q_l3_B4 | Q4_K | 4 | 4.500 | 36,139 | 22.85 | 22.85 | 1.3e-7 | 0 | engine | – |
| q4k_ssm_out_l0_B4 | Q4_K | 4 | 2.250 | 18,171 | 22.72 | 22.72 | 5.8e-7 | 0 | engine | – |
| **q6k_qkv_gate_l0_B4** | Q6_K | 4 | 9.844 | 53,806 | 33.57 | **33.57** | 7.9e-8 | 0 | DDR | **PASS** |
| q6k_attn_v_l3_B4 | Q6_K | 4 | 0.413 | 3,004 | 25.25 | 25.25 | 1.6e-7 | 0 | DDR (< 1 MiB/ch) | – |
| bf16for32_hc_attn_down_l0_B4 | BF16_FOR32 | 4 | 1.505 | 74,682 | 3.70 | 3.70 | 2.2e-7 | 0 | engine | – |
| bf16for32_idx_q_l3_B4 | BF16_FOR32 | 4 | 0.732 | 43,984 | 3.05 | 3.05 | 1.1e-7 | 0 | engine | – |
| bf16raw_hc_attn_down_l0_B4 | BF16_RAW | 4 | 2.035 | 62,296 | 6.00 | 6.00 | 2.2e-7 | 0 | engine | – |
| f32_router_l3_B4 | F32 | 4 | 1.002 | 16,338 | 11.25 | 11.25 | 9.7e-8 | 0 | DDR class, < 1 MiB/ch | – |
| **lm_head_q6k_B4** (Top-K 32) | LM_HEAD_Q6K | 4 | 198.932 | 1,001,085 | 36.46 | **36.46** | 7.3e-8 | 0 | DDR | **PASS** |
| ptq1_gate_l0_B4 | PTQ1 (slot) | 4 | 0.439 | 2,125 | 18.97 | 18.97 | 1.3e-7 | 0 | engine | – |
| ptq1_up_l0_B4 | PTQ1 (slot) | 4 | 0.439 | 2,122 | 19.00 | 19.00 | 1.3e-7 | 0 | engine | – |
| ptq1_down_l0_B4 | PTQ1 (slot) | 4 | 0.220 | 2,770 | 14.56 | 14.56 | 8.6e-8 | 0 | engine | – |
| ptq1_ffn_l0_B4 | PTQ1 fused | 4 | 0.659 | 9,647 | 12.54 | 12.54 | 8.6e-8 | 0 | engine | – |
| q4k_attn_q_l3_B16 | Q4_K | 16 | 4.500 | 143,198 | 5.77 | 5.77 | 1.2e-7 | 0 | engine | – |
| q4k_ssm_out_l0_B16 | Q4_K | 16 | 2.250 | 71,399 | 5.78 | 5.78 | 6.5e-7 | 0 | engine | – |
| q6k_qkv_gate_l0_B16 (**2 × B8**) | Q6_K | 16 | 9.844 | 214,274 | 16.86 | 16.86 | 5.7e-8 | 0 | engine | – |
| q6k_attn_v_l3_B16 | Q6_K | 16 | 0.413 | 10,787 | 7.03 | 7.03 | 6.1e-8 | 0 | engine | – |
| bf16for32_hc_attn_down_l0_B16 | BF16_FOR32 | 16 | 1.505 | 297,181 | 0.93 | 0.93 | 2.2e-7 | 0 | engine | – |
| bf16for32_idx_q_l3_B16 | BF16_FOR32 | 16 | 0.732 | 173,874 | 0.77 | 0.77 | 9.8e-8 | 0 | engine | – |
| bf16raw_hc_attn_down_l0_B16 | BF16_RAW | 16 | 2.035 | 247,961 | 1.51 | 1.51 | 2.2e-7 | 0 | engine | – |
| f32_router_l3_B16 | F32 | 16 | 1.002 | 64,166 | 2.87 | 2.87 | 9.9e-8 | 0 | engine | – |
| lm_head_q6k_B16 (Top-K 32, 4 passes) | LM_HEAD_Q6K | 16 | 198.932 | 4,003,644 | 9.12 | 36.47 | 5.2e-8 | 0 | engine (4 tiles) | – |
| ptq1_gate_l0_B16 | PTQ1 (slot) | 16 | 0.439 | 7,146 | 5.64 | 5.64 | 1.3e-7 | 0 | engine | – |
| ptq1_up_l0_B16 | PTQ1 (slot) | 16 | 0.439 | 7,142 | 5.65 | 5.65 | 1.4e-7 | 0 | engine | – |
| ptq1_down_l0_B16 | PTQ1 (slot) | 16 | 0.220 | 10,007 | 4.03 | 4.03 | 8.7e-8 | 0 | engine | – |
| ptq1_ffn_l0_B16 | PTQ1 fused | 16 | 0.659 | 34,989 | 3.46 | 3.46 | 8.7e-8 | 0 | engine | – |

Compact set (39 vectors, Lab-sized shapes): 117 / 117 runs `relL2(exact) = 0`, max `relL2(ref)`
7.9e-7, Top-K sets exact; its GB/s figures are dominated by fixed latency and are not reported.

"0 bit-exact vs M3" in the tool summary is expected. `out_ref` is the M3 host kernel (different
summation order, ≤ 7.9e-7 away); the RTL contract is bit-exactness to the DSP model `out_exact`.

### 3.3 DDR4 utilization and host resources

* Gated reads: 33.6–36.5 GB/s = **87–95 %** of the 38.4 GB/s EMIF peak, and 92–100 % of the
  Lab-measured 36.5 GB/s sustained ceiling.
* Host: `fpga_gate_g4_verify --live --set all` takes 2.3–2.4 s per repetition (0.66 GiB of
  weight images, each written H2D and read back D2H). Peak working set **303.7 MiB** (separate 4th run, not a rep).
* Not applicable at this gate: tok/s and bytes/token (single-layer gate; M5 measures them).

## 4. Die temperature

BAR0 `TEMP` is read before every vector (39 + 39 samples per rep) and at start / end:

| Rep | Start | Min | Max | End |
|---|---:|---:|---:|---:|
| 1 | 51.05 | 50.37 | 51.72 | 51.05 |
| 2 | 51.05 | 50.37 | 51.72 | 51.72 |
| 3 | 51.05 | 50.37 | 51.72 | 51.72 |

The curve is flat: every sample is 50.4, 51.0 or 51.7 °C, which are adjacent sensor codes
(~0.67 °C steps). The board was idling at 50.4–51.0 °C during the first probe.

## 5. Caveats and follow-ups

1. **Thermal evidence is short-burst only.** One repetition is ~2.4 s, and the core is busy for
   only a fraction of it. This shows no excursion under the G4 workload. It is **not** a sustained
   full-load soak. The 27.2 W `quartus_pow` estimate (vectorless) is unverified on the board.
   Recommend a ≥ 10 min continuous decode-pattern soak (back-to-back `lm_head` + trunk + fused FFN
   descriptors) with a temperature log before or at the start of M5.
2. **Backend batch / row splitting is verified against the mock only.** The new
   `Fpga1768Backend::submit()` paths are verified offline: `test_fpga1768_backend` covers 64 / 64
   greedy tokens == oracle, logits bit-identical to host-only, a B = 64 prefill chunk, `B = 4`
   verify, and 0 failed descriptors with the mock now enforcing the silicon limits. They exercise
   `lm_head` full-logit row slices on every step, but not on silicon. The live run used
   `gate_g4.cpp`'s own sub-batching. The first live E2E engine run (4.50 GiB upload) belongs to
   M5 / WP-3.1b.
3. **Engine-bound formats.** Q4_K (~24 GB/s), BF16_RAW (23.6 GB/s) and especially FOR-32
   (11.7–14.5 GB/s at B = 1, ~1 GB/s at B = 16) set the M5 per-token budget, not DDR4. This
   matches the WP-2.2b estimate (§2 there: ×2 FOR-32 / Q4_K engines worth ~6.4 / ~1.6 ms/token).
4. **B > 4 on the integer engines scales ~linearly in cycles** (`q4k` B16 = 4.2× B4), so prefill
   throughput on the device is compute-bound per 4-token tile. M5 prefill planning should use the
   measured cycles above, not DDR rates.
5. The pre-fix artifacts `runs/gate-g4/live_full_raw.json` (contains `inf`) and
   `live_compact.json` are kept for history. The rep files supersede them.

## 6. Reproduce

```powershell
# VS 2022 x64 env + LLVM clang-cl (CMakePresets: release / pgo-use)
cmake --build host/build/release; cmake --build host/build/pgo-use     # 0 warnings (clean rebuilds, 62 / 62 targets)
ctest --test-dir host/build/release --output-on-failure                # 18 / 18 pass (2,008 s)
ctest --test-dir host/build/pgo-use -R "fpga|trunk_xbyak|qsa_kernels|ptq1_xbyak"   # 8 / 8 pass
# live board, tf_shell.sof already loaded (never programs / reboots):
1..3 | % { host\build\release\fpga_gate_g4_verify.exe --live --set all --json runs\gate-g4\live_all_rep$_.json }
```
