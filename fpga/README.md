# FPGA design

> Status: architecture locked (ADR 0006, 2026-12-06); no RTL until M2b quality
> and M3 host gates pass.

Target: Microsoft 1768 / Catapult v3 (Arria 10 `10AXF40GAA`, 10AX115 class —
427K ALMs, 1,518 DSPs, 8.4 MiB on-chip SRAM, 4.50 GiB DDR4 72-bit raw @
36.4 GB/s), Quartus Prime Pro 25.1.

## Specialized single-core scope (`AitherZeal-35B-v2-PTQ1_0-MoTE`)

The FPGA implements **one unified descriptor-driven dual-format streaming
matrix core** — no GDN, QSA Indexer, KV cache, or FlashAttention RTL:

- **DDR4 map (4.50 GiB, 72-bit raw, ECC disabled for read-only weights):**
  ~0.70 GiB 50% Trunk (lossless BF16 exponent packed) + ~0.20 GiB 50% `lm_head`
  + **~3.60 GiB hot routed `PTQ1_0` experts (~55% of all 10,240 experts)**.
- **ALM ternary core (~160–200K ALMs):** 4,096–6,144 add/sub lanes @ 200 MHz
  with hardwired 9-stage `FWHT-512` and fused SwiGLU (`B = 1..64`).
- **Fixed-point DSP core (~1,024–1,280 DSPs):** dual 18×18 / packed INT8 @
  250 MHz with streaming `Q4_K`, `Q6_K`, and bit-exact lossless `BF16`
  exponent unpackers (`B = 1..64`).
- **Hard FP32 assist (~128–256 DSPs):** group scales, router F32, partial-sum
  reduction, and `lm_head` Top-32 filter.
- **PCIe Gen3 x8 polling ring:** 4–8 KiB activations/partials only, zero
  per-token weight streaming; sustained DDR gate ≥ 30 GB/s (72-bit raw).

Board shell, DDR4 EMIF, and PCIe DMA bring-up live in
[`MS-FPGA1768-Hardware-Lab`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab).

## Layout (WP-2.2a / WP-2.2b)

| Path | Content |
|---|---|
| `spec/ddr4_map_and_abi.md`, `rtl/tf_abi_pkg.sv` | frozen ABI 1.0 (BAR0, descriptors, DDR4 map, packing) |
| `rtl/core/` | `tf_matrix_core` (WP-2.2a), see its README |
| `rtl/shell/` | flat shell: PCIe DMA descriptor controller, ring / executor, DDR ports, core link, board top `tf_shell` (WP-2.2b) |
| `shell/` | Quartus Prime Pro 25.1 project: `make_qsys.tcl` / `gen_qsys.ps1` (Platform Designer), `tf_shell.qsf/.sdc`, `tf_shell_fit.sdc` (fitter-only over-constraint), `build.ps1`, `sta_report.tcl`, `sta_fail.tcl` (failing-endpoint census) |
| `sim/` | Questa: `run_sim.ps1` (core: FP32 units, `-FxRound` pipelined-rounding equivalence, 39 golden vectors), `run_shell_sim.ps1` (full shell) |

Results: `reports/m4-wp22-rtl-fit.md`.
