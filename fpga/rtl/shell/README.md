# TritFabric flat shell (WP-2.2b)

Single static Arria 10 bitstream for the Microsoft 1768 (PCB `M1003380-005`): PCIe #1 Gen3 x8
Avalon-MM DMA hard IP (external descriptor controller) + 2 x 72-bit DDR4-2133 EMIF (ECC off) +
`tf_matrix_core`. No partial reconfiguration. Frozen ABI 1.0: `fpga/spec/ddr4_map_and_abi.md`,
`fpga/rtl/tf_abi_pkg.sv`. Quartus project: `fpga/shell/`; simulation: `fpga/sim/tb_shell.sv`.
Results: `reports/m4-wp22-rtl-fit.md`.

Board facts and IP parameters are reused from the shells verified on this card:
MS-FPGA1768-Hardware-Lab `projects/05_ddr4` (EMIF, `ddr_port` boundary stage), `projects/07_dma`
(hard-IP descriptor / status formats, readyLatency-3 issue rule, TXS record discipline) and the SRU
flat shell that merged both (`E:\Projects\SRU\board\shell`, `sru_afifo`).

## Files

| File | Module(s) | Clock(s) | Role |
|---|---|---|---|
| `tf_shell.sv` | `tf_shell` | all | board top: Platform Designer `tf_shell_sys`, power-on pulses, PCIe / datapath reset distribution, temperature sensor, LEDs, instances below |
| `tf_pcie_poll_ring.sv` | `tf_pcie_poll_ring` | PCIe | BAR0 register file, doorbell, descriptor prefetch (8-deep FIFO), H2D tag router, serial executor (NOP, DMA H2D / D2H DDR, GEMM / LM_HEAD), completion records, head write-back |
| `tf_pcie_dma_engine.sv` | `tf_pcie_dma_engine`, `tf_ram_2c`, `tf_chunk_tbl` | PCIe | hard-IP descriptor controller: H2D landing ring (64 KiB), D2H staging + packer (64 KiB), `dma_rd_master` / `dma_wr_master` slaves, TXS writer, host chunk-table window |
| `tf_ddr_port.sv` | `tf_ddr_port` | EMIF user + PCIe | per channel: Lab 05 boundary stage (capture -> 4-entry FIFO -> output register driving the EMIF), core / DMA ownership mux, DMA command and return async FIFOs, write-accept counter |
| `tf_core_link.sv` | `tf_core_link` | PCIe + core | descriptor hand-off, activation FIFO + feeder (drops beats of rejected descriptors), result FIFO with in-band DONE record, core time base |
| `tf_ddr_gearbox.sv` | `tf_gb_256to576`, `tf_gb_576to256` | PCIe | 256-bit PCIe beat <-> 576-bit DDR word conversion, 64-bit lanes, 1 beat / cycle |
| `tf_shell_prims.sv` | `tf_cdc_sync`, `tf_cdc_word`, `tf_cdc_count`, `tf_afifo`, `tf_sfifo`, `tf_rslice` | - | CDC primitives (uniquely named CDC registers for the SDC), Gray async FIFO (MLAB), shallow FIFO (registers), 2-entry register slice |

## Descriptor flow

* Host writes `TfFpgaDesc` entries, then `DOORBELL = tail` (wrapped index, as
  `host/src/fpga/fpga_transport.cpp` does). The prefetcher reads up to 8 descriptors per H2D
  request; `RING_HEAD` is the fetch index.
* The executor runs one descriptor at a time in ring order, so `FL_FENCE` holds trivially:
  * `OP_NOP`: completion record only (measures the bare doorbell round trip).
  * `OP_DMA_H2D_DDR`: host `[act, act + 72(c0+c1))` -> landing ring -> 256->576 gearbox -> Ch0 words
    then Ch1 words; completes when every write has been accepted by its EMIF.
  * `OP_DMA_D2H_DDR`: Ch0 / Ch1 reads -> 576->256 gearbox -> D2H packer -> host.
  * `OP_GEMM_*` / `OP_LM_HEAD_Q6K`: descriptor to the core, activations straight into `act_wr`,
    results to the D2H packer (row `t` at `out + t * stride`; packed rows merge into one transfer),
    in-band DONE record ends the op.
* Then the 16-byte `TfFpgaStatus` through TXS (dwords 1..3, then `seq_id`), unless `FL_NO_STATUS`,
  and the head write-back (`RING_CTRL[1]`).
* Shell checks: DDR ready / quiesce, DMA word ranges, host alignment (H2D sources and activations
  32 B, D2H destinations / strides 4 B, status 16 B) -> `ERR_BAD_ADDR` etc.; `DOORBELL` RESET (idle
  only) and ABORT (finish the in-flight descriptor, fail the rest with `ERR_ABORTED`).
* A descriptor that cannot be read (H2D status done = 0) halts the ring (`ERR_PCIE_READ` in
  `ERR_FLAGS`, no record: its status address is not trustworthy) until DOORBELL RESET.

## Hard-IP usage (Quartus 25.1 `altpcieav_dma_*`)

* Read DMA descriptors are <= 4 KiB, never cross a 4 KiB host page (so never a 4 MiB window
  chunk) nor the landing-ring end, and are always 32-byte granular (Lab 07's proven envelope).
  Beats land at their Avalon address in any order; a descriptor becomes visible to the in-order
  consumer when its status (matched by ID, any order) is back.
* Write DMA descriptors are one row x 4 KiB host page segment. The packer keeps staging byte S
  equal to host byte D modulo 4096, so src == dst mod 32: the mover never realigns, unaligned
  heads / tails use its native SEND_HEAD / SEND_TAIL byte enables.
* readyLatency-3 rule (issue only if ready was high 3 cycles earlier, nothing issued in the 3
  cycles before), statuses registered once, TXS single-dword writes with `seq_id` last: as Lab 07.

## Timing structure (PCIe core clock 3.906 ns, EMIF user clocks 3.752 ns)

* Shallow FIFOs (`tf_sfifo`) keep their storage in registers: an inferred M20K / MLAB puts its
  ~2 ns unregistered read in front of every consumer.
* Long hops between the PCIe-side executor (next to the hard IP) and the per-channel DDR ports
  (next to their EMIF banks) / the core link go through `tf_rslice` register slices
  (DDR command and return, activation input, result output); the ports and the link use local
  copies of their resets.
* BAR0 writes are registered once before the register decode; the executor's `B x` row products
  are 2-step partial products (state `E_DEC3`); the 256->576 gearbox keeps `left != 0`
  registered; the landing and staging rings (64 KiB, many M20K columns) have a 3-cycle read.
* `fpga/shell/tf_shell_fit.sdc` adds fitter-only setup uncertainty (PCIe +0.3 ns, EMIF user
  +0.15 ns, clk_core +0.2 ns); sign-off STA uses the real constraints.

## Clock-domain crossings (complete list; constrained by `fpga/shell/tf_shell.sdc`)

| Crossing | Structure |
|---|---|
| PCIe <-> core | `tf_core_link`: toggle-handshake descriptor (`tfcdc_hold -> tfcdc_bdata`), `tf_afifo` x 2, `tf_cdc_word` time base |
| PCIe <-> EMIF top / bottom | `tf_ddr_port`: `tf_afifo` command / return, `tf_cdc_count` write accepts, `tf_cdc_word` read count |
| core <-> EMIF top / bottom | inside `tf_matrix_core` (`ddr_burst_streamer`: Gray written count, start toggle, release-pointer handshake, quasi-static cfg) |
| clk_100 -> all | datapath reset (`tf_cdc_sync`), temperature word (`tf_cdc_word`) |
| EMIF / PLL / PCIe status -> clk_100, PCIe | `tf_cdc_sync` (calibration, user resets, PLL lock, LEDs) |

## Verification

`pwsh fpga/sim/run_shell_sim.ps1` (Questa Sim-64 2024.1, `vlog -lint` 0 errors / 0 warnings): the
real `tf_shell` with a behavioral `tf_shell_sys` (same 135 ports as the generated system: BAR0
master, readyLatency-3 read / write movers with shuffled bursts and swapped statuses, TXS slave,
sparse host RAM, 2 x EMIF models with stalls). See `reports/m4-wp22-rtl-fit.md` for the table.
