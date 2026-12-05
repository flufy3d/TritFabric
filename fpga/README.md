# FPGA design

> Status: planned. No RTL yet.

Target: 1768 / Arria 10 10AX115 class, Quartus Prime Pro 25.1.

Planned blocks:

```text
fpga/
  rtl/
    top.sv
    pcie_ring.sv
    weight_loader.sv
    ternary_gemv.sv
    tile_buffer.sv
    ffn_controller.sv
  constraints/
    timing.sdc
    pins.qsf
  scripts/
    quartus_build.ps1
```

Design targets:

- ~4,000 ternary lanes, 150 MHz.
- PTQ1_0 5-trit/byte decode; 2-bit/trit internal layout.
- 1–2 MiB tile double buffer; two DDR4 channels.
- 36.4 GB/s sustained, gate ≥28 GB/s.
- PCIe x8 Gen3; 10 KiB hidden + 10 KiB partial per layer.
- Single-layer replay against host reference before integration.

Do not start RTL until the host/QSA/MTP gates in `docs/plan.md` pass. The board
shell, DDR4 and PCIe bring-up live in
[`MS-FPGA1768-Hardware-Lab`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab).
