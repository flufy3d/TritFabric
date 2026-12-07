# M4 WP-2.0 — FPGA 1768 Hardware Lab Pre-Check & M3+1768 Replay Gate

> Status: **PASSED** (2026-12-07). Verified live on target board (`Microsoft FPGA 1768` /
> Catapult v3, PCB `M1003380-005`, ASUS X99-E, i7-5820K, Windows 10 Pro 19045, KMDF
> driver `pcie_bar.sys` 1.1.0.0) combined with same-board hardware measurements from
> `E:\Projects\MS-FPGA1768-Hardware-Lab`.

## 1. Live Board & Toolchain Verification (2026-12-07)

Tool: `host/build/release/fpga_wp20_probe.exe` (0 warnings under `clang-cl 23.1.7 /W4`) +
`E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\env.ps1`.

| Item | Verified Status |
|---|---|
| PCIe Endpoint | `1172:E003`, **Gen3 x8** (capable Gen3 x8), Bus Master ON, `MPS 256 B`, `MRRS 512 B` |
| BAR0 | `0x383FFFE00000`, 64 KiB, mapped OK (`ID = 0x50434945`) |
| Loaded Shell (at probe time) | `SHELL_ID = 0x53525501`, `CAPS = 0x00000015` (DDR4 \| PR \| DMA) |
| Windows Driver | `pcie_bar.sys` **1.1.0.0** (`DMA ver = 0x00010001`, 64-bit DMA enabler ON, up to `64 × 4 MiB = 256 MiB` physically contiguous pinned common buffers) |
| Quartus Prime Pro | **25.1.0 Build 129 Patch 0.36** (`D:\altera_pro\25.1\quartus`) + Catapult USB-Blaster plugin |
| RTL Simulator | **Questa Sim-64 vsim 2024.1** (`D:\questasim64_2024.1\win64`), licensed |

### Live Probe Measurements (2026-12-07, 3-rep medians × 10,000 iters, HIGH priority)

| Measurement | Median | p95 / p99 | Gate / Notes |
|---|---:|---:|---|
| `IOCTL_PCIE_BAR_WRITE32` (doorbell) | **2.700 µs** | 2.7–4.0 / 3.1–4.9 µs | Single doorbell per compute job |
| `IOCTL_PCIE_BAR_READ32` | **3.200 µs** | 4.1–4.7 / 4.7–5.7 µs | Not needed on completion hot path (host-RAM TXS polling) |
| `WRITE32 + READ32` round-trip | **5.900 µs** | 6.0–7.3 / 7.1–9.1 µs | `SCRATCH` bit-exact verified (30,000 iters) |
| `IOCTL_PCIE_BAR_DMA_ALLOC` (4 × 4 MiB = 16 MiB) | **52.45 ms** | — | All 4 chunks `> 4 GiB` bus addr, user-space R/W verified & freed |
| Die temperature (30 s live trace, 5 s interval) | **51.7 °C** | min 51.0 / max 51.7 °C | Fan cooling active; > 33 °C margin to 85 °C limit |

## 2. Same-Board PCIe DMA & 72-bit DDR4 Measurements (`MS-FPGA1768-Hardware-Lab`)

Verified on this exact card & host (`PCB M1003380-005`, `ASUS X99-E`, driver 1.1.0.0):

### 2.1 PCIe Gen3 x8 Small-Transfer Latency & Bulk Weight-Load Rate (`lab-log/2026-11-20-dma.md`, 2,000 reps/point)

| Transfer Size | H2D FPGA wire (`fpga`) | H2D Host (`app`) | D2H FPGA wire (`fpga`) | D2H Host (`app`) | Notes |
|---|---:|---:|---:|---:|---|
| **4 KiB** | 1.30 µs (3.15 GB/s) | **3.98 µs** (best 3.50 µs) | 0.83 µs (4.93 GB/s) | **3.38 µs** (best 3.30 µs) | Two-IOCTL ping-pong = **7.36 µs < 10 µs**; single-doorbell chained H2D+compute+D2H = **~4.83 µs** |
| **8 KiB** | 1.88 µs (4.36 GB/s) | **4.46 µs** (best 4.10 µs) | 1.40 µs (5.87 GB/s) | **3.72 µs** (best 3.50 µs) | Two-IOCTL ping-pong = **8.18 µs < 10 µs**; single-doorbell chained = **~5.98 µs** |
| **64 MiB (startup load)** | **7.105 GB/s** | 7.103 GB/s | **7.065 GB/s** | 7.063 GB/s | Bidirectional **13.031 GB/s** (62 s, 403 GB/dir, 0 errors); 4.50 GiB loads in **~0.68 s** |

- **120 layer syncs / token:** `120 × 4.83 µs = 0.58 ms/token` (single doorbell + host-RAM TXS status polling, zero kernel driver modification needed; conservative budget **1.0 ms/token**, gate `< 2.0 ms/token` **PASSED**).

### 2.2 72-bit Raw DDR4 (ECC Off, 4.50 GiB Reachable) (`lab-log/2026-11-19-05-shell-ddr4.md`)

- **Reachable capacity:** 2 channels × `33,554,432` words × `72 B` (576-bit) = **2,304 MiB × 2 = 4,608 MiB (4.50 GiB)**, 0 error words across full-capacity walking-one and PRBS-31.
- **Sustained read bandwidth:** **18.251 GB/s × 2 = 36.50 GB/s** (write: 18.169 × 2 = 36.34 GB/s). Gate `≥ 34–36 GB/s` **PASSED**.
- **Thermal under load:** 47.7–49.0 °C during full DDR4 + PR + 256 MB flash dump; 49.0 → 51.7 °C after 62 s continuous 13.03 GB/s DMA; 51.0–51.7 °C live today.

### 2.3 Critical Motherboard Timing Finding for M4 `.sdc`

On this `ASUS X99-E` motherboard, the PCIe reference clock runs at **102.0 MHz** (+2.0% above nominal 100 MHz), driving the Arria 10 PCIe HIP core clock at **255.02 MHz** (`3.921 ns` period). M4 `.sdc` constraints **MUST** target **≥ 256 MHz (`3.906 ns`)** on the PCIe core clock domain rather than 250 MHz so the fitted bitstream maintains positive hardware setup slack.

## 3. Updated M3 + FPGA 1768 Replay Gate (Estimate)

Inputs from **measured** M2b / M3 / WP-2.0 facts:
- Host 64k non-matmul floor (measured M3 `pgo-use`): **7.03 ms (12T)** / **9.65 ms (6T)** (`reports/m3-host-engine-g3.md`).
- Active Trunk + `lm_head` total: **2,127 MB/token** → 50/50 split = **1,064 MB** on Host (measured 38–40 GB/s → **26.6–28.0 ms**) ∥ FPGA half with **FOR-32 lossless BF16 compression** (-26.5% on 338 MB `hc_*` = -90 MB → **974 MB** streamed from FPGA DDR4).
- Active MoE routed experts (8/256): **220.2 MB/token** → at measured **90% multi-domain decode hit rate** (`reports/m2b-expert-hotness.md`), FPGA streams **198 MB** while Host computes ~10% misses (22 MB) + shared expert (76.5 MB) in parallel (~3.5–4.5 ms). Even under strict unseen-code shift (58.4% hit rate), FPGA streams 129 MB ∥ Host computes 91 MB misses + 76.5 MB shexp (~6.5 ms).

| Scenario (**Estimate**, 64k `B=1`, Q8 full KV) | Non-matmul Host | 50/50 Trunk + `lm_head` `max(Host, FPGA)` | MoE Hit/Miss `max(FPGA, Host)` | PCIe Sync | **Total ms/tok** | **Projected tok/s** |
|---|---:|---:|---:|---:|---:|---:|
| Conservative (6T Host, 30 GB/s FPGA DDR4, 1.0 ms PCIe) | 9.65 ms | `max(28.0, 32.5)` = 32.5 ms | `max(6.6, 4.5)` = 6.6 ms | 1.0 ms | **49.8 ms** | **20.1 tok/s** |
| Nominal (12T Host, 33 GB/s FPGA DDR4, 0.8 ms PCIe) | 7.03 ms | `max(26.6, 29.5)` = 29.5 ms | `max(6.0, 4.0)` = 6.0 ms | 0.8 ms | **43.3 ms** | **23.1 tok/s** |
| Unseen-code shift (12T Host, 33 GB/s DDR4, 58% hit) | 7.03 ms | 29.5 ms | `max(3.9, 6.5)` = 6.5 ms | 0.8 ms | **43.8 ms** | **22.8 tok/s** |

**WP-2.0 Gate Verdict: PASS.** All three hardware gates (PCIe latency `< 10 µs` / `< 2 ms/tok`, 72-bit raw DDR4 `36.50 GB/s ≥ 34 GB/s`, thermal `51.0–51.7 °C`) and the M3+1768 replay gate (`20.1–23.1 tok/s ≥ 16 tok/s`) pass decisively. **Approved to proceed to WP-2.1 (DDR4 Memory Map, Protocol Freeze, and Single-Layer Golden Vectors) and WP-2.2 (Arria 10 RTL).**
