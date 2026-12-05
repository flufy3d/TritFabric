# G0 hardware facts — measured 2026-12-05

> Status: **hardware part recorded; G0 not fully closed.**
> Board: Microsoft FPGA 1768 / Catapult v3 Longs Peak, PCB `M1003380-005`
> Host: ASUS X99-E, BIOS 1801, Intel i7-5820K, Windows 10 Pro 19045
> Scope: JTAG reads only. No RTL was built, no `.sof` was loaded, `program.ps1` was not
> run, and the configuration flash was not read or written.
> Updated files: `configs/hardware/fpga1768.yaml`, `configs/hardware/host.yaml`.
> Nothing was committed.
> Board-lab sources (`docs/...`, `lab-log/...`, `scripts/...`) are cited relative to
> `E:\Projects\MS-FPGA1768-Hardware-Lab`; TritFabric files are cited from the repo root.

## 1. Summary

| Fact | Measured / documented value | Status |
|---|---|---|
| JTAG IDCODE | **`0x02E060DD`** | verified 2026-12-05 |
| JTAG chain | 1 device, `10AT115S(1\|2)`, IR length 10, cable `Microsoft Catapult (64) [USB-0]` | verified 2026-12-05 |
| FTDI programmer | FT232H `0403:6014`, **no serial string programmed**, USB instance `USB\VID_0403&PID_6014\5&1CC0E58A&0&6`, `Port_#0006.Hub_#0003` | verified 2026-12-05 |
| Board presence | FTDI present; FPGA enumerated at PCI bus 2, device 0, function 0; lab slot `PCIEX16_2` (x8) | verified 2026-12-05 |
| PCIe enumeration | `1172:E003` `PCIe BAR0 Test Endpoint`, Gen3 x8, BAR0 64-bit, driver 1.1.0.0, problem 0. **No `1414:*` device.** | verified 2026-12-05 |
| PCIe edge width | **x16 physical edge, 2 independent x8 Gen3 endpoints** (lanes 0-7 and 8-15); the x8 slot uses PCIe #1 only | documented 2026-11-20 |
| FPGA part/class | Altera Arria 10 `10AXF40GAA`, 10AX115 class (equivalent `10AX115N4F40E3SG` reported) | documented 2026-11-17 |
| FPGA resources | 427,200 ALMs, 2,713 M20K, 1,518 DSP, 48 transceivers, FBGA-1517 40 mm | documented 2026-11-17 |
| On-chip RAM | 8.4 MiB (6.8 MiB M20K + 1.6 MiB MLAB); 1-2 MiB tile fit is **deferred M3** | documented / deferred |
| DDR4 part | SK hynix `H5AN4G6NAFR-UHC`, 4 Gb x16, 10 devices (5 per channel) | documented 2026-11-19 |
| DDR4 per channel | 72-bit (64 data + 8 ECC); 2.5 GiB physical, **2.25 GiB reachable**, 2 GiB data | documented 2026-11-19 |
| DDR4 total | 2 channels: 5 GiB physical, **4.5 GiB reachable**, 4 GiB data with ECC | documented 2026-11-19 |
| DDR4 speed | DDR4-2133, 1066.667 MHz memory clock, 72-bit; 17.1 GB/s per channel / 34.1 GB/s both on 64 data bits | documented 2026-11-19 |
| QSFP / retimer | 1 x QSFP+ (4 lanes, 40/50G) through TI `DS250DF810` 8-channel retimer U17 at I2C `0x22`; 644.53125 MHz reference Y5 | documented 2026-11-19; link untested |
| Power | PCIe edge 12 V + 3.3 V; auxiliary 6-pin 12 V; ~75 W class | documented 2026-11-19 |
| Thermal | no fan: 130.2 degC die, power loss 78 s later; small fan: 47.7-49.0 degC steady | lab-measured 2026-11-19 |
| Board serial / MAC | PCB `M1003380-005`; no unique serial or MAC found in lab docs; U16 `M24128` EEPROM at I2C `0x51` unread | PCB verified; serial/MAC deferred |
| Host CPU | Intel Core i7-5820K, Haswell-E, **6 cores / 12 threads**, 3.301 GHz max, L3 15 MiB | verified 2026-12-05 |
| Host SIMD | AVX2=1, FMA=1, BMI2=1; AVX-512F/BW/VL=0; XCR0=0x7 | verified 2026-12-05 (CPUID) |
| Host DRAM | **4 channels populated**: 4 x 8 GiB Kingston `KHX2133C14/8G` in A1/B1/C1/D1; 32 GiB total; rated 2133 MT/s, configured 2176 MT/s | verified 2026-12-05 |
| GPU | NVIDIA RTX 3070, 8192 MiB, driver 621.14, PCI `01:00.0` | verified 2026-12-05 |
| GPU role | **optional development/measurement only; not a deployment dependency** | project policy |
| OS | Windows 10 Pro 10.0.19045, build 19045, 64-bit | verified 2026-12-05 |
| Toolchain | PowerShell 5.1.19041.6456; CMake 4.1.2; VS 2022 Community 17.6.3 (MSVC 14.33.31629 default, 14.36.32532 installed) | verified 2026-12-05 |
| Free disk E: | 1,981.37 GiB free of 3,726.01 GiB (final check; 1,987.91 GiB at start; free space is dynamic) | verified 2026-12-05 |

## 2. Commands and raw outputs

### 2.1 JTAG identity and chain layout

Run from `E:\Projects\MS-FPGA1768-Hardware-Lab`:

```powershell
. .\scripts\env.ps1
.\scripts\jtag-scan.ps1
jtagconfig --output json --enum
python .\scripts\jtag_mpsse_idcode.py --speed 500000 --raw
```

`scripts\jtag-scan.ps1`:

```text
=== jtagconfig ===
1) Microsoft Catapult (64) [USB-0]
  02E060DD   10AT115S(1|2)

OK: Arria 10 10AX115 detected (IDCODE 0x02E060DD).

=== device details ===
1) Microsoft Catapult (64) [USB-0]
  02E060DD   10AT115S(1|2)
```

`jtagconfig --output json --enum` (idcode 48259293 = 0x02E060DD):

```json
{
  "chain": [
    {
      "devices": [
        {
          "idcode": 48259293,
          "ir_len": 10,
          "name": "10AT115S(1|2)"
        }
      ],
      "hardware": "Microsoft Catapult (64) [USB-0]",
      "server_version": "Version 25.1.0 Build 129 03/26/2025 SC Pro Edition"
    }
  ],
  "return_code": 0
}
```

Direct MPSSE cross-check, bypassing Quartus' JTAG server API:

```text
TCK=500000 Hz divisor=59 raw=bb060740
IDCODE=0x02E060DD
OK: Arria 10 10AX115
```

`jtag_bitbang_idcode.py` was also tried but returned `FT_Open failed: status 3`; the
MPSSE path above is the working independent cross-check. The Quartus JTAG server was
left running; no configuration or flash operation was performed.

### 2.2 Board presence, FTDI, PCIe

```powershell
cd E:\Projects\MS-FPGA1768-Hardware-Lab
. .\scripts\env.ps1
.\scripts\board-status.ps1

Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'PCI\VEN_1172*' }
Get-PnpDeviceProperty -InstanceId 'PCI\VEN_1172&DEV_E003&SUBSYS_00000000&REV_00\4&2A43D483&0&0010'
Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'PCI\VEN_1414*' }
```

`scripts\board-status.ps1` (note: it only looks for `1414:*`, so it reports none even
though the card is present as `1172:E003`):

```text
=== PCIe devices (Microsoft 1414:*) ===
  none - FPGA unconfigured, card not seated, or no PCIe bitstream loaded

=== FTDI programmer ===
  OK  USB Serial Converter  USB\VID_0403&PID_6014\5&1CC0E58A&0&6

=== JTAG chain ===
  1) Microsoft Catapult (64) [USB-0]
    02E060DD   10AT115S(1|2)
```

`1172` query:

```text
Device: PCI\VEN_1172&DEV_E003&SUBSYS_00000000&REV_00\4&2A43D483&0&0010
  DEVPKEY_Device_LocationInfo = PCI bus 2, device 0, function 0
  DEVPKEY_Device_ProblemCode = 0
  DEVPKEY_Device_Parent = PCI\VEN_8086&DEV_2F04&SUBSYS_00008086&REV_02\3&11583659&0&10
  DEVPKEY_Device_UINumber = 6
  DEVPKEY_PciDevice_CurrentLinkSpeed = 3
  DEVPKEY_PciDevice_CurrentLinkWidth = 8
  DEVPKEY_PciDevice_MaxLinkSpeed = 3
  DEVPKEY_PciDevice_MaxLinkWidth = 8
  DEVPKEY_PciDevice_BarTypes = 65536
  DEVPKEY_PciDevice_CurrentPayloadSize = 1
  DEVPKEY_PciDevice_MaxReadRequestSize = 2
  DEVPKEY_Device_DriverVersion = 1.1.0.0
```

Interpretation of the numeric link fields: speed 3 = 8 GT/s (Gen3), width 8 = x8,
payload size 1 = 256 bytes, max read request size 2 = 512 bytes. This matches the lab
DMA design (`projects/07_dma`) and its measurement.

`1414` query: **none**. The lab README and
`lab-log/2026-11-19-flash-program.md` record that this card's configuration flash was
rewritten with `projects/05_ddr4` on 2026-11-19; the factory Microsoft `1414:B204`
image is gone. The card therefore boots as `1172:E003`, not `1414:*`. This is expected
for this board, not a failure to enumerate.

FTDI D2XX query (`FT_ListDevices`, `FT_OPEN_BY_SERIAL_NUMBER`):

```text
FT_ListDevices(NUMBER_ONLY) status=0 count=1
  serial[0] status=0 value=b''
  desc[0]   status=0 value=b'Single RS232-HS'
FTDI library version 3.2.33
```

The FT232H has **no serial string programmed**. The stable identifiers are the USB
instance `USB\VID_0403&PID_6014\5&1CC0E58A&0&6` and location `Port_#0006.Hub_#0003`.

### 2.3 Host facts

```powershell
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L3CacheSize
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,TotalPhysicalMemory
Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer,Product,Version
Get-CimInstance Win32_BIOS | Select-Object SMBIOSBIOSVersion,ReleaseDate
Get-CimInstance Win32_PhysicalMemory | Select-Object BankLabel,DeviceLocator,Capacity,Speed,ConfiguredClockSpeed,PartNumber
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,OSArchitecture
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,PNPDeviceID
nvidia-smi --query-gpu=name,memory.total,driver_version,pci.bus_id --format=csv
Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='E:'" | Select-Object Size,FreeSpace
Get-Command cmake,cl,python,git
cmake --version
cmd /c "call vcvars64.bat && cl"
```

Key raw output:

```text
Name                      : Intel(R) Core(TM) i7-5820K CPU @ 3.30GHz
NumberOfCores             : 6
NumberOfLogicalProcessors : 12
MaxClockSpeed             : 3301
L3CacheSize               : 15360

Manufacturer              : ASUS
Model                     : All Series
TotalPhysicalMemory       : 34266341376

Product                   : X99-E
Version                   : Rev 1.xx

SMBIOSBIOSVersion         : 1801
ReleaseDate               : 8/11/2017 2:00:00 AM

BankLabel DeviceLocator Capacity Speed ConfiguredClockSpeed Manufacturer PartNumber
NODE 1    DIMM_A1       8589934592 2133 2176 Kingston KHX2133C14/8G
NODE 1    DIMM_B1       8589934592 2133 2176 Kingston KHX2133C14/8G
NODE 1    DIMM_C1       8589934592 2133 2176 Kingston KHX2133C14/8G
NODE 1    DIMM_D1       8589934592 2133 2176 Kingston KHX2133C14/8G

DIMM count          : 4
Total physical RAM  : 34359738368 bytes = 32 GiB
Distinct speeds     : 2133
Distinct configured : 2176

Caption        : Microsoft Windows 10 Pro
Version        : 10.0.19045
BuildNumber    : 19045
OSArchitecture : 64-bit

Name          : NVIDIA GeForce RTX 3070
DriverVersion : 32.0.16.2114
PNPDeviceID   : PCI\VEN_10DE&DEV_2488&SUBSYS_404C1458&REV_A1\4&31024D2F&0&0018

name, memory.total [MiB], driver_version, pci.bus_id
NVIDIA GeForce RTX 3070, 8192 MiB, 621.14, 00000000:01:00.0

E: free = 1987.91 GiB / 3726.01 GiB
```

A final check after the config and report writes showed `E: free GiB = 1981.37`; free
space is dynamic and the exact figure should be re-read before a build.

`Win32_PhysicalMemoryArray` reports `MemoryDevices = 8`; four slots are populated
(A1/B1/C1/D1), so **all four channels are populated with one DIMM each**.

CPUID check (compiled and run locally with MSVC):

```text
CPUID max leaf: 15
leaf1: FMA=1 AVX=1 OSXSAVE=1
XCR0=0x7 (SSE=1 AVX=1 AVX512=0)
leaf7.0: AVX2=1 AVX512F=0 AVX512BW=0 AVX512VL=0 BMI2=1
```

Toolchain raw output:

```text
PowerShell 5.1.19041.6456
cmake version 4.1.2
MSVC: Microsoft (R) C/C++ Optimizing Compiler Version 19.33.31631 for x64
      Microsoft (R) Incremental Linker Version 14.33.31631.0
VS 2022 Community 17.6.3; MSVC toolsets 14.29.30133, 14.33.31629 (default), 14.36.32532
```

`cl.exe` is not on the default PATH; it is available after
`VC\Auxiliary\Build\vcvars64.bat`. The lab model-acquisition note records the
14.36.32532 toolset; it is installed, but the default `vcvars64.bat` selects 14.33.

## 3. Board facts from the lab docs

Rows marked **lab-measured** used an earlier lab bitstream (for example
`projects/05_ddr4`); they are evidence for the board state, not no-bitstream
measurements. Everything else in this table is a datasheet, BOM or silkscreen fact.

| Fact | Value | Source (file + section) | Status |
|---|---|---|---|
| FPGA part/class | `10AXF40GAA`, 10AX115 class, equivalent to `10AX115N4F40E3SG` (reported) | `docs/hardware/fpga.md` §"The part number puzzle" | verified (IDCODE + Quartus acceptance) |
| FPGA resources | 1,150,000 LEs, 427,200 ALMs, 2,713 M20K, 1,518 DSP, 48 transceivers, FBGA-1517 40 mm | `docs/hardware/fpga.md` §"Device resources (10AX115 class)" | documented |
| On-chip RAM | 8.4 MiB total (2,713 M20K = 6.8 MiB + 1.6 MiB MLAB); 1-2 MiB tile fit **deferred M3** | `docs/hardware/fpga.md` §"Device resources"; `configs/hardware/fpga1768.yaml` | documented / deferred M3 |
| DDR4 part | SK hynix `H5AN4G6NAFR-UHC`, 4 Gb, x16, DDR4-2400 17-17-17 | `docs/hardware/ddr4.md` §"Topology" | documented |
| DDR4 devices | 10 devices, U2-U6 (bottom) and U7-U11 (top), 5 per channel | `docs/hardware/ddr4.md` §"Topology" | documented |
| DDR4 per channel | 72-bit (64 data + 8 ECC); 2.5 GiB physical, 2.25 GiB reachable, 2 GiB data | `docs/hardware/ddr4.md` §"Capacity" | documented |
| DDR4 total | 2 channels: 5 GiB physical, 4.5 GiB reachable, 4 GiB data | `docs/hardware/ddr4.md` §"Capacity" | documented |
| DDR4 speed | DDR4-2133, 1066.667 MHz, 72-bit; 17.1 GB/s per channel, 34.1 GB/s both on 64 data bits | `docs/hardware/ddr4.md` §"Speed" | documented |
| DDR4 capacity test | 2304 MiB per channel, walking-one + PRBS-31, 0 errors, 18.2 GB/s per channel | `lab-log/2026-11-19-05-shell-ddr4.md` | lab-measured 2026-11-19 |
| PCIe edge | x16 physical edge; 2 independent x8 Gen3 endpoints (lanes 0-7 and 8-15); 1 x8 to Mellanox NIC via OCuLink | `docs/hardware/pcie.md` §"Overview"; `docs/hardware/overview.md` §"Interfaces" | documented |
| QSFP / retimer | 1 x QSFP+ (4 lanes, 40/50G) through TI `DS250DF810` U17 at I2C `0x22`; 644.53125 MHz reference Y5 | `docs/hardware/ethernet-qsfp.md` §"Topology" | documented; register access verified 2026-11-19; link untested |
| Power input | PCIe edge 12 V + 3.3 V; auxiliary 6-pin 12 V; ~75 W class | `docs/hardware/power.md` §"Inputs" | documented |
| Thermal | no fan: 130.2 degC die, power loss 78 s later; small fan: 47.7-49.0 degC steady | `docs/hardware/power.md` §"Safety"; `lab-log/2026-11-19-05-shell-ddr4.md` | lab-measured 2026-11-19 |
| Board PCB | `M1003380-005` | `docs/00-what-is-this-board.md` §"Names and numbers found on the hardware" | documented |
| Board serial / MAC | no unique serial or MAC in lab docs; U16 `M24128` EEPROM at I2C `0x51` not read | `docs/hardware/i2c.md` bus #2; `docs/hardware/mellanox-nic.md` | deferred (needs I2C design) |
| Config flash | Micron `N25Q00AA`, 1 Gb (128 MB), ASx4, `EPCQL1024`-compatible | `docs/hardware/fpga.md` §"Configuration scheme" | documented |
| Config flash state | programmed with `projects/05_ddr4` on 2026-11-19; `1172:E003`; Microsoft `1414:B204` image gone | `lab-log/2026-11-19-flash-program.md` | lab-measured 2026-11-19 |

## 4. Deferred measurements

These need a loaded design, a different host condition, or an I2C master. They are
recorded as deferred in the YAML files, not guessed.

| Item | Why deferred | Milestone | Gate |
|---|---|---|---|
| FPGA DDR sustained bandwidth for the FFN design | needs the M3 FFN bitstream and a DDR traffic generator; the existing 18.2 GB/s per channel is a `05_ddr4` lab number | **M3** | G4: >=28 GB/s sustained |
| On-chip RAM fit for a 1-2 MiB tile | needs the M3 fit report (`fit.summary`) | **M3** | G4 |
| Thermal behaviour at FFN load | needs die temperature and Quartus power during the M3 replay | **M3** | G4 |
| PCIe runtime link width for the TritFabric design | current lab shell is Gen3 x8; the deployment design needs a cold boot and a new enumeration check | **M4** | G5 |
| PCIe per-token ring latency | needs the M4 PCIe ring, pinned buffers and doorbell; G5 target <3 ms/step | **M4** | G5 |
| Board unique serial / MAC | needs an FPGA I2C master to read U16 `M24128` at `0x51`; not a G0 gate | M3 one-off | not a gate |
| QSFP link | requires a module/loopback and a design that drives the QSFP transceivers; outside the FFN path | not scheduled | not a gate |
| Host STREAM read / copy / triad | needs an idle-host M1 benchmark, 3 repetitions, median | **M1** | G1: >=40 GB/s |
| 4-query GEMV | needs the M1 host kernel | **M1** | G1: >=250 GMAC/s |

The existing lab `05_ddr4` result (18.2 GB/s per channel, 36.4 GB/s aggregate) is a
**lab reference**, not a TritFabric gate. The theoretical 64-bit data bandwidth is
34.1 GB/s; the 36.4 GB/s figure uses 576-bit user data, so it is not directly
comparable to the G4 target.

## 5. Remaining G0 items

The **hardware part of G0 is recorded**: IDCODE, chain layout, DDR capacity, PCIe edge
width and current link, and host DRAM channels are measured or explicitly deferred with
a milestone. G0 as a whole is not closed by this task:

1. **Model manifest.** `configs/models/bonsai25-27b-qsa.yaml` records the SHA256, size,
   tensor count, QSA indexer count and MTP head. The actual file is not downloaded or
   hash-verified here; `docs/research/model-acquisition.md` says no full model transfer
   was performed. This is a separate G0 item.
2. **Repo hygiene.** `.gitignore` covers `models/`, `runs/`, build products, bitstreams
   and large logs. A full large-file audit of the working tree was not performed.
3. **Not done by design.** No RTL, no `.sof` load, no `program.ps1`, no configuration
   flash read or write, no commit.

## 6. Discrepancies found in the lab docs

- `README.md` "Board at a glance" and `docs/hardware/overview.md` still say **9** DDR4
  devices. `docs/hardware/ddr4.md` §"Topology" says the BOM lists **10** (U2-U11) and
  that the earlier nine-device note was wrong. The YAML uses 10 / 5 per channel.
- The lab `AGENTS.md` hardware registry spells the FPGA `10AXF40AA`; the lid and the
  Quartus projects use `10AXF40GAA`. The YAML uses the lid marking.
- SMBIOS reports **2176 MT/s configured** for DIMMs rated 2133 MT/s. This is consistent
  with the lab's measured ~102 MHz BCLK / PCIe reference clock
  (`lab-log/2026-11-20-dma.md`), but the BIOS base clock was not checked here.
- `scripts/board-status.ps1` only searches for `1414:*`. On this card the correct
  presence check is `1172:E003`, because the flash now holds the lab shell.
