# TritFabric FAQ

Questions people asked about the project, the FPGA 1768 card and the server. Start with the
[README](../README.md) for the overview and [`server.md`](server.md) for the server reference.

## The model and the speed

### Do I need the FPGA?

No. `start_server.ps1` falls back to the host-only engine when the board is not there (`-Backend host` forces it).
Host-only was measured at 15.30 tok/s (64k decode); the FPGA adds about a third on decode (20.87 tok/s) and cuts cold
prefill time by about 40 % (32k: 9.05 -> 5.49 min).

### Is this a 1-bit model? How good is it?

It is ternary, and only in part: the 256 routed experts are `PTQ1_0` at 1.75 bits per weight, while attention,
DeltaNet, the shared expert, the router, PLE and `lm_head` keep their `Q4_K` / `Q6_K` / BF16 / F32 tensors, and the KV
cache is Q8. The quantization is Aitherium's work, not ours (`AitherZeal-35B-v2-PTQ1_0-MoTE`); their published
numbers are a KL(teacher || student) of 0.306 nats after QAT against their BF16 SFT teacher. What TritFabric adds on top
of the quant was measured to be nothing: the host engine is bit-exact to `llama.cpp` on the same GGUF, the FPGA path
changes NLL by +0.001 (confidence interval spans 0), Q8 KV vs F16 KV by +0.0015 +- 0.0026, and QSA sparse attention
vs forced dense attention by +0.004 +- 0.002 (QSA is the model's native attention, not our shortcut). Long-context
retrieval on the board: 10 / 10 at 32k, 5 / 6 at 128k (4 / 4 exact needles, NoLiMa 1 / 2). The engine is a speed
result; whether a ternary 35B fits your task is a model question.

On standard benchmarks the ternary model is clearly weaker than its base model at 4 bits, and the loss is the model's:
the same GGUF scores the same on the `llama.cpp` oracle, while 3.9 % of its responses end in a loop
([full report](../reports/quality-benchmarks.md): methods, intervals, limitations):

| Effort `high`, default sampling | BFCL tool calls (280) | HumanEval+ (164) | IFEval (120) | GSM8K (100) | MMLU-Pro (112) |
|---|---:|---:|---:|---:|---:|
| Ternary model on TritFabric | 80.0 % | 54.9 % | 66.7 % | 88.0 % | 60.7 % |
| Base `Qwen4-35B-A3B` `Q4_K_M` (32.9 GB) | 85.4 % | 88.4 % | 83.3 % | 98.0 % | 91.1 % |

### Can I stack cards? Will 4 cards give 80 tok/s?

No. One card adds about a third on decode (15.30 -> 20.87 tok/s); it does not bring 20 tok/s by itself. Decode is
bound by memory bandwidth: each token reads ~1.5 GB of weights from host DDR4 and ~0.9 GB from the card's DDR4. A
second card would add another 4.5 GiB of DDR4 with its own ~36 GB/s and could take more of the trunk and more experts
off the host, but the host still owns the KV cache, attention and the PLE n-gram lookups, so the gain would flatten
fast. Today the engine and the DDR4 map assume exactly one card; multi-card is not built.

### Would a newer CPU be faster?

Not measured, but very likely: host decode reads ~1.5 GB per token, and its large matrix-vector products already run
at 93 – 97 % of the i7-5820K's ~43 GB/s DRAM bandwidth, so memory bandwidth (channels x speed) matters more than core count. The JIT kernels need AVX2 / FMA
(Haswell or newer).

### Why not just run `llama.cpp` on the CPU?

At short context a plain CPU run is respectable. The gap opens with long context: on the same i7-5820K the `llama.cpp`
baseline does 5.0 tok/s at 32k, TritFabric 15.30 tok/s host-only at 64k and 20.87 with the FPGA, and 128k costs
almost the same as 64k (QSA reads ~2,048 selected tokens per layer). Cold prefill of 32k: 35.5 min vs 5.49 min.

### Can it run another model, or on Linux?

No. Engine, RTL and DDR4 map are specialized end to end for this one GGUF (ADR 0006), and the host side is Win32
(thread pool, memory mapping, FPGA driver, server sockets).

## The FPGA 1768 card

### What is the card called, and what does it cost?

It goes by several names, which makes searching painful: Microsoft **FPGA 1768**, also sold as "50G Accelerator
Card" (model `MSIP-REM-MSK-1768`); internal codename Catapult v3 "Longs Peak"; PCB marking `M1003380-005`. The FPGA is
an Altera Arria 10 marked `10AXF40GAA` (a 10AX115-class part), which is why listings say "Arria 10". Buy the PCIe card
(Longs Peak), not its OCP mezzanine sibling (Dragontails Peak). The $50 in the table is a typical used price in
Dec 2026 for the card alone, as are the GPU prices next to it; used prices move, so check current listings. Photos and identification:
[Hardware Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab).

### Do I need a Quartus license?

To use the card, no. The repository ships the prebuilt `tf_shell.sof` (compiled with a full license, not
time-limited); the free stand-alone Quartus Prime Pro Programmer loads it, and so does writing it to the configuration
flash (below). To rebuild the RTL, yes: Arria 10 needs Quartus Prime Pro with a paid license (the free tier covers
Cyclone 10 GX, Agilex 3 and Agilex 5 E-Series only); Quartus Pro's 30-day evaluation mode is enough to try a build.

### Where does the JTAG cable go? I do not want to fry the board.

Into the card's own USB-B port. The card carries an FT232H USB-JTAG programmer, so no external programmer or header
wiring is needed; Quartus sees it after a one-off plugin install
([Hardware Lab: on-board USB-Blaster](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab/blob/main/docs/toolchain/onboard-usb-blaster.md)).
The QSFP+ port is not used by `tf_shell`: bitstreams load over JTAG or from the configuration flash, never over the
network port.

### The FPGA 1768 runs hot on my desk. Is that normal?

The card is passively cooled and was built for server-chassis airflow; in a desktop case it has to get its own fan.
We run it with the 40 mm fan shroud from the Hardware Lab, which is open source and printable:
[`MS-FPGA1768-Hardware-Lab/hardware/cooling`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab/tree/main/hardware/cooling)
(FreeCAD source, STEP, STL, fitting notes). On our card, cooled that way, the die stayed at or below 68.0 °C through
the 128k campaign and at 55 – 63 °C under the server. Watch it yourself: `GET /stats` reports `fpga_die_temp_c` and every request line
in the server log ends with the die temperature. Do not run long prefills on a card without airflow.

### After a reboot the server starts host-only.

A bitstream loaded over JTAG is volatile: after a power cycle the card boots whatever its configuration flash holds.
If that is not `tf_shell`, either program `tf_shell.sof` again with the Hardware Lab scripts (step 2 of
[Build, program, reproduce](../README.md#build-program-reproduce)), warm-reboot and `-Restart` the server, or write the bitstream
to the flash once, so that the card boots it by itself:

```powershell
# Quartus Prime Pro shell (Hardware Lab: . .\scripts\env.ps1). Stop the server first.
quartus_cpf -c -d EPCQL1024 -s 10AXF40AA -m ASx4 fpga\shell\output_files\tf_shell.sof tf_shell.jic
quartus_pgm -m jtag -o "p;<Hardware Lab>\firmware\prebuilt\Catapult_v3_sfl.sof"   # serial flash loader (volatile)
quartus_pgm -m jtag -o "p;tf_shell.jic"                                           # erase + program the flash
quartus_pgm -m jtag -o "v;tf_shell.jic"                                           # CRC verification
```

**This replaces what the flash holds.** On a card that still has its factory Microsoft image, that image cannot be
restored afterwards: read the Hardware Lab's
[build-and-program notes](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab/blob/main/docs/toolchain/build-and-program.md)
first. After the write the FPGA runs the loader, not the shell: power-cycle the machine, or load `tf_shell.sof` over
JTAG once more and warm-reboot. On the reference card the flash was written on 2026-12-10 (loader 8 min 10 s, erase +
program 8 min 13 s, CRC verification passed; `tf_shell.jic` is 134,217,969 bytes, SHA-256 `A2C61B4F...9BCDDB`). After
a full power-off the card came up from flash by itself: Windows enumerated `1172:E003` at Gen3 x8 during boot with no
JTAG operation, `start_server.ps1` picked the FPGA backend, Gate G4 passed (78 / 78 golden vectors exact, DDR4 read
36.47 GB/s, both channels calibrated) and 40 seeded answers matched the run made before the write text for text. If a
card does not come up from flash, JTAG still works: load the `.sof` as before.

### What is the FPGA's on-chip memory used for?

The weights live in the card's DDR4; the M20K blocks (637 of 2,713 used) hold the double-buffered weight streams from
both DDR4 channels, the activation banks for `B = 1..64` tokens, the result path and the PCIe shell FIFOs. Details:
[`architecture.md`](architecture.md), fit report [`m4-wp22-rtl-fit.md`](../reports/m4-wp22-rtl-fit.md).

## Running the server

### The server answers, but far below ~21 tok/s. Why?

We hit every one of these while bringing the server up; the request line in `runs\server\server-*.log` names the
three most expensive engine buckets and tells them apart.

| Symptom | Cause | Fix |
|---|---|---|
| ~5 tok/s, every bucket inflated | 12 decode threads at normal priority: another busy process preempts a spinning pool thread and every parallel phase waits for it | the defaults: `-Threads 6 -Priority high` (20.7 – 21.0 tok/s; 12 threads only with high priority) |
| ~3 tok/s, `ple` ~260 ms/step | cold file cache: each token reads 16 rows of the 13.1 GiB PLE table at random offsets, 16 disk seeks on an HDD | wait for `PLE n-gram table: ... read into the file cache` in the log (~1 min after start); do not pass `--no-warm-ple` |
| 6 – 10 tok/s on new text and new prompts at ~23 tok/s, `ple` 40 – 90 ms/step | the GGUF is on a hard disk: 32 GB cannot keep the whole PLE table cached next to other applications, so n-grams not touched recently are disk seeks | **put the GGUF on an SSD** (`C:\TritFabric\models\` is picked up automatically; the script prints a note when the model is on an HDD). Same request, same tokens: decode 6.47 -> 11.96 tok/s right after the move and 16 – 18 tok/s in steady state, cold prefill of 11k tokens 491.8 s -> 122.2 s |
| first long prompt stalls for minutes, process at 0 % CPU | hot weights read through page faults (7 MB/s from an HDD) | the defaults read and pin them at startup; do not pass `--no-prefault` / `--no-lock-weights` |
| prompts are processed at ~13 tok/s instead of ~95 | the FPGA stayed on its decode map during prefill | `start_server.ps1` passes `--fpga-prefill auto`; do the same when starting `tritfabric_server.exe` by hand |
| prompts at ~38 tok/s | 6 prefill threads | the default `-PrefillThreads 12` |

### The first request of a coding agent takes two minutes, later ones are instant. Why?

The agent's system prompt and tool definitions (~10k tokens for opencode) are computed once, at ~95 tok/s, and saved
as a prefix snapshot; later sessions restore it in ~0.1 s, also after a server restart. The same happens once per
reasoning effort, because the effort is written at the very start of the prompt. See
[Prefix cache](server.md#prefix-cache-what-is-not-recomputed).

### How large does the cache get?

`runs\server-cache` is capped at 8 GiB by default (`-CacheGb`); a 10k-token snapshot is 193 MB. When a save goes over
the cap the least recently used snapshots are deleted. Deleting the directory is always safe.

### The model called a tool with a missing argument / repeated itself.

That is the model, not the transport: `--dump-dir <dir>` writes every request and the raw generated text, and the
tool calls we checked were parsed exactly as generated. Agents normally recover on the next turn (the tool error goes
back to the model). One slip the model makes in long write / edit calls, opening the second parameter with a bare
`<content>` instead of `<parameter=content>`, is recovered by the server's parser. A lower reasoning effort makes slips more likely; `high` is the default for a reason.
