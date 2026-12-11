# TritFabric

### A 35B LLM. No GPU. 20+ tok/s on a $50 FPGA and a 2014 PC.

[![Watch the trailer: TritFabric, a 35B LLM at 20+ tok/s with no GPU, a $50 FPGA, ~25 W and a 2014 PC](docs/media/trailer-thumbnail.png)](https://youtu.be/EkcDacI6ET0)

▶ **[Watch the 2-minute trailer on YouTube](https://youtu.be/EkcDacI6ET0)**

| Speed (64K context) | Context | Accelerator price | Accelerator power | GPU |
|:---:|:---:|:---:|:---:|:---:|
| **20.87 tok/s** (30.35 with lossless speculation) | **128K** (full Q8 KV) | **$50**¹ | **~25 W**² | **none** |

**Accelerator price and power vs. the GPUs people buy for local AI**¹ ²

| Accelerator | Price (USD) | Power |
|---|---:|---:|
| **Microsoft FPGA 1768 (TritFabric)** | **$50** | **~25 W (est.)** |
| Tesla P40 24 GB | $285 | 250 W |
| RTX 2080 Ti 22 GB (modded) | $500 | 250 W |
| Instinct MI50 32 GB | $550 | 300 W |
| RTX 3090 24 GB | $1,600 | 350 W |
| RTX 5090 32 GB | $1,999 (launch MSRP) | 575 W |
| RTX 4090 24 GB | $3,250 | 450 W |

<sub>¹ Accelerator card only: CPU, RAM, motherboard, PSU and cooling are excluded on every side. Used prices are
approximate eBay sold medians, Dec 2026 (pcprice.watch, gpudojo.com, insiderllm.com, localaimaster.com,
runaihome.com); the RTX 5090 is shown at its launch MSRP, since used listings ask far more. FPGA 1768: typical
used-market price, Dec 2026. The GPUs are compared on price and power only; they were not benchmarked.
² Accelerator board power only; the CPU is excluded on every side. GPUs: manufacturer-rated board power (TGP / TDP).
FPGA 1768: ~25 W is an estimate (21–27 W; Quartus power analysis of this design: 27.2 W at an 85 °C junction), not a
wall measurement; the card is a 75 W-class PCIe board. In TritFabric the CPU also does part of the inference work.
The test PC also has a display GPU, which is not used for inference.</sub>

**A specialized heterogeneous LLM inference engine (custom C++20/Clang/AVX2/Xbyak host + Arria 10 FPGA 1768) for
ultra-long-context ternary MoE inference — without retraining or GPUs.**

> **Status: M0–M6 complete (2026-12-09).** One model on one deliberately cheap machine, measured end to end on silicon:
> `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary MoE) on a 2014 i7-5820K + 32 GB DDR4-2133 + a Microsoft
> FPGA 1768 (Arria 10 10AX115, `tf_shell.sof` @ 175 MHz), full Q8 KV, f32 GDN state, no GPU, no training.
> 64k decode **20.87 tok/s** (`B = 1`) / **30.35 tok/s** (`B = 4` lossless n-gram speculation), 128k decode
> **20.44 tok/s**, cold prefill **5.49 min** (32k) / **11.29 min** (64k) / **23.15 min** (128k); 128k retrieval +
> NoLiMa **5/6** (exact needles 4/4 at 5–95 % depth, NoLiMa 1/2) answered from a **1.68 GB** prefix snapshot restored
> in **0.78 s**, bit-identical to continuing directly. Final report:
> [`reports/m6-128k-and-hardening.md`](reports/m6-128k-and-hardening.md).

## Quick start: a local OpenAI-compatible server

`tritfabric_server` serves the model over the OpenAI chat-completions API (streaming, tool calls, four reasoning
efforts, prefix caching). Full reference: [`docs/server.md`](docs/server.md).

**Fastest route: the prebuilt package.** Download `TritFabric-<version>-win-x64.zip` from the
[latest release](https://github.com/flufy3d/TritFabric/releases/latest) (server + tools, no build toolchain needed),
unzip it, put the model GGUF from Hugging Face
([`Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE), 21.9 GiB)
in `C:\TritFabric\models\` and run `pwsh -File scripts\start_server.ps1` inside the unzipped folder. The weights are
not part of the release.

**From source you need:** Windows 10 x64, an AVX2 / FMA CPU (Haswell or newer), 32 GB of RAM, the toolchain of the
[Environment](#environment) table (VS 2022, LLVM `clang-cl`, CMake + Ninja), and the model GGUF
([`models/README.md`](models/README.md)) **on an SSD**:
`start_server.ps1` looks in `C:\TritFabric\models\` first (`-ModelDir` / `-Model` / `$env:TRITFABRIC_MODEL` change
that), then in `models\qwen4-ternary\`. From a hard disk the same server is 2.5x slower on new text and 4x slower on
new prompts ([FAQ](#faq)). The FPGA 1768 is optional: without it the same server runs on the host-only engine.

```powershell
# 1. start (builds tritfabric_server.exe on first use; uses the FPGA when the board and its DDR4 images are there)
pwsh -File scripts\start_server.ps1

# 2. talk to it
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{\"model\":\"aitherzeal-35b\",\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'

# 3. status / stop
pwsh -File scripts\start_server.ps1 -Status
pwsh -File scripts\start_server.ps1 -Stop
```

- **Base URL** `http://127.0.0.1:8080/v1`, model id `aitherzeal-35b`, no API key by default. To serve other machines:
  `-BindHost 0.0.0.0 -ApiKey <key>` (no TLS: use a reverse proxy outside a trusted LAN).
- **Reasoning effort** per request: `"reasoning_effort": "off" | "low" | "high" | "xhigh"` (default `high`), or a
  model-name suffix such as `aitherzeal-35b:off`.
- **Prefix cache:** a request only computes the part of its prompt that is not already cached: the live sequence,
  in-RAM checkpoints of the last prompts, and prefix snapshots on disk (`runs\server-cache`, default budget 8 GiB,
  least recently used snapshots are deleted first; `-CacheGb` changes it). A coding agent's ~10k-token system prompt
  is computed once (~1.8 min) and restored in ~0.1 s by every later session, also after a server restart.
- **Pictures:** with the model's vision projector next to the model file (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, 614 MB,
  [`models/README.md`](models/README.md)) requests may carry OpenAI `image_url` parts (`data:` URLs). A 640 × 384
  screenshot is 240 tokens and takes ~6 s before the answer starts, a 1280 × 800 one 1,000 tokens and ~25 s; later
  turns reuse it from the prefix cache. The projector is loaded by the first picture: a text-only session is
  unaffected. See [Image input](docs/server.md#image-input).
- **Measured through the API on the dev box** (FPGA backend, defaults, model on a SATA SSD): 16.4 tok/s on text seen
  for the first time at a 10k-token context (17.9 when repeated, ~21 at a short context), cold prefill 93.5 tok/s,
  11.9 GiB working set at a 64k context window. See [Performance and tuning](docs/server.md#performance-and-tuning).

**opencode** (2.3.2): add this to `~/.config/opencode/opencode.jsonc`, then pick `TritFabric (local)` with `/models`;
`ctrl+t` cycles the reasoning effort.

```jsonc
"providers": {
  "tritfabric": {
    "name": "TritFabric (local)",
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": { "baseURL": "http://127.0.0.1:8080/v1" },
    "models": {
      "aitherzeal-35b": {
        "name": "AitherZeal 35B (CPU + FPGA 1768)",
        "capabilities": {
          "tools": true, "input": ["text", "image"], "output": ["text"], "temperature": true,
          "reasoning": { "supported": true, "effort": ["off", "low", "high", "xhigh"] }
        },
        "compatibility": { "reasoningField": "reasoning_content" },
        "limit": { "context": 65536, "output": 8192 },
        "cost": { "input": 0, "output": 0 }
      }
    }
  }
}
```

## The machine and the model

- **Host:** Intel i7-5820K (Haswell-E, 2014, 6C/12T, AVX2/FMA/F16C/BMI2), 32 GB DDR4-2133 (4-channel, ~43 GB/s
  measured), Windows 10. **No GPU.**
- **Accelerator:** Microsoft FPGA 1768 / Catapult v3 (Arria 10 10AX115: 427K ALMs, 1,518 DSPs, 8.4 MiB on-chip
  SRAM), 4.50 GiB DDR4 (2 x 72-bit raw, ECC off, **36.47 GB/s** measured), PCIe Gen3 x8 (7.1 GB/s each way).
- **Model:** `AitherZeal-35B-v2-PTQ1_0-MoTE` (Qwen4-35B-A3B ternary MoE, 23.55 GB GGUF): 40 layers (30 Gated-DeltaNet +
  10 QSA sparse-attention), `d = 2048`, 256 routed experts (8 active, PTQ1_0 1.75 bpw, FWHT-512) + 1 shared expert,
  20B-row PLE n-gram table. Active weights **2.347 GB/token**.

## Measured results (live board, medians of >= 3 reps unless noted)

| Configuration | 64k decode `B=1` | 64k `B=4` spec | 128k decode `B=1` | 32k / 64k / 128k cold prefill | Long-context quality |
|---|---:|---:|---:|---:|---|
| `llama.cpp` oracle / baseline (`104431274`, 6 T) | 5.0 tok/s at 32k (64k not run) | — | — | 35.5 min (32k) | 32k RULER 7/7, NoLiMa 3/3 (G2b) |
| **M3 host-only engine** (C++20 / Xbyak, 12 T) | **15.30 tok/s** (FOR-32; G3 14.42) | — | **15.01 tok/s** (M6) | 9.05 (WP-3.3) / 19.7 (M3) min | bit-exact to the oracle (rel L2 = 0) |
| **M5 / M6 Host + FPGA 1768** (12 T) | **20.87 tok/s** | **30.35 tok/s** | **20.44 tok/s** | **5.49 / 11.29 / 23.15 min** | 32k **10/10** on silicon; 128k **5/6** |

Bytes per decoded token: 64k host 1,498.5 + FPGA DDR4 888.5 + PCIe 6.9 MB; 128k host 1,520.8 + FPGA DDR4 889.0 +
PCIe 6.9 MB (PCIe carries activations / partial sums only). Every 128k process stays <= 11.8 GiB of host RAM including
the mapped weights (budget 24 GiB; the full 128k Q8 KV store is 1.54 GiB). FPGA die <= 68.0 °C.

| Gate | Criterion | Verdict |
|---|---|---|
| G2b (M2b) | 32k retrieval quality, expert hotness, BF16 entropy | ✅ (multi-hop arithmetic waiver recorded) |
| G3 (M3) | 64k host-only `B=1` >= 9 tok/s, bit-exact, RAM <= 24 GB | ✅ 14.42 tok/s (now 15.30) |
| G4 (M4) | DDR4 >= 30 GB/s, golden vectors exact, timing closure | ✅ 36.47 GB/s, 78/78 rel L2(exact) = 0, 175 MHz |
| G5 (M5) | 64k decode >= 16, spec >= 28 tok/s, PCIe < 2 ms/step, quality | ✅ (20.87 / 30.35 / 1.42 ms / 10 of 10); ❌ cold prefill <= 3 / 6 min (5.49 / 11.29 min: host-only operator floor 2.89 / 5.97 min) |
| G6 (M6) | 128k quality + speed documented, snapshot, one-click reproduction | ✅ 128k decode 20.44 tok/s, prefill 23.15 min, quality 5/6 (pre-registered gate), 1.68 GB snapshot restored in 0.78 s and bit-identical to direct continuation, `verify_tritfabric.ps1 -Mode all` PASS |

## Why this design works

- The **host** keeps everything that is state or control: full Q8 KV (1.33 GiB K+V at 128k), f32 GDN state (60 MiB),
  QSA indexer + exact Top-K, compact `kv_rows` GQA-8 sparse FlashAttention, PLE lookups, its share of the trunk /
  `lm_head` rows, cold MoE experts. Xbyak JIT kernels reproduce the `llama.cpp` arithmetic bit for bit.
- The **FPGA** runs one descriptor-driven dual-format matrix core (ALM ternary `PTQ1_0` + FWHT-512, DSP `Q4_K` /
  `Q6_K` / BF16, `B = 1..64`) over weights resident in its DDR4: the rebalanced trunk / `lm_head` row split and
  5,860 hot routed experts for decode, a K-quant prefill map for long prompts (ADR 0007). Weights never cross PCIe
  per token.
- QSA keeps attention reads at ~2,048 selected tokens per layer, so 128k costs little more than 64k: only the
  indexer scoring and the exact Top-K grow with the context.

## Hard constraints

- **Inference only.** No training, distillation, pruning, or QAT.
- **No GPU dependency.** Deployment is strictly CPU + 1768.
- **Full Q8 KV retention.** No pure sliding window or irreversible eviction.
- **f32 GDN state.** No recurrent-state quantization.
- **Zero per-token weight streaming over PCIe.**
- **Quality & host gates before RTL.**

## Environment

| Component | Version / location |
|---|---|
| OS | Windows 10 Pro 19045 x64 |
| Host compiler | LLVM **23.1.7** `clang-cl` / `lld-link` / `llvm-profdata` (`C:\Program Files\LLVM\bin`), ThinLTO + PGO |
| MSVC environment | Visual Studio 2022 (vcvars64; headers / libs / Windows SDK) |
| Build | CMake >= 3.28 (presets v6) + Ninja (`E:\msys64\ucrt64\bin`) |
| JIT | Xbyak v7.46 (`third_party/xbyak`) |
| Python | 3.9 stdlib only (`.venv`), for the benchmark harnesses |
| Oracle / tokenizer pin | `flufy3d/llama.cpp` `feat/qsa-sparse-decode` @ `104431274` (`E:\Projects\llama.cpp\build-tf-qsa`) |
| FPGA toolchain | Quartus Prime Pro 25.1, Questa (simulation) |
| Board support | [`MS-FPGA1768-Hardware-Lab`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab): Lab KMDF PCIe driver 1.1, JTAG programming scripts |
| Model | `models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (23,550,832,512 B, SHA-256 `100ba4d5…c637`) |

## Build, program, reproduce

```powershell
# 1. host engine: release (ThinLTO) with the 0-warning gate, then CTest
pwsh -File scripts\verify_tritfabric.ps1 -Mode build
pwsh -File scripts\verify_tritfabric.ps1 -Mode test            # -TestSet full: every test (~50 min)

# 2. FPGA bitstream (only when the RTL changes; the released one is fpga/shell/output_files/tf_shell.sof,
#    SHA-256 BBB61CDD...17EB4F, 175 MHz)
pwsh -File fpga\shell\gen_qsys.ps1; pwsh -File fpga\shell\build.ps1   # Quartus Prime Pro 25.1 (Platform Designer, then syn/fit/sta/asm, ~3.3 h)
# program it over JTAG (volatile; operator step, ~8.5 min, lost on power cycle) with the Hardware Lab:
#   E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\program.ps1 -Sof <repo>\fpga\shell\output_files\tf_shell.sof
#   then let the host re-enumerate PCI 1172:E003 (Lab docs: PCIe hot update); TritFabric scripts never program or flash
# or write it to the board's configuration flash once, so that the card boots it at power-up: see
#   "After a reboot the server starts host-only" in the FAQ

# 3. pre-packed DDR4 images of the rebalanced decode map (once per model / split)
host\build\release\fpga_pack_weights.exe --out-dir runs\fpga-images-rebal --bf16-raw --hc-down-fpga-frac 0.28 `
    --hc-up-fpga-frac 0.25 --q4k-fpga-frac 0.38 --q6k-fpga-frac 0.47 --lm-fpga-frac 0.45 --bf16-fpga-frac 0.20 --f32-fpga-frac 0.65

# 4. one-click verification on the live board: Gate G4 re-check, 64k + 128k decode, 32k ADR 0007 prefill
pwsh -File scripts\verify_tritfabric.ps1 -Mode all -Preset pgo-use

# 5. M6 128k campaign (prompts, warm-up, prefill + snapshot, restores, 6 answers, report)
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py all
```

## Repository map

| Path | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Dataflow, 4.5 GiB DDR map, C++20/Xbyak host & FPGA matrix core |
| [`docs/server.md`](docs/server.md) | `tritfabric_server`: OpenAI-compatible API, reasoning efforts, image input, prefix cache, opencode setup, tuning |
| [`docs/decisions/`](docs/decisions/) | Active ADRs (`0006`, `0007`) |
| [`reports/`](reports/) | Measured reports, M2b → M7 |
| [`host/`](host/) | Standalone C++20/Clang/AVX2/Xbyak engine, vision tower, FPGA 1768 runtime, CLI, OpenAI-compatible server, tests |
| [`fpga/`](fpga/) | Arria 10 dual-format matrix core RTL, flat PCIe + DDR4 shell, Quartus project, Questa sims |
| [`benchmarks/`](benchmarks/) | Quality harnesses (32k G2b / G5, 128k M6) and micro-benchmarks |
| [`scripts/`](scripts/) | `start_server.ps1` (one-click server), `verify_tritfabric.ps1` (one-click verification) and helpers |
| [`configs/`](configs/) | Model and hardware manifests |
| `models/`, `runs/` | Local weights and outputs (git-ignored) |

## FAQ

**Do I need the FPGA?**
No. `start_server.ps1` falls back to the host-only engine when the board is not there (`-Backend host` forces it).
Host-only was measured at 15.30 tok/s (64k decode); the FPGA adds about a third on decode (20.87 tok/s) and cuts cold
prefill time by about 40 % (32k: 9.05 -> 5.49 min).

**Is this a 1-bit model? How good is it?**
It is ternary, and only in part: the 256 routed experts are `PTQ1_0` at 1.75 bits per weight, while attention,
DeltaNet, the shared expert, the router, PLE and `lm_head` keep their `Q4_K` / `Q6_K` / BF16 / F32 tensors, and the KV
cache is Q8. The quantization is Aitherium's work, not ours (`AitherZeal-35B-v2-PTQ1_0-MoTE`); their published
numbers are a KL(teacher || student) of 0.306 nats after QAT against their BF16 SFT teacher. What TritFabric adds on top
of the quant was measured to be nothing: the host engine is bit-exact to `llama.cpp` on the same GGUF, the FPGA path
changes NLL by +0.001 (confidence interval spans 0), Q8 KV vs F16 KV by +0.0015 +- 0.0026, and QSA sparse attention
vs forced dense attention by +0.004 +- 0.002 (QSA is the model's native attention, not our shortcut). Long-context
retrieval on the board: 10 / 10 at 32k, 5 / 6 at 128k (4 / 4 exact needles, NoLiMa 1 / 2). The engine is a speed
result; whether a ternary 35B fits your task is a model question.

**What is the card called, and what does it cost?**
It goes by several names, which makes searching painful: Microsoft **FPGA 1768**, also sold as "50G Accelerator
Card" (model `MSIP-REM-MSK-1768`); internal codename Catapult v3 "Longs Peak"; PCB marking `M1003380-005`. The FPGA is
an Altera Arria 10 marked `10AXF40GAA` (a 10AX115-class part), which is why listings say "Arria 10". Buy the PCIe card
(Longs Peak), not its OCP mezzanine sibling (Dragontails Peak). The $50 in the table is a typical used price in
Dec 2026; listings vary a lot by seller and region, and some eBay listings ask around $250. Either way it is the price
of the card alone, as are the GPU prices next to it. Photos and identification:
[Hardware Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab).

**Do I need a Quartus license?**
To use the card, no. The repository ships the prebuilt `tf_shell.sof` (compiled with a full license, not
time-limited); the free stand-alone Quartus Prime Pro Programmer loads it, and so does writing it to the configuration
flash (below). To rebuild the RTL, yes: Arria 10 needs Quartus Prime Pro with a paid license (the free tier covers
Cyclone 10 GX, Agilex 3 and Agilex 5 E-Series only); Quartus Pro's 30-day evaluation mode is enough to try a build.

**Where does the JTAG cable go? I do not want to fry the board.**
Into the card's own USB-B port. The card carries an FT232H USB-JTAG programmer, so no external programmer or header
wiring is needed; Quartus sees it after a one-off plugin install
([Hardware Lab: on-board USB-Blaster](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab/blob/main/docs/toolchain/onboard-usb-blaster.md)).
The QSFP+ port is not used by `tf_shell`: bitstreams load over JTAG or from the configuration flash, never over the
network port.

**Can I stack cards? Will 4 cards give 80 tok/s?**
No. One card adds about a third on decode (15.30 -> 20.87 tok/s); it does not bring 20 tok/s by itself. Decode is
bound by memory bandwidth: each token reads ~1.5 GB of weights from host DDR4 and ~0.9 GB from the card's DDR4. A
second card would add another 4.5 GiB of DDR4 with its own ~36 GB/s and could take more of the trunk and more experts
off the host, but the host still owns the KV cache, attention and the PLE n-gram lookups, so the gain would flatten
fast. Today the engine and the DDR4 map assume exactly one card; multi-card is not built.

**Would a newer CPU be faster?**
Not measured, but very likely: host decode reads ~1.5 GB per token, and its large matrix-vector products already run
at 93 – 97 % of the i7-5820K's ~43 GB/s DRAM bandwidth, so memory bandwidth (channels x speed) matters more than core count. The JIT kernels need AVX2 / FMA
(Haswell or newer).

**Why not just run `llama.cpp` on the CPU?**
At short context a plain CPU run is respectable. The gap opens with long context: on the same i7-5820K the `llama.cpp`
baseline does 5.0 tok/s at 32k, TritFabric 15.30 tok/s host-only at 64k and 20.87 with the FPGA, and 128k costs
almost the same as 64k (QSA reads ~2,048 selected tokens per layer). Cold prefill of 32k: 35.5 min vs 5.49 min.

**What is the FPGA's on-chip memory used for?**
The weights live in the card's DDR4; the M20K blocks (637 of 2,713 used) hold the double-buffered weight streams from
both DDR4 channels, the activation banks for `B = 1..64` tokens, the result path and the PCIe shell FIFOs. Details:
[`docs/architecture.md`](docs/architecture.md), fit report [`reports/m4-wp22-rtl-fit.md`](reports/m4-wp22-rtl-fit.md).

**The FPGA 1768 runs hot on my desk. Is that normal?**
The card is passively cooled and was built for server-chassis airflow; in a desktop case it has to get its own fan.
We run it with the 40 mm fan shroud from the Hardware Lab, which is open source and printable:
[`MS-FPGA1768-Hardware-Lab/hardware/cooling`](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab/tree/main/hardware/cooling)
(FreeCAD source, STEP, STL, fitting notes). On our card, cooled that way, the die stayed at or below 68.0 °C through
the 128k campaign and at 55 – 63 °C under the server. Watch it yourself: `GET /stats` reports `fpga_die_temp_c` and every request line
in the server log ends with the die temperature. Do not run long prefills on a card without airflow.

**The server answers, but far below ~21 tok/s. Why?**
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

**The first request of a coding agent takes two minutes, later ones are instant. Why?**
The agent's system prompt and tool definitions (~10k tokens for opencode) are computed once, at ~95 tok/s, and saved
as a prefix snapshot; later sessions restore it in ~0.1 s, also after a server restart. The same happens once per
reasoning effort, because the effort is written at the very start of the prompt. See
[Prefix cache](docs/server.md#prefix-cache-what-is-not-recomputed).

**How large does the cache get?**
`runs\server-cache` is capped at 8 GiB by default (`-CacheGb`); a 10k-token snapshot is 193 MB. When a save goes over
the cap the least recently used snapshots are deleted. Deleting the directory is always safe.

**After a reboot the server starts host-only.**
A bitstream loaded over JTAG is volatile: after a power cycle the card boots whatever its configuration flash holds.
If that is not `tf_shell`, either program `tf_shell.sof` again with the Hardware Lab scripts (step 2 of
[Build, program, reproduce](#build-program-reproduce)), warm-reboot and `-Restart` the server, or write the bitstream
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

**The model called a tool with a missing argument / repeated itself.**
That is the model, not the transport: `--dump-dir <dir>` writes every request and the raw generated text, and the
tool calls we checked were parsed exactly as generated. Agents normally recover on the next turn (the tool error goes
back to the model). One slip the model makes in long write / edit calls, opening the second parameter with a bare
`<content>` instead of `<parameter=content>`, is recovered by the server's parser. A lower reasoning effort makes slips more likely; `high` is the default for a reason.

**Can it run another model, or on Linux?**
No. Engine, RTL and DDR4 map are specialized end to end for this one GGUF (ADR 0006), and the host side is Win32
(thread pool, memory mapping, FPGA driver, server sockets).

## Acknowledgements

- **The Qwen team** (Alibaba Cloud) for the base model, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  ([QwenLM on GitHub](https://github.com/QwenLM)), released under Apache-2.0.
- **Aitherium** for the ternary quantization this project is built around: `AitherZeal-35B-v2-PTQ1_0-MoTE`, published
  in [Aitherium/aitherkvcache](https://github.com/Aitherium/aitherkvcache)
  ([release `aitherzeal-35b-v2-ptq1-mote`](https://github.com/Aitherium/aitherkvcache/releases/tag/aitherzeal-35b-v2-ptq1-mote)).
- **[MS-FPGA1768-Hardware-Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab)**, our own open board-support
  project for the Microsoft FPGA 1768: pinout and bring-up notes, the KMDF PCIe driver, JTAG programming scripts and
  the cooling shroud that this engine depends on.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (our pinned fork:
  [flufy3d/llama.cpp](https://github.com/flufy3d/llama.cpp)) as the numerical oracle every host kernel is checked
  against, and [Xbyak](https://github.com/herumi/xbyak) for the JIT assembler.

## License

Original TritFabric code and docs are MIT-licensed (see [`LICENSE`](LICENSE)).
Qwen4-35B-A3B base model is Apache-2.0. Third-party licenses remain with their
upstream projects (see [`third_party/README.md`](third_party/README.md)).
