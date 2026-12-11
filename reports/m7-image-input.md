# M7 — Image input: the model's vision tower on the host, bit-exact, at no cost to text

> Status: measured 2026-12-11 on the dev box (i7-5820K 6C/12T, 32 GiB DDR4-2133, Windows 10 19045; Microsoft 1768 /
> Arria 10 with `tf_shell.sof` @ 175 MHz from the configuration flash; **0 RTL / 0 ABI 1.0 / 0 DDR4-map changes**).
> Host code: `b78fe73` + the uncommitted changes of §2. Toolchain: clang-cl / lld-link 23.1.7, ThinLTO; server timings
> are the `pgo-use` build with the **unchanged** M6 profile (§5), 6 decode / 12 prefill threads, HIGH priority. Model
> `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` on a SATA SSD; projector `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (614,194,208 B,
> SHA-256 `a9a7a9f7…c491`) unless noted. Oracle: `flufy3d/llama.cpp` @ `104431274` (`build-tf-qsa`, `mtmd` on the CPU
> backend, flash attention on). The pm2 `node` service ran throughout (~2.3 cores, not stopped). Raw logs:
> `runs/vision/`, `runs/oracle/vision_*`, `runs/server/server-20261211-*.log` (git-ignored).

## 0. Result

| Item | Target | Measured | Verdict |
|---|---|---|---|
| Vision tower == oracle `mtmd` (decoded pixels → embeddings) | bit-exact | 3 cases (PNG / JPEG, Q8_0 / F16 projector, with and without resize): **embeddings bit-identical**, and **55 intermediate tensors per case bit-identical** (patch conv, position embeddings, layers 0 and 13 op by op, every layer output); independent of the thread count (6 / 12) | **PASS** |
| Trunk with image cells == oracle | bit-exact | text batch after the picture and first decode step: **every dumped tensor rel L2 = 0** (834 – 1,249 per case), logits argmax and top-32 equal; **greedy tokens 3 / 3, 16 / 16, 16 / 16**; image batch itself: 0 on every tensor that feeds state (the last layer's FFN outputs of a batch without output rows differ by ≤ 7e-7 and are never read, §3) | **PASS** |
| Text path numerics | unchanged | `layer_oracle_short` still rel L2 = 0, greedy 64 / 64; chat-template goldens (12 text cases) unchanged | **PASS** |
| Text path speed | unchanged | A/B of the two `pgo-use` builds, host-only decode at 8k context, 6 interleaved pairs of 3 × 48 steps: **76.6 ms/tok before, 76.5 ms/tok after** (medians; run-to-run spread 75.2 – 80.0) | **PASS** |
| Text-only footprint | nothing loaded | no projector mapped, no thread, no buffer until the first picture; the PGO profile of the text path still matches (0 `-Wprofile-instr-out-of-date`) | **PASS** |
| Vision tower time (12 threads, HIGH, 3-rep median) | documented | **2.52 s** for 240 tokens (640 × 384), **14.24 s** for 1,000 tokens (1280 × 800); F16 projector 2.83 s / 15.87 s | recorded |
| Trunk prefill of the picture's tokens, live FPGA (3-rep median) | documented | 289 tokens in **3.24 s** (89 tok/s), 1,056 tokens in **10.80 s** (98 tok/s) | recorded |
| Time to first answer token, new picture | documented | **6.0 s** (240 tokens), **25.1 s** (1,000 tokens) | recorded |
| Decode after a picture, live FPGA (3-rep median, 64 tokens) | as text | **20.20 tok/s** at a 289-token context, **17.78 tok/s** at 1,056 | recorded |
| Follow-up turn (picture in the live prefix) | no recompute | 22 new tokens in **0.52 s**, `0 images computed`; after a restart the conversation and its pictures come back from the disk snapshot (524 tokens with two pictures in 33 ms) | **PASS** |
| Host RAM / FPGA | budget 24 GiB / < 75 °C | peak working set **11.9 GiB** (12,141 MiB) at a 64k context window after the image runs of §4, 12.2 GiB (12,536 MiB) in a session that also prefilled a 10k-token agent prompt with a picture (text-only figure of `docs/server.md`: 11.9 GiB; the projector's 614 MB are file-backed pages the OS trims first); FPGA DDR4 image and bytes per decoded token unchanged (same 4.50 GiB map, same per-token weights); die ≤ **61.9 °C** during the image runs | **PASS** |
| Reading quality (ternary trunk, effort off, greedy) | works | test picture: exit code, file and line, three shapes and colours all correct; a 1280 × 800 screenshot of 40 lines of C++: function at a given line number, its return value and the next function all correct; through opencode 2.3.2 (`opencode run -f`): correct | recorded |
| Builds / tests | 0 warnings, tests green | `release` and `pgo-use`: 0 warnings; `vision_unit`, `vision_tower_*` ×3, `vision_trunk_*` ×3, `server_chat` (315 checks), `layer_oracle_short`, `qsa_kernels`, `toolchain_smoke` pass | **PASS** |
| Constraints | | inference only; no GPU; full Q8 KV, f32 GDN state; PCIe carries hidden / partial tensors only; default numerics bit-exact | **PASS** |

## 1. Why it was missing, and what the model needs

`AitherZeal-35B-v2` is an image-text-to-text model whose vision half ships as a separate GGUF (`clip.projector_type =
qwen3vl_merger`): a 27-layer ViT (D = 1152, 16 heads of 72, FFN 4304, patch 16, 48 × 48 learned position embeddings,
2-D RoPE) and a 2 × 2 patch merger (4608 → 4608 → 2048), 0.45 B parameters. TritFabric had none of it: the server
refused image parts, the engine could only read token ids, and its rotary positions were text-only.

A picture is resized to a multiple of 32 px per side and becomes one embedding row per 32 × 32 pixels. In the trunk
those rows are ordinary sequence cells with three differences, all taken from llama.cpp's embedding batch for an M-RoPE
model: the input is the tower's row instead of a `token_embd` row; the n-gram PLE lookup sees the image token
(`<|image_pad|>` = 248056) for them; and all cells of a picture share one sequence position, with their row and column
on the height / width sections of the interleaved M-RoPE, the picture taking `max(nx, ny)` positions.

## 2. What was built

| Area | Files | Change |
|---|---|---|
| Vision tower | `host/include/tritfabric/vision.hpp`, `vision_kernels.hpp`, `host/src/vision/{image_io,vision_kernels,vision_tower}.cpp` | library `tritfabric_vision`: `stb_image` decode, Pillow fixed-point bicubic resize, `VisionTower` (mmap loader, `geometry`, `encode`), and the tower's operators with the oracle's arithmetic (Q8_0 × Q8_0 and F16 × F32 tinyBLAS products, F16 im2col conv, layer norm, F16-table GELU, vision RoPE, tiled flash attention with F16 K / V) |
| Third party | `third_party/stb/stb_image.h` | v2.34, the copy the oracle uses |
| Engine | `host/include/tritfabric/{engine,state_cache,kernels}.hpp`, `host/src/{engine,state_cache}.cpp`, `host/src/kernels/norm_rope_hc.cpp` | `Qwen4Engine::forward_image`; `StateCache::ImageSpan` / `pos_of` / `sequence_keys`, an optional TFSS section for the spans, digest and rewind aware of them; `rope_cache_init3` (three position sections). The hot functions keep their control flow: new branches live in new functions (`image_embd_rows`, `image_ple_rows`, `rope_at`, `drop_images_from`, `adopt_images`, …) |
| Server | `host/src/server/vision_service.{hpp,cpp}`, `chat_template.{hpp,cpp}`, `prefix_cache.{hpp,cpp}`, `server_main.cpp` | `--mmproj`, `--image-max-tokens` (1024), `--image-min-tokens` (16), `--image-cache-mb` (128); `image_url` parts (`data:` URLs) in `user` / `tool` messages; a picture's cells appear in the prompt as keys derived from a hash of its bytes, so the three prefix-cache layers work on prompts with pictures unchanged; the tower runs only when the prefill has to compute a picture, on the engine's pool; `/v1/models` `input_modalities`, `/stats` `images`, `timings.image_*` |
| Scripts | `scripts/start_server.ps1` | `-Mmproj auto|off|PATH` (auto: the projector next to the model), `-ImageMaxTokens` |
| Oracle tooling | `host/tools/oracle_dumper.cpp` | `--mmproj --image [--image-max-tokens N] [--vit-dump]`: runs the prompt through `mtmd` (text / image / text), dumps the embeddings, the tower's named intermediates and the trunk's tensors of the image batch |
| Tests | `host/tests/test_vision.cpp`, `test_layer_oracle.cpp`, `test_server_chat.cpp`, `host/tests/data/vision_*`, `host/tools/gen_vision_test_image.py`, `gen_chat_template_cases.py` | see §3 |
| Docs | `docs/server.md` (Image input), `docs/architecture.md`, `README.md`, `models/README.md`, `host/README.md`, `tests/README.md`, `scripts/README.md`, `third_party/README.md`, `AGENTS.md` | |

## 3. Numerics

**Oracle cases** (`runs/oracle/vision_*`, prompt `tests/data/vision_prompt.txt`: system line, user turn with the picture
and "What is the exit code shown in this screenshot?", effort off):

| Case | Picture → tokens | Projector | Oracle answer | Tower vs oracle | Trunk vs oracle |
|---|---|---|---|---|---|
| `png_q8` | PNG 640 × 384 → 20 × 12 = 240 | Q8_0 | "42" | embeddings + 55 tensors bit-identical | 1,249 tensors, max rel L2 7.0e-07 (unused, below), greedy 3 / 3 |
| `jpg_q8_b128` | JPEG, same size; `n_batch` 128: the picture is two ubatches | Q8_0 | "42 … The screenshot shows a build failure" | bit-identical | 834 tensors, **max rel L2 0**, greedy 16 / 16 |
| `png_f16_t64` | PNG scaled to 320 × 192 → 10 × 6 = 60 (`--image-max-tokens 64`) | F16 | "42" | bit-identical | 1,249 tensors, max rel L2 6.9e-07 (unused), greedy 16 / 16 |

The only tensors that are not bit-identical are the last layer's FFN-side outputs (`hc_mixed-39_1` … `result_norm`) of
the image batch: the oracle's image batch has no output row, so its graph does not crop the last layer to one row and
computes that FFN with batch kernels for all rows, while the engine computes it for the last row with `B = 1` kernels.
Nothing reads those values (no state is written after the last layer's token mixer and no logits are requested), and
every later tensor is identical.

**What had to be reproduced** (each found in the oracle's source and confirmed by the dumps):

- preprocessing: `smart_resize` in float, Pillow's separable bicubic with 22-bit fixed-point weights, `u8 / 255`,
  `(v - 0.5) / 0.5`;
- patch conv as `ggml_conv_2d` does it: im2col **to F16**, then the tinyBLAS F16 × F32 product; position embeddings
  through `ggml_interpolate` (bilinear, align corners) whenever the patch grid is not 48 × 48;
- linear layers: Q8_0 weights make ggml quantize the activations to Q8_0 (`quantize_row_q8_0`) before an integer dot
  per 32-value block with one FMA per block; F16 weights (all of the F16 file, `ffn_down` of the Q8_0 file, whose 4304
  inputs are not a multiple of 32) take the f32 activations directly;
- GELU through ggml's 64 Ki-entry **F16 lookup table**; layer norm with double sums and 8-lane variance partials;
- attention: 2-D RoPE with restarting frequency sections, K and V **rounded to F16**, then the tiled flash-attention
  kernel (64-row K / V tiles, online softmax with `ggml_v_expf`, the denominator summed through a double);
- trunk: by-order k-pools (cells, not positions), M-RoPE positions per cell including the pooled indexer keys, the
  image token as the PLE predecessor — and one quirk: for the first two cells of a **later ubatch of the same picture**
  llama.cpp looks the n-gram predecessors up by position and finds the tokens *before the picture*, not the picture's
  previous cells. `image_ple_rows` reproduces it (the `jpg_q8_b128` case covers it).

**Scope of the claim.** Bit-exactness holds for pictures of at least 16 tokens (64 patches): below that the oracle
takes an untiled attention path that the tower does not implement, so the server's minimum is 16 tokens where the
oracle's is 8 (a smaller picture is scaled up; the oracle with `--image-min-tokens 16` does the same). As with text,
equality with the oracle holds for the same ubatch boundaries (the server's `--chunk 512` is llama-server's default).

## 4. Performance

Tower, `test_vision --bench`, 12 threads, HIGH priority, 3 reps (median, min – max):

| Picture | Patches | Q8_0 projector | F16 projector | of which (Q8_0): Q8_0 products / F16 products / attention |
|---|---:|---:|---:|---|
| 640 × 384 (240 tokens) | 960 | **2,515 ms** (2,508 – 2,606) | 2,832 ms (2,815 – 2,913) | 1,423 / 703 / 339 ms |
| 1280 × 800 (1,000 tokens) | 4,000 | **14,238 ms** (14,174 – 14,598) | 15,870 ms (15,593 – 15,894) | 5,837 / 2,959 / 5,426 ms |

Through the live server (FPGA backend, three fresh conversations per picture, each followed by a second turn):

| Picture | Tower (first sight) | Trunk prefill, 3 reps | First answer token after | Decode, 64 tokens, median | Follow-up turn |
|---|---:|---|---:|---:|---|
| 640 × 384, 289-token prompt | 2.62 s | 3.40 / 3.22 / 3.24 s | 6.0 s | 20.20 tok/s | 22 tokens in 0.52 s, 17.4 tok/s |
| 1280 × 800, 1,056-token prompt | 14.54 s | 10.57 / 10.80 / 10.88 s | 25.1 s | 17.78 tok/s | 22 tokens in 0.53 s, 16.5 tok/s |

The second and third conversation of each picture did not run the tower (embedding cache). The first decode run after a
picture was slower (15.4 and 14.9 tok/s: PLE pages of text not seen before).

Where the tower's time goes: the kernels reach 10.7 – 11.1 (Q8_0) and 6.7 – 9.2 (F16) multiply-accumulates per core
cycle on cache-resident data (`test_vision --kbench`), against 16 that the two FMA / multiply ports allow (llvm-mca: 16
cycles for the 8 dots of a Q8_0 tile iteration; measured ~23). Twelve threads matter here: with six, threads that share
a physical core with the `node` service fall behind and the static split waits for them (4.5 s instead of 2.5 s for the
small picture). Attention is quadratic in the patch count and overtakes the F16 products at about 500 tokens.

## 5. What a text-only session pays

- **Nothing is loaded.** `VisionService` records the projector's path; the GGUF is mapped by the first request that
  carries a picture, its weights are paged in by the first encode, and the tower uses the engine's thread pool. The
  embedding cache is empty until a picture is encoded.
- **The hot path is the code it was.** In the engine a text chunk makes two extra calls that return at once
  (`image_embd_rows`, `image_ple_rows`) and resolves rotary positions through `rope_at`, which is `rope_cache_init` when
  the sequence has no picture. The `pgo-use` build uses the M6 profile as it is: no function of the trained set changed
  its control flow (0 profile-mismatch warnings), so no retraining was needed.
- **Measured:** `bench_decode_profile --ctx 8192 --steps 48 --reps 3 --threads 6 --priority high`, old and new
  `pgo-use` executables alternating, median ms per token: old 76.02 / 76.75 / 75.22 / 76.51 / 80.00 / 79.43, new 76.38 /
  76.37 / 79.66 / 76.64 / 75.64 / 76.64 → medians **76.6 vs 76.5**.
- **Files stay compatible.** A text-only TFSS snapshot is byte-for-byte what it was (the image spans are an optional
  last section; a snapshot written by the previous build loads, checked on `runs/snapshots/cli_short.tfss`), so the
  existing disk cache keeps working.

## 6. Limits and what was not done

- Pictures only: audio and video parts are refused. Images are accepted in `user` and `tool` messages, as `data:` URLs
  (the server makes no outbound requests).
- The picture's identity is a 64-bit XXH64 of its bytes seeded with the projector and the token limits; it is not a
  cryptographic hash. On a single-user local server a collision could at worst reuse the cells of another picture.
- The tower's kernels run at about 60 % of what the execution ports allow, and the F16 products of a large picture are
  memory-heavy (weights and activations of `ffn_down` together exceed the L3 cache); both are open for a later pass.
  Nothing of the tower is offloaded to the FPGA.
- Pictures smaller than 16 tokens are scaled up (see §3).
- Reading quality was spot-checked, not benchmarked: no OCR or grounding suite was run on the ternary trunk.

## 7. Reproduce

```powershell
# projector next to the model, then the server finds it
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir C:\TritFabric\models
pwsh -File scripts\start_server.ps1 -Restart

# oracle dumps (once), then the comparisons
$env:PATH = "E:\Projects\llama.cpp\build-tf-qsa\bin;$env:PATH"
host\build\release\oracle_dumper.exe --mode oracle --model <gguf> --prompt-file host\tests\data\vision_prompt.txt `
    --mmproj <mmproj Q8_0> --image host\tests\data\vision_test.png --n-ctx 1024 --n-gen 12 --vit-dump --out-dir runs\oracle\vision_png_q8
#   vision_jpg_q8_b128:  --image ...vision_test.jpg --n-batch 128 --n-gen 16 --ignore-eos
#   vision_png_f16_t64:  --mmproj <mmproj F16> --image-max-tokens 64 --n-gen 16 --ignore-eos
ctest --test-dir host\build\release -R "vision_"

# timings
host\build\release\test_vision.exe --bench <picture> --mmproj <mmproj> --threads 12 --reps 3 --priority high
host\build\release\test_vision.exe --kbench 6 --priority high
```
