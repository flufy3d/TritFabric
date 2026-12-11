# Tests

The executable tests live next to the engine in [`host/tests/`](../host/tests) and run through CTest
(`host/CMakeLists.txt`); `scripts/verify_tritfabric.ps1 -Mode test` is the one-click entry point. Every numerical
test is bit-exact (rel L2 = 0) against the `llama.cpp` oracle (`flufy3d/llama.cpp` `feat/qsa-sparse-decode` @
`104431274`, dumps under `runs/oracle/`) or against the engine's own oracle-literal reference kernels.

| CTest | Label | What it proves |
|---|---|---|
| `toolchain_smoke` | | clang-cl / AVX2 / F16C / Xbyak work |
| `gguf_and_pool` | | zero-copy GGUF loader + Qwen4 weight binding, spin-barrier thread pool |
| `layer_oracle_short`, `layer_oracle_ctx4k`, `layer_oracle_ctx8k` | ctx4k / ctx8k: `long` | every layer's tensors and the greedy tokens == oracle dumps |
| `qsa_kernels` | | QSA indexer scoring, exact Top-K, GQA-8 sparse FA == reference kernels; **M6: Top-K over 32,768 / 33,023 pools, FA rows up to cell 132,094, `StateCache(132096)` layout / digest** |
| `ptq1_xbyak`, `trunk_xbyak` | | Xbyak PTQ1_0 / BF16 / F32 / Q4_K / Q6_K kernels, fused groups, TP seam == reference |
| `bench_decode_profile_smoke` | `bench` | the decode benchmark runs |
| `tokenizer_parity` | | standalone BPE tokenizer == oracle prompt tokens (prompt text and tokens both from `runs/oracle/*/manifest.json`) |
| `snapshot_and_spec` | `long` | TFSS snapshot round trips, lossless n-gram `B = 4` speculation, synthetic 64k snapshot |
| `cli_spec_snapshot_save`, `cli_snapshot_load` | | CLI snapshot save / load (tracked prompt `host/tests/data/short_prompt.txt`) |
| `cli_append_direct`, `cli_append_from_snapshot` | | **M6: answering an appended segment from a restored snapshot == continuing directly (`--append-prompt-file`, `--trace-strict`: every token and logits row)** |
| `snapshot_synthetic_128k` | `long` | **M6: 131,072-token synthetic snapshot (1.7 GB) digest round trip, foreign-model and smaller-`max_ctx` refusals** |
| `fpga_pack_weights`, `fpga_export_golden`, `fpga_packer` | | frozen ABI 1.0 DDR4 packers / map, golden vectors |
| `fpga_gate_g4_mock` | | Gate G4 flow on the offline mock |
| `fpga1768_backend` | | descriptor ring, 50/50 TP + Hit/Miss MoE on the mock == host-only |
| `fpga1768_images_split` | `long` | pre-packed images, residency check, rebalanced split, MoE host share |
| `fpga1768_phase_switch` | | ADR 0007 decode <-> prefill map switch, prefill -> switch -> decode == host-only |
| `fpga1768_microbatch` | | WP-3.3 interleaved micro-batch prefill == serial == host-only |
| `vision_unit` | | **M7: image input without model files** — Pillow bicubic resize; every vision-tower kernel (Q8_0 / F16 products with bias + residual, patch conv, GELU table, flash attention, layer norm, RoPE) against a plain reference; `StateCache` image spans (2-D positions, keys, rewind, snapshot round trip, text-only snapshot unchanged); 3-section RoPE cache == text form |
| `vision_tower_png_q8`, `vision_tower_jpg_q8_b128`, `vision_tower_png_f16_t64` | | **M7: host vision tower == oracle `mtmd`**, bit for bit: decoded pixels to embeddings plus 55 intermediate tensors (`runs/oracle/vision_*`, written by `oracle_dumper --mmproj --image --vit-dump`; skipped when the dump or the projector is absent) |
| `vision_trunk_png_q8`, `vision_trunk_jpg_q8_b128`, `vision_trunk_png_f16_t64` | | **M7: the engine with image cells == oracle**: the image batch (one or two ubatches), the text batch after it, the first decode step and the greedy tokens (same dumps; skipped when absent) |
| `server_chat` | | `tritfabric_server` parts without the engine: ordered JSON; base64; image parts of the chat template (cells as image keys, prompts with different pictures part at the picture, no cut inside one) and of the disk cache (a snapshot with a picture restores its identity and positions; one that holds another picture than its entry names is refused); the C++ chat template == Jinja2 renderings of the GGUF's own template (13 cases, `host/tests/data/chat_template_cases.json`, regenerate with `host/tools/gen_chat_template_cases.py`), its token form and prefix property; reasoning / answer / tool-call parsing of generated tokens; disk prefix cache round trip, index rebuild and least-recently-used eviction under a byte budget |

The server's HTTP path, prefix reuse and client integration are checked live (`scripts/start_server.ps1`, then any
OpenAI client; `docs/server.md` lists the measured numbers), not by CTest.

Live-board checks are not CTests (they need the configured FPGA 1768): `fpga_gate_g4_verify --live --set all`
(`-Mode gate-g4`) and the M5 / M6 end-to-end traces (`tritfabric --fpga ... --trace-out / --trace-ref`).
