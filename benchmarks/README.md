# Benchmarks

Reusable benchmark definitions. Results live in `runs/` (git-ignored) and are summarized in `reports/`.

## Entry points

| Benchmark | What it measures | Report |
|---|---|---|
| `host/build/<preset>/bench_decode_profile` | `B = 1` decode at synthetic long context (real weights, Q8_0 KV + indexer fill), per-op QPC medians, bytes/token, peak working set / private commit; `--fpga` adds fpga_wait / pcie_sync / device busy / DDR4 / PCIe bytes / die temperature; `--prefill N` a profiled cold prefill | M3 G3, M5, M6 |
| `host/build/<preset>/tritfabric` | end-to-end CLI: prefill / decode tok/s + bytes/token, snapshots, `--profile`, `--ppl` teacher-forced quality, `--trace-out / --trace-ref` parity | M3–M6 |
| [`run_m2b_32k_quality.py`](run_m2b_32k_quality.py) | Gate G2b / G5: 32k RULER (7) + NoLiMa (3) + multi-hop from snapshots, paired runs (`--out`, `--tf-extra "--fpga ..."`) | `reports/m2b-32k-quality-g2b.md`, M5 |
| [`run_m6_128k_quality.py`](run_m6_128k_quality.py) | **M6**: ~128,000-token haystack (G2b filler), exact needles at 5 / 35 / 65 / 95 % + 2 zero-overlap NoLiMa clues, 128k prefill on the live FPGA, `m6_128k.tfss` save / restore, 6 answers from the snapshot, snapshot-vs-direct and `n_ctx` 131,072 vs 132,096 bit-identity | `reports/m6-128k-and-hardening.md` |
| [`run_server_sampling.py`](run_server_sampling.py) | Served model through the HTTP API: 40 auto-graded short tasks (arithmetic chains, Python output prediction) per sampling setting / reasoning effort and seed; reports correct answers, responses that **hit the token limit** and responses with a **repeated block** (loops) separately, paired McNemar comparison of two runs | `docs/server.md` (Sampling) |
| [`run_quality_bench.py`](run_quality_bench.py) | Standard benchmarks through any OpenAI-compatible server (stdlib only): BFCL v4 function calling, HumanEval+, IFEval, GSM8K, MMLU-Pro on the fixed items of [`quality_bench_items.json`](quality_bench_items.json); per-item seeds, client-side loop detection, Wilson intervals, paired McNemar comparison of two servers | `reports/quality-benchmarks.md` |
| [`audit_bf16_entropy.py`](audit_bf16_entropy.py) | BF16 exponent entropy / lossless compression of the HC tensors | `reports/m2b-bf16-entropy.md` |
| `fpga_gate_g4_verify --live` | Gate G4: DDR4 read GB/s, golden-vector bit-exactness, `OP_NOP` round trip, loopback | `reports/m4-gate-g4-onboard.md` |
| [`../scripts/verify_tritfabric.ps1`](../scripts/verify_tritfabric.ps1) | one-click build / CTest / Gate G4 / 64k + 128k decode + 32k prefill regression guards | M6 |

M6 128k quality campaign (stages are resumable; `--host-only` for dry runs without the board):

```powershell
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py build      # prompts + manifest (llama-tokenize @ 104431274)
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py warmup     # untimed page-cache pass (E: is an HDD)
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py prefill    # 128k prefill + m6_128k.tfss + Q1 direct
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py restore    # 3 x --snapshot-load
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py quality    # Q1..Q6 from the snapshot (+ bit-identity checks)
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py prefill-fast
.venv\Scripts\python.exe -I benchmarks\run_m6_128k_quality.py report
```

Server sampling runs (the server must be running; records in `runs/server-sampling/`, a run resumes where it stopped):

```powershell
.venv\Scripts\python.exe -I benchmarksun_server_sampling.py run --name low_default --effort low --seeds 1 2   # server defaults
.venv\Scripts\python.exe -I benchmarksun_server_sampling.py run --name off_t1.0 --effort off --temp 1.0 --top-p 0.95 --seeds 1 2
.venv\Scripts\python.exe -I benchmarksun_server_sampling.py report --pair low_default_s1 off_t1.0_s1
```

## Rules

- Report the median of >= 3 runs (per-step medians for decode), plus the individual reps.
- Always report context, KV type, weight format, batch, numerics mode (Exact / `--fast-math`), host / FPGA split.
- A speed number without bytes/token is not a result; record peak host RAM, FPGA DDR4 bytes and die temperature.
- Long prefills: page-cache warm-up first (the repository disk `E:` is an HDD), `--priority high`, 12 threads, never
  start another process during a timed run; the pm2 `node` service on the dev box is a known noisy neighbor.
- A quality number needs its paired reference (oracle, host-only, or the previous milestone's run).
- Sampled-output quality: report the share of responses that hit the token limit and the share with a repeated block
  next to the correct answers, never one "length" count for both (`run_server_sampling.py report`).
