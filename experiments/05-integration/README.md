# 05 — Host + FPGA 1768 integration (M5, Qwen4-35B-A3B)

**Question:** Does the heterogeneous engine (host i7-5820K + FPGA 1768 dual-format matrix core,
trunk / `lm_head` row split + Hit/Miss MoE, polling PCIe ring) beat the standalone host engine at 64k
`B=1` decode, and reach Gate G5 (≥ 16 tok/s `B=1`, ≥ 28 tok/s `B=4` speculation, PCIe sync < 2 ms/step,
quality equal to the oracle) without RTL or ABI changes?

## Protocol

1. Load the frozen WP-2.1 DDR4 map (pre-packed images, `fpga_pack_weights --out-dir`) and run the engine
   with `--fpga --fpga-images` (`tritfabric`, `bench_decode_profile`).
2. End-to-end correctness: live board vs the offline mock executing the RTL's DSP numerics (must be
   bit-identical) and vs the host M3 engine (greedy agreement, logits rel L2); teacher-forced quality
   (`tritfabric --ppl`, paired ΔNLL with 95 % CI) against the oracle-equal host engine.
3. 64k `B=1` decode, 3 reps × 32 steps after 8 warm-up steps, HIGH priority, 12 T and 6 T; per-op host
   time vs FPGA wait, per-class device busy vs host half, bytes/token split into host / FPGA DDR4 / PCIe.
4. Software rebalance (P2 #1): per-class FPGA row shares, BF16 device format, MoE host share; sweep at 64k.
5. `B=4` n-gram speculation from snapshots (3 reps, lossless vs `B=1`).
6. Thermal soak ≥ 10 min of continuous 64k decode with a 1 Hz temperature log.

## Gate (G5, decode part)

- 64k `B=1` ≥ 16 tok/s; `B=4` speculation ≥ 28 tok/s at 64k; PCIe sync < 2 ms/step; quality equal to
  the oracle. (The 32k cold-prefill part of G5 belongs to WP-3.2.)

## Status (2026-12-09, `reports/m5-live-heterogeneous.md`)

- [x] Image cache + residency: resident 0.06 s, image from the OS cache 1.15 s, cold HDD ~41 s
- [x] Live E2E: live == RTL DSP-model mock bit-identical; teacher-forced ΔNLL +0.0012 (CI includes 0),
      argmax agreement 96.8 % (oracle's own decode-vs-batch arithmetic: 96.9 %)
- [x] Frozen 50/50: 12.27 tok/s at 64k (FPGA-bound: FOR-32 `hc_up` 4.6 GB/s, Q4_K 24 GB/s at 175 MHz)
- [x] Rebalanced (0 RTL): **20.85 tok/s** at 64k (12 T), PCIe sync 1.42 ms/step
- [x] `B=4` speculation: 30.35 tok/s on the 64k copy-heavy prefix (lossless); no gain on prose
- [x] Thermal soak: peak 64.6 °C over 10.5 min
- [x] 32k / 64k cold prefill with the phase-level prefill map (WP-3.2, ADR 0007 accepted) — measured, gate **not met**:
      see below
- [x] WP-3.3 host prefill GEMM + micro-batch Host || FPGA pipeline: 32k 5.49 / 5.17 min, 64k 11.29 min — gate still **not met**:
      see below

## WP-3.2 protocol additions (ADR 0007, `reports/m5-prefill-adr0007-g5.md`)

7. Phase pair: the decode map + its long-prefill partner (K-quant trunk only, shared expert region) from
   `fpga_pack_weights --prefill` / `--prefill-only` or live packing; `--fpga-prefill auto|on|off`.
8. Correctness of the phase cycle: mock (M3 numerics) bit-identical to host-only (CTest `fpga1768_phase_switch`); live
   vs `--fpga-mock-dsp` through prefill map → switch → decode; decode after the switch vs a fresh process decoding the
   saved snapshot on the decode map only.
9. Tuning on `hot_code` (4,476 tokens): prefill K-quant shares 0.5–0.9, MoE host share 0–5, chunk 256 / 512 / 1024.
10. Gate G5 prefill: real 32k text (RULER haystack, 32,449 tokens), host-only warm-up first (page cache), Exact /
    `--fast-math` interleaved × 3, warm host-only reference; one real 64k run (p64k, 64,584 tokens); 1 Hz die temperature.
11. Gate G5 quality on silicon: `benchmarks/run_m2b_32k_quality.py quality --out runs/m5-prefill/quality --tf-extra
    "--fpga ..."` + `compare` against the M2b host run; teacher-forced ΔNLL of the prefill numerics.

## Status WP-3.2 (2026-12-09)

- [x] ADR 0007 accepted; phase switch into prefill 0.06–0.11 s (370.1 MiB, median 0.065 s), back 0.12–0.15 s (744.2 MiB,
      median 0.119 s); 0 RTL / ABI
- [x] Mock bit-identical to host-only; live == DSP-model mock (`short` 64/64, 3-chunk `p1k` 16/16 rows); no residual state after the switch (32/32 rows)
- [x] Tuning: balanced split q4k 0.48 / q6k 0.45 + MoE host share 4 = 76.7 tok/s on `hot_code` (host 56.1; 0.9 / 0.9, the
      share closest to the proposal's 100 % that was timed, is the slowest: 59.5) — now the defaults
- [ ] **32k cold prefill ≤ 3 min: FAIL** — 7.21 min Exact / 6.77 min fast-math (host-only 9.85 min; 1.37× / 1.45×);
      host-only operators alone need 3.56 / 3.13 min
- [ ] **64k cold prefill ≤ 6 min: FAIL** — 14.4 min (M3 host-only 19.7 min); host-only floor 7.3 min
- [x] G5 quality on silicon: 32k RULER 7/7 + NoLiMa 3/3 = 10/10, identical answers to the host; ΔNLL +0.0003 (CI ∋ 0)
- [x] Die temperature through every prefill ≤ 59.2 °C
- [x] Builds: `release` + retrained `pgo-use` 0 warnings; CTest `release` 20/20 (new `fpga1768_phase_switch`), `pgo-use`
      subset 13/13; 64k decode unchanged (20.82 tok/s)

## WP-3.3 protocol additions (host prefill GEMM + micro-batch pipeline, `reports/m5-wp33-prefill-opt.md`)

12. Host BF16 / F32 prefill GEMM: `test_trunk_xbyak` parity (rel L2 = 0 on every trunk matrix, every batched BF16 / F32
    path on the new kernels), `test_layer_oracle` `short` / `ctx4k` / `ctx8k` (rel L2 0 vs the llama.cpp oracle),
    `test_trunk_xbyak --bench-hc --hc-T 512|256` (the `hc_gemv` bucket of one hc_mix, WP-1.3c vs WP-3.3 kernels
    interleaved, outputs compared bit for bit), `llvm-mca -mcpu=haswell` of the dumped inner loops (`--dump-code`).
13. Micro-batch pipeline correctness: CTest `fpga1768_microbatch` (mock M3 numerics: micro-batched == serial ==
    host-only for every logits row, multi-chunk prompt + greedy, small-arena stress); live micro-batched vs serial
    (`--prefill-mb 1`) vs `--fpga-mock-dsp` (`p1k`, all chunks micro-batched); snapshot decode after a pipelined prefill.
14. Prefill-map re-balance for the pipeline: `hot_code` sweeps (q4k / q6k 0.45–0.85, per-role `ssm_out` /
    `attn_output` share, MoE host share 0–4, filler vs ticketed pipeline), then single 32k points around the 4k optimum;
    the defaults are the measured 32k optima per numerics mode.
15. Gate G5 prefill: as 10 (page-cache warm-up first, HIGH priority, fresh process per run), Exact / `--fast-math`
    interleaved × 3 at each candidate default, Lever 1 alone (serial engine, WP-3.2 split), warm host-only reference;
    device utilization = completion-record busy time / wall time.
16. No-regression: G5 RULER + NoLiMa through the pipeline (prefill map auto), teacher-forced ppl with 512-token chunks
    (pipeline) vs host-only, one 64k cold prefill (warm page cache), 64k `B=1` decode (WP-3.1b command) on `release`
    and the retrained `pgo-use`.

## Status WP-3.3 (2026-12-09)

- [x] Lever 1: 2 × 6 tinyBLAS-order BF16 / F32 GEMM kernel at the FMA bound (llvm-mca 100 % of ports 0 / 1, was 75 %);
      `hc_gemv` 3.30 → 1.99 ms/tok Exact / 2.77 → 1.53 fast-math (`--bench-hc`, T = 512); rel L2 0 on every path
- [x] Lever 2: ticketed u0 / u1 micro-batch pipeline (≤ 2 device groups in flight, arena ring); bit-identical to the serial
      engine on the mock (every logits row) and on silicon (live == serial == `--fpga-mock-dsp`, snapshot decode 32/32)
- [x] Prefill map re-balanced for the pipeline: per-role `out_frac`; per-mode defaults (Exact 0.60 / out 0.85 / K 0,
      fast-math 0.55 / out 0.80 / K 1)
- [x] 32k cold prefill 7.21 → **5.49 min** Exact / 6.77 → **5.17 min** fast-math (1.31×; host-only 9.05 min), device busy 82 %,
      99.8 MB/tok (host 32.7 + DDR4 61.5 + PCIe 5.59), peak RSS 7.4 GiB, die ≤ 67.3 °C — WP-3.3 goal (4.5–5.5 min) met
- [ ] **G5 32k ≤ 3 min / 64k ≤ 6 min: still FAIL** — 5.49 / 11.29 min; host-only operators alone 2.89 / 5.97 min
- [x] G5 quality on silicon through the pipeline: RULER 7/7 + NoLiMa 3/3 = 10/10, identical answers; ΔNLL −0.0011 (CI ∋ 0)
- [x] 64k `B=1` decode unchanged: same-session interleaved A/B vs the WP-3.2 code, `release` 20.80 / `pgo-use` 20.87 tok/s
      vs 20.83 (a 0.2 ms/tok cost of the stage refactor was found by the A/B and fixed); first decode tokens after a long
      prefill pay the expert first touch at prefill MoE share 0 (`--prefault-experts` removes it)
- [x] Builds: `release` + retrained `pgo-use` 0 warnings; CTest `release` 21/21 (new `fpga1768_microbatch`), `pgo-use`
      subset 14/14; final binaries reproduce the 32k campaign (329.9 s `release`, 328.7 s `pgo-use`)
