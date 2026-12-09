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
- [ ] 32k / 64k cold prefill with the phase-level prefill map (WP-3.2, ADR 0007)
