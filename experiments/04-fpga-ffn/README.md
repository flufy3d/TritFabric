# 04 — FPGA FFN kernel

**Question:** Can a 4,000-lane ternary GEMV engine sustain ≥28 GB/s from the
1768 DDR and match the host reference on one FFN layer?

## Protocol

1. Build a single-layer FFN kernel with PTQ1_0 5-trit decode and 2-bit/trit
   internal layout.
2. Tile 1–2 MiB, double buffer, two DDR channels.
3. Replay a fixed hidden vector; compare against host reference.
4. Record ALM/DSP/M20K/MLAB, Fmax, power/temperature.
5. Sweep lanes (2,000/3,000/4,000) and tile sizes.

## Gate

- ≥28 GB/s sustained.
- Relative error ≤1e-3 or bit-exact per fixed-point spec.
- Timing closure at target clock; no thermal throttling.

## Status

- [ ] RTL skeleton
- [ ] Single-layer replay
- [ ] DDR throughput
- [ ] Timing/resource report
- [ ] Gate decision
