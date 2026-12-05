# 05 — Host + FPGA integration

**Question:** Can the host and FPGA overlap attention/GDN with FFN streaming and
reach 10–14 tok/s at 64k Q8 + MTP?

## Protocol

1. FFN tensor parallel split by measured bandwidth/compute.
2. PCIe ring with pinned buffers, double buffering, doorbell/polling.
3. Interleave host attention/GDN for layer L with FPGA FFN for layer L−1 where
   dependencies allow; otherwise batch micro-steps.
4. End-to-end 64k Q8 + MTP; quality must match host-only token-for-token.
5. Record per-layer host/FPGA busy time, PCIe time, DDR utilization.

## Gate

- ≥10 tok/s at 64k Q8 + MTP; 12 stretch.
- PCIe sync <3 ms/step.
- No quality drift vs host-only.
- If <8 tok/s, go to full tensor parallel or drop target to 8–10.

## Status

- [ ] FFN split integrated
- [ ] Overlap measured
- [ ] End-to-end 64k
- [ ] Quality parity
- [ ] Gate decision
