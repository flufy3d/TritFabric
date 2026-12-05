# Experiments

Each directory answers one pre-registered question. Record the command, seed,
git commit, model hash, hardware state, and raw output in the directory or in
`runs/` (git-ignored), then summarize the result here.

| Directory | Question | Gate |
|---|---|---|
| `00-baseline` | What does the host/model actually do at 64k? | G1/G2 |
| `01-host-kernel` | Can the host reach 250 GMAC/s with reorder + 4-query GEMV? | G1 |
| `02-qsa` | Is QSA 64k quality within 1–2 pp of dense? | G2 |
| `03-mtp` | What is the real acceptance and rollback cost? | G2 |
| `04-fpga-ffn` | Can the FPGA sustain 28 GB/s and match the host? | G4 |
| `05-integration` | Can host+FPGA reach 10 tok/s at 64k? | G5 |
| `06-long-context` | Is 128k/256k usable with QSA + cache? | G7 |

Every experiment README must contain:

1. Question and hypothesis.
2. Protocol and exact commands.
3. Metrics and gate.
4. Results table (median, repetitions).
5. Decision: pass/fail/stop.
6. Links to artifacts under `runs/`.
