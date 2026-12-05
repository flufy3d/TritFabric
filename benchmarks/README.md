# Benchmarks

Reusable benchmark definitions. Results live in `runs/` (git-ignored) and are
summarized in the relevant experiment README.

## Speed

- `stream`: host read/copy/triad, 6/12 threads, 3 reps.
- `gemv`: real matrix shapes, 1/2/4/8 queries, PTQ byte vs 2-bit/trit reorder.
- `attention`: QSA 2048 vs dense 64k, Q8 KV, 4 queries.
- `mtp`: acceptance by position, tokens/step, rollback cost.
- `e2e`: 64k Q8 + MTP, host-only and host+FPGA; bytes/token, tok/s, latency.
- `fpga`: DDR GB/s, lane count, Fmax, power/temperature.
- `pcie`: 10 KiB round-trip, 128 round-trips/step.

## Quality

- RULER: multi-key/multi-query/multi-value NIAH, variable tracking, CWE/FWE.
- NoLiMa: semantic needles without lexical overlap.
- LongBench-v2: long-doc QA, code repo understanding.
- Project set: Chinese long docs, code cross-file references, fact updates.
- PPL: PG-19, Japanese Wikipedia, Python stdlib; secondary only.

## Rules

- Report median of ≥3 runs, plus min/max.
- Always report context, KV type, weight format, batch, MTP on/off.
- A speed number without bytes/token is not a result.
- A quality number without the dense A/B is not a result.
