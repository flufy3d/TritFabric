# Host runtime

> Status: planned. No runtime code yet.

The host runtime starts from the maintained `flufy3d/llama.cpp` fork, not a
from-scratch engine. QSA, MTP, and the FPGA FFN hook are added as narrowly scoped
changes so the fork can still merge upstream. Custom AVX2 kernels are added only
where the fork's kernels are insufficient.

- GGUF loader for PTQ1_0/QSA/MTP text tensors.
- Load-time lossless reorder from 5-trit/byte to 2-bit/trit.
- 4-query batched ternary GEMV with int8 activations.
- QSA indexer + top-k block selection.
- Q8 KV cache; paged by layer/KV head/block.
- GDN f32 state + chunkwise/replay rollback.
- MTP draft + prompt n-gram lookup.
- Prefix snapshot: KV + GDN state + QSA metadata.
- PCIe ring buffer for FFN partials.

Planned layout:

```text
host/
  fork/                 (sibling checkout of flufy3d/llama.cpp; not vendored)
  patches/              (TritFabric-specific QSA/MTP/FPGA patches)
  src/                  (custom kernels/hooks only)
  tests/
```

Near-term: use the maintained fork plus the QSA reference patch for the M1
baseline; do not write the custom runtime until G1/G2 pass. Pin the exact fork
commit in every experiment report.
