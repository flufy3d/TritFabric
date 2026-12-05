# Host runtime

> Status: planned. No runtime code yet.

Planned C++20/AVX2 runtime for the host side:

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
  CMakeLists.txt        (later)
  src/
    main.cpp
    model/gguf.cpp
    model/ptq.cpp
    kernel/gemv_avx2.cpp
    kernel/attention_qsa.cpp
    kernel/gdn.cpp
    runtime/mtp.cpp
    runtime/cache.cpp
    runtime/pcie.cpp
  tests/
```

Near-term: use the patched PrismML `llama.cpp` engine for the M1 baseline; do not
write the custom runtime until G1/G2 pass.
