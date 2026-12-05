# Tests

Planned contract tests. No tests are implemented yet.

## Contracts

1. **Model loading**
   - PTQ1_0 tensor decode matches reference for a fixed block.
   - Load-time 2-bit/trit reorder is lossless (trit-for-trit).
   - QSA indexer count = 16 layers; 80 tensors; SHA256 matches manifest.
2. **Numerics**
   - Host GEMV vs scalar reference: max relative error and token parity.
   - FPGA single-layer FFN vs host: relative error or bit-exactness.
   - QSA top-k selection vs dense top-k oracle recall.
3. **State**
   - GDN f32 chunkwise update vs token-by-token reference.
   - ABCCBA replay rollback yields identical state.
   - Q8 KV quantize/dequantize bounds.
4. **Runtime**
   - Prefix cache keys equal the exact token prefix.
   - MTP verification never commits rejected tokens.
   - PCIe ring ordering and error recovery.

## Rules

- Tests must be runnable without the full model where possible (synthetic
  tensors), and with the model for parity tests.
- Any test that needs the model must read its path from an environment variable,
  not a hard-coded absolute path.
