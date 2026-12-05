# Patches

Vendored, byte-identical patches applied to the host runtime fork. Each patch
lists its upstream source, revision, checksum, and the exact base commit it was
tested against.

## `bonsai-qsa-engine.patch`

QSA engine patch for the Ternary Bonsai 2.5 27B QSA GGUF: adds the QSA indexer
graph, the pool/selection path, and the block-sparse attention kernel.

| Field | Value |
| --- | --- |
| Source URL | https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/patches/bonsai-qsa-engine.patch |
| Source revision | `9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247` (Hugging Face repo commit) |
| SHA-256 | `1a564f2030848f806f65f81fe57432b878241a20342c8dd46eb2b14abf8b4917` |
| Size | 71310 bytes |
| Base commit | `ba8becbe83fc7026ead9775f9f9696b576f64417` (`PrismML-Eng/llama.cpp`, branch `prism`) |
| Local branch | `qsa-cpu-m1` |

Apply from the root of the `llama-prism` clone:

```sh
git checkout -b qsa-cpu-m1 ba8becbe83fc7026ead9775f9f9696b576f64417
git apply patches/bonsai-qsa-engine.patch
```

### CPU vs CUDA behavior

The direct block-sparse QSA kernel is **CUDA-only**. It lives in
`ggml/src/ggml-cuda/` (`qsa-attn.cu`, `qsa-attn-kernels.cuh`, `qsa-attn.cuh`) and
is selected only when the layer's backend device type is
`GGML_BACKEND_DEVICE_TYPE_GPU` and a pool block map is present.

On a CPU-only build, no CUDA sources are compiled and that branch is never
taken. The graph builder instead materializes a dense selection mask with
`ggml_top_k` and the mask construction path in `src/models/qwen35.cpp`, then
calls `build_attn_mha` (regular `GGML_OP_FLASH_ATTN_EXT`) against the full KV
cache. This keeps full Q8 KV without eviction, as required by the project scope;
it is slower than the CUDA kernel but numerically the reference path.

`ggml_top_k` is a core ggml op with a CPU implementation, so the mask path is
expected to compile and run without the CUDA backend. The build in
`build-tf-qsa` exists to confirm that expectation.
