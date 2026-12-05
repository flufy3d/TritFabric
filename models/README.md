# Local model cache

Model files are **not committed**. Put them here or under `runs/models/`.

Primary target:

```text
models/bonsai25-27b/
  Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf   6.00 GiB
  patches/bonsai-qsa-engine.patch
  SHA256SUMS
  release-manifest.json
```

Fallback dense:

```text
models/bonsai25-27b/
  Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
```

Verification:

```bash
sha256sum -c SHA256SUMS
```

Record the actual SHA256 in `configs/models/bonsai25-27b-qsa.yaml` and in the
experiment report before running any benchmark.

The QSA model is a community graft; verify that the upstream ternary tensors are
bit-identical to the official `prism-ml` release before trusting quality claims.
