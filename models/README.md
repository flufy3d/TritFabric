# Local model cache

Model files are **not committed** (git-ignored). **Keep the GGUF on an SSD**: its 13.1 GiB PLE n-gram table is read
16 rows per token at random offsets and does not stay in the file cache of a 32 GB machine, so from a hard disk new
text decodes 2.5x slower and new prompts are processed 4x slower (measured: `docs/server.md`). `start_server.ps1`
looks for the file in `C:\TritFabric\models\` first (`-ModelDir`), then here. The tests and CLI tools default to this
directory (`TRITFABRIC_MODEL_GGUF` in CMake, `--model` on the command line):

```text
models/qwen4-ternary/
  AitherZeal-35B-v2-PTQ1_0-MoTE.gguf   23,550,832,512 bytes (21.93 GiB)
```

**Download** the single file from Hugging Face,
[`Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE) (only
`AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` is needed; the MTP and `mmproj` files are not used):

```powershell
# browser: https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE/resolve/main/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf
# or the Hugging Face CLI (pip install -U huggingface_hub):
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE AitherZeal-35B-v2-PTQ1_0-MoTE.gguf --local-dir C:\TritFabric\models
```

The same file is also published as 13 raw byte parts (`*.gguf.part00` … `part12`, 1.9 GB each, with `MANIFEST.json`
and `SHA256SUMS.txt`) under release tag `aitherzeal-35b-v2-ptq1-mote` of `Aitherium/aitherkvcache`. Join them in order:

```powershell
cmd /c copy /b AitherZeal-35B-v2-PTQ1_0-MoTE.gguf.part00+AitherZeal-35B-v2-PTQ1_0-MoTE.gguf.part01+... AitherZeal-35B-v2-PTQ1_0-MoTE.gguf
```

Expected SHA-256 (see [`configs/models/qwen4-35b-a3b-mote.yaml`](../configs/models/qwen4-35b-a3b-mote.yaml)):

```text
100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637
```
