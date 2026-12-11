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

**Download** the model file from Hugging Face,
[`Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE) (the MTP
files of that repository are not used):

```powershell
# browser: https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE/resolve/main/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf
# or the Hugging Face CLI (pip install -U huggingface_hub):
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE AitherZeal-35B-v2-PTQ1_0-MoTE.gguf --local-dir C:\TritFabric\models
```

**Image input (optional).** The model's vision tower is a second file of the same repository. Put it in the same
directory and `start_server.ps1` enables image input (`docs/server.md`, "Image input"); without it the server is
text-only. Nothing of it is loaded until a request carries a picture.

```powershell
hf download Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir C:\TritFabric\models
```

```text
mmproj-Qwen4-35B-A3B-Q8_0.gguf   614,194,208 bytes  sha256 a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491   (recommended)
mmproj-Qwen4-35B-A3B-F16.gguf    899,282,880 bytes  sha256 a5fb984a04aa59eab1cc70383f4d70bc93cf8a02cbdd241f6bf02cd5858b43a6   (same tower, F16 weights)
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
