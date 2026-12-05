# Bonsai 2.5 27B acquisition and M1 host compatibility

**2026-12-05. Acquisition is pinned. M1 inference is blocked on the maintained fork at `04134d65f70c5edc655e96a2548c6ceaa2f39ebb`.** The selected file is `Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf` (6,442,564,320 bytes, 6.00 GiB rounded). Its LFS SHA256 is `c800d52b78c1eeda904ca8a7b25e2f31c4f51733b60dd306db672773f12b7b68`. The fork has a Qwen3.5 MTP graph, but lacks both the Prism PTQ1_0 type and the Qwen3.5 Bonsai QSA path. The released patch fails a read-only applicability check. No full model transfer, build, inference or M1 measurement was performed. [Release manifest](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/release-manifest.json) · [maintained source](https://github.com/flufy3d/llama.cpp/tree/04134d65f70c5edc655e96a2548c6ceaa2f39ebb)

## Acquisition

From the TritFabric root, the future download command is `.\scripts\fetch-model.ps1`. It targets `models\Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf`, checks the exact length and SHA256 on each invocation, and publishes a new download only after both match. An existing mismatched file raises an error and stays available for inspection. The digest above identifies the published LFS object. Local verification happens when the script is run.

The official repository packages the Qwen3.8-27B-derived hybrid model as GGUF architecture `qwen35` with native context 262144. Its three text packings are PTQ1_0 (dense ternary packing, author-reported 1.76 bits/weight), PQ2_0 (two-bit slots), and Q2_0. Each has a plain version and a version with one extra official MTP draft block. Neither vision projector is needed for text. The card declares Apache-2.0 and base model `Qwen/Qwen3.8-27B`. [Official card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/raw/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md)

The community card lists the official Bonsai GGUF, `Qwen/Qwen3.8-27B`, and `higa2515/Qwen3.8-27B-QSA-BF16` as bases. The release manifest identifies the official PTQ1_0 **MTP** file as the parent and higa2515 v2 as the indexer warm start. All six community GGUFs include the released Bonsai-specific indexers. The authors report preserving upstream ternary weight tensors verbatim. The model and indexers are Apache-2.0, the engine patch is MIT. [Community card](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/README.md) · [manifest](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/release-manifest.json)

For the dense **same-file A/B**, load the primary QSA+MTP file in both processes and toggle the patched graph. For a separate dense+MTP fallback use `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` from Prism. The former manifest entry `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` is a real dense file without the head. All PTQ1_0 variants require PTQ1_0 runtime support. [Official card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/raw/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md) · [community A/B instructions](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/README.md)

### GGUF inventory

Exact bytes and SHA256 below come from each sibling's LFS entry. The repository revisions are Git commits, distinct from file digests.

**prism-ml/Ternary-Bonsai-2.5-27B-GGUF**, revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`. [Pinned API](https://huggingface.co/api/models/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/revision/28a7093cc25bc151cc2b284c5570f12ce343fdcf?blobs=true)

| Filename | Bytes | LFS SHA256 |
|---|---:|---|
| Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf | 7492338944 | ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23 |
| Ternary-Bonsai-2.5-27B-PQ2_0.gguf | 7253354848 | 103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85 |
| Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf | 6232818944 | e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431 |
| Ternary-Bonsai-2.5-27B-PTQ1_0.gguf | 5993834848 | 929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe |
| Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf | 7912178944 | b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306 |
| Ternary-Bonsai-2.5-27B-Q2_0.gguf | 7673194848 | 84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa |
| Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf | 931145856 | e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7 |
| Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf | 629246976 | 6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903 |

**sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF**, revision `9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247`. [Pinned API](https://huggingface.co/api/models/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/revision/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247?blobs=true)

| Filename | Bytes | LFS SHA256 |
|---|---:|---|
| Ternary-Bonsai-2.5-27B-PQ2_0-QSA-bonsai-v1-mtp.gguf | 7702084320 | d0e214fee5566ea68f68b8b3bca7035f2e922047c92fa683fdb0b1ec8b1880cc |
| Ternary-Bonsai-2.5-27B-PQ2_0-QSA-bonsai-v1.gguf | 7463100192 | bc021efb880546786134fbfa4bf75ceb6509f42ed5b1b93b62d7e5d75f0d7775 |
| Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf | 6442564320 | c800d52b78c1eeda904ca8a7b25e2f31c4f51733b60dd306db672773f12b7b68 |
| Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1.gguf | 6203580192 | 6923c9dba58d9d6f539d9460185bb068bd495797daf0b72a9e1861416bce249d |
| Ternary-Bonsai-2.5-27B-Q2_0-QSA-bonsai-v1-mtp.gguf | 8121924320 | 8d95dee3ffd3a7699ad3a39937b96bcf3d5a47b2bb3be1c1119db75efaaed499 |
| Ternary-Bonsai-2.5-27B-Q2_0-QSA-bonsai-v1.gguf | 7882940192 | d908d737ddaed26c5609521924fec2ae5a7382fb1e097c566db9780ffa2f8342 |

The optional standalone `bonsai25-qsa-indexers.safetensors` is 209,750,664 bytes, LFS SHA256 `e39af5f21e86aa980000f22011681fed472a7afd50bec34ef1485f3aa2a0d0aa`. It is a donor for the published grafter. A runtime loading the primary GGUF reads 80 embedded FP32 indexer tensors across trunk layers 3, 7, …, 63. Each indexer has four heads of dimension 128. It scores four-token pooled blocks using the normalized attention input. The released budget is 2048 tokens (up to 512 pooled blocks plus the query's own block). The MTP head at `blk.64` attends densely. [Grafter](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/scripts/bonsai_qsa_graft.py) · [model card](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/README.md) · [release manifest](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/release-manifest.json)

### Reproducing model evidence (PowerShell)

```powershell
$official = 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF'
$community = 'sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF'
$revisions = @{
    $official = '28a7093cc25bc151cc2b284c5570f12ce343fdcf'
    $community = '9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247'
}
foreach ($repo in $official,$community) {
    $headInfo = Invoke-RestMethod "https://huggingface.co/api/models/${repo}?blobs=true"
    $headInfo.sha
    $rev = $revisions[$repo]
    $m = Invoke-RestMethod "https://huggingface.co/api/models/$repo/revision/${rev}?blobs=true"
    $m.sha
    $m.gguf | Select-Object architecture,context_length
    $m.cardData | Select-Object license,base_model
    $m.siblings | Where-Object { $_.rfilename -match '\.(gguf|safetensors)$' } |
        ForEach-Object { '{0} {1} {2}' -f $_.rfilename,$_.lfs.size,$_.lfs.sha256 }
    curl.exe -fsSL "https://huggingface.co/$repo/raw/$rev/README.md"
}
$raw = "https://huggingface.co/$community/raw/$($revisions[$community])"
curl.exe -fsSL "$raw/release-manifest.json"
curl.exe -fsSL "$raw/scripts/bonsai_qsa_graft.py"
```

The first 32 KiB of the primary GGUF contain its v3 header (946 tensors), `general.architecture=qwen35`, 65 blocks including one NextN block, 64 trunk layers with a full attention interval of four, and the attention/SSM dimensions recorded in the YAML. The physical header is more specific than the repository-level API summary. To reproduce using Node and curl.exe from PowerShell, read only bytes 0–32767. Stop before long vocabulary or sign arrays. The model-card quality values retained in the YAML are **author-reported** references, with no local reproduction. [Primary artifact](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/resolve/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf) · [quality tables](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/README.md)

```powershell
$env:BONSAI_HEADER_URL = 'https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/resolve/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf'
@'
const { execFileSync } = require('node:child_process');
const b = execFileSync('curl.exe', ['-fsSL', '--range', '0-32767', '--max-filesize',
    '32768', process.env.BONSAI_HEADER_URL]);
let p = 4;
function u32() { const n = b.readUInt32LE(p); p += 4; return n; }
function u64() { const n = Number(b.readBigUInt64LE(p)); p += 8; return n; }
function str() { const n = u64(); p += n; return b.toString('utf8', p-n, p); }
function value(type) {
    if (type === 8) return str();
    if (type === 4) return u32();
    if (type === 5 || type === 6) {
        const n = type === 5 ? b.readInt32LE(p) : b.readFloatLE(p);
        p += 4;
        return n;
    }
    if (type === 9) {
        const itemType = u32(), count = u64();
        return Array.from({length: count}, () => value(itemType));
    }
    throw Error('Unexpected metadata type ' + type);
}
console.log(b.toString('ascii', 0, 4), u32(), u64(), u64());
while (p < b.length) {
    const key = str();
    if (key.startsWith('prism.hadamard.')) break;
    console.log(key, value(u32()));
}
'@ | node
```

## Runtime gate (2026-12-05)

The model is **not loadable by an engine without the QSA patch**, even in dense mode:
the non-QSA build aborts with `expected 946, got 866` because it never creates the
80 indexer tensors. The patched build (`ba8becb` + patch) loads all 946 tensors.

A 4k-context smoke (6 threads, `-ngl 0 -fa on`, Q8 K/V, MTP draft 3, 24 generated
tokens) reported **2.0 t/s prompt, 1.6 t/s generation**. This is a smoke, not a
gate: it shows the loader and the MTP path work, and that short-context decode is
weight-bound. The PTQ1_0 path in that build is the generic C `vec_dot`; the G1
4-query kernel work is the next lever. No 64k run has been made.

## Maintained engine and patch

The fork dispatches `LLM_ARCH_QWEN35` and `LLM_ARCH_QWEN3NEXT` separately. Both have NextN code. In the hybrid memory branch, `needs_mem_idx` selects QWEN4EXP or KIMI_K31. The QWEN4EXP graph loads its own indexer settings. QWEN35 sets up ordinary hybrid attention/recurrent memory and its trunk builds ordinary attention. There is no Bonsai `blk.*.indexer.*` loader or sparse selection in its graph. Recurrent state is allocated as F32. [Memory dispatch](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/llama-model.cpp) · [indexer cache](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/llama-memory-hybrid-idx.h) · [Qwen3.5](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/models/qwen35.cpp) · [Qwen3-Next](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/models/qwen3next.cpp) · [Qwen4exp](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/models/qwen4exp.cpp)

The maintained GGML type registry includes TQ1_0 and Q2_0 but lacks Prism PTQ1_0 and PQ2_0. The fork recognizes Prism Hadamard metadata, which alone cannot decode PTQ1_0 weights. The QSA patch assumes a Prism-capable base and supplies no PTQ1_0 type or CPU matmul implementation. Port the PTQ1_0 reader/type traits and CPU kernels, then the Qwen3.5 loader, memory dispatch and attention path. A Q2_0 community GGUF would still need the Qwen3.5 QSA port. [Type registry](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/ggml/include/ggml.h) · [Hadamard keys](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/llama-arch.cpp) · [patch](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/patches/bonsai-qsa-engine.patch)

`--spec-type draft-mtp` selects the shared-model MTP context and `--spec-draft-n-max` sets draft length. QWEN35 has a single-NextN-block draft graph. The old `--draft-max` option raises a removal error. Target and draft cache options separately accept `f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`. This is the parser list. Quantized V requires flash attention, and individual backend/type combinations have additional constraints. [Arguments](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/common/arg.cpp) · [draft context](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/common/speculative.cpp) · [context validation](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/src/llama-context.cpp)

The published grafter writes `qwen35.attention.indexer.top_k` and per-layer `qwen35.attention.compress_ratios`. The patched loader reads them. No dedicated Bonsai runtime top-k or block-size flag was found. `--top-k` controls vocabulary sampling. Generic `--override-kv` exists, but changing these selection settings on a future port is **UNVERIFIED**. The patch reads `LLAMA_QSA_DENSE` once per process (nonzero bypasses QSA), and `LLAMA_QSA_BLOCK_KERNEL=0` disables the specialized block kernel while retaining the mask-based QSA path. Its packed block-attention dispatch checks for a GPU. CPU mask selection alone establishes neither reduced physical KV reads nor faster decode. Both environment variables are absent at the maintained pin. [Grafter](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/scripts/bonsai_qsa_graft.py) · [patch](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/patches/bonsai-qsa-engine.patch) · [argument parser](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/common/arg.cpp)

The local trees had no Bonsai QSA patch file. The community repository publishes a 71,310-byte patch with independently computed SHA256 `1a564f2030848f806f65f81fe57432b878241a20342c8dd46eb2b14abf8b4917`. The author targets the PrismML `prism` branch. On the specified maintained pin, `git apply --check` fails in six existing files, including `src/llama-model.cpp` and `src/models/qwen35.cpp`. Applying it verbatim cannot unblock M1. [Patch bytes](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/patches/bonsai-qsa-engine.patch) · [author build instructions](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/README.md)

```powershell
$src = 'E:\Projects\llama.cpp'
git -C $src rev-parse HEAD
git -C $src remote get-url origin
git -C $src status --short
rg --files --hidden --no-ignore -g '*.patch' -g '*.diff' E:\Projects\TritFabric $src
Push-Location $src
rg -n 'needs_mem_idx|llama_memory_hybrid_idx|recurrent_type.*F32' src/llama-model.cpp
rg -in 'qsa|indexer|nextn|build_attn\(' src/models/qwen35.cpp src/models/qwen3next.cpp src/models/qwen4exp.cpp
rg -in 'indexer|qsa' src/llama-memory-hybrid-idx.h src/llama-memory-hybrid-idx.cpp
rg -in 'PTQ1_0|PQ2_0|TQ1_0|Q2_0' ggml/include/ggml.h ggml/src/ggml.c
rg -in 'LLAMA_QSA_|indexer|--spec-type|--spec-draft|--draft-max|--top-k|--override-kv|kv_cache_types' common/arg.cpp src/models/qwen35.cpp
rg -n 'draft-mtp|creating MTP draft context|cache_type_[kv]' common/speculative.cpp
rg -n 'quantized V cache' src/llama-context.cpp
Pop-Location
$patchUrl = "$raw/patches/bonsai-qsa-engine.patch"
$bytes = (New-Object Net.WebClient).DownloadData($patchUrl)
$bytes.Length
[BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($bytes)).Replace('-','')
# Raw pipe preserves original bytes on Windows PowerShell as well as PowerShell 7.
cmd.exe /d /c "curl.exe -fsSL $patchUrl | git -C E:/Projects/llama.cpp apply --check -"
```

## CPU build plan (PowerShell, unexecuted)

The host has CMake 4.1.2 at `E:\msys64\ucrt64\bin\cmake.exe`. Its help lists the VS 2022 generator. VS Community 2022 17.6.3 is installed with the x64 MSVC 14.36.32532 compiler. Use a fresh build directory to avoid inheriting a GPU backend from another build. MSVC's GGML AVX2 branch sets `/arch:AVX2` and implies FMA/F16C. [Build options and output directory](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/CMakeLists.txt) · [backend defaults](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/ggml/CMakeLists.txt) · [MSVC CPU flags](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/ggml/src/ggml-cpu/CMakeLists.txt) · [tools](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/tools/CMakeLists.txt)

```powershell
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Get-ChildItem "$vs\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe"
$cmake = (Get-Command cmake.exe).Source
& $cmake --version
& $cmake --help | Select-String 'Visual Studio 17 2022'

$src = 'E:\Projects\llama.cpp'
$build = 'E:\Projects\TritFabric\runs\build-m1-avx2'
& $cmake -S $src -B $build -G 'Visual Studio 17 2022' -A x64 -T v143 `
    "-DCMAKE_GENERATOR_INSTANCE=$vs" -DGGML_NATIVE=OFF -DGGML_CPU=ON `
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF `
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_SYCL=OFF -DGGML_OPENCL=OFF `
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF `
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
if ($LASTEXITCODE) { throw 'Configure failed' }
& $cmake --build $build --config Release --target llama-server llama-cli --parallel 6
if ($LASTEXITCODE) { throw 'Build failed' }
```

Expected executables are `E:\Projects\TritFabric\runs\build-m1-avx2\bin\Release\llama-server.exe` and `llama-cli.exe` in the same directory. Building the current pin produces no additional model support.

## 64k A/B invocation after the port

**No working command exists for this GGUF on the audited pin.** These are exact proposed invocations for a maintained build that has acquired PTQ1_0 CPU support and preserved the published patch controls. The CLI options are source-confirmed. Both full CPU runs and the port's environment-variable behavior are **UNVERIFIED**. Use one server process at a time, replay the same tokenized prompt and seed, and allow space within 65,536 tokens for the response. A short prompt only tests startup. [Server arguments](https://github.com/flufy3d/llama.cpp/blob/04134d65f70c5edc655e96a2548c6ceaa2f39ebb/common/arg.cpp) · [QSA switches](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/patches/bonsai-qsa-engine.patch)

```powershell
$server = 'E:\Projects\TritFabric\runs\build-m1-avx2\bin\Release\llama-server.exe'
$model = 'E:\Projects\TritFabric\models\Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf'
$opts = @('-m', $model, '-ngl', '0', '-t', '6', '-c', '65536', '-np', '1',
          '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '--no-context-shift',
          '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
          '--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q8_0',
          '--temp', '0', '--seed', '42')
$env:LLAMA_QSA_BLOCK_KERNEL = '0'
$env:LLAMA_QSA_DENSE = '0'
& $server @opts
# After completing the QSA request and stopping the first server (Ctrl+C):
$env:LLAMA_QSA_DENSE = '1'
& $server @opts
```

Before interpreting A/B results, confirm both contexts report Q8 K/V, the draft context uses the embedded head and proposes tokens, and only the sparse arm builds the indexer selection on long prompts. The published patch labels graph nodes `indexer_top_k` and `kq_mask_qsa`. Measure bytes/token on CPU alongside quality and throughput before drawing a bandwidth conclusion. [Patch](https://huggingface.co/sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF/raw/9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247/patches/bonsai-qsa-engine.patch) · [M1 plan](../plan.md)
