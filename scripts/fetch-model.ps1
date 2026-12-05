# Fetch only the M1 GGUF. Pinned Hugging Face LFS metadata is recorded in the manifest.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repository = 'sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF'
$revision = '9c2690fcfd5dc0b1b7aec70da6f2f7cf2f29d247'
$name = 'Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf'
$expectedBytes = [long]6442564320
$expectedHash = 'c800d52b78c1eeda904ca8a7b25e2f31c4f51733b60dd306db672773f12b7b68'
$url = "https://huggingface.co/$repository/resolve/$revision/$name"
$directory = Join-Path (Split-Path -Parent $PSScriptRoot) 'models'
$null = [IO.Directory]::CreateDirectory($directory)
$destination = Join-Path $directory $name

function Assert-ModelFile([string]$Path) {
    $bytes = (Get-Item -LiteralPath $Path).Length
    if ($bytes -ne $expectedBytes) {
        throw "Size mismatch for $Path ($bytes bytes, expected $expectedBytes)."
    }
    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($hash -ne $expectedHash) {
        throw "SHA256 mismatch for $Path ($hash, expected $expectedHash)."
    }
}

if (Test-Path -LiteralPath $destination) {
    Assert-ModelFile $destination
} else {
    $partial = "$destination.$([Guid]::NewGuid()).part"
    try {
        & curl.exe --fail --location --retry 3 --output $partial $url
        if ($LASTEXITCODE -ne 0) { throw "curl.exe exited with code $LASTEXITCODE." }
        Assert-ModelFile $partial
        try {
            [IO.File]::Move($partial, $destination)
        } catch [IO.IOException] {
            # Another fetch may have published the same file.
            if (-not [IO.File]::Exists($destination)) { throw }
            Assert-ModelFile $destination
        }
    } finally {
        if ([IO.File]::Exists($partial)) { [IO.File]::Delete($partial) }
    }
}
Write-Output "Verified $destination ($expectedBytes bytes, SHA256 $expectedHash)"
