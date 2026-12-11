<#
.SYNOPSIS
    TritFabric one-click LLM server: start / stop / status of tritfabric_server.exe (OpenAI-compatible API).

.DESCRIPTION
    Starts the server in the background, waits until it answers /health and prints the endpoint:

      pwsh -File scripts\start_server.ps1            start (no-op when it already runs)
      pwsh -File scripts\start_server.ps1 -Status    is it up, what is it doing (GET /stats)
      pwsh -File scripts\start_server.ps1 -Stop      graceful stop (parks the conversation in the disk cache)
      pwsh -File scripts\start_server.ps1 -Restart   stop, then start with the given options

    Backend: -Backend auto (default) uses the FPGA 1768 when the board enumerates (PCI 1172:E003, tf_shell.sof
    programmed) and the pre-packed DDR4 images exist, otherwise the host-only engine; fpga / host force one.
    The script never programs or flashes the board.

    Binary: a prebuilt bin\tritfabric_server.exe (GitHub release package) is used when present; otherwise it is
    built on demand (cmake preset, target tritfabric_server). -Preset release / pgo-use always uses the source build.
    Logs go to runs\server\server-<timestamp>.log, the PID / port record to runs\server\server.json and prefix
    snapshots to runs\server-cache\ (all git-ignored).

.EXAMPLE
    pwsh -File scripts\start_server.ps1
.EXAMPLE
    pwsh -File scripts\start_server.ps1 -BindHost 0.0.0.0 -ApiKey (New-Guid).Guid -Ctx 131072
.EXAMPLE
    pwsh -File scripts\start_server.ps1 -Foreground -Backend host

.NOTES
    Exit code: 0 = running / stopped as asked, 1 = the server did not come up, 2 = environment / setup error.
#>
[CmdletBinding()]
param(
    [switch]$Stop,
    [switch]$Status,
    [switch]$Restart,
    [switch]$Foreground,                        # run in this console (Ctrl+C stops it) instead of the background
    [int]$Port = 8080,
    [string]$BindHost = '127.0.0.1',            # 0.0.0.0 = every interface (use -ApiKey)
    [string]$ApiKey = '',
    [string]$Alias = 'aitherzeal-35b',          # model id reported by /v1/models
    [int]$Ctx = 65536,                          # context window (131072 supported: +0.77 GiB of Q8 KV)
    [int]$Threads = 6,                          # decode threads: one per physical core (12: ~10 % faster, every logical CPU busy)
    [int]$PrefillThreads = 12,                  # prompt processing is 2.5x faster on all 12 logical CPUs
    [ValidateSet('auto', 'fpga', 'host')]
    [string]$Backend = 'auto',
    [ValidateSet('auto', 'release', 'pgo-use')]
    [string]$Preset = 'auto',                   # auto: bin\ (release package), else pgo-use when built, else release
    [ValidateSet('off', 'low', 'high', 'xhigh')]
    [string]$Effort = 'high',                   # reasoning effort of requests that do not ask for one
    [int]$SpecK = 3,                            # lossless n-gram speculation drafts per step (0 = off)
    [double]$CacheGb = 8,                       # disk budget of the prefix snapshot cache (0 = off)
    [string]$CacheDir = 'runs\server-cache',
    [string]$FpgaImages = 'runs\fpga-images-rebal',
    [string]$Model = '',                        # GGUF path; default: $env:TRITFABRIC_MODEL, else -ModelDir, else models\qwen4-ternary
    [string]$ModelDir = 'C:\TritFabric\models',  # preferred model location: keep the GGUF on an SSD (see docs/server.md)
    [string]$Mmproj = 'auto',                   # image input: the vision projector GGUF. auto = the mmproj-Qwen4-35B-A3B-*.gguf next to the model (none: text only); off = text only
    [int]$ImageMaxTokens = 1024,                # larger pictures are scaled down to this many tokens (one per 32 x 32 pixels)
    [ValidateSet('normal', 'high')]
    [string]$Priority = 'high',                 # normal: other busy processes preempt the engine's spinning threads (slow)
    [string]$ExtraArgs = '',                    # more tritfabric_server.exe options, e.g. -ExtraArgs '--temp 0.7 --top-k 40'
    [int]$StartTimeoutS = 600,
    [string]$VsVars = '',
    [string]$LlvmDir = 'C:\Program Files\LLVM\bin',
    [string]$ToolsDir = 'E:\msys64\ucrt64\bin'
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$HostDir = Join-Path $RepoRoot 'host'
$RunDir = Join-Path $RepoRoot 'runs\server'
$StateFile = Join-Path $RunDir 'server.json'
$ModelName = 'AitherZeal-35B-v2-PTQ1_0-MoTE.gguf'
if (-not $Model -and $env:TRITFABRIC_MODEL) { $Model = $env:TRITFABRIC_MODEL }
if (-not $Model -and $ModelDir -and (Test-Path (Join-Path $ModelDir $ModelName))) { $Model = Join-Path $ModelDir $ModelName }
if (-not $Model) { $Model = Join-Path $RepoRoot (Join-Path 'models\qwen4-ternary' $ModelName) }
# image input: the model's vision projector (a separate GGUF of the same Hugging Face repository). The server maps it when
# the first image arrives, so a text-only session pays nothing for it. Q8_0 is the smaller and faster of the two.
$MmprojPath = ''
if ($Mmproj -eq 'auto') {
    foreach ($dir in @((Split-Path $Model -Parent), $ModelDir, (Join-Path $RepoRoot 'models\qwen4-ternary'))) {
        foreach ($name in @('mmproj-Qwen4-35B-A3B-Q8_0.gguf', 'mmproj-Qwen4-35B-A3B-F16.gguf')) {
            if (-not $MmprojPath -and $dir -and (Test-Path (Join-Path $dir $name))) { $MmprojPath = Join-Path $dir $name }
        }
    }
} elseif ($Mmproj -and $Mmproj -ne 'off') {
    $MmprojPath = $Mmproj
}
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

function Get-State {
    if (-not (Test-Path $StateFile)) { return $null }
    try { $s = Get-Content $StateFile -Raw | ConvertFrom-Json } catch { return $null }
    $p = Get-Process -Id $s.pid -ErrorAction SilentlyContinue
    if (-not $p -or $p.ProcessName -ne 'tritfabric_server') { return $null }
    return $s
}

function Invoke-Api([string]$Method, [string]$Url, [string]$Key, [int]$TimeoutSec = 5) {
    $headers = @{}
    if ($Key) { $headers['Authorization'] = "Bearer $Key" }
    return Invoke-RestMethod -Method $Method -Uri $Url -Headers $headers -TimeoutSec $TimeoutSec
}

function Get-LocalUrl($s) {
    $h = if ($s.host -eq '0.0.0.0' -or $s.host -eq '::') { '127.0.0.1' } else { $s.host }
    return "http://${h}:$($s.port)"
}

function Stop-Server {
    $s = Get-State
    if (-not $s) { Write-Host 'tritfabric_server is not running.'; return }
    Write-Host "Stopping tritfabric_server (PID $($s.pid)) ..."
    try { Invoke-Api 'POST' ((Get-LocalUrl $s) + '/admin/shutdown') $s.apiKey | Out-Null } catch { Write-Host "  shutdown request failed ($($_.Exception.Message)); terminating the process" }
    $p = Get-Process -Id $s.pid -ErrorAction SilentlyContinue
    if ($p -and -not $p.WaitForExit(90000)) {
        Write-Host '  still running after 90 s: terminating'
        Stop-Process -Id $s.pid -Force -Confirm:$false
    }
    Remove-Item $StateFile -Force -ErrorAction SilentlyContinue
    Write-Host 'Stopped.'
}

function Show-Status {
    $s = Get-State
    if (-not $s) { Write-Host 'tritfabric_server is not running.'; return $false }
    $url = Get-LocalUrl $s
    Write-Host "tritfabric_server: PID $($s.pid), $url/v1, backend $($s.backend), log $($s.log)"
    try {
        $st = Invoke-Api 'GET' "$url/stats" $s.apiKey
        $st | ConvertTo-Json -Depth 5 | Write-Host
    } catch { Write-Host "  /stats did not answer: $($_.Exception.Message)" }
    return $true
}

function Initialize-Toolchain {
    $vc = $VsVars
    if (-not $vc) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path $vswhere) {
            $inst = & $vswhere -latest -products * -property installationPath 2>$null
            if ($inst) { $vc = Join-Path ($inst | Select-Object -First 1) 'VC\Auxiliary\Build\vcvars64.bat' }
        }
    }
    if (-not $vc -or -not (Test-Path $vc)) {
        foreach ($root in @('C:\Program Files', 'D:\Program Files', 'E:\Program Files')) {
            foreach ($ed in @('Community', 'Professional', 'Enterprise', 'BuildTools')) {
                $cand = Join-Path $root "Microsoft Visual Studio\2022\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { $vc = $cand }
            }
        }
    }
    if (-not $vc -or -not (Test-Path $vc)) { throw 'VS 2022 vcvars64.bat not found (pass -VsVars <path>)' }
    cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path ("env:" + $Matches[1]) -Value $Matches[2] }
    }
    foreach ($d in @($LlvmDir, $ToolsDir)) { if (Test-Path $d) { $env:PATH = "$d;$env:PATH" } }
}

function Build-Server([string]$BuildPreset) {
    Write-Host "Building tritfabric_server ($BuildPreset preset) ..."
    Initialize-Toolchain
    Push-Location $HostDir
    try {
        if (-not (Test-Path (Join-Path $HostDir "build\$BuildPreset\build.ninja"))) {
            & cmake --preset $BuildPreset | Out-Host
            if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }
        }
        & cmake --build "build\$BuildPreset" --target tritfabric_server | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'build failed' }
    } finally { Pop-Location }
}

function Test-Board {
    try {
        $dev = Get-PnpDevice -PresentOnly -ErrorAction Stop | Where-Object { $_.InstanceId -match 'VEN_1172&DEV_E003' -and $_.Status -eq 'OK' }
        return [bool]$dev
    } catch { return $false }
}

# ---------------------------------------------------------------------------------------------------------------------
if ($Status) { if (Show-Status) { exit 0 } else { exit 1 } }
if ($Stop) { Stop-Server; exit 0 }
if ($Restart) { Stop-Server }

$running = Get-State
if ($running) {
    Write-Host "tritfabric_server already runs (PID $($running.pid)) at $(Get-LocalUrl $running)/v1 - use -Restart to apply new options."
    exit 0
}

try {
    if (-not (Test-Path $Model)) {
        throw "model not found: $Model`n  Place $ModelName in $ModelDir (an SSD) or in models\qwen4-ternary (see models\README.md), or pass -Model <path>."
    }
    # the 13.1 GiB PLE n-gram table is read 16 rows per token at random offsets: from a hard disk that is the bottleneck
    try {
        $letter = (Resolve-Path $Model).Drive.Name
        $media = (Get-Partition -DriveLetter $letter -ErrorAction Stop | Get-Disk | Get-PhysicalDisk).MediaType
        if ($media -eq 'HDD') {
            Write-Host "NOTE: the model is on a hard disk (${letter}:). New text will decode at 6 - 10 tok/s instead of ~16 because PLE rows are" -ForegroundColor Yellow
            Write-Host "      disk seeks. Copy $ModelName to an SSD, e.g. $ModelDir (picked up automatically), or pass -Model." -ForegroundColor Yellow
        }
    } catch { }
    # ---- binary
    $presetUse = $Preset
    $prebuilt = Join-Path $RepoRoot 'bin\tritfabric_server.exe'
    if ($Preset -eq 'auto' -and (Test-Path $prebuilt)) {
        $presetUse = 'prebuilt'
        $exe = $prebuilt
    } else {
        if ($Preset -eq 'auto') {
            $presetUse = if (Test-Path (Join-Path $HostDir 'build\pgo-use\tritfabric_server.exe')) { 'pgo-use' } else { 'release' }
        }
        $exe = Join-Path $HostDir "build\$presetUse\tritfabric_server.exe"
        if (-not (Test-Path $exe)) { Build-Server $presetUse }
    }
    if (-not (Test-Path $exe)) { throw "build did not produce $exe" }

    # ---- backend
    $images = if ([System.IO.Path]::IsPathRooted($FpgaImages)) { $FpgaImages } else { Join-Path $RepoRoot $FpgaImages }
    $haveImages = Test-Path (Join-Path $images 'manifest.json')
    $useFpga = $false
    if ($Backend -eq 'fpga') {
        if (-not (Test-Board)) { throw 'FPGA 1768 not found (PCI 1172:E003): program tf_shell.sof and let the host re-enumerate it, or use -Backend host' }
        if (-not $haveImages) { throw "FPGA DDR4 images not found in $images (README: fpga_pack_weights --out-dir ...)" }
        $useFpga = $true
    } elseif ($Backend -eq 'auto') {
        $board = Test-Board
        $useFpga = $board -and $haveImages
        if (-not $board) { Write-Host 'FPGA 1768 not present (PCI 1172:E003): starting the host-only engine.' -ForegroundColor Yellow }
        elseif (-not $haveImages) { Write-Host "FPGA board present but no DDR4 images in ${images}: starting the host-only engine." -ForegroundColor Yellow }
    }
    $backendName = if ($useFpga) { 'host+fpga1768' } else { 'host' }

    $srvArgs = @('--model', $Model, '--host', $BindHost, '--port', "$Port", '--alias', $Alias, '--n-ctx', "$Ctx", '--threads', "$Threads", '--threads-prefill', "$PrefillThreads",
        '--spec-ngram', "$SpecK", '--reasoning-effort', $Effort, '--cache-dir', $CacheDir,
        '--cache-max-gb', $CacheGb.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    if ($ApiKey) { $srvArgs += @('--api-key', $ApiKey) }
    if ($useFpga) { $srvArgs += @('--fpga', '--fpga-images', $images, '--fpga-moe-host-share', '4', '--fpga-chunks', '32', '--fpga-prefill', 'auto') }
    if ($MmprojPath) {
        if (-not (Test-Path $MmprojPath)) { throw "vision projector not found: $MmprojPath (pass -Mmproj off for a text-only server)" }
        $srvArgs += @('--mmproj', $MmprojPath, '--image-max-tokens', "$ImageMaxTokens")
    }
    $srvArgs += @('--priority', $Priority)
    if ($ExtraArgs) { $srvArgs += @($ExtraArgs -split '\s+' | Where-Object { $_ }) }

    if ($Foreground) {
        Write-Host "Starting tritfabric_server ($backendName, $presetUse) in the foreground; Ctrl+C stops it."
        Push-Location $RepoRoot
        try { & $exe @srvArgs; exit $LASTEXITCODE } finally { Pop-Location }
    }

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $log = Join-Path $RunDir "server-$stamp.log"
    $srvArgs += @('--log-file', $log)
    $quoted = $srvArgs | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }
    Write-Host "Starting tritfabric_server ($backendName, $presetUse build, n_ctx $Ctx, port $Port) ..."
    # created through WMI, not as a child of this shell: the server inherits no handles (piping this script's output
    # does not wait for it) and it outlives the terminal that started it. ShowWindow = 0 (SW_HIDE): no console window
    # on the desktop; the log file and -Status show what it does.
    $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = ('"' + $exe + '" ' + ($quoted -join ' ')); CurrentDirectory = $RepoRoot; ProcessStartupInformation = $startup }
    if ($created.ReturnValue -ne 0) { throw "could not start $exe (Win32_Process.Create returned $($created.ReturnValue))" }
    $proc = Get-Process -Id $created.ProcessId -ErrorAction SilentlyContinue
    [pscustomobject]@{ pid = [int]$created.ProcessId; port = $Port; host = $BindHost; apiKey = $ApiKey; alias = $Alias; backend = $backendName; log = $log; started = $stamp } |
        ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8

    $probe = if ($BindHost -eq '0.0.0.0' -or $BindHost -eq '::') { '127.0.0.1' } else { $BindHost }
    $url = "http://${probe}:$Port"
    $deadline = (Get-Date).AddSeconds($StartTimeoutS)
    $up = $false
    while ((Get-Date) -lt $deadline) {
        if (-not $proc -or $proc.HasExited) { break }
        try { Invoke-Api 'GET' "$url/health" '' 2 | Out-Null; $up = $true; break } catch { Start-Sleep -Milliseconds 1000 }
    }
    if (-not $up) {
        Write-Host 'tritfabric_server did not come up. Last log lines:' -ForegroundColor Red
        if (Test-Path $log) { Get-Content $log -Tail 25 | ForEach-Object { Write-Host "  $_" } }
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -Confirm:$false }
        Remove-Item $StateFile -Force -ErrorAction SilentlyContinue
        exit 1
    }
    Write-Host ''
    Write-Host "tritfabric_server is up (PID $($created.ProcessId), $backendName)." -ForegroundColor Green
    Write-Host "  OpenAI base URL : $url/v1"
    Write-Host "  model file      : $Model"
    Write-Host "  model id        : $Alias   (reasoning effort per request: reasoning_effort = off | low | high | xhigh)"
    if ($MmprojPath) { Write-Host "  image input     : $MmprojPath (up to $ImageMaxTokens tokens per image; loaded by the first image)" }
    else { Write-Host '  image input     : off (no mmproj-Qwen4-35B-A3B-*.gguf next to the model; see models\README.md)' }
    if ($ApiKey) { Write-Host '  API key         : required (Authorization: Bearer <key>)' }
    Write-Host "  log             : $log"
    Write-Host "  status / stop   : pwsh -File scripts\start_server.ps1 -Status | -Stop"
    Write-Host ''
    Write-Host '  try it:'
    Write-Host ("    curl $url/v1/chat/completions -H `"Content-Type: application/json`" -d `"{\`"model\`":\`"$Alias\`",\`"messages\`":[{\`"role\`":\`"user\`",\`"content\`":\`"Hello!\`"}]}`"")
    exit 0
} catch {
    Write-Host "start_server: $($_.Exception.Message)" -ForegroundColor Red
    exit 2
}
