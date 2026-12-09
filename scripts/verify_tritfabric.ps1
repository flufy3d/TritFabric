<#
.SYNOPSIS
    TritFabric one-click build / verify / reproduce (M6, WP-4.0).

.DESCRIPTION
    Configures the toolchain (VS 2022 x64 environment via vcvars64.bat, LLVM 23.1.7 clang-cl / lld-link, CMake >= 3.28 +
    Ninja), then runs one or more verification steps and prints a structured PASS / FAIL table:

      -Mode build    configure (if needed) + build the preset (default: release) from scratch (--clean-first);
                     PASS iff the build succeeds with 0 compiler / linker warnings
      -Mode test     CTest of the preset: -TestSet core (default: every test not labeled `long`, incl. the FPGA mock,
                     ADR 0007 phase-switch, WP-3.3 micro-batch, snapshot / CLI bit-identity and 128k kernel regressions),
                     full (all tests, ~50 min: + oracle ctx4k / ctx8k, snapshot_and_spec, images_split, 128k snapshot)
      -Mode gate-g4  live FPGA 1768: fpga_gate_g4_verify --live --set all; PASS iff 78 / 78 golden vectors with
                     rel L2(exact) == 0, every bandwidth-gated vector >= 30 GB/s DDR4 read, OP_NOP median < 10 us
      -Mode bench    live FPGA 1768: 64k + 128k B = 1 decode (bench_decode_profile, rebalanced decode map, 3 reps x 32
                     steps, 12 threads, HIGH priority) and the 32k cold prefill on the ADR 0007 prefill map (Exact,
                     page-cache warm-up pass first unless -NoWarmUp); regression guards -Min64kTokS / -Min128kTokS /
                     -Max32kPrefillMin
      -Mode all      build -> test -> gate-g4 -> bench (stops after a failed build)

    Logs, JSON and the Markdown summary go to runs/verify/<timestamp>/ (git-ignored). The script never programs, flashes
    or reboots anything; it only talks to an already configured board through the Lab KMDF driver. NOTE: gate-g4
    overwrites DDR4 words (it clears MAP_HASH), so the next FPGA run re-uploads its image (~1 s from the OS cache,
    ~41 s from the HDD) - bench always runs after gate-g4 in -Mode all.

.EXAMPLE
    pwsh -File scripts\verify_tritfabric.ps1 -Mode gate-g4
.EXAMPLE
    pwsh -File scripts\verify_tritfabric.ps1 -Mode test -Preset pgo-use
.EXAMPLE
    pwsh -File scripts\verify_tritfabric.ps1 -Mode all -TestSet full

.NOTES
    Exit code: 0 = every check PASS, 1 = a check FAILED, 2 = environment / setup error.
#>
[CmdletBinding()]
param(
    [ValidateSet('build', 'test', 'gate-g4', 'bench', 'all')]
    [string]$Mode = 'all',
    [ValidateSet('release', 'pgo-use')]
    [string]$Preset = 'release',
    [ValidateSet('core', 'full')]
    [string]$TestSet = 'core',
    [string]$TestRegex = '',                    # optional ctest -R filter (applied on top of -TestSet)
    [switch]$Incremental,                       # build without --clean-first (warning count then covers rebuilt files only)
    [switch]$NoWarmUp,                          # bench: skip the untimed 32k page-cache warm-up prefill
    [string]$FpgaImages = 'runs/fpga-images-rebal',
    [int]$Threads = 12,
    [double]$Min64kTokS = 19.5,                 # M5 measured 20.87 (pgo-use) / 20.80 (release); M6 20.81
    [double]$Min128kTokS = 19.0,                # M6 measured 20.44 (pgo-use, reports/m6-128k-and-hardening.md)
    [double]$Max32kPrefillMin = 6.0,            # M5 WP-3.3 measured 5.49 min (Exact)
    [double]$MinG4GBps = 30.0,
    [double]$MaxNopUs = 10.0,
    [string]$VsVars = '',                       # vcvars64.bat (default: vswhere, then the known install paths)
    [string]$LlvmDir = 'C:\Program Files\LLVM\bin',
    [string]$ExpectLlvm = '23.1.7',
    [string]$ToolsDir = 'E:\msys64\ucrt64\bin', # cmake + ninja (prepended to PATH when present)
    [string]$OutDir = ''
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$HostDir = Join-Path $RepoRoot 'host'
$BuildDir = Join-Path $HostDir ("build\" + $Preset)
$Model = Join-Path $RepoRoot 'models\qwen4-ternary\AitherZeal-35B-v2-PTQ1_0-MoTE.gguf'
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot ('runs\verify\' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Results = New-Object System.Collections.Generic.List[object]
$Utf8 = New-Object System.Text.UTF8Encoding($false)
$PrevConsoleEncoding = [Console]::OutputEncoding
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8   # tritfabric prints UTF-8 generated text

function Add-Result([string]$Step, [string]$Check, [string]$Result, [string]$Value, [string]$Threshold, [string]$Detail = '') {
    $script:Results.Add([pscustomobject]@{ Step = $Step; Check = $Check; Result = $Result; Value = $Value; Threshold = $Threshold; Detail = $Detail })
    $color = if ($Result -eq 'PASS') { 'Green' } elseif ($Result -eq 'FAIL') { 'Red' } else { 'Yellow' }
    Write-Host ("  [{0}] {1} / {2}: {3} (threshold {4}) {5}" -f $Result, $Step, $Check, $Value, $Threshold, $Detail) -ForegroundColor $color
}

function Write-Section([string]$Text) { Write-Host ''; Write-Host ('=== ' + $Text + ' ===') -ForegroundColor Cyan }

# Output of a short native command (stderr dropped) without Windows PowerShell 5.1 turning stderr into a terminating error.
function Get-NativeOutput([scriptblock]$Block) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { return (& $Block 2>$null) } finally { $ErrorActionPreference = $prev }
}

# A UTF-8 log as one string with LF line ends (the logs are written with CRLF).
function Read-Log([string]$Path) { return ([System.IO.File]::ReadAllText($Path) -replace "`r`n", "`n") }

# Runs a native command with stdout + stderr streamed to the console and to a UTF-8 log; returns the exit code.
function Invoke-Logged([string]$Exe, [string[]]$Arguments, [string]$Log, [string]$WorkDir = $RepoRoot, [switch]$Quiet) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'   # native stderr must not become a terminating error (Windows PowerShell 5.1)
    $sw = New-Object System.IO.StreamWriter($Log, $false, $Utf8)
    Push-Location $WorkDir
    try {
        $sw.WriteLine('$ ' + $Exe + ' ' + ($Arguments -join ' '))
        Write-Host ('  $ ' + $Exe + ' ' + ($Arguments -join ' ')) -ForegroundColor DarkGray
        & $Exe @Arguments 2>&1 | ForEach-Object {
            $line = "$_"
            $sw.WriteLine($line)
            if (-not $Quiet) { Write-Host $line }
        }
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
        $sw.Close()
        $ErrorActionPreference = $prev
    }
    return $code
}

# ------------------------------------------------------------------------------------------------
# toolchain environment
# ------------------------------------------------------------------------------------------------
function Initialize-Toolchain {
    Write-Section 'toolchain'
    $vc = $VsVars
    if (-not $vc) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        if (Test-Path $vswhere) {
            $inst = Get-NativeOutput { & $vswhere -latest -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath }
            if ($inst) { $vc = Join-Path ($inst | Select-Object -First 1) 'VC\Auxiliary\Build\vcvars64.bat' }
        }
    }
    if (-not $vc -or -not (Test-Path $vc)) {
        foreach ($root in @('E:\Program Files', 'C:\Program Files', 'D:\Program Files')) {
            foreach ($ed in @('Community', 'Professional', 'Enterprise', 'BuildTools')) {
                $cand = Join-Path $root "Microsoft Visual Studio\2022\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { $vc = $cand; break }
            }
            if ($vc -and (Test-Path $vc)) { break }
        }
    }
    if (-not $vc -or -not (Test-Path $vc)) { throw 'VS 2022 vcvars64.bat not found (pass -VsVars <path>)' }
    # import the vcvars64 environment into this process
    $envDump = Get-NativeOutput { & cmd.exe /c "call `"$vc`" >nul 2>&1 && set" }
    foreach ($ln in $envDump) {
        $i = $ln.IndexOf('=')
        if ($i -gt 0) { [Environment]::SetEnvironmentVariable($ln.Substring(0, $i), $ln.Substring($i + 1), 'Process') }
    }
    if (-not $env:VCToolsInstallDir) { throw "vcvars64.bat did not set up the MSVC environment ($vc)" }
    if (-not (Test-Path (Join-Path $LlvmDir 'clang-cl.exe'))) { throw "clang-cl.exe not found in $LlvmDir (pass -LlvmDir)" }
    $env:PATH = $LlvmDir + ';' + $env:PATH
    if (Test-Path $ToolsDir) { $env:PATH = $ToolsDir + ';' + $env:PATH }
    $clang = (Get-NativeOutput { & (Join-Path $LlvmDir 'clang-cl.exe') --version } | Select-Object -First 1)
    $cmakeV = (Get-NativeOutput { & cmake --version } | Select-Object -First 1)
    $ninja = Get-Command ninja -ErrorAction SilentlyContinue
    Write-Host "  vcvars64 : $vc (VCTools $($env:VCToolsVersion))"
    Write-Host "  clang-cl : $clang"
    Write-Host "  cmake    : $cmakeV; ninja: $(if ($ninja) { $ninja.Source } else { 'MISSING' })"
    if (-not $ninja) { throw 'ninja not found (pass -ToolsDir <dir with cmake.exe / ninja.exe>)' }
    $llvmV = if ($clang -match 'version\s+([\d.]+)') { $Matches[1] } else { "$clang" }
    $okLlvm = $llvmV -eq $ExpectLlvm
    Add-Result 'env' 'LLVM version' $(if ($okLlvm) { 'PASS' } else { 'FAIL' }) $llvmV $ExpectLlvm "clang-cl / lld-link / llvm-profdata from $LlvmDir"
    if ($cmakeV -match '(\d+)\.(\d+)') {
        $okCmake = ([int]$Matches[1] -gt 3) -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -ge 28)
        Add-Result 'env' 'CMake version' $(if ($okCmake) { 'PASS' } else { 'FAIL' }) ($cmakeV -replace '^cmake version\s+', '') '>= 3.28'
    }
    $commit = Get-NativeOutput { & git -C $RepoRoot rev-parse --short HEAD }
    $dirty = @(Get-NativeOutput { & git -C $RepoRoot status --porcelain }).Count
    Write-Host "  repo     : $RepoRoot @ $commit$(if ($dirty) { " (+$dirty uncommitted paths)" })"
    return $okLlvm
}

function Assert-Binary([string]$Name) {
    $p = Join-Path $BuildDir ($Name + '.exe')
    if (-not (Test-Path $p)) { throw "$p not found: run -Mode build -Preset $Preset first" }
    return $p
}

function Test-Board {
    $dev = Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.InstanceId -like 'PCI\VEN_1172&DEV_E003*' }
    if (-not $dev) { return 'FPGA 1768 (PCI 1172:E003) not enumerated: load tf_shell.sof first (this script never programs the board)' }
    if (($dev | Select-Object -First 1).Status -ne 'OK') { return "FPGA 1768 device status $(($dev | Select-Object -First 1).Status)" }
    return ''
}

# ------------------------------------------------------------------------------------------------
# steps
# ------------------------------------------------------------------------------------------------
function Invoke-Build {
    Write-Section "build ($Preset)"
    if ($Preset -eq 'pgo-use' -and -not (Test-Path (Join-Path $RepoRoot 'runs\pgo\tritfabric.profdata'))) {
        Add-Result 'build' 'PGO profile' 'FAIL' 'missing' 'runs/pgo/tritfabric.profdata' 'train with the pgo-gen preset first (see host/README.md)'
        return $false
    }
    if (-not (Test-Path (Join-Path $BuildDir 'CMakeCache.txt'))) {
        $c = Invoke-Logged 'cmake' @('--preset', $Preset) (Join-Path $OutDir "configure_$Preset.log") $HostDir
        if ($c -ne 0) { Add-Result 'build' 'configure' 'FAIL' "exit $c" 'exit 0'; return $false }
    }
    $log = Join-Path $OutDir "build_$Preset.log"
    $cmArgs = @('--build', $BuildDir)
    if (-not $Incremental) { $cmArgs += '--clean-first' }
    $t0 = Get-Date
    $code = Invoke-Logged 'cmake' $cmArgs $log $HostDir -Quiet
    $sec = ((Get-Date) - $t0).TotalSeconds
    $lines = Get-Content -LiteralPath $log -Encoding UTF8
    $objs = @($lines | Where-Object { $_ -match 'Building CXX object' }).Count
    $warn = @($lines | Where-Object { $_ -match '(?i)\bwarning\b' -and $_ -notmatch 'Building CXX object|Linking CXX' })
    $warn | Select-Object -First 20 | ForEach-Object { Write-Host "    $_" -ForegroundColor Yellow }
    $ok = ($code -eq 0) -and ($warn.Count -eq 0)
    Add-Result 'build' "$Preset compile + link" $(if ($code -eq 0) { 'PASS' } else { 'FAIL' }) ("exit $code, {0} objects, {1:N0} s" -f $objs, $sec) 'exit 0' $(if ($Incremental) { 'incremental' } else { 'clean rebuild' })
    Add-Result 'build' "$Preset warnings" $(if ($warn.Count -eq 0) { 'PASS' } else { 'FAIL' }) "$($warn.Count)" '0' "log: $log"
    return $ok
}

function Invoke-Tests {
    Write-Section "test ($Preset, $TestSet)"
    $log = Join-Path $OutDir "ctest_${Preset}_$TestSet.log"
    $ctArgs = @('--test-dir', $BuildDir, '--output-on-failure', '--timeout', '7200')
    if ($TestSet -eq 'core') { $ctArgs += @('-LE', 'long') }
    if ($TestRegex) { $ctArgs += @('-R', $TestRegex) }
    $t0 = Get-Date
    $code = Invoke-Logged 'ctest' $ctArgs $log $HostDir
    $sec = ((Get-Date) - $t0).TotalSeconds
    $summary = Get-Content -LiteralPath $log -Encoding UTF8 | Where-Object { $_ -match 'tests passed, \d+ tests failed out of \d+' } | Select-Object -Last 1
    $failed = @(Get-Content -LiteralPath $log -Encoding UTF8 | Where-Object { $_ -match '\*\*\*Failed|\*\*\*Timeout|\(Failed\)|Exception:' })
    $value = if ($summary) { ($summary.Trim() + (" ({0:N0} s)" -f $sec)) } else { "no summary (exit $code)" }
    $ok = ($code -eq 0) -and ($summary -match '100% tests passed')
    Add-Result 'test' "CTest $TestSet" $(if ($ok) { 'PASS' } else { 'FAIL' }) $value '100% passed' $(if ($failed.Count) { ($failed | Select-Object -First 3) -join ' | ' } else { "log: $log" })
    return $ok
}

function Invoke-GateG4 {
    Write-Section 'gate-g4 (live FPGA 1768)'
    $why = Test-Board
    if ($why) { Add-Result 'gate-g4' 'board' 'FAIL' 'absent' 'PCI 1172:E003 OK' $why; return $false }
    $exe = Assert-Binary 'fpga_gate_g4_verify'
    $golden = Join-Path $RepoRoot 'runs\fpga-golden\vectors'
    if (-not (Test-Path $golden)) {
        Write-Host '  golden vectors missing: regenerating (fpga_pack_weights --verify, fpga_export_golden)'
        $c1 = Invoke-Logged (Assert-Binary 'fpga_pack_weights') @('--model', $Model, '--verify') (Join-Path $OutDir 'pack_weights.log') $RepoRoot -Quiet
        $c2 = Invoke-Logged (Assert-Binary 'fpga_export_golden') @('--model', $Model) (Join-Path $OutDir 'export_golden.log') $RepoRoot -Quiet
        if ($c1 -ne 0 -or $c2 -ne 0) { Add-Result 'gate-g4' 'golden vectors' 'FAIL' "exit $c1 / $c2" 'exit 0'; return $false }
    }
    $json = Join-Path $OutDir 'gate_g4.json'
    $code = Invoke-Logged $exe @('--live', '--set', 'all', '--json', $json) (Join-Path $OutDir 'gate_g4.log') $RepoRoot
    if (-not (Test-Path $json)) { Add-Result 'gate-g4' 'fpga_gate_g4_verify' 'FAIL' "exit $code, no JSON" 'exit 0'; return $false }
    $g = Get-Content -LiteralPath $json -Raw -Encoding UTF8 | ConvertFrom-Json
    $bwCases = @($g.golden.cases | Where-Object { $_.bw_gated })
    $bwMin = if ($bwCases.Count) { ($bwCases | Measure-Object -Property ddr_gbps -Minimum).Minimum } else { 0 }
    $lm = @($g.golden.cases | Where-Object { $_.prefix -like 'lm_head_q6k_B1' -and $_.set -eq 'full' } | Select-Object -First 1)
    $loopOk = @($g.loopback | Where-Object { -not $_.bit_exact }).Count -eq 0
    Add-Result 'gate-g4' 'BAR0 contract' $(if ($g.bar0.ok) { 'PASS' } else { 'FAIL' }) ("shell {0}, {1} MHz, DDR_STATUS {2}" -f $g.bar0.shell_id, ($g.clk_hz / 1e6), $g.bar0.ddr_status) 'ok'
    Add-Result 'gate-g4' 'golden vectors rel L2(exact) == 0' $(if ($g.golden.pass -eq $g.golden.n -and $g.golden.exact_zero -eq $g.golden.n -and $g.golden.n -ge 78) { 'PASS' } else { 'FAIL' }) ("{0}/{1} pass, {2}/{1} exact" -f $g.golden.pass, $g.golden.n, $g.golden.exact_zero) '78/78'
    Add-Result 'gate-g4' 'DDR4 read (bandwidth-gated vectors)' $(if ($bwCases.Count -gt 0 -and $g.golden.bw_pass -eq $g.golden.bw_gated -and $bwMin -ge $MinG4GBps) { 'PASS' } else { 'FAIL' }) ("min {0:N2} GB/s over {1} vectors{2}" -f $bwMin, $bwCases.Count, $(if ($lm.Count) { (", lm_head B1 {0:N2}" -f $lm[0].ddr_gbps) } else { '' })) (">= {0} GB/s" -f $MinG4GBps)
    Add-Result 'gate-g4' 'OP_NOP round trip' $(if ($g.nop.med_us -lt $MaxNopUs) { 'PASS' } else { 'FAIL' }) ("median {0:N2} us, p99 {1:N2} us" -f $g.nop.med_us, $g.nop.p99_us) ("< {0} us" -f $MaxNopUs)
    Add-Result 'gate-g4' 'H2D / D2H loopback' $(if ($loopOk) { 'PASS' } else { 'FAIL' }) (($g.loopback | ForEach-Object { "Ch{0} {1:N2}/{2:N2} GB/s" -f $_.ch, $_.h2d_wall_gbps, $_.d2h_wall_gbps }) -join ', ') 'bit-exact'
    Add-Result 'gate-g4' 'die temperature' 'INFO' ("{0:N1} -> {1:N1} C" -f $g.temp_start_c, $g.temp_end_c) '< 75 C (G4 thermal)'
    return ($code -eq 0) -and [bool]$g.pass
}

function Get-Match([string]$Text, [string]$Pattern) {
    $m = [regex]::Match($Text, $Pattern)
    if ($m.Success) { return $m } else { return $null }
}

function Invoke-Bench {
    Write-Section 'bench (live FPGA 1768)'
    $why = Test-Board
    if ($why) { Add-Result 'bench' 'board' 'FAIL' 'absent' 'PCI 1172:E003 OK' $why; return $false }
    $bench = Assert-Binary 'bench_decode_profile'
    $tf = Assert-Binary 'tritfabric'
    $imgs = Join-Path $RepoRoot $FpgaImages
    if (-not (Test-Path (Join-Path $imgs 'manifest.json'))) { Add-Result 'bench' 'FPGA images' 'FAIL' 'missing' $FpgaImages 'pack with fpga_pack_weights --out-dir'; return $false }
    $fa = @('--fpga', '--fpga-images', $imgs, '--fpga-moe-host-share', '4')
    $ok = $true
    # ---- 64k + 128k B = 1 decode
    $log = Join-Path $OutDir 'bench_decode_64k_128k.log'
    $code = Invoke-Logged $bench ($fa + @('--model', $Model, '--ctx', '65536,131072', '--steps', '32', '--reps', '3', '--warmup', '8', '--threads', "$Threads",
            '--priority', 'high', '--csv', (Join-Path $OutDir 'bench_decode_64k_128k.csv'))) $log $RepoRoot
    $txt = Read-Log $log
    foreach ($ctx in @(65536, 131072)) {
        $m = Get-Match $txt ("=== n_kv {0} \(pools \d+\):.*?\n  decode median ([\d.]+) ms/tok \(([\d.]+) tok/s\)  \[rep medians: ([\d. ]+)\]  bytes/tok ([\d.]+) MB" -f $ctx)
        $f = Get-Match $txt ("(?s)=== n_kv {0} .*?FPGA per step \(medians\): fpga_wait ([\d.]+) ms \| pcie_sync ([\d.]+) ms .*?dev DDR ([\d.]+) MB \| PCIe ([\d.]+) MB" -f $ctx)
        $mem = Get-Match $txt ("(?s)=== n_kv {0} .*?peak working set (\d+) MiB   peak private commit (\d+) MiB" -f $ctx)
        $min = if ($ctx -eq 65536) { $Min64kTokS } else { $Min128kTokS }
        if ($m) {
            $tps = [double]$m.Groups[2].Value
            $detail = "rep medians [$($m.Groups[3].Value.Trim())] ms, host $($m.Groups[4].Value) MB/tok"
            if ($f) { $detail += ", FPGA DDR4 $($f.Groups[3].Value) MB + PCIe $($f.Groups[4].Value) MB/tok, fpga_wait $($f.Groups[1].Value) ms, pcie_sync $($f.Groups[2].Value) ms" }
            if ($mem) { $detail += ", peak WS $($mem.Groups[1].Value) MiB / commit $($mem.Groups[2].Value) MiB" }
            Add-Result 'bench' ("{0}k B=1 decode (FPGA)" -f ($ctx / 1024)) $(if ($tps -ge $min) { 'PASS' } else { 'FAIL' }) ("{0:N2} tok/s ({1} ms/tok)" -f $tps, $m.Groups[1].Value) (">= {0} tok/s" -f $min) $detail
            $ok = $ok -and ($tps -ge $min)
        } else {
            Add-Result 'bench' ("{0}k B=1 decode (FPGA)" -f ($ctx / 1024)) 'FAIL' "no result (exit $code)" (">= {0} tok/s" -f $min) "log: $log"
            $ok = $false
        }
    }
    $replay = $txt -match 'BENCH OK'
    Add-Result 'bench' 'decode replay determinism' $(if ($replay -and $code -eq 0) { 'PASS' } else { 'FAIL' }) $(if ($replay) { 'identical reps' } else { "exit $code" }) 'BENCH OK'
    $ok = $ok -and $replay -and ($code -eq 0)
    # ---- 32k cold prefill, ADR 0007 prefill map (Exact)
    $p32 = Join-Path $RepoRoot 'runs\m2b-quality\ruler32k\prefix.txt'
    if (-not (Test-Path $p32)) {
        Write-Host '  runs/m2b-quality/ruler32k/prefix.txt missing: regenerating the G2b prompts (deterministic, seed 42)'
        $py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
        if (-not (Test-Path $py)) { $py = 'python' }
        $c = Invoke-Logged $py @('-I', (Join-Path $RepoRoot 'benchmarks\run_m2b_32k_quality.py'), 'build') (Join-Path $OutDir 'g2b_build.log') $RepoRoot
        if ($c -ne 0 -or -not (Test-Path $p32)) { Add-Result 'bench' '32k prompt' 'FAIL' "exit $c" 'prefix.txt'; return $false }
    }
    $pf = @('--model', $Model) + $fa + @('--fpga-chunks', '32', '--fpga-prefill', 'auto', '--prompt-file', $p32, '--special', '--n-ctx', '36864',
            '--n-gen', '0', '--threads', "$Threads", '--priority', 'high')
    if (-not $NoWarmUp) {
        Write-Host '  32k page-cache warm-up prefill (untimed; E: is an HDD and CTest / gate-g4 evict GGUF pages)'
        $null = Invoke-Logged $tf $pf (Join-Path $OutDir 'prefill32k_warmup.log') $RepoRoot -Quiet
    }
    $log = Join-Path $OutDir 'prefill32k.log'
    $code = Invoke-Logged $tf ($pf + @('--fpga-temp-log', (Join-Path $OutDir 'prefill32k_temp.csv'))) $log $RepoRoot
    $txt = Read-Log $log
    $m = Get-Match $txt '\[tritfabric\] prefill: (\d+) tokens in ([\d.]+) ms = ([\d.]+) tok/s'
    $sw = Get-Match $txt 'prefill incl\. ADR 0007 phase switches: \d+ tokens in ([\d.]+) ms .*?\(switch in ([\d.]+) ms \+ out ([\d.]+) ms\), peak RSS (\d+) MiB'
    $mb = Get-Match $txt 'interleaved micro-batches: (\d+) of the prefill chunks'
    $by = Get-Match $txt '\[fpga\] prefill bytes/tok: host ([\d.]+) MB \+ FPGA DDR4 ([\d.]+) MB \+ PCIe ([\d.]+) MB = ([\d.]+) MB'
    $tp = Get-Match $txt 'die temperature \(session so far, 1 Hz through the prefill\): start ([\d.]+) C, peak ([\d.]+) C'
    if ($m -and $sw) {
        $minutes = [double]$m.Groups[2].Value / 60000.0
        $detail = "{0} tok, {1} tok/s; ADR 0007 switch in {2} ms + out {3} ms; peak RSS {4} MiB" -f $m.Groups[1].Value, $m.Groups[3].Value, $sw.Groups[2].Value, $sw.Groups[3].Value, $sw.Groups[4].Value
        if ($mb) { $detail += "; $($mb.Groups[1].Value) micro-batched chunks" }
        if ($by) { $detail += "; host $($by.Groups[1].Value) + DDR4 $($by.Groups[2].Value) + PCIe $($by.Groups[3].Value) MB/tok" }
        if ($tp) { $detail += "; die $($tp.Groups[1].Value) -> peak $($tp.Groups[2].Value) C" }
        Add-Result 'bench' '32k cold prefill (ADR 0007, Exact)' $(if ($minutes -le $Max32kPrefillMin -and $code -eq 0) { 'PASS' } else { 'FAIL' }) ("{0:N2} min" -f $minutes) ("<= {0} min" -f $Max32kPrefillMin) $detail
        $ok = $ok -and ($minutes -le $Max32kPrefillMin) -and ($code -eq 0)
    } else {
        Add-Result 'bench' '32k cold prefill (ADR 0007, Exact)' 'FAIL' $(if ($m) { 'no ADR 0007 phase switch' } else { "no result (exit $code)" }) ("<= {0} min" -f $Max32kPrefillMin) "log: $log"
        $ok = $false
    }
    return $ok
}

# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------
$exitCode = 0
try {
    Write-Host "TritFabric verify: mode $Mode, preset $Preset, out $OutDir"
    $null = Initialize-Toolchain
    $steps = if ($Mode -eq 'all') { @('build', 'test', 'gate-g4', 'bench') } else { @($Mode) }
    foreach ($s in $steps) {
        $ok = switch ($s) {
            'build' { Invoke-Build }
            'test' { Invoke-Tests }
            'gate-g4' { Invoke-GateG4 }
            'bench' { Invoke-Bench }
        }
        if ($s -eq 'build' -and -not $ok -and $Mode -eq 'all') {
            Add-Result 'all' 'remaining steps' 'SKIP' 'build failed' '-'
            break
        }
    }
    if (@($Results | Where-Object { $_.Result -eq 'FAIL' }).Count -gt 0) { $exitCode = 1 }
} catch {
    Write-Host ("ERROR: " + $_.Exception.Message) -ForegroundColor Red
    Add-Result 'setup' 'environment' 'FAIL' $_.Exception.Message '-'
    $exitCode = 2
} finally {
    [Console]::OutputEncoding = $PrevConsoleEncoding
}

Write-Section 'summary'
$Results | Format-Table -AutoSize -Wrap Step, Check, Result, Value, Threshold | Out-String -Width 220 | Write-Host
$verdict = if ($exitCode -eq 0) { 'PASS' } else { 'FAIL' }
$md = New-Object System.Text.StringBuilder
[void]$md.AppendLine("# TritFabric verify ($Mode, $Preset) - $verdict")
[void]$md.AppendLine('')
[void]$md.AppendLine("$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), commit $(Get-NativeOutput { & git -C $RepoRoot rev-parse --short HEAD }), logs: $OutDir")
[void]$md.AppendLine('')
[void]$md.AppendLine('| Step | Check | Result | Value | Threshold | Detail |')
[void]$md.AppendLine('|---|---|---|---|---|---|')
foreach ($r in $Results) { [void]$md.AppendLine("| $($r.Step) | $($r.Check) | **$($r.Result)** | $($r.Value) | $($r.Threshold) | $($r.Detail) |") }
[System.IO.File]::WriteAllText((Join-Path $OutDir 'summary.md'), $md.ToString(), $Utf8)
[System.IO.File]::WriteAllText((Join-Path $OutDir 'summary.json'), ((@{ mode = $Mode; preset = $Preset; verdict = $verdict; results = $Results } | ConvertTo-Json -Depth 4)), $Utf8)
Write-Host ("verdict: {0} (exit {1}); summary: {2}" -f $verdict, $exitCode, (Join-Path $OutDir 'summary.md')) -ForegroundColor $(if ($exitCode -eq 0) { 'Green' } else { 'Red' })
exit $exitCode
