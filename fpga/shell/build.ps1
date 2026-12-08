# Compile the TritFabric flat shell (PowerShell, FPGA host). Run gen_qsys.ps1 first.
#   fpga\shell\build.ps1 [-Stage all|staged|syn|fit|sta|asm|pow] [-Seed N]
#     all     quartus_syn -> quartus_fit -> quartus_sta -> quartus_asm (default)
#     staged  quartus_fit --plan / --place, post-place timing estimate (quartus_sta --snapshot=placed),
#             --route / --finalize, quartus_sta, quartus_asm (synthesis must be done); progress in
#             logs\progress.txt (one line per finished step)
#     pow     quartus_pow (vectorless estimate; after a fit)
# Produces output_files\tf_shell.sof and prints its SHA-256. It NEVER programs the board: JTAG
# loading (quartus_pgm), flash writes and reboots are done by the supervisor separately.
# The assembler occasionally crashes at start-up on this host (DDM_T::verify_token,
# MS-FPGA1768-Hardware-Lab 05_ddr4 README): it is retried once.
param(
  [ValidateSet('all', 'staged', 'syn', 'fit', 'sta', 'asm', 'pow')][string]$Stage = 'all',
  [int]$Seed = -1,
  [string]$LabEnv = "E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\env.ps1"
)
$ErrorActionPreference = 'Stop'
. $LabEnv *> $null
$bin = Join-Path $env:QUARTUS_ROOTDIR 'bin64'
$rev = 'tf_shell'

Push-Location $PSScriptRoot
try {
  New-Item -ItemType Directory -Force logs | Out-Null
  $seedArg = @()
  if ($Seed -ge 0) { $seedArg = @("--seed=$Seed") }
  function Invoke-Step([string]$tool, [string[]]$extra, [string]$tag) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $name = if ($tag) { $tag } else { $tool }
    $log = "logs\$name.log"
    & (Join-Path $bin "$tool.exe") $rev -c $rev @extra *> $log
    $code = $LASTEXITCODE
    $sum = Select-String -Path $log -Pattern "was successful|was unsuccessful|errors?, \d+ warnings?" | Select-Object -Last 2
    $line = ("== {0,-16} exit {1}  {2}  {3}" -f $name, $code, $sw.Elapsed.ToString('hh\:mm\:ss'), (($sum | ForEach-Object { $_.Line.Trim() }) -join ' | '))
    Write-Host $line
    Add-Content -Path logs\progress.txt -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $line)
    return $code
  }
  # step = @(tool, extra args, log tag); a hashtable keeps one-step lists from being unrolled
  $table = @{
    'all'    = @(@('quartus_syn', @(), 'quartus_syn'), @('quartus_fit', $seedArg, 'quartus_fit'),
                 @('quartus_sta', @('--do_report_timing'), 'quartus_sta'), @('quartus_asm', @(), 'quartus_asm'))
    'staged' = @(@('quartus_fit', (@('--plan') + $seedArg), 'fit_plan'), @('quartus_fit', (@('--place') + $seedArg), 'fit_place'),
                 @('quartus_sta', @('--snapshot=placed', '--do_report_timing'), 'sta_placed'),
                 @('quartus_fit', (@('--route') + $seedArg), 'fit_route'), @('quartus_fit', (@('--finalize') + $seedArg), 'fit_finalize'),
                 @('quartus_sta', @('--do_report_timing'), 'quartus_sta'), @('quartus_asm', @(), 'quartus_asm'))
    'syn'    = @(,@('quartus_syn', @(), 'quartus_syn'))
    'fit'    = @(@('quartus_fit', $seedArg, 'quartus_fit'), @('quartus_sta', @('--do_report_timing'), 'quartus_sta'))
    'sta'    = @(,@('quartus_sta', @('--do_report_timing'), 'quartus_sta'))
    'asm'    = @(,@('quartus_asm', @(), 'quartus_asm'))
    'pow'    = @(,@('quartus_pow', @(), 'quartus_pow'))
  }
  $steps = $table[$Stage]
  foreach ($s in $steps) {
    $tool = $s[0]; $extra = [string[]]$s[1]; $tag = $s[2]
    $code = Invoke-Step $tool $extra $tag
    if ($code -ne 0 -and $tool -eq 'quartus_asm') {
      Write-Host '== assembler failed; retrying once'
      $code = Invoke-Step $tool $extra $tag
    }
    if ($code -ne 0 -and $tool -ne 'quartus_sta') { exit $code }
  }
  $sof = "output_files\$rev.sof"
  if (($Stage -eq 'all' -or $Stage -eq 'staged' -or $Stage -eq 'asm') -and (Test-Path $sof)) {
    $h = Get-FileHash -Algorithm SHA256 $sof
    $line = "== $sof  SHA-256 $($h.Hash)  $((Get-Item $sof).Length) bytes"
    Write-Host $line
    Add-Content -Path logs\progress.txt -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $line)
  }
} finally {
  Pop-Location
}
