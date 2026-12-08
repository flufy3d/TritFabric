# Generate the TritFabric shell's Platform Designer system (PowerShell, FPGA host):
#   fpga\shell\gen_qsys.ps1 [-CoreMHz 200.0] [-ScriptOnly]
#   1. writes tf_shell_cfg.tcl (matrix-core clock), runs qsys-script on make_qsys.tcl
#      -> tf_shell_sys.qsys + ip\tf_shell_sys\*.ip (IP_FILE lines appended to tf_shell.qsf)
#   2. qsys-generate (synthesis HDL). Serial generation (--parallel=off): parallel generation
#      hangs on this host (MS-FPGA1768-Hardware-Lab projects/05_ddr4 README, 2026-11-19).
# Uses the Lab environment script (Quartus 25.1 + licence); installs / changes nothing.
param(
  [double]$CoreMHz = 200.0,
  [switch]$ScriptOnly,
  [string]$LabEnv = "E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\env.ps1"
)
$ErrorActionPreference = 'Stop'
. $LabEnv *> $null
$qsys = Join-Path (Split-Path $env:QUARTUS_ROOTDIR -Parent) 'qsys\bin'

Push-Location $PSScriptRoot
try {
  Set-Content -Path tf_shell_cfg.tcl -Value ("set CORE_MHZ {0:F3}" -f $CoreMHz) -Encoding ascii
  # keep BAR0 CLK_HZ (tf_shell parameter CORE_CLK_HZ) equal to the IOPLL output
  $hz = [int64][math]::Round($CoreMHz * 1e6)
  $qsf = Get-Content tf_shell.qsf -Encoding utf8
  $qsf = $qsf -replace '^set_parameter -name CORE_CLK_HZ \d+$', "set_parameter -name CORE_CLK_HZ $hz"
  Set-Content -Path tf_shell.qsf -Value $qsf -Encoding utf8
  Write-Host "clk_core $CoreMHz MHz (CORE_CLK_HZ $hz)"
  Remove-Item -Recurse -Force ip\tf_shell_sys, tf_shell_sys, tf_shell_sys.qsys -ErrorAction SilentlyContinue
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & (Join-Path $qsys 'qsys-script.exe') --script=make_qsys.tcl --quartus-project=tf_shell.qpf *> qsys_script.log
  if ($LASTEXITCODE -ne 0) { Get-Content qsys_script.log | Select-Object -Last 30; throw "qsys-script failed ($LASTEXITCODE)" }
  Write-Host "qsys-script ok ($($sw.Elapsed.ToString('mm\:ss')))"
  # the fitter-only SDC must stay after the IP_FILE lines qsys-script (re)wrote (SDC read order)
  $q = @(Get-Content tf_shell.qsf -Encoding utf8 | Where-Object { $_ -notmatch 'SDC_FILE tf_shell_fit\.sdc' -and $_ -notmatch '^# fitter-only over-constraint' })
  while ($q.Count -gt 0 -and $q[-1] -eq '') { $q = $q[0..($q.Count - 2)] }
  $q += ''
  $q += '# fitter-only over-constraint: must stay after the IP_FILE lines (read after the IP SDC files)'
  $q += 'set_global_assignment -name SDC_FILE tf_shell_fit.sdc'
  Set-Content -Path tf_shell.qsf -Value $q -Encoding utf8
  if (-not $ScriptOnly) {
    & (Join-Path $qsys 'qsys-generate.exe') tf_shell_sys.qsys --quartus-project=tf_shell.qpf `
        --rev=tf_shell --synthesis=VERILOG --parallel=off --family="Arria 10" --part=10AXF40AA *> qsys_generate.log
    if ($LASTEXITCODE -ne 0) { Get-Content qsys_generate.log | Select-Object -Last 40; throw "qsys-generate failed ($LASTEXITCODE)" }
    Write-Host "qsys-generate ok ($($sw.Elapsed.ToString('mm\:ss')))"
  }
} finally {
  Pop-Location
}
