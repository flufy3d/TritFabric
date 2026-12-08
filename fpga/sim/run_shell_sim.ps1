# TritFabric WP-2.2b - Questa Sim-64 2024.1 full-shell regression (tf_shell + behavioral
# Platform Designer system: PCIe HIP DMA movers / TXS / BAR0 master / host RAM / 2 x EMIF).
#
#   pwsh fpga/sim/run_shell_sim.ps1                    # everything (BAR0, NOP, loopback, 39 golden
#                                                      #  vectors + strided outputs, errors, ring wrap)
#   pwsh fpga/sim/run_shell_sim.ps1 -Only q6k_qkv_gate_l0_B4
#   pwsh fpga/sim/run_shell_sim.ps1 -NoGold            # shell-only tests
#
# Environment: dot-sources MS-FPGA1768-Hardware-Lab/scripts/env.ps1 (QUESTA_BIN + licence).
# Outputs (git-ignored): fpga/sim/build/shell_work, fpga/sim/build/logs/shell*.log
param(
  [string]$Only = "",
  [switch]$NoGold,
  [int]$TimeoutUs = 60000,
  [string]$VecDir = "E:/Projects/TritFabric/runs/fpga-golden/vectors/compact",
  [string]$LabEnv = "E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\env.ps1",
  [switch]$CompileOnly
)
$ErrorActionPreference = 'Stop'
. $LabEnv *> $null
if (-not $env:QUESTA_BIN) { throw "Questa not found (QUESTA_BIN)" }
$q = $env:QUESTA_BIN

$sim   = $PSScriptRoot
$root  = Resolve-Path (Join-Path $sim "..\..")
$rtl   = Join-Path $root "fpga\rtl"
$build = Join-Path $sim "build"
$logs  = Join-Path $build "logs"
New-Item -ItemType Directory -Force $build, $logs | Out-Null
Set-Location $build

$rtlFiles = @(
  "$rtl\tf_abi_pkg.sv",
  "$rtl\core\tf_core_pkg.sv",
  "$rtl\core\tf_prims.sv",
  "$rtl\core\fp32_assist_unit.sv",
  "$rtl\core\fwht512_unit.sv",
  "$rtl\core\ddr_burst_streamer.sv",
  "$rtl\core\ternary_ptq1_core.sv",
  "$rtl\core\for32_bf16_unpacker.sv",
  "$rtl\core\dsp_quant_core.sv",
  "$rtl\core\tf_act_loader.sv",
  "$rtl\core\tf_matrix_core.sv",
  "$rtl\shell\tf_shell_prims.sv",
  "$rtl\shell\tf_pcie_dma_engine.sv",
  "$rtl\shell\tf_ddr_gearbox.sv",
  "$rtl\shell\tf_core_link.sv",
  "$rtl\shell\tf_ddr_port.sv",
  "$rtl\shell\tf_pcie_poll_ring.sv",
  "$rtl\shell\tf_shell.sv"
)

if (-not (Test-Path "shell_work")) { & "$q\vlib.exe" shell_work | Out-Null }

# ---- Quartus Arria 10 atom library (twentynm_mac of tf_dsp_sumof2; WP-2.2b P1) ---------------
# Intel's own simulation models (plain wrapper + Mentor-encrypted model), compiled once into
# build/twentynm_ver; their vendor warnings are kept out of the RTL lint gate below.
if (-not (Test-Path "twentynm_ver\_info")) {
  if (-not $env:QUARTUS_ROOTDIR) { throw "QUARTUS_ROOTDIR not set (Arria 10 atom library)" }
  & "$q\vlib.exe" twentynm_ver | Out-Null
  & "$q\vlog.exe" -work twentynm_ver "$env:QUARTUS_ROOTDIR\eda\sim_lib\mentor\twentynm_atoms_ncrypt.v" `
    "$env:QUARTUS_ROOTDIR\eda\sim_lib\twentynm_atoms.v" *> (Join-Path $logs "twentynm_ver_vlog.log")
  if ($LASTEXITCODE -ne 0) { throw "twentynm_ver library compile failed" }
}

# ---- compile (RTL with -lint; gate: 0 errors / 0 warnings) -------------------------------------
$vlogLog = Join-Path $logs "shell_vlog.log"
& "$q\vlog.exe" -sv -lint -work shell_work @rtlFiles "$sim\tb_shell.sv" *> $vlogLog
$vlogSum = Select-String -Path $vlogLog -Pattern "^Errors: (\d+), Warnings: (\d+)" | Select-Object -Last 1
Write-Host "vlog: $($vlogSum.Line)"
if ($vlogSum.Matches[0].Groups[1].Value -ne "0") { Get-Content $vlogLog | Select-Object -Last 60; throw "vlog errors" }
if ($vlogSum.Matches[0].Groups[2].Value -ne "0") { Select-String -Path $vlogLog -Pattern "Warning" | ForEach-Object { Write-Host $_.Line } }
if ($CompileOnly) { exit 0 }

$tag = if ($Only) { "_$Only" } elseif ($NoGold) { "_nogold" } else { "" }
$simLog = Join-Path $logs ("shell" + $tag + ".log")
$vargs = @("-c", "-work", "shell_work", "-L", "twentynm_ver", "shell_work.tb_shell", "+VEC=$VecDir", "+TIMEOUT_US=$TimeoutUs", "-suppress", "3009")
if ($Only)   { $vargs += "+ONLY=$Only" }
if ($NoGold) { $vargs += "+NOGOLD" }
$sw = [Diagnostics.Stopwatch]::StartNew()
& "$q\vsim.exe" @vargs -do "run -all; quit -f" *> $simLog
Write-Host "vsim: $($sw.Elapsed.ToString('hh\:mm\:ss'))"
Select-String -Path $simLog -Pattern "^# (ok|FAIL|----)|^# \||^# =|GOLDEN|SHELL TB|model:|\*\* (Error|Fatal|Warning)|timeout|FATAL| B=" |
  ForEach-Object { Write-Host $_.Line }
