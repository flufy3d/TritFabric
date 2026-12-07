# TritFabric WP-2.2a - Questa Sim-64 2024.1 regression for the matrix core.
#
#   pwsh fpga/sim/run_sim.ps1                 # FP32 unit tests + all 39 compact golden vectors
#   pwsh fpga/sim/run_sim.ps1 -Only q4k_attn_q_l3_B4
#   pwsh fpga/sim/run_sim.ps1 -FpUnits        # FP32 / FWHT / Q8_0 unit tests only
#   pwsh fpga/sim/run_sim.ps1 -Golden         # golden vectors only
#
# Environment: dot-sources MS-FPGA1768-Hardware-Lab/scripts/env.ps1 (QUESTA_BIN + licence).
# Outputs (git-ignored): fpga/sim/build/{work, fpunit, logs}, report CSV in fpga/sim/build/logs.
param(
  [string]$Only = "",
  [switch]$FpUnits,
  [switch]$Golden,
  [int]$Lat = 24,
  [int]$Stall = 15,
  [string]$VecDir = "E:/Projects/TritFabric/runs/fpga-golden/vectors/compact",
  [string]$FullDir = "E:/Projects/TritFabric/runs/fpga-golden/vectors/full",
  [string]$LabEnv = "E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\env.ps1",
  [int]$FpN = 100000,
  [int]$Limit = 400000,
  [int]$Mon = 20000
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
  "$rtl\core\tf_matrix_core.sv"
)

if (-not (Test-Path "work")) { & "$q\vlib.exe" work | Out-Null }

# ---- compile (RTL with -lint; the gate is 0 errors / 0 warnings) ------------------------------
$vlogLog = Join-Path $logs "vlog.log"
& "$q\vlog.exe" -sv -lint -work work @rtlFiles "$sim\tb_fp32_units.sv" "$sim\tb_matrix_core.sv" *> $vlogLog
$vlogSum = Select-String -Path $vlogLog -Pattern "^Errors: (\d+), Warnings: (\d+)" | Select-Object -Last 1
Write-Host "vlog: $($vlogSum.Line)"
if ($vlogSum.Matches[0].Groups[1].Value -ne "0") { Get-Content $vlogLog | Select-Object -Last 40; throw "vlog errors" }

$runFp = $FpUnits -or (-not $Golden -and $Only -eq "")
$runGv = $Golden -or (-not $FpUnits)

if ($runFp) {
  # ---- x86 reference vectors (same SSE/AVX2/FMA/F16C instructions as M3) ----------------------
  $fp = Join-Path $build "fpunit"
  New-Item -ItemType Directory -Force $fp | Out-Null
  $exe = Join-Path $fp "fp32_ref_gen.exe"
  $env:MSYS2_ARG_CONV_EXCL = "*"
  & "C:\Program Files\LLVM\bin\clang-cl.exe" /nologo /O2 /arch:AVX2 /fp:precise /EHsc "$sim\ref\fp32_ref_gen.cpp" "/Fe:$exe" "/Fo:$fp\\" | Out-Null
  & $exe $fp $FpN | Out-Null
  $fpLog = Join-Path $logs "fp32_units.log"
  & "$q\vsim.exe" -c work.tb_fp32_units "+FPDIR=$($fp -replace '\\','/')" "+FULLDIR=$FullDir" -do "run -all; quit -f" *> $fpLog
  Select-String -Path $fpLog -Pattern "^# \[|UNIT TESTS|\*\* (Error|Warning)" | ForEach-Object { Write-Host $_.Line }
}

if ($runGv) {
  $gvLog = Join-Path $logs ("golden" + ($(if ($Only) { "_$Only" } else { "" })) + ".log")
  $csv   = Join-Path $logs ("golden" + ($(if ($Only) { "_$Only" } else { "" })) + ".csv")
  $args  = @("-c", "work.tb_matrix_core", "+VEC=$VecDir", "+LAT=$Lat", "+STALL=$Stall", "+LIMIT=$Limit", "+MON=$Mon",
             "+REPORT=$($csv -replace '\\','/')")
  if ($Only) { $args += "+ONLY=$Only" }
  & "$q\vsim.exe" @args -do "run -all; quit -f" *> $gvLog
  Select-String -Path $gvLog -Pattern "^# \||^# ===|GOLDEN VECTORS|\*\* (Error|Fatal|Warning)|timeout|got \d+ output|\[mon\]|PASS|FAIL" | ForEach-Object { Write-Host $_.Line }
}
