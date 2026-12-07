# TritFabric WP-2.2a - Quartus Prime Pro 25.1 synthesizability check of the matrix core.
#
#   pwsh fpga/sim/quartus_syn_check.ps1            # Analysis & Elaboration of tf_matrix_core
#   pwsh fpga/sim/quartus_syn_check.ps1 -Full      # full quartus_syn (long: resource report)
#   pwsh fpga/sim/quartus_syn_check.ps1 -Top tf_fp32_fma -Full   # one module
#
# Device: Arria 10 10AXF40AA (Microsoft 1768, 10AX115 class). The project lives in
# fpga/sim/build/quartus (git-ignored); fit / timing closure belong to WP-2.2b / 2.3.
param(
  [string]$Top = "tf_matrix_core",
  [switch]$Full,
  [string]$LabEnv = "E:\Projects\MS-FPGA1768-Hardware-Lab\scripts\env.ps1"
)
$ErrorActionPreference = 'Stop'
. $LabEnv *> $null
$sim  = $PSScriptRoot
$root = Resolve-Path (Join-Path $sim "..\..")
$rtl  = Join-Path $root "fpga\rtl"
$dir  = Join-Path $sim "build\quartus\$Top"
New-Item -ItemType Directory -Force $dir | Out-Null
Set-Location $dir

$files = @(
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
$qsf = @(
  "set_global_assignment -name FAMILY `"Arria 10`"",
  "set_global_assignment -name DEVICE 10AXF40AA",
  "set_global_assignment -name TOP_LEVEL_ENTITY $Top",
  "set_global_assignment -name NUM_PARALLEL_PROCESSORS ALL",
  # simulation-only assertions are guarded by `ifndef SYNTHESIS
  "set_global_assignment -name VERILOG_MACRO `"SYNTHESIS=1`"",
  # the core is a sub-block of the WP-2.2b shell: keep its ports virtual for a standalone run
  "set_instance_assignment -name VIRTUAL_PIN ON -to *"
)
foreach ($f in $files) { $qsf += "set_global_assignment -name SYSTEMVERILOG_FILE `"$($f -replace '\\','/')`"" }
Set-Content -Path "$Top.qsf" -Value $qsf -Encoding ascii
Set-Content -Path "$Top.qpf" -Value "PROJECT_REVISION = `"$Top`"" -Encoding ascii

$qargs = [System.Collections.Generic.List[string]]::new()
$qargs.Add($Top)
if (-not $Full) { $qargs.Add("--analysis_and_elaboration") }
$log = Join-Path $dir "quartus_syn.log"
& "$env:QUARTUS_ROOTDIR\bin64\quartus_syn.exe" $qargs.ToArray() *> $log
Select-String -Path $log -Pattern "Error \(|Critical Warning|quartus_syn was successful|errors?, \d+ warnings?" |
  ForEach-Object { Write-Host $_.Line }
