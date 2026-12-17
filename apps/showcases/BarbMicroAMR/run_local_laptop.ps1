param(
    [string]$Prm = "barb_micro_local_test.prm",
    [int]$Ranks = 8,
    [switch]$BuildOnly
)

$ErrorActionPreference = "Stop"
$scriptWin = $PSScriptRoot
$scriptWsl = (wsl -d Ubuntu-24.04 -- wslpath -a ($scriptWin -replace '\\', '/')).Trim()
$buildFlag = if ($BuildOnly) { "1" } else { "0" }

Write-Host "Launching BarbMicroAMR in WSL2 (Ubuntu-24.04): PRM=$Prm, MPI ranks=$Ranks, BuildOnly=$buildFlag"
wsl -d Ubuntu-24.04 -- bash -lc "cd '$scriptWsl' && bash ./run_local_wsl.sh '$Prm' $Ranks $buildFlag"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
