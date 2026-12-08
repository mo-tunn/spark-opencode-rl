param(
    [Parameter(Mandatory)][ValidatePattern('^train-[a-z0-9][a-z0-9-]{5,44}$')][string] $RunId,
    [Parameter(Mandatory)][ValidatePattern('^ap-[a-zA-Z0-9]+$')][string] $AppId
)

$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE='metekizilcik'
$env:PYTHONPATH='src'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_MODULES_CACHE=(Resolve-Path '.cache/hf-model-modules').Path
$cli=(Resolve-Path '.venv-broker/Scripts/python.exe').Path
$launch="artifacts/$RunId-launch"
$root="artifacts/$RunId"
$manifest=Get-Content "$launch/launch.json" -Raw | ConvertFrom-Json
if ((Get-Content "$launch/app-id.txt" -Raw).Trim() -ne $AppId -or $manifest.run_id -ne $RunId) {
    throw 'Run manifest and runner identity differ'
}

function Confirm-Idle([string] $Id) {
    $containers=& $cli -m modal container list --app-id $Id --json
    if ($LASTEXITCODE -ne 0 -or ($containers -join '').Trim() -ne '[]') {
        throw "Containers did not stop for $Id"
    }
}

$deadline=(Get-Date).AddSeconds([int]$manifest.hard_timeout + 900)
while ((Get-Date) -lt $deadline) {
    $raw=& $cli -m modal app list --json
    if ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds 60; continue }
    $apps=$raw | ConvertFrom-Json
    $runner=@($apps | Where-Object {$_.app_id -eq $AppId -and $_.description -eq 'spark-opencode-rl'})
    if ($runner.Count -ne 1) { throw 'Could not identify the exact runner' }
    if ($runner[0].state -eq 'stopped' -and [int]$runner[0].tasks -eq 0) { break }
    Start-Sleep -Seconds 90
}
if ($runner.Count -ne 1 -or $runner[0].state -ne 'stopped' -or [int]$runner[0].tasks -ne 0) {
    throw 'Training app did not stop before the archive deadline'
}
Confirm-Idle $AppId
$sandbox=@($apps | Where-Object description -eq "spark-opencode-rl-sb-$RunId")
if ($sandbox.Count -gt 1) { throw 'Cannot select an ambiguous sandbox app' }
if ($sandbox.Count -eq 1) {
    if ($sandbox[0].state -ne 'stopped') {
        & $cli -m modal app stop --yes $sandbox[0].app_id
        if ($LASTEXITCODE -ne 0) { throw 'Could not stop the run sandbox app' }
    }
    Confirm-Idle $sandbox[0].app_id
}

$verified=$false
for ($attempt=0; $attempt -lt 3; $attempt++) {
    try {
        & "$PSScriptRoot/modal-ops.ps1" -Action fetch -RunId $RunId -ResumeFetch -Transfers 3
        if ($LASTEXITCODE -eq 0) { $verified=$true; break }
    } catch { Write-Warning $_.Exception.Message }
    Start-Sleep -Seconds 45
}
if (!$verified) { throw 'Could not verify the sealed artifact inventory' }

$checkpoint=Get-ChildItem -LiteralPath "$root/checkpoints" -Directory -ErrorAction SilentlyContinue |
    Where-Object Name -match '^\d{5}-\d{5}$' | Sort-Object Name -Descending | Select-Object -First 1
if ($checkpoint) {
    & .venv-policy/Scripts/python.exe scripts/check-rl-checkpoint.py $checkpoint.FullName --output "$launch/final-checkpoint-proof.json"
    if ($LASTEXITCODE -ne 0) { throw 'Final checkpoint did not independently reload' }
}
$state=Get-Content "$root/state.json" -Raw | ConvertFrom-Json
$billing=& $cli -m modal billing report --start 2026-12-01 --resolution h --json
if ($LASTEXITCODE -eq 0) { $billing | Set-Content -Encoding utf8 "$launch/billing-at-close.json" }
[ordered]@{
    run_id=$RunId; app_id=$AppId; sandbox_app_id=$sandbox.app_id; state=$state.state;
    observed_utc=(Get-Date).ToUniversalTime().ToString('o'); checkpoint=$checkpoint.Name;
    artifact_inventory_sha256=(Get-FileHash "$root/checksums.sha256").Hash.ToLowerInvariant()
} | ConvertTo-Json | Set-Content -Encoding utf8 "$launch/archive-result.json"
