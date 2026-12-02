param(
    [Parameter(Mandatory)]
    [ValidatePattern('^(eval|train|pilot)-[a-z0-9][a-z0-9-]{5,44}$')]
    [string] $RunId,
    [Parameter(Mandatory)]
    [ValidatePattern('^ap-[A-Za-z0-9]+$')]
    [string] $AppId
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE = 'metekizilcik'
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$cli = (Resolve-Path -LiteralPath '.venv-broker/Scripts/python.exe').Path
$launch = "artifacts/$RunId-launch"
$manifest = Get-Content -LiteralPath "$launch/run-manifest.json" -Raw | ConvertFrom-Json
$stage = ($RunId -split '-', 2)[0]
if ($manifest.run_id -ne $RunId -or $manifest.stage -ne $stage -or $manifest.app_id -ne $AppId -or
    $manifest.hard_timeout -lt 60 -or $manifest.hard_timeout -gt 20000) {
    throw 'The requested worker does not match the persisted launch.'
}

function Get-ModalApps {
    $reply = & $cli -m modal app list --json
    if ($LASTEXITCODE -ne 0) { throw 'Could not list Modal apps.' }
    return ($reply | ConvertFrom-Json)
}

function Test-IdleApp([string] $Identifier) {
    $reply = & $cli -m modal container list --app-id $Identifier --json
    if ($LASTEXITCODE -ne 0) { throw "Could not verify containers for $Identifier." }
    return (($reply -join '').Trim() -eq '[]')
}

$until = [DateTimeOffset]::UtcNow.AddSeconds([int]$manifest.hard_timeout + 300)
$workerClosed = $false
while ([DateTimeOffset]::UtcNow -lt $until) {
    try {
        $apps = @(Get-ModalApps)
        $worker = @($apps | Where-Object app_id -eq $AppId)
        if ($worker.Count -ne 1 -or $worker[0].description -ne 'spark-opencode-rl') {
            throw 'The persisted project app could not be identified.'
        }
        if ($worker[0].state -eq 'stopped' -and (Test-IdleApp $AppId)) {
            $workerClosed = $true
            break
        }
    } catch {
        Write-Warning $_.Exception.Message
    }
    Start-Sleep -Seconds 45
}
if (!$workerClosed) { throw 'Modal did not confirm worker closure before the collection deadline.' }

$sandboxes = @($apps | Where-Object description -eq "spark-opencode-rl-sb-$RunId")
foreach ($sandbox in $sandboxes) {
    if ($sandbox.state -ne 'stopped') {
        & $cli -m modal app stop --yes $sandbox.app_id
        if ($LASTEXITCODE -ne 0) { throw "Could not stop sandbox $($sandbox.app_id)." }
    }
    $until = [DateTimeOffset]::UtcNow.AddSeconds(120)
    while (!(Test-IdleApp $sandbox.app_id)) {
        if ([DateTimeOffset]::UtcNow -ge $until) { throw "Sandbox $($sandbox.app_id) still has containers." }
        Start-Sleep -Seconds 5
    }
}
$billing = & $cli -m modal billing report --for 'this month' --json
if ($LASTEXITCODE -eq 0) {
    $ids = @($AppId) + @($sandboxes | ForEach-Object app_id)
    $posted = @($billing | ConvertFrom-Json | Where-Object { $_.object_id -in $ids })
    [pscustomobject]@{
        observed_at = [DateTimeOffset]::UtcNow.ToString('o')
        rows = $posted
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$launch/billing-at-close.json" -Encoding utf8
}

$fetched = $false
for ($attempt = 0; $attempt -lt 3; $attempt++) {
    try {
        & "$PSScriptRoot/modal-ops.ps1" -Action fetch -RunId $RunId -ResumeFetch -Transfers 3
        if ($LASTEXITCODE -eq 0) {
            $fetched = $true
            break
        }
    } catch {
        Write-Warning $_.Exception.Message
    }
    if ($attempt -lt 2) { Start-Sleep -Seconds 15 }
}
if (!$fetched) { throw 'Could not fetch and verify the sealed run.' }
if ($stage -eq 'eval') {
    & $cli scripts/report-paired.py "artifacts/$RunId" --output "reports/$RunId"
    if ($LASTEXITCODE -ne 0) { throw 'Could not verify the paired evaluation report.' }
} else {
    & $cli scripts/report-runs.py "artifacts/$RunId" --output "reports/$RunId"
    if ($LASTEXITCODE -ne 0) { throw 'Could not summarize the sealed training run.' }
    $latest = Get-ChildItem -LiteralPath "artifacts/$RunId/checkpoints" -Directory -ErrorAction SilentlyContinue |
        Where-Object Name -match '^\d{5}-\d{5}$' | Sort-Object Name -Descending | Select-Object -First 1
    if ($latest) {
        $env:HF_HUB_OFFLINE = '1'
        $env:TRANSFORMERS_OFFLINE = '1'
        $env:HF_MODULES_CACHE = (Join-Path (Get-Location) '.cache/hf-model-modules')
        $env:OMP_NUM_THREADS = '8'
        $env:MKL_NUM_THREADS = '8'
        $proofOptions = @('--output', "$launch/final-checkpoint-proof.json")
        if ($stage -eq 'pilot') {
            $proofOptions += @('--pilot-result', "artifacts/$RunId/policy_result.json")
        }
        & .venv-policy/Scripts/python.exe scripts/check-rl-checkpoint.py $latest.FullName @proofOptions
        if ($LASTEXITCODE -ne 0) { throw 'Could not reload the final continuation checkpoint.' }
    } elseif ($stage -eq 'pilot') {
        throw 'Qualification ended without an optimizer checkpoint.'
    }
}
