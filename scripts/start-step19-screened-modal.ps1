[CmdletBinding(DefaultParameterSetName='Credit')]
param(
    [Parameter(Mandatory,ParameterSetName='Credit')][decimal] $VerifiedCreditUsd,
    [Parameter(Mandatory,ParameterSetName='Billed')][decimal] $WorkspaceUsageLimitUsd
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE = 'metekizilcik'
$env:SPARK_MODAL_STAGE = 'train'
$env:SPARK_MODAL_HARD_TIMEOUT = '7290'
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$modal = (Resolve-Path '.venv-broker/Scripts/modal.exe').Path
$python = (Resolve-Path '.venv-broker/Scripts/python.exe').Path
$runId = 'train-20261204-screened19'
$launchDir = "artifacts/$runId-launch"
$previewDir = "artifacts/$runId-preflight"

$billedMode = $PSCmdlet.ParameterSetName -eq 'Billed'
if (!$billedMode -and $VerifiedCreditUsd -lt 10.50) { throw 'At least $10.50 of verified usable credit is required.' }
if (Test-Path -LiteralPath $launchDir) { throw 'Launch record already exists. Check the remote run before attempting another launch.' }

function Read-ModalJson([string[]] $Arguments) {
    $value = & $modal @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Modal $($Arguments -join ' ') failed." }
    ConvertFrom-Json -InputObject ($value -join "`n")
}

function Modal-AppId($Row) {
    if ($Row.app_id) { return $Row.app_id }
    return $Row.'App ID'
}

function Modal-TaskCount($Row) {
    if ($null -ne $Row.tasks) { return [int]$Row.tasks }
    return [int]$Row.'Tasks'
}

& $python scripts/preflight-step19-screened.py
if ($LASTEXITCODE -ne 0) { throw 'Local checkpoint or source preflight failed.' }
$apps = @(Read-ModalJson -Arguments @('app','list','--limit','100','--json'))
$active = @($apps | Where-Object {
    $_.description -like 'spark-opencode-rl*' -and (Modal-TaskCount $_) -gt 0
})
if ($active.Count) { throw 'A Spark project app already has active tasks.' }

$rows = @(Read-ModalJson -Arguments @('billing','report','--for','this month','--json'))
$trainingIds = @(Get-ChildItem -Path 'artifacts/train-*-launch/app-id.txt' -File | ForEach-Object {
    (Get-Content -LiteralPath $_.FullName -Raw).Trim()
})
$total = [decimal]0
$training = [decimal]0
foreach ($row in $rows) {
    $cost = [decimal]$row.cost
    $total += $cost
    if ($row.object_id -in $trainingIds -or $row.description -like 'spark-opencode-rl-sb-train-*') {
        $training += $cost
    }
}

$inputs = Get-Content "$previewDir/launcher-inputs.json" -Raw | ConvertFrom-Json -AsHashtable
[void]$inputs.Remove('prepare_only')
$summary = $null
$billed = $null
if ($billedMode) {
    $summary = Read-ModalJson -Arguments @('billing','summary','--for','this month','--json')
    if ($null -eq $summary.billed_cost) { throw 'Modal CLI did not provide monthly billed cost.' }
    $billed = [decimal]::Parse([string]$summary.billed_cost, $culture)
    if ($billed -lt 0 -or ($WorkspaceUsageLimitUsd - $billed) -lt 10.50) {
        throw 'The attested workspace limit does not cover billed usage, the run cap and the $3 reserve.'
    }
    $inputs['screened_usage_limit'] = $WorkspaceUsageLimitUsd.ToString($culture)
    $inputs['screened_billed_so_far'] = $billed.ToString($culture)
} else {
    $inputs['credit'] = $VerifiedCreditUsd.ToString($culture)
}
$inputs['committed_total'] = $total.ToString($culture)
$inputs['committed_stage'] = $training.ToString($culture)
$inputs['approve_screened_budget'] = $true
$inputs['spawn_detached'] = $true
$argsList = @('run','--detach','modal_app.py::launch')
foreach ($item in $inputs.GetEnumerator()) {
    $flag = '--' + $item.Key.Replace('_','-')
    if ($item.Value -is [bool]) {
        if ($item.Value) { $argsList += $flag }
    } else {
        $argsList += @($flag, [string]$item.Value)
    }
}

New-Item -ItemType Directory -Path $launchDir | Out-Null
[ordered]@{
    operator_attested_credit_usd = if ($billedMode) { $null } else { $VerifiedCreditUsd.ToString($culture) }
    operator_attested_workspace_limit_usd = if ($billedMode) { $WorkspaceUsageLimitUsd.ToString($culture) } else { $null }
    modal_cli_billed_cost_usd = if ($billedMode) { $billed.ToString($culture) } else { $null }
    operator_approved_additional_usd = '7.50'
    preserved_credit_usd = '3.00'
    workspace_posted_usage_usd = $total.ToString($culture)
    labeled_training_posted_usage_usd = $training.ToString($culture)
    observed_utc = [DateTimeOffset]::UtcNow.ToString('o')
} | ConvertTo-Json | Set-Content -LiteralPath "$launchDir/budget-authorization.json" -Encoding utf8
if ($summary) { $summary | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath "$launchDir/billing-summary-at-launch.json" -Encoding utf8 }

& $modal @argsList 1> "$launchDir/modal-cli-stdout.log" 2> "$launchDir/modal-cli-stderr.log"
$exitCode = $LASTEXITCODE
$output = @(Get-Content "$launchDir/modal-cli-stdout.log", "$launchDir/modal-cli-stderr.log")
$launch = $output | Where-Object { $_.StartsWith('Spark launch ') } | Select-Object -First 1
$spawn = $output | Where-Object { $_.StartsWith('Spark spawned ') } | Select-Object -First 1
if ($launch) { $launch.Substring(13) | Set-Content "$launchDir/launch.json" -Encoding utf8 }
if ($spawn) {
    $receipt = $spawn.Substring(14) | ConvertFrom-Json
    $spawn.Substring(14) | Set-Content "$launchDir/spawn-receipt.json" -Encoding utf8
    $receipt.function_call_id | Set-Content "$launchDir/function-call-id.txt" -Encoding ascii
}

$appIds = @($output | ForEach-Object {
    if ($_ -match 'https://modal.com/apps/[^/]+/[^/]+/(ap-[a-zA-Z0-9]+)') { $Matches[1] }
} | Sort-Object -Unique)
if ($appIds.Count -eq 0) {
    $previous = @($apps | ForEach-Object { Modal-AppId $_ })
    $after = @(Read-ModalJson -Arguments @('app','list','--limit','100','--json'))
    $appIds = @($after | Where-Object {
        $_.description -eq 'spark-opencode-rl' -and (Modal-AppId $_) -notin $previous
    } | ForEach-Object { Modal-AppId $_ })
}
if ($appIds.Count -eq 1) { $appIds[0] | Set-Content "$launchDir/app-id.txt" -Encoding ascii }
if (!$launch -or !$spawn -or $appIds.Count -ne 1) {
    throw "Detached launch could not be confirmed (CLI exit $exitCode). Inspect the saved receipts before a retry."
}
Write-Output "Detached training $runId started on $($appIds[0]), function $($receipt.function_call_id)."
