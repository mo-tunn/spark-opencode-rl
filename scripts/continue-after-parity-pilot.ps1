param(
    [Parameter(Mandatory)][ValidatePattern('^pilot-[a-z0-9][a-z0-9-]{5,44}$')][string] $PilotRun,
    [Parameter(Mandatory)][ValidatePattern('^ap-[a-zA-Z0-9]+$')][string] $PilotApp,
    [Parameter(Mandatory)][ValidatePattern('^train-[a-z0-9][a-z0-9-]{5,44}$')][string] $TrainingRun,
    [Parameter(Mandatory)][decimal] $AttestedCredit,
    [Parameter(Mandatory)][string] $PriorBilling,
    [Parameter(Mandatory)][decimal] $PriorTotalCommitment,
    [Parameter(Mandatory)][decimal] $PriorTrainingCommitment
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
$policy=(Resolve-Path '.venv-policy/Scripts/python.exe').Path
$volume='spark-opencode-rl-runs-v1'
$culture=[System.Globalization.CultureInfo]::InvariantCulture
$pilotLaunch="artifacts/$PilotRun-launch"
$mainLaunch="artifacts/$TrainingRun-launch"
$parityProof='artifacts/parity-diagnostic-20261202/parity-fix-probe-b-proof.json'
$parentRun='train-20261202e'
$parentCheckpoint="$parentRun/checkpoints/00009-00029"
$parentProof="artifacts/$parentRun-launch/final-checkpoint-proof.json"
$sandboxName="spark-opencode-rl-sb-$PilotRun"

function Get-Apps {
    $raw=& $cli -m modal app list --json
    if ($LASTEXITCODE -ne 0) { throw 'Modal application query failed' }
    $raw | ConvertFrom-Json
}

function Confirm-Idle([string] $Id) {
    $list=& $cli -m modal container list --app-id $Id --json
    if ($LASTEXITCODE -ne 0 -or ($list -join '').Trim() -ne '[]') {
        throw "Could not verify that all containers stopped for $Id"
    }
}

function Read-BillingTotal($Entries, [string[]] $Excluded) {
    $total=[decimal]0
    foreach($entry in $Entries) {
        if ($entry.object_id -notin $Excluded) {
            $total += [decimal]::Parse([string]$entry.cost,$culture)
        }
    }
    return $total
}

$il=Get-Content "$pilotLaunch/budget.json" -Raw | ConvertFrom-Json
if ((Get-Content "$pilotLaunch/app-id.txt" -Raw).Trim() -ne $PilotApp -or
    [decimal]$il.credit_usd -ne $AttestedCredit) { throw 'Pilot app or credit receipt does not match' }
if (Test-Path -LiteralPath $mainLaunch) { throw 'Continuation already has a launch directory' }
$before=Get-Content -LiteralPath $PriorBilling -Raw | ConvertFrom-Json
$end=(Get-Date).AddSeconds([int]$il.hard_timeout_seconds + 420)
$sandboxId=$null
while ((Get-Date) -lt $end) {
    $apps=@(Get-Apps)
    $runner=@($apps | Where-Object {$_.app_id -eq $PilotApp -and $_.description -eq 'spark-opencode-rl'})
    if ($runner.Count -ne 1) { throw 'Could not identify the exact pilot app' }
    $sandbox=@($apps | Where-Object description -eq $sandboxName)
    if ($sandbox.Count -gt 1) { throw 'Ambiguous pilot sandbox app' }
    if ($sandbox.Count -eq 1) { $sandboxId=$sandbox[0].app_id }
    if ($runner[0].state -eq 'stopped' -and [int]$runner[0].tasks -eq 0) { break }
    Start-Sleep -Seconds 25
}
if ($runner[0].state -ne 'stopped' -or [int]$runner[0].tasks -ne 0) {
    throw 'Pilot did not reach the stopped state before the controller deadline'
}
Confirm-Idle $PilotApp
if ($sandboxId) {
    if ($sandbox[0].state -ne 'stopped') {
        & $cli -m modal app stop --yes $sandboxId
        if ($LASTEXITCODE -ne 0) { throw 'Pilot sandbox stop failed' }
    }
    Confirm-Idle $sandboxId
}
& "$PSScriptRoot/modal-ops.ps1" -Action fetch -RunId $PilotRun -ResumeFetch -Transfers 3
if ($LASTEXITCODE -ne 0) { throw 'Pilot artifacts did not verify' }
$pilotRoot="artifacts/$PilotRun"
$terminal=Get-Content "$pilotRoot/state.json" -Raw | ConvertFrom-Json
if ($terminal.state -ne 'finished' -or $terminal.policy_exit_code -ne 0) { throw "Pilot finished as $($terminal.state)" }
$outcome=Get-Content "$pilotRoot/policy_result.json" -Raw | ConvertFrom-Json
if (!$outcome.pilot_live_update_and_sync -or $outcome.optimizer_steps -lt 1 -or
    $outcome.last_update.checkpoint -notmatch '^checkpoints/\d{5}-\d{5}$') {
    throw 'Pilot did not prove both a real update and the next OpenCode episode on the updated policy'
}
$nativeProof="$pilotLaunch/final-checkpoint-proof.json"
& $policy scripts/check-rl-checkpoint.py "$pilotRoot/$($outcome.last_update.checkpoint)" --pilot-result "$pilotRoot/policy_result.json" --output $nativeProof
if ($LASTEXITCODE -ne 0) { throw 'Independent pilot checkpoint reload failed' }
$proof=Get-Content $nativeProof -Raw | ConvertFrom-Json
if ($proof.attention_backend -ne 'efficient_sdpa' -or $proof.parity_proof_sha256 -ne (Get-FileHash $parityProof).Hash.ToLowerInvariant()) {
    throw 'Independent proof did not verify the current attention backend and probe receipt'
}

$balanceQueryTime=(Get-Date).ToUniversalTime().ToString('o')
$billing=& $cli -m modal billing report --start 2026-12-01 --resolution h --json
if ($LASTEXITCODE -ne 0) { throw 'Modal billing refresh failed before the main launch' }
$billing | Set-Content -Encoding utf8 "$pilotLaunch/billing-before-continuation.json"
$after=$billing | ConvertFrom-Json
$ids=@($PilotApp)
if ($sandboxId) { $ids += $sandboxId }
$otherDelta=[Math]::Max([decimal]0,(Read-BillingTotal $after $ids)-(Read-BillingTotal $before $ids))
$pilotPosted=(Read-BillingTotal $after @())-(Read-BillingTotal $after $ids)
$pilotUpper=[Math]::Min([decimal]$il.upper_bound_usd,[decimal]$terminal.resource_upper_bound_usd + .25 + ([decimal]120*3.5/3600))
$pilotDebit=[Math]::Ceiling([Math]::Max($pilotPosted,$pilotUpper)*100000000)/100000000
$credit=[Math]::Floor(($AttestedCredit-$otherDelta-$pilotDebit)*100000000)/100000000
$hard=[int][Math]::Min(20000,[Math]::Floor(($credit-.25)*3600/3.5)-120)
$seconds=$hard-45
if ($seconds -lt 345) { throw 'Available credit cannot cover a bounded main training episode' }

$apps=@(Get-Apps)
if (@($apps | Where-Object {$_.description -like 'spark-opencode-rl*' -and [int]$_.tasks -gt 0}).Count) {
    throw 'An experiment is still active before main launch'
}
New-Item -ItemType Directory -Path $mainLaunch | Out-Null
$bound=[Math]::Ceiling((.25+([decimal]($hard+120)*3.5/3600))*100000000)/100000000
[ordered]@{
    run_id=$TrainingRun; observed_billing_utc=$balanceQueryTime; attested_credit_usd=$AttestedCredit;
    posted_usage_delta_outside_pilot_usd=$otherDelta; posted_pilot_usd=$pilotPosted; pilot_reserved_usd=$pilotDebit;
    credit_for_launch_usd=$credit; gross_resource_rate_ceiling_usd_per_hour=3.5;
    credit_reserve_usd=0; fixed_cost_ceiling_usd=.25; cleanup_seconds=120; hard_timeout_seconds=$hard;
    worker_seconds=$seconds; upper_bound_usd=$bound; native_pilot_app=$PilotApp; native_pilot_run=$PilotRun;
    native_pilot_proof_sha256=(Get-FileHash $nativeProof).Hash.ToLowerInvariant();
    initial_billing_sha256=(Get-FileHash $PriorBilling).Hash.ToLowerInvariant()
} | ConvertTo-Json | Set-Content -Encoding utf8 "$mainLaunch/budget.json"

$env:SPARK_MODAL_STAGE='train'
$env:SPARK_MODAL_HARD_TIMEOUT=[string]$hard
$trainArgs=@(
    '-m','modal','run','--detach','modal_app.py::launch','--run-id',$TrainingRun,
    '--workspace-image',$proof.workspace_image,'--seconds',[string]$seconds,'--groups','40',
    '--credit',$credit.ToString($culture),'--committed-total',($PriorTotalCommitment+$pilotDebit).ToString($culture),
    '--committed-stage',($PriorTrainingCommitment+$pilotDebit).ToString($culture),
    '--checkpoint',$parentCheckpoint,'--checkpoint-proof',$parentProof,'--pilot-proof',$nativeProof,
    '--qualification','artifacts/local-task-qualification/qualification.json',
    '--turn-limit','2048','--episode-token-limit','8192','--model-context-limit','12288',
    '--opencode-context-limit','10240','--agent-timeout-seconds','240','--action-limit','16',
    '--reasoning-effort','high','--disable-title','--full-precision-bf16-reduction','--main-training',
    '--attention-backend','efficient_sdpa','--parity-proof',$parityProof,'--spend-remaining-credit',
    '--main-resume-from',"artifacts/$parentRun"
)
& $cli @trainArgs 2>&1 | ForEach-Object {
    $line=[string]$_
    Add-Content -LiteralPath "$mainLaunch/cli.log" -Value $line -Encoding utf8
    if ($line -match 'https://modal.com/apps/[^/]+/main/(ap-[a-zA-Z0-9]+)') {
        $Matches[1] | Set-Content -Encoding ascii "$mainLaunch/app-id.txt"
    }
    if ($line.StartsWith('Spark launch ')) {
        $line.Substring(13) | Set-Content -Encoding utf8 "$mainLaunch/launch.json"
    }
    $line
}
exit $LASTEXITCODE
