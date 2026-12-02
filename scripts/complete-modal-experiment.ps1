param(
    [Parameter(Mandatory)][ValidatePattern('^train-[a-z0-9][a-z0-9-]{5,44}$')][string] $TrainingRun,
    [Parameter(Mandatory)][ValidatePattern('^ap-[A-Za-z0-9]+$')][string] $TrainingApp,
    [Parameter(Mandatory)][ValidatePattern('^eval-[a-z0-9][a-z0-9-]{5,44}$')][string] $EvalRun,
    [switch] $CheckOnly
)

$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE='metekizilcik'
$env:PYTHONPATH='src'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_MODULES_CACHE=(Join-Path (Get-Location) '.cache/hf-model-modules')
$env:OMP_NUM_THREADS='8'
$env:MKL_NUM_THREADS='8'
$cli=(Resolve-Path -LiteralPath '.venv-broker/Scripts/python.exe').Path
$policy=(Resolve-Path -LiteralPath '.venv-policy/Scripts/python.exe').Path
$volume='spark-opencode-rl-runs-v1'
$trainingLaunch="artifacts/$TrainingRun-launch"
$evaluationLaunch="artifacts/$EvalRun-launch"
$manifest=Get-Content -LiteralPath "$trainingLaunch/run-manifest.json" -Raw | ConvertFrom-Json
$trainLog=Get-Content -LiteralPath "$trainingLaunch/cli.log" -Raw
if ($manifest.run_id -ne $TrainingRun -or $manifest.stage -ne 'train' -or
    $manifest.hard_timeout -ne 7290 -or $manifest.turn_limit -ne 512 -or
    !$manifest.full_precision_bf16_reduction -or
    $trainLog -notmatch ('/main/' + [regex]::Escape($TrainingApp) + '\b')) {
    throw 'The training run and app do not match the frozen main experiment.'
}

function Get-ModalApps {
    $reply = & $cli -m modal app list --json
    if ($LASTEXITCODE -ne 0) { throw 'Could not list apps for the experiment workspace.' }
    return ($reply | ConvertFrom-Json)
}

function Confirm-IdleGpu([string] $AppIdentifier) {
    $reply = & $cli -m modal container list --app-id $AppIdentifier --json
    if ($LASTEXITCODE -ne 0) { throw "Could not verify containers for $AppIdentifier." }
    if (@($reply | ConvertFrom-Json).Count -gt 0 -and ($reply -join '').Trim() -ne '[]') {
        throw "Project app $AppIdentifier still has a container."
    }
}

function Wait-Stage([string] $RunIdentifier, [string] $AppIdentifier, [string] $LocalLaunch, [int] $Limit) {
    $until=[DateTimeOffset]::UtcNow.AddSeconds($Limit + 300)
    $dest=Join-Path $LocalLaunch 'observed-state.json'
    while ([DateTimeOffset]::UtcNow -lt $until) {
        try {
            & $cli -m modal volume get $volume "/$RunIdentifier/state.json" $dest --force 2>&1 | Out-Null
            if ($LASTEXITCODE -eq 0) {
                $current=Get-Content -LiteralPath $dest -Raw | ConvertFrom-Json
                if ($current.run_id -ne $RunIdentifier) { throw 'Run heartbeat does not match requested run.' }
                Write-Host "$(Get-Date -AsUTC -Format o) $RunIdentifier $($current.state) $($current.elapsed_seconds) s"
                if ($current.state -ne 'running') {
                    $app=@(Get-ModalApps | Where-Object app_id -eq $AppIdentifier)
                    if ($app.Count -eq 0 -or ($app[0].state -eq 'stopped' -and [int]$app[0].tasks -eq 0)) {
                        Confirm-IdleGpu $AppIdentifier
                        return $current
                    }
                }
            }
        } catch {
            Write-Warning $_.Exception.Message
        }
        Start-Sleep -Seconds 20
    }
    throw "No terminal and idle state for $RunIdentifier before the controller deadline."
}

function Stop-StageSandbox([string] $RunIdentifier) {
    $names=@(Get-ModalApps | Where-Object description -eq "spark-opencode-rl-sb-$RunIdentifier")
    if ($names.Count -eq 0) { return }
    if ($names.Count -ne 1) { throw "Cannot identify the exact sandbox app for $RunIdentifier." }
    $sandbox=$names[0]
    if ($sandbox.state -ne 'stopped') {
        & $cli -m modal app stop --yes $sandbox.app_id
        if ($LASTEXITCODE -ne 0) { throw "Cannot stop the sandbox app for $RunIdentifier." }
    }
    Confirm-IdleGpu $sandbox.app_id
}

$running = @(Get-ModalApps | Where-Object app_id -eq $TrainingApp)
if ($running.Count -ne 1 -or $running[0].description -ne 'spark-opencode-rl') {
    throw 'Training app identity does not match the experiment.'
}
if ($CheckOnly) {
    Write-Output "Verified $TrainingRun / $TrainingApp. No stage was launched."
    exit 0
}
if (Test-Path -LiteralPath $evaluationLaunch) { throw "Existing evaluation launch directory: $evaluationLaunch" }

$training = Wait-Stage $TrainingRun $TrainingApp $trainingLaunch 7290
Stop-StageSandbox $TrainingRun
& "$PSScriptRoot/modal-ops.ps1" -Action fetch -RunId $TrainingRun -ResumeFetch
if ($LASTEXITCODE -ne 0) { throw 'The training artifacts failed integrity verification.' }
if ($training.state -notin @('finished','stopped_budget')) {
    throw "Training ended as $($training.state); review its sealed evidence before evaluation."
}

$finalProof=Join-Path $trainingLaunch 'final-checkpoint-proof.json'
$latest=Get-ChildItem -LiteralPath "artifacts/$TrainingRun/checkpoints" -Directory |
    Where-Object Name -match '^\d{5}-\d{5}$' | Sort-Object Name -Descending | Select-Object -First 1
if (!$latest) { throw 'No learned checkpoint was committed.' }
& $policy scripts/check-rl-checkpoint.py $latest.FullName --output $finalProof
if ($LASTEXITCODE -ne 0) { throw 'The selected final checkpoint does not reload; evaluation is blocked.' }
$checkpoint=(Get-Content -LiteralPath $finalProof -Raw | ConvertFrom-Json).checkpoint_path

$runPaths = Get-ChildItem -LiteralPath artifacts -Directory |
    Where-Object { $_.Name -match '^pilot-202612(01[b-e]|02f)$' -or $_.Name -eq $TrainingRun } |
    Sort-Object Name | ForEach-Object FullName
& $cli scripts/report-runs.py @runPaths --output "$trainingLaunch/measured-training"
if ($LASTEXITCODE -ne 0) { throw 'Cannot summarize measured training runs.' }
& $cli scripts/audit-rollouts.py @runPaths --output "$trainingLaunch/measured-training/trace_audit.json"
if ($LASTEXITCODE -ne 0) { throw 'Cannot reconcile exact training capture.' }

if (git status --porcelain) { throw 'Commit the evaluation software and protocol before starting the holdout.' }
if (@(Get-ModalApps | Where-Object { $_.description -like 'spark-opencode-rl*' -and [int]$_.tasks -gt 0 }).Count) {
    throw 'An experiment app is still active.'
}

# Reserve the complete pilot allocation and the training planning bound. Deduct
# any other posted workspace spend as well when applying the operator attestation.
$billingAt=(Get-Date).ToUniversalTime().ToString('o')
$billing=& $cli -m modal billing report --start 2026-12-01 --resolution h --json
if ($LASTEXITCODE -ne 0) { throw 'Cannot reconcile posted workspace usage.' }
$preEvalBilling="$trainingLaunch/workspace-usage-pre-eval.json"
$billing | Set-Content -LiteralPath $preEvalBilling -Encoding utf8
$project=[decimal]0
$other=[decimal]0
foreach ($row in ($billing | ConvertFrom-Json)) {
    if ($row.Description -like 'spark-opencode-rl*') { $project += [decimal]$row.Cost }
    else { $other += [decimal]$row.Cost }
}
$committed=[math]::Max([decimal]10.46, $project)
$credit=[math]::Floor(([decimal]30 - $committed - $other) * 100) / [decimal]100
if ($credit -lt [decimal]6.96) { throw 'The attestation and the posted usage cannot cover evaluation and reserve.' }
$creditText=$credit.ToString('0.00',[Globalization.CultureInfo]::InvariantCulture)
$committedText=$committed.ToString('0.00000000',[Globalization.CultureInfo]::InvariantCulture)

New-Item -ItemType Directory -Path $evaluationLaunch | Out-Null
$env:SPARK_MODAL_STAGE='eval'
$env:SPARK_MODAL_HARD_TIMEOUT='3690'
& $cli -m modal run --detach modal_app.py::launch --run-id $EvalRun --workspace-image $manifest.workspace_image `
    --seconds 3600 --groups 30 --credit $creditText --committed-total $committedText --committed-stage 0 `
    --pilot-proof reports/modal/pilot-f-reload.json --checkpoint $checkpoint --checkpoint-proof $finalProof `
    --full-precision-bf16-reduction --turn-limit 512 2>&1 | Tee-Object -FilePath "$evaluationLaunch/cli.log"
if ($LASTEXITCODE -ne 0) { throw 'Evaluation CLI returned a failure. Inspect the exact app and launch log.' }
$evalLog=Get-Content -LiteralPath "$evaluationLaunch/cli.log" -Raw
if ($evalLog -notmatch '/main/(ap-[A-Za-z0-9]+)\b') { throw 'No exact evaluation app ID in launch log.' }
$evalApp=$Matches[1]
$evaluation=Wait-Stage $EvalRun $evalApp $evaluationLaunch 3690
Stop-StageSandbox $EvalRun
& "$PSScriptRoot/modal-ops.ps1" -Action fetch -RunId $EvalRun -ResumeFetch
if ($LASTEXITCODE -ne 0) { throw 'The evaluation artifacts failed integrity verification.' }

& $cli scripts/report-paired.py "artifacts/$EvalRun"
if ($LASTEXITCODE -ne 0) { throw 'Cannot summarize measured paired evaluation.' }
& uv run --locked --no-default-groups --with matplotlib==3.10.8 python scripts/plot-paired.py
if ($LASTEXITCODE -ne 0) { throw 'Cannot render measured paired evaluation.' }
$finalBillingAt=(Get-Date).ToUniversalTime().ToString('o')
$finalBilling=& $cli -m modal billing report --start 2026-12-01 --resolution h --json
if ($LASTEXITCODE -eq 0) {
    $finalBillingPath="$evaluationLaunch/workspace-usage-after-eval.json"
    $finalBilling | Set-Content -LiteralPath $finalBillingPath -Encoding utf8
} else {
    $finalBillingPath=$preEvalBilling
    $finalBillingAt=$billingAt
}
& $cli scripts/report-modal-billing.py $finalBillingPath --observed-at $finalBillingAt
if ($LASTEXITCODE -ne 0) { throw 'Cannot summarize posted billing.' }
@{training_run=$TrainingRun; training_app=$TrainingApp; evaluation_run=$EvalRun;
  evaluation_app=$evalApp; evaluation_state=$evaluation.state; checkpoint=$checkpoint;
  measured_paired_report='reports/paired/summary.json'} |
    ConvertTo-Json | Set-Content -LiteralPath "$evaluationLaunch/controller-result.json" -Encoding utf8
