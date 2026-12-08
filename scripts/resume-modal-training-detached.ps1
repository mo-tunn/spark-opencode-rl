param(
    [string] $ParentRun = 'train-20261203j',
    [string] $RunId = 'train-20261203k',
    [string] $CreditSourceRun = 'train-20261203b',
    [decimal] $AttestedCreditUsd = 0,
    [switch] $OperatorUnmetered,
    [ValidateSet(1,2,4,8,16)][int] $RolloutConcurrency = 16,
    [ValidateSet(1,2,4,8,16)][int] $InferenceBatchSize = 16,
    [ValidateSet(1,2,4)][int] $GroupsPerUpdate = 4,
    [string] $InferenceProfileProof = '',
    [ValidateRange(0,19955)][int] $MaxWorkerSeconds = 0,
    [ValidateRange(0,1000)][int] $MaxGroups = 0,
    [string] $ParityProof = 'artifacts/parity-diagnostic-20261203/parity-fix-probe-a-proof.json'
)

$ErrorActionPreference = 'Stop'
if ($OperatorUnmetered -and ($AttestedCreditUsd -ne 0 -or !$InferenceProfileProof)) {
    throw 'A continuation without a credit cap requires operator authorization and a passing cached inference profile.'
}

function Get-ModalField {
    param($Row, [string[]] $Names)
    foreach ($name in $Names) {
        $property = $Row.PSObject.Properties[$name]
        if ($null -ne $property) { return $property.Value }
    }
    return $null
}

function ConvertTo-ModalAppRows {
    param($Rows)
    @($Rows | ForEach-Object {
        [pscustomobject]@{
            app_id = Get-ModalField -Row $_ -Names @('app_id', 'App ID')
            description = Get-ModalField -Row $_ -Names @('description', 'Description')
            state = Get-ModalField -Row $_ -Names @('state', 'State')
            tasks = [int](Get-ModalField -Row $_ -Names @('tasks', 'Tasks'))
            created_at = Get-ModalField -Row $_ -Names @('created_at', 'Created at')
            stopped_at = Get-ModalField -Row $_ -Names @('stopped_at', 'Stopped at')
        }
    })
}

function ConvertTo-ModalBillingRows {
    param($Rows)
    @($Rows | ForEach-Object {
        [pscustomobject]@{
            object_id = Get-ModalField -Row $_ -Names @('object_id', 'Object ID')
            description = Get-ModalField -Row $_ -Names @('description', 'Description')
            cost = Get-ModalField -Row $_ -Names @('cost', 'Cost')
        }
    })
}
if ($GroupsPerUpdate -gt 1 -and !$InferenceProfileProof) {
    throw 'Multi-group training requires a checkpoint-bound passing inference profile.'
}
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE = 'metekizilcik'
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_MODULES_CACHE = (Resolve-Path '.cache/hf-model-modules').Path

$cli = (Resolve-Path '.venv-broker/Scripts/python.exe').Path
$policy = (Resolve-Path '.venv-policy/Scripts/python.exe').Path
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$parentRoot = "artifacts/$ParentRun"
$parentLaunch = "$parentRoot-launch"
$parentAppId = (Get-Content "$parentLaunch/app-id.txt" -Raw).Trim()
$newLaunch = "artifacts/$RunId-launch"
$parent = Get-Content "$parentLaunch/launch.json" -Raw | ConvertFrom-Json
$parentFinalProofPath = "$parentLaunch/final-checkpoint-proof.json"
$usesParentLatestCheckpoint = Test-Path -LiteralPath $parentFinalProofPath
if ($usesParentLatestCheckpoint) {
    $checkpointRun = $ParentRun
    $checkpointProofPath = $parentFinalProofPath
} else {
    $checkpointRun = (($parent.checkpoint) -split '/')[0]
    $checkpointLaunch = "artifacts/$checkpointRun-launch"
    $checkpointProofPath = "$checkpointLaunch/final-checkpoint-proof.json"
}
$pilotProofPath = 'artifacts/pilot-20261202h-launch/final-checkpoint-proof.json'
$parentParityProofPath = 'artifacts/parity-diagnostic-20261202/parity-fix-probe-b-proof.json'
$parityProofPath = $ParityProof
$qualificationPath = 'artifacts/local-task-qualification/qualification.json'

if ($RunId -notmatch '^train-[a-z0-9][a-z0-9-]{5,44}$' -or (Test-Path $newLaunch)) {
    throw 'Run ID is invalid or already has a launch record.'
}
foreach ($path in @($parentRoot, $checkpointProofPath, $pilotProofPath, $parityProofPath, $qualificationPath)) {
    if (!(Test-Path -LiteralPath $path)) { throw "Required resume evidence is missing: $path" }
}

$parentState = Get-Content "$parentRoot/state.json" -Raw | ConvertFrom-Json
$proof = Get-Content $checkpointProofPath -Raw | ConvertFrom-Json
$sourceLaunch = "artifacts/$CreditSourceRun-launch"
$sourceBudgetRaw = Get-Content "$sourceLaunch/budget.json" -Raw
$sourceBudget = $sourceBudgetRaw | ConvertFrom-Json
$sourceBudgetDoc = [System.Text.Json.JsonDocument]::Parse($sourceBudgetRaw)
$sourceLaunchTimeText = $sourceBudgetDoc.RootElement.GetProperty('observed_at_utc').GetString()
if ($parent.run_id -ne $ParentRun -or $parent.stage -ne 'train' -or
    $parentState.run_id -ne $ParentRun -or $parentState.state -notin @('interrupted','stopped_budget','finished') -or
    $proof.run_id -ne $checkpointRun -or
    (!$usesParentLatestCheckpoint -and $proof.checkpoint_path -ne $parent.checkpoint) -or
    ($usesParentLatestCheckpoint -and $proof.checkpoint_path -notlike "$ParentRun/checkpoints/*") -or
    $proof.optimizer_step -lt 1 -or !$proof.separate_process_reload -or
    !$proof.optimizer_lineage_verified -or !$proof.optimizer_loaded_on_cpu -or
    !$proof.cpu_rng_restored -or !$proof.cuda_rng_state_present) {
    throw 'The latest parent checkpoint does not have the required independent reload proof.'
}

$proofHash = (Get-FileHash $checkpointProofPath).Hash.ToLowerInvariant()
$pilotHash = (Get-FileHash $pilotProofPath).Hash.ToLowerInvariant()
$parityHash = (Get-FileHash $parityProofPath).Hash.ToLowerInvariant()
$priorParityHash = (Get-FileHash $parentParityProofPath).Hash.ToLowerInvariant()
$newParityProbe = Get-Content $parityProofPath -Raw | ConvertFrom-Json
$qualificationHash = (Get-FileHash $qualificationPath).Hash.ToLowerInvariant()
if ($pilotHash -ne $parent.pilot_proof_sha256 -or
    $parityHash -ne $parent.parity_proof_sha256 -or
    ($parent.parity_proof_lineage -and $priorParityHash -ne $parent.parity_proof_lineage.prior_parity_proof_sha256) -or
    $qualificationHash -ne $parent.qualification_sha256 -or
    (!$usesParentLatestCheckpoint -and (Get-FileHash $checkpointProofPath).Hash.ToLowerInvariant() -ne $parent.checkpoint_proof_sha256) -or
    (!$usesParentLatestCheckpoint -and $parent.resume.optimizer_step -ne $proof.optimizer_step) -or
    (!$usesParentLatestCheckpoint -and $parent.resume.adapter_sha256 -ne $proof.adapter_sha256) -or
    (!$usesParentLatestCheckpoint -and $parent.resume.adapter_file_sha256 -ne $proof.adapter_file_sha256) -or
    (!$usesParentLatestCheckpoint -and $parent.resume.training_state_sha256 -ne $proof.training_state_sha256)) {
    throw 'Resume evidence hashes do not match the sealed parent manifest.'
}
if ($newParityProbe.status -ne 'passed' -or $newParityProbe.backend -ne 'efficient_sdpa' -or
    $newParityProbe.loss_scorer_source_sha256 -ne (Get-FileHash 'src/spark_opencode_rl/episode_grpo.py').Hash.ToLowerInvariant() -or
    $newParityProbe.attention_source_sha256 -ne (Get-FileHash 'src/spark_opencode_rl/parity_attention.py').Hash.ToLowerInvariant()) {
    throw 'Fresh L40S parity evidence does not cover the current source.'
}
$groupsPath = "$parentRoot/groups.jsonl"
if (Test-Path -LiteralPath $groupsPath) {
    $groups = @(Get-Content -LiteralPath $groupsPath | ForEach-Object { $_ | ConvertFrom-Json })
} else {
    $episodesPath = "$parentRoot/episodes.jsonl"
    if ($parentState.state -ne 'interrupted' -or !(Test-Path -LiteralPath $episodesPath)) {
        throw 'A missing group log is valid only for an interrupted run with an episode log.'
    }
    $expectedGroup = 'g{0:D5}' -f [int]$parent.start_group_index
    $attempts = @(Get-Content -LiteralPath $episodesPath | ForEach-Object { $_ | ConvertFrom-Json })
    if (@($attempts | Where-Object { $_.group_id -ne $expectedGroup }).Count -gt 0 -or
        @($attempts | Where-Object { $_.group_id -eq $expectedGroup -and $_.scored -eq $true }).Count -ge 4) {
        throw 'The missing group log cannot be reconstructed as one incomplete group.'
    }
    $groups = @()
}
 $completedGroups = @($groups | Where-Object { $_.status -ne 'incomplete_budget' })
if ($ParentRun -ne $checkpointRun) {
    if (@($completedGroups | Where-Object { $_.updated -ne $false -or $_.optimizer_step -ne $proof.optimizer_step }).Count) {
        throw 'The child run changed policy weights and cannot resume from its ancestor checkpoint.'
    }
}
$null = & $policy -m spark_opencode_rl verify-artifacts $parentRoot
if ($LASTEXITCODE -ne 0) { throw 'Parent run artifact inventory failed local verification.' }

$appsRaw = & $cli -m modal app list --json
if ($LASTEXITCODE -ne 0) { throw 'Modal CLI app inventory failed.' }
$apps = ConvertTo-ModalAppRows ($appsRaw | ConvertFrom-Json)
$activeSpark = @($apps | Where-Object {
    $_.description -like 'spark-opencode-rl*' -and [int]$_.tasks -gt 0
})
if ($activeSpark.Count) { throw 'A Spark Modal app still has active tasks.' }
$parentSandboxApps = @($apps | Where-Object { $_.description -eq "spark-opencode-rl-sb-$ParentRun" })
if ($parentSandboxApps.Count -gt 1) { throw 'Parent sandbox app identity is ambiguous.' }
$parentAppIds = @($parentAppId)
if ($parentSandboxApps.Count -eq 1) { $parentAppIds += $parentSandboxApps[0].app_id }
$parentApps = @($apps | Where-Object { $_.app_id -in $parentAppIds })
if (@($parentApps | Where-Object { $_.state -ne 'stopped' -or [int]$_.tasks -ne 0 }).Count) {
    throw 'The interrupted parent worker or sandbox is not fully stopped.'
}

$billingRaw = & $cli -m modal billing report --for 'this month' --json
if ($LASTEXITCODE -ne 0) { throw 'Modal CLI billing refresh failed.' }
$billingPath = "$newLaunch/billing-before-resume.json"
$billing = ConvertTo-ModalBillingRows ($billingRaw | ConvertFrom-Json)
$sourceLaunchTime = [DateTimeOffset]::Parse($sourceLaunchTimeText, $culture)
$upperBounds = @{}
foreach ($directory in Get-ChildItem -LiteralPath 'artifacts' -Directory -Filter '*-launch') {
    $idPath = Join-Path $directory.FullName 'app-id.txt'
    if (!(Test-Path -LiteralPath $idPath)) { continue }
    $launchPath = Join-Path $directory.FullName 'launch.json'
    if (!(Test-Path -LiteralPath $launchPath)) { continue }
    $mappedRunId = (Get-Content -LiteralPath $launchPath -Raw | ConvertFrom-Json).run_id
    $statePath = "artifacts/$mappedRunId/state.json"
    if (!(Test-Path -LiteralPath $statePath)) { continue }
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($state.resource_upper_bound_usd) {
        $upperBounds[(Get-Content -LiteralPath $idPath -Raw).Trim()] = [decimal]$state.resource_upper_bound_usd
    }
}
$postLaunchCost = [decimal]0
$postLaunchCostRows = @()
foreach ($appRecord in $apps) {
    $created = [DateTimeOffset]::Parse([string]$appRecord.created_at)
    if ($created.UtcDateTime -lt $sourceLaunchTime.UtcDateTime) { continue }
    $appCost = [decimal]0
    foreach ($row in $billing) {
        if ([string]$row.object_id -ceq [string]$appRecord.app_id) {
            $appCost += [decimal]::Parse([string]$row.cost, $culture)
        }
    }
    if ($upperBounds.ContainsKey([string]$appRecord.app_id)) {
        $appCost = [Math]::Max($appCost, $upperBounds[[string]$appRecord.app_id])
    }
    $postLaunchCost += $appCost
    if ($appCost -gt 0) { $postLaunchCostRows += [pscustomobject]@{app_id=$appRecord.app_id; cost=$appCost} }
}
$creditSource = 'prior operator attestation reconciled to posted Modal app IDs since source launch'
if ($OperatorUnmetered) {
    $available = $null
    $creditSource = 'operator authorized continuation without a credit cap; technical timeout applies'
} elseif ($AttestedCreditUsd -gt 0) {
    $available = $AttestedCreditUsd
    $creditSource = 'user-reported current Modal balance; Modal CLI does not expose a live balance'
} else {
    $available = [decimal]::Parse([string]$sourceBudget.reconciled_credit_usd, $culture) - $postLaunchCost
}
if (!$OperatorUnmetered) {
    $available = [Math]::Floor($available * 100000000) / 100000000
    if ($available -le 0.5) { throw 'The conservatively reconciled credit cannot cover a bounded continuation.' }
}

$fixed = [decimal]0.25
$creditHardTimeout = if ($OperatorUnmetered) { 20000 } else { [Math]::Floor((($available - $fixed) * 3600) / [decimal]3.5) - 120 }
$hardTimeout = [int][Math]::Min($creditHardTimeout, 20000)
if ($MaxWorkerSeconds -gt 0) { $hardTimeout = [Math]::Min($hardTimeout, $MaxWorkerSeconds + 45) }
$workerSeconds = $hardTimeout - 45
if ($hardTimeout -lt 300) { throw 'Reconciled credit or profiling cap yields an invalid hard timeout.' }
$scheduledGroups = [int]$parent.groups - $completedGroups.Count
if ($MaxGroups -gt 0) { $scheduledGroups = [Math]::Min($scheduledGroups, $MaxGroups) }
if ($scheduledGroups -lt 1) { throw 'The parent run has no remaining groups.' }

New-Item -ItemType Directory -Path $newLaunch | Out-Null
$billingRaw | Set-Content -Encoding utf8 $billingPath
$budget = [ordered]@{
    run_id = $RunId
    observed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
    source_credit_usd = if ($OperatorUnmetered) { $null } elseif ($AttestedCreditUsd -gt 0) { $AttestedCreditUsd.ToString($culture) } else { [string]$sourceBudget.reconciled_credit_usd }
    source_run = $CreditSourceRun
    source = $creditSource
    posted_and_conservative_usage_since_source_usd = $postLaunchCost.ToString($culture)
    cost_app_ids = $postLaunchCostRows
    reconciled_credit_usd = if ($OperatorUnmetered) { $null } else { $available.ToString($culture) }
    credit_source_note = if ($OperatorUnmetered) { $creditSource } elseif ($AttestedCreditUsd -gt 0) { 'Starting balance supplied by the user. Modal CLI confirms posted usage, not live account balance.' } else { 'Modal CLI reports usage, not account balance; remainder is inferred from the prior attestation.' }
    conservative_rate_usd_per_hour = '3.5'
    fixed_cost_allowance_usd = '0.25'
    cleanup_seconds = 120
    hard_timeout_seconds = $hardTimeout
    worker_seconds = $workerSeconds
    scheduled_groups = $scheduledGroups
    worker_upper_bound_usd = ([decimal]$workerSeconds * [decimal]3.5 / 3600).ToString($culture)
    checkpoint = $proof.checkpoint_path
    checkpoint_proof_sha256 = $proofHash
    function_call_mode = 'Function.spawn plus modal run --detach'
} | ConvertTo-Json -Depth 8
$budget | Set-Content -Encoding utf8 "$newLaunch/budget.json"

$env:SPARK_MODAL_STAGE = 'train'
$env:SPARK_MODAL_HARD_TIMEOUT = [string]$hardTimeout
$argsList = @(
    '-m', 'modal', 'run', '--detach', 'modal_app.py::launch',
    '--run-id', $RunId,
    '--workspace-image', $parent.workspace_image,
    '--seconds', [string]$workerSeconds,
    '--groups', [string]$scheduledGroups,
    '--committed-total', [string]$parent.committed_total_usd,
    '--committed-stage', [string]$parent.committed_stage_usd,
    '--checkpoint', $proof.checkpoint_path,
    '--checkpoint-proof', $checkpointProofPath,
    '--pilot-proof', $pilotProofPath,
    '--qualification', $qualificationPath,
    '--turn-limit', '2048',
    '--episode-token-limit', '8192',
    '--model-context-limit', '12288',
    '--opencode-context-limit', '10240',
    '--agent-timeout-seconds', '240',
    '--action-limit', '16',
    '--reasoning-effort', 'high',
    '--disable-title',
    '--full-precision-bf16-reduction',
    '--main-training',
    '--attention-backend', 'efficient_sdpa',
    '--parity-proof', $parityProofPath,
    '--spend-remaining-credit',
    '--main-resume-from', $parentRoot,
    '--spawn-detached'
)
$argsList += @('--rollout-concurrency', [string]$RolloutConcurrency,
               '--groups-per-update', [string]$GroupsPerUpdate,
               '--inference-max-batch-size', [string]$InferenceBatchSize,
               '--inference-batch-wait-ms', '8', '--adaptive-sampling',
               '--adaptive-history-runs', 'train-20261202g,train-20261203b',
               '--prior-parity-proof', $parentParityProofPath)
if ($InferenceProfileProof) {
    $argsList += @('--inference-backend', 'l40s_cached', '--inference-profile-proof', $InferenceProfileProof)
}
if ($OperatorUnmetered) { $argsList += '--operator-unmetered' }
else { $argsList += @('--credit', $available.ToString($culture)) }

$stdoutPath = "$newLaunch/modal-cli-stdout.log"
$stderrPath = "$newLaunch/modal-cli-stderr.log"
& $cli @argsList 1> $stdoutPath 2> $stderrPath
$cliExitCode = $LASTEXITCODE
$modalOutput = @()
if (Test-Path $stdoutPath) { $modalOutput += Get-Content -LiteralPath $stdoutPath -Encoding utf8 }
if (Test-Path $stderrPath) { $modalOutput += Get-Content -LiteralPath $stderrPath -Encoding utf8 }
$modalOutput | ForEach-Object {
    $line = [string]$_
    Add-Content -LiteralPath "$newLaunch/cli.log" -Value $line -Encoding utf8
    if ($line -match 'https://modal.com/apps/[^/]+/main/(ap-[a-zA-Z0-9]+)') {
        $Matches[1] | Set-Content -Encoding ascii "$newLaunch/app-id.txt"
    }
    if ($line.StartsWith('Spark launch ')) {
        $line.Substring(13) | Set-Content -Encoding utf8 "$newLaunch/launch.json"
    }
    if ($line.StartsWith('Spark spawned ')) {
        $spawned = $line.Substring(14) | ConvertFrom-Json
        $spawned.function_call_id | Set-Content -Encoding ascii "$newLaunch/function-call-id.txt"
        $spawned | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 "$newLaunch/spawn-receipt.json"
    }
    $line
}
$afterRaw = & $cli -m modal app list --json
if ($LASTEXITCODE -ne 0) { throw 'Could not confirm the spawned app.' }
$after = ConvertTo-ModalAppRows ($afterRaw | ConvertFrom-Json)
if (!(Test-Path "$newLaunch/app-id.txt")) {
    $previousIds = @($apps | ForEach-Object app_id)
    $candidates = @($after | Where-Object {
        $_.description -eq 'spark-opencode-rl' -and $_.app_id -notin $previousIds -and [int]$_.tasks -gt 0
    })
    if ($candidates.Count -eq 1) {
        $candidates[0].app_id | Set-Content -Encoding ascii "$newLaunch/app-id.txt"
    }
}
if (!(Test-Path "$newLaunch/app-id.txt") -or !(Test-Path "$newLaunch/function-call-id.txt") -or
    !(Test-Path "$newLaunch/launch.json")) {
    throw 'Modal did not return a complete detached launch receipt.'
}

$appId = (Get-Content "$newLaunch/app-id.txt" -Raw).Trim()
$receipt = Get-Content "$newLaunch/spawn-receipt.json" -Raw | ConvertFrom-Json
$launchedApp = @($after | Where-Object { $_.app_id -eq $appId })
if ($launchedApp.Count -ne 1 -or $launchedApp[0].description -ne 'spark-opencode-rl') {
    throw 'Could not identify the exact newly spawned training app.'
}
$containersRaw = & $cli -m modal container list --app-id $appId --json
if ($LASTEXITCODE -ne 0) { throw 'Could not verify the new worker container.' }
$containers = $containersRaw | ConvertFrom-Json
if ($containers.Count -lt 1) { throw 'Spawned training has no active Modal worker container.' }

[ordered]@{
    run_id = $RunId
    app_id = $appId
    function_call_id = $receipt.function_call_id
    state = $launchedApp[0].state
    tasks = $launchedApp[0].tasks
    container_count = $containers.Count
    checkpoint = $proof.checkpoint_path
    available_credit_estimate_usd = if ($OperatorUnmetered) { $null } else { $available.ToString($culture) }
    hard_timeout_seconds = $hardTimeout
    modal_cli_exit_code = $cliExitCode
    modal_cli_note = if ($cliExitCode -eq 0) { 'completed' } else { 'spawn receipt and live remote container were verified despite a local final-log wait timeout' }
    observed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
} | ConvertTo-Json | Set-Content -Encoding utf8 "$newLaunch/initial-state.json"

Write-Output "Spawned $RunId on Modal app $appId. Function call ID is stored at $newLaunch/function-call-id.txt."
Write-Output "The job is remote; this local command has returned and the computer may be shut down."
