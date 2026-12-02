param(
    [Parameter(Mandatory)][string] $ControllerResult,
    [Parameter(Mandatory)][string] $Output
)

$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE='metekizilcik'
$env:PYTHONUTF8='1'
$cli=(Resolve-Path -LiteralPath '.venv-broker/Scripts/python.exe').Path
$runs=Get-Content -LiteralPath $ControllerResult -Raw | ConvertFrom-Json
$raw=& $cli -m modal app list --json
if ($LASTEXITCODE -ne 0) { throw 'The Modal CLI did not return the application list.' }
$apps=@($raw | ConvertFrom-Json)
$observations=foreach ($stage in @('training','evaluation')) {
    $run=$runs."${stage}_run"
    $id=$runs."${stage}_app"
    if ($run -notmatch '^(train|eval)-[a-z0-9][a-z0-9-]{5,44}$' -or $id -notmatch '^ap-[a-zA-Z0-9]+$') {
        throw "Invalid controller identity for $stage."
    }
    $targets=@{
        runner=@($apps | Where-Object { $_.app_id -eq $id -and $_.description -eq 'spark-opencode-rl' })
        sandbox=@($apps | Where-Object description -eq "spark-opencode-rl-sb-$run")
    }
    foreach ($role in @('runner','sandbox')) {
        $selected=$targets[$role]
        if ($selected.Count -gt 1) { throw "Ambiguous Modal app for $run/$role." }
        if ($selected.Count -eq 0) {
            [ordered]@{stage=$stage; run_id=$run; role=$role; app_id= $(if ($role -eq 'runner') {$id});
                       state=$null; tasks=$null; container_ids=$null}
            continue
        }
        $app=$selected[0]
        $containers=& $cli -m modal container list --app-id $app.app_id --json
        if ($LASTEXITCODE -ne 0) { throw "Container query failed for $($app.app_id)." }
        [ordered]@{stage=$stage; run_id=$run; role=$role; app_id=$app.app_id; state=$app.state;
                   tasks=[int]$app.tasks; stopped_at=$app.stopped_at;
                   container_ids=@($containers | ConvertFrom-Json | ForEach-Object { $_.container_id })}
    }
}
$document=[ordered]@{schema_version=1; observed_at_utc=(Get-Date).ToUniversalTime().ToString('o');
    profile=$env:MODAL_PROFILE; app_list_command='modal app list --json';
    container_command='modal container list --app-id APP_ID --json'; observations=@($observations)}
$document | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Output -Encoding utf8
