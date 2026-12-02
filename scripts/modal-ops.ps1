param(
    [Parameter(Mandatory)]
    [ValidateSet('doctor','status','logs','monitor','stop','fetch')]
    [string] $Action,
    [string] $RunId,
    [string] $AppId,
    [string] $Destination,
    [switch] $ResumeFetch,
    [ValidateRange(1,12)]
    [int] $Transfers = 6,
    [ValidateRange(1,1000)]
    [int] $Checks = 3
)

$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:MODAL_PROFILE='metekizilcik'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONPATH='src'
$cli='.venv-broker/Scripts/python.exe'
if (Test-Path -LiteralPath $cli) { $cli=(Resolve-Path -LiteralPath $cli).Path }
else { $cli=(Get-Command python -CommandType Application).Source }
$volume='spark-opencode-rl-runs-v1'

function Get-ProjectApp {
    if ($AppId -notmatch '^ap-[A-Za-z0-9]+$') {
        throw 'Pass the exact app ID from the launch log.'
    }
    $apps = (& $cli -m modal app list --json) | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw 'Modal app listing failed.' }
    $app = $apps | Where-Object {
        ($_.app_id -eq $AppId -or $_.'App ID' -eq $AppId) -and $_.description -eq 'spark-opencode-rl'
    }
    if (@($app).Count -ne 1) { throw 'App ID does not identify one experiment app.' }
    return $app
}

switch ($Action) {
    'doctor' {
        & $cli -m modal --version
        & $cli -m modal profile list
        & $cli -m modal app list --json
        & $cli -m modal billing report --for 'this month' --json
    }
    'status' { Get-ProjectApp }
    'logs' {
        $null = Get-ProjectApp
        & $cli -m modal app logs $AppId --follow
    }
    'monitor' {
        for ($i=0; $i -lt $Checks; $i++) {
            $app = Get-ProjectApp
            $app
            if ($app.state -eq 'stopped') { break }
            & $cli -m modal container list --app-id $AppId --json
            if ($i + 1 -lt $Checks) { Start-Sleep -Seconds 15 }
        }
    }
    'stop' {
        $app = Get-ProjectApp
        if ($app.state -ne 'stopped') { & $cli -m modal app stop --yes $AppId }
    }
    'fetch' {
        if ($RunId -notmatch '^(pilot|train|eval)-[a-z0-9][a-z0-9-]{5,44}$') {
            throw 'Pass the exact run ID from the launch manifest.'
        }
        if (!$Destination) { $Destination = "artifacts/$RunId" }
        if ((Test-Path -LiteralPath $Destination) -and !$ResumeFetch) {
            throw 'Use a new destination or pass -ResumeFetch to verify and reuse existing files.'
        }
        New-Item -ItemType Directory -Force -Path $Destination | Out-Null
        $Destination=(Resolve-Path -LiteralPath $Destination).Path
        $inventory = Join-Path $Destination 'checksums.sha256'
        & $cli -m modal volume get $volume "/$RunId/checksums.sha256" $inventory --force
        if ($LASTEXITCODE -ne 0) { throw 'No final checksum inventory available.' }
        $known = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        $downloads = @(
        foreach ($line in (Get-Content -LiteralPath $inventory)) {
            if ($line -notmatch '^([0-9a-f]{64})  ([A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*)$') {
                throw 'Unexpected artifact checksum entry.'
            }
            $digest = $Matches[1]
            $part = $Matches[2]
            if (($part -split '/') -contains '..' -or ($part -split '/') -contains '.') {
                throw 'Invalid artifact path component.'
            }
            if (!$known.Add($part)) { throw 'Duplicate artifact path in checksum inventory.' }
            $local = Join-Path $Destination $part
            if ((Test-Path -LiteralPath $local -PathType Leaf) -and
                (Get-FileHash -LiteralPath $local -Algorithm SHA256).Hash -eq $digest) { continue }
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $local) | Out-Null
            [pscustomobject]@{ Remote="/$RunId/$part"; Local=$local }
        }
        )
        $failed = @($downloads | ForEach-Object -Parallel {
            $transferCli=$using:cli
            $transferVolume=$using:volume
            $transferOutput=& $transferCli -m modal volume get $transferVolume $_.Remote $_.Local --force 2>&1
            if ($LASTEXITCODE -ne 0) { "Transfer failed for $($_.Remote): $transferOutput" }
        } -ThrottleLimit $Transfers)
        if ($failed.Count) { throw ($failed -join "`n") }
        & $cli -m spark_opencode_rl verify-artifacts $Destination
    }
}
exit $LASTEXITCODE
