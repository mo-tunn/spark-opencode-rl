param(
    [string] $CredentialFile = (Join-Path (Split-Path -Parent $PSScriptRoot) 'kaggle (1).json'),
    [string] $ReceiptRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) 'artifacts/kaggle-eval-preflight'),
    [ValidateRange(0,1800)][int] $WaitSeconds = 0,
    [switch] $Cpu
)

$ErrorActionPreference = 'Stop'
$prefix = if ($Cpu) { 'cpu-' } else { '' }
$submission = Get-Content -LiteralPath (Join-Path $ReceiptRoot "${prefix}submission.json") -Raw | ConvertFrom-Json
if ($submission.kernel -notmatch '^[A-Za-z0-9_-]+/spark-bf16-preflight-[0-9]{8}-[0-9]{6}(-cpu)?$' -or
    $submission.kernel.EndsWith('-cpu') -ne $Cpu.IsPresent) {
    throw 'Invalid preflight notebook identifier.'
}
$kernelVersion = "$($submission.kernel)/1"
$credential = Get-Content -LiteralPath $CredentialFile -Raw | ConvertFrom-Json
$previous = @{
    KAGGLE_USERNAME = $env:KAGGLE_USERNAME
    KAGGLE_KEY = $env:KAGGLE_KEY
    KAGGLE_API_TOKEN = $env:KAGGLE_API_TOKEN
}
try {
    if ($credential.username -ne ($submission.kernel -split '/')[0] -or !$credential.key) {
        throw 'The credential does not match the recorded notebook owner.'
    }
    $env:KAGGLE_USERNAME = [string]$credential.username
    $env:KAGGLE_KEY = [string]$credential.key
    $env:KAGGLE_API_TOKEN = $null
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds($WaitSeconds)
    do {
        $reply = & python -m kaggle -W kernels status $kernelVersion 2>&1
        if ($LASTEXITCODE -ne 0) { throw 'Kaggle CLI could not read notebook status.' }
        $status = [regex]::Match(($reply -join ' '), 'KernelWorkerStatus\.([A-Z_]+)').Groups[1].Value
        if (!$status) { throw 'Unexpected Kaggle CLI status format.' }
        [ordered]@{
            kernel_version = $kernelVersion
            state = $status
            observed_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        } | ConvertTo-Json -Compress | Set-Content -LiteralPath (Join-Path $ReceiptRoot "${prefix}remote-status.json") -Encoding utf8NoBOM
        Write-Output "$kernelVersion $status"
        if ($status -eq 'COMPLETE') {
            $target = Join-Path $ReceiptRoot "${prefix}kaggle-output"
            & python -m kaggle -W kernels output $kernelVersion -p $target --file-pattern '(^|/)spark-preflight\.json$' --force
            if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath (Join-Path $target 'spark-preflight.json'))) {
                throw 'The completed job did not produce the expected receipt.'
            }
            Get-Content -LiteralPath (Join-Path $target 'spark-preflight.json')
            break
        }
        if ($status -in @('ERROR','CANCELLED','FAILED')) {
            & python -m kaggle -W kernels logs $kernelVersion |
                Set-Content -LiteralPath (Join-Path $ReceiptRoot "${prefix}remote-execution.log") -Encoding utf8NoBOM
            break
        }
        if ([DateTimeOffset]::UtcNow -ge $deadline) { break }
        Start-Sleep -Seconds 20
    } while ([DateTimeOffset]::UtcNow -lt $deadline)
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
    $credential = $null
}
