param([int]$WaitMinutes = 15)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
$python = (Get-Command python.exe).Source
$connectionPath = Join-Path $root 'artifacts/kaggle-training-task-screen-20261203/jupyter-url.txt'
$mutex = [Threading.Mutex]::new($false, 'Local\SparkStep19WslScreen')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (!$ownsMutex) { throw 'Another step-19 controller already owns this screen.' }
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    $sessionFloor = (Get-Date).AddHours(-3)
    Write-Output 'Waiting for a refreshed local Kaggle Jupyter connection.'
    while ((Get-Date) -lt $deadline) {
        $connection = Get-Item -LiteralPath $connectionPath -ErrorAction SilentlyContinue
        if ($connection -and $connection.LastWriteTime -ge $sessionFloor) {
            & $python -u scripts/start_kaggle_step19_wsl.py
            if ($LASTEXITCODE -eq 0) {
                & $python -u scripts/run_kaggle_step16_screen.py --step19 --smoke-then-remaining --retry-unscored
                exit $LASTEXITCODE
            }
            throw 'Step-19 notebook bootstrap failed; see the launch diagnostics.'
        }
        Start-Sleep -Seconds 5
    }
    throw 'Timed out waiting for the refreshed Kaggle connection.'
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
