param([int]$BootstrapProcessId = 0)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = '1'
$python = (Get-Command python.exe).Source
$directory = 'artifacts/kaggle-step19-fresh50'
$mutex = [Threading.Mutex]::new($false, 'Local\SparkKaggleFresh50')
$owns = $false
try {
    try { $owns = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owns = $true }
    if (!$owns) { throw 'A fresh-50 Kaggle controller is already active.' }
    if (!$BootstrapProcessId) {
        & $python -u scripts/start_kaggle_step19_wsl.py --fresh50
        if ($LASTEXITCODE -ne 0) { throw 'Step-19 Kaggle bootstrap failed.' }
    }
    $deadline = (Get-Date).AddMinutes(18)
    while (!(Test-Path "$directory/selection.json") -or !(Test-Path "$directory/interactive-model-receipt.json")) {
        if ((Get-Date) -ge $deadline) { throw 'Kaggle model load or task qualification did not finish.' }
        if (!(Test-Path "$directory/interactive-model-receipt.json") -and $BootstrapProcessId -gt 0 -and
            !(Get-Process -Id $BootstrapProcessId -ErrorAction SilentlyContinue)) {
            throw 'Kaggle bootstrap exited without a verified model receipt.'
        }
        Start-Sleep -Seconds 5
    }
    $options = @('--fresh50', '--remaining')
    if (!(Test-Path "$directory/interactive-screen-summary.json")) { $options += '--smoke-then-remaining' }
    & $python -u scripts/run_kaggle_step16_screen.py @options
    exit $LASTEXITCODE
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
