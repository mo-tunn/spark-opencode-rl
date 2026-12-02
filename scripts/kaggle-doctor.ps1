param([string] $CredentialFile = (Join-Path (Split-Path -Parent $PSScriptRoot) 'kaggle (1).json'))

$ErrorActionPreference = 'Stop'
$credential = Get-Content -LiteralPath $CredentialFile -Raw | ConvertFrom-Json
$previous = @{
    KAGGLE_USERNAME = $env:KAGGLE_USERNAME
    KAGGLE_KEY = $env:KAGGLE_KEY
    KAGGLE_API_TOKEN = $env:KAGGLE_API_TOKEN
}
try {
    if ($credential.PSObject.Properties.Name -contains 'username' -and
        $credential.PSObject.Properties.Name -contains 'key') {
        $env:KAGGLE_USERNAME = [string]$credential.username
        $env:KAGGLE_KEY = [string]$credential.key
        $env:KAGGLE_API_TOKEN = $null
    } elseif ($credential.PSObject.Properties.Name -contains 'token') {
        $env:KAGGLE_API_TOKEN = [string]$credential.token
        $env:KAGGLE_USERNAME = $null
        $env:KAGGLE_KEY = $null
    } else {
        throw 'Unsupported Kaggle credential file.'
    }
    & python -m kaggle kernels list --mine --page-size 1 *> $null
    if ($LASTEXITCODE -ne 0) { throw 'Kaggle rejected the read-only account check.' }
    'Kaggle CLI authenticated successfully.'
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
    $credential = $null
}
