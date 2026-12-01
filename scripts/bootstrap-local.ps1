$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Assert-NativeExit([string] $Action) {
    if ($LASTEXITCODE -ne 0) { throw "$Action failed with exit $LASTEXITCODE" }
}

function Receive-VerifiedAsset([string] $Url, [string] $Destination, [string] $Sha256) {
    if ((Test-Path -LiteralPath $Destination) -and
        (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $Sha256) { return }
    New-Item -ItemType Directory -Path (Split-Path -Parent $Destination) -Force | Out-Null
    $partial = "$Destination.part"
    curl.exe --fail --silent --show-error --location --retry 2 --connect-timeout 15 --max-time 600 --continue-at - --output $partial $Url
    Assert-NativeExit "Download of $Destination"
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $Sha256) {
        throw "Digest mismatch for $Destination"
    }
    Move-Item -LiteralPath $partial -Destination $Destination -Force
}

$dataset = '.cache/dataset-lf'
$revision = '3f3cfaf6c8ebcc43335296a50f164f7ade6612ad'
if (!(Test-Path -LiteralPath "$dataset/.git")) {
    git init -b pinned $dataset
    Assert-NativeExit 'Dataset repository initialization'
    git -C $dataset config core.autocrlf false
    Assert-NativeExit 'Pinning LF checkout'
}
git -C $dataset -c core.longpaths=true fetch --depth=1 https://huggingface.co/datasets/efederici/smol-software-harbor $revision
Assert-NativeExit 'Dataset fetch'
git -C $dataset -c core.longpaths=true checkout --detach $revision
Assert-NativeExit 'Dataset checkout'

$assets = @(
    @{ Url = 'https://github.com/anomalyco/opencode/releases/download/v1.19.6/opencode-linux-x64.tar.gz'; Destination = '.cache/tools/opencode-linux-x64.tar.gz'; Sha256 = '47734e08968b30cc22a0bffb6d9feeed76ad4aa743213a12122040392d09a057' }
    @{ Url = 'https://github.com/ggml-org/llama.cpp/releases/download/b12902/llama-b12902-bin-ubuntu-x64.tar.gz'; Destination = '.cache/tools/llama-b12902-bin-ubuntu-x64.tar.gz'; Sha256 = '921f7abd9b08785c39ed569f6bb5514111e15dc30ea4bfc220bcacef61524007' }
    @{ Url = 'https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF/resolve/c4bc25be0e537d55266d90a08bdef931f4cf580a/Spark-X2.6-1.7B-Q4_K_M.gguf'; Destination = '.cache/models/Spark-X2.6-1.7B-Q4_K_M.gguf'; Sha256 = '7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7' }
    @{ Url = 'https://archive.ubuntu.com/ubuntu/pool/main/b/bubblewrap/bubblewrap_0.9.0-1ubuntu0.3_amd64.deb'; Destination = '.cache/tools/bwrap/bubblewrap.deb'; Sha256 = '2461f1beee9cb04c8942739fe1a2b37e7b7c2a3d518f0779dc75f9245baa3094' }
    @{ Url = 'https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-14/libgomp1_14-20240412-0ubuntu1_amd64.deb'; Destination = '.cache/tools/libgomp/libgomp.deb'; Sha256 = 'cc2ca1193d2c11d7383bdb03dd333cc621d128237b82dafeb8d7f2bd8302f3dd' }
)
foreach ($asset in $assets) { Receive-VerifiedAsset @asset }
wsl -d Ubuntu -- bash -ec 'mkdir -p .cache/tools/oc .cache/tools/llama; tar xzf .cache/tools/opencode-linux-x64.tar.gz -C .cache/tools/oc; tar xzf .cache/tools/llama-b12902-bin-ubuntu-x64.tar.gz -C .cache/tools/llama; dpkg -x .cache/tools/bwrap/bubblewrap.deb .cache/tools/bwrap; dpkg -x .cache/tools/libgomp/libgomp.deb .cache/tools/libgomp'
Assert-NativeExit 'WSL tool extraction'
uv pip install --target .cache/tools/pydeps --python-platform x86_64-unknown-linux-gnu --python-version 3.12 pytest==9.0.2 iniconfig==2.3.1 packaging==26.4 pluggy==1.7.0 pygments==2.21.0
Assert-NativeExit 'Smoke verifier dependencies'
