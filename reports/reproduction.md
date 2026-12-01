# Reproduction

Run from the repository root using PowerShell 7. Bootstrap draws only from pinned public assets and checks hashes before extraction.

```powershell
./scripts/bootstrap-local.ps1
$env:PYTHONPATH='src'
uv run --locked --python 3.12 pytest -q
python -m spark_opencode_rl prepare-data
wsl -d Ubuntu -- bash scripts/local-smoke.sh controls
wsl -d Ubuntu -- bash scripts/local-smoke.sh all 20261201
python scripts/summarize-evidence.py
uv run --locked --no-default-groups --with matplotlib==3.10.8 python scripts/plot-prefill.py
```

The original 8K run preceded the now-explicit 12K cap and no-context-shift setting. The 12K configuration verifies the current wiring and may produce a different outcome under sampling.

To repeat the local BF16 numerical probe, use a new output directory.

```powershell
$env:PYTHONPATH='src'
$env:UV_PROJECT_ENVIRONMENT='.venv-policy'
uv sync --locked --python 3.12 --no-default-groups --group policy
python scripts/fetch-policy.py .cache/upstream/model
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_MODULES_CACHE=(Join-Path (Get-Location) '.cache/hf-model-modules')
& .venv-policy/Scripts/python.exe scripts/model-probe.py --snapshot .cache/upstream/model --output artifacts/local-bf16-probe-repeat
```

The probe runs on CPU and may take several minutes. The broker has a separate environment.

```powershell
$env:UV_PROJECT_ENVIRONMENT='.venv-broker'
uv sync --locked --python 3.12 --no-default-groups --group broker
& .venv-broker/Scripts/openenv.exe harbor info --harness opencode --json
```

Authenticated Modal commands and credit prerequisites are in the runbook. The local tests do not substitute for qualification of a real paid pilot. [CLI runbook](../docs/modal_runbook.md)
