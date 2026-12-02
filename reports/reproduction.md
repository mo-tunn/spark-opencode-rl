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

Authenticated Modal preparation, bounded launch commands and monitored app operations are in the runbook. The isolated task controls can be reproduced with `wsl -d Ubuntu -- env PYTHONPATH=src python3 scripts/qualify-data.py --output artifacts/local-task-qualification-repeat`. The local BF16 broker contract and the upstream TRL CPU fixture are independently executable with the pinned interpreters.

```powershell
& .venv-policy/Scripts/python.exe scripts/capture-contract.py --snapshot .cache/upstream/model --broker-python .venv-broker/Scripts/python.exe --output artifacts/local-bf16-openenv-repeat
& .venv-policy/Scripts/python.exe scripts/test-trl-adapter.py .cache/upstream/model artifacts/local-trl-fork-repeat
./scripts/modal-ops.ps1 -Action fetch -RunId <completed-run-id>
python scripts/report-runs.py artifacts/<completed-run-id>
python scripts/audit-rollouts.py artifacts/<completed-run-id>
uv run --locked --no-default-groups --with matplotlib==3.10.8 python scripts/plot-modal-runs.py
```

The local tests and tests with synthetic traces address specific contracts. The paid pilot supplies the real Spark/OpenCode traces needed for qualification. [CLI runbook](../docs/modal_runbook.md)

For the billing record, query with the existing CLI profile, preserve the original response privately, and generate the project-only report. Posted usage covers full hourly intervals and may lag the running stage.

```powershell
$env:MODAL_PROFILE='metekizilcik'
$observedUtc=(Get-Date).ToUniversalTime().ToString('o')
python -m modal billing report --start 2026-12-01 --resolution h --json | Set-Content -Encoding utf8 .cache/modal-billing.json
python scripts/report-modal-billing.py .cache/modal-billing.json --observed-at $observedUtc
```

After evaluation has ended and the exact app is idle, use `scripts/report-paired.py` on its sealed directory. It verifies the frozen split and 180 s common arm cap, computes the common subset, and counts tool calls from the raw OpenEnv captures. The following chart is generated only if paired scores are present.

```powershell
python scripts/report-paired.py artifacts/<eval-run-id>
uv run --locked --no-default-groups --with matplotlib==3.10.8 python scripts/plot-paired.py
```

After the controller has written its terminal result, capture application and container closure from the authenticated Modal CLI, and produce the joined report. The join rechecks both sealed file inventories, the adapter and training-state hashes, the evaluation launch binding, and task-level scores before rendering the aggregate result. Hourly posted usage and estimated execution costs remain separate. The CLI does not expose current credit.

```powershell
$result='artifacts/eval-20261202a-launch/controller-result.json'
$closure='artifacts/eval-20261202a-launch/closure.json'
./scripts/capture-modal-closure.ps1 -ControllerResult $result -Output $closure
python scripts/report-final.py $result --closure $closure
```

The outputs are `reports/main_results.md` and `reports/main_results.json`, with the sealed task table in `reports/paired/tasks.csv`. A missing closure snapshot or missing app evidence does not imply that resources were stopped.

`plot-paired.py` writes the estimated paired difference, a paired runtime view using the same task order, and the paired contingency and missing-score counts. The runtime view connects both arms on each scored task, and marks the tasks both policies solved. Empty metrics remain unplotted. Cost per successful episode uses whole-evaluation spend and all successful task-arm episodes; the shared app does not meter a separate cost per arm.

For a local resume compatibility smoke, the following command loads the pilot adapter, AdamW slots and CPU RNG in two fresh processes. Each process applies one in-memory AdamW transition with zero gradients and checks the counters and resulting adapter hash. It saves no changed weights and uses no task data. It does not prove that a CUDA worker was restarted.

```powershell
$env:PYTHONPATH='src'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_MODULES_CACHE=(Join-Path (Get-Location) '.cache/hf-model-modules')
& .venv-policy/Scripts/python.exe scripts/check-optimizer-resume.py artifacts/pilot-20261202f/checkpoints/00001-00001 `
  --output artifacts/pilot-20261202f-launch/optimizer-resume-smoke.json
```

### Optional local merged BF16 and GGUF

These steps require a measured paired BF16 result and CLI-confirmed teardown. They load the same final evaluated adapter in the locked CPU policy environment. The BF16 merge preserves the pinned Spark config, remote code, tokenizer and standalone Jinja template. Before saving, it checks three fixed non-holdout token sequences against the unmerged adapted model (mean absolute log probability error ≤ 0.03, maximum ≤ 0.10). The reload command requires matching prompts and reproduces the merged probes in a separate process. These checks do not measure held-out GGUF performance.

```powershell
$env:PYTHONPATH='src'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_MODULES_CACHE=(Join-Path (Get-Location) '.cache/hf-model-modules')
$policy='.venv-policy/Scripts/python.exe'
$merged='artifacts/export-final-bf16'
$reload='artifacts/export-final-bf16-reload.json'
& $policy scripts/export-bf16.py --output $merged
& $policy scripts/export-bf16.py --output $merged --reload-proof $reload
git clone --depth 1 --branch b12902 --single-branch https://github.com/ggml-org/llama.cpp.git .cache/tools/llama-source-b12902
& $policy scripts/export-gguf.py $merged --reload-proof $reload --output artifacts/export-final-q8
$gguf=Get-Content artifacts/export-final-q8/gguf.json -Raw | ConvertFrom-Json
wsl -d Ubuntu -- bash scripts/local-smoke.sh all 20261201 py-air-quality--pm25-breakpoint "artifacts/export-final-q8/$($gguf.gguf_name)" $gguf.gguf_sha256
```

The converter command requires the exact b12902 source revision. Omit the clone if that clean checkout already exists. The default exports Q8_0 directly; `--quantization Q4_K_M` converts from merged BF16 with the pinned WSL binary. The smoke takes the checked GGUF hash, uses a training-side task and the real OpenCode client, and records CPU peak server RSS and measured decode throughput. The pinned Linux smoke binary runs with zero GPU layers; local VRAM is unmeasured by this command.
