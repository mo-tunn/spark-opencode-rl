# Spark X2.6 1.7B in native OpenCode

This repository records the local feasibility work for an online GRPO and PEFT LoRA experiment with the official OpenCode CLI. The target comparison is the pinned BF16 base policy against that policy with a reloaded RL adapter on matched held-out tasks.

## Current state

The pinned local GGUF model executed native OpenCode tools in a disposable workspace. The verifier controls passed and a local episode solved the smoke task. Cloud BF16 training and paired evaluation are pending. Modal CLI auth succeeded and the available credit balance is unverified. See [progress](docs/progress.md), [compatibility](docs/compatibility_matrix.md), and [the report](reports/article.md).

## Local reproduction

On Windows with PowerShell 7, Git, Python 3.12, uv and Ubuntu 24.04 on WSL2:

```powershell
./scripts/bootstrap-local.ps1
$env:PYTHONPATH='src'
uv run --locked --python 3.12 pytest -q
python -m spark_opencode_rl prepare-data
wsl -d Ubuntu -- bash scripts/local-smoke.sh
```

The bootstrap verifies public asset digests and extracts dependencies into the project cache. The smoke is CPU only and uses a loopback-only network namespace and Bubblewrap. Run `bash scripts/local-smoke.sh controls` inside WSL to exercise only the verifier controls. Per-run evidence appears under `artifacts/`.

To inspect an artifact directory:

```powershell
python -m spark_opencode_rl summarize-smoke artifacts/<run-id>
python -m spark_opencode_rl seal-artifacts artifacts/<run-id>
python -m spark_opencode_rl verify-artifacts artifacts/<run-id>
```

The [Modal runbook](docs/modal_runbook.md) covers the authenticated CLI and the budget gate. The [protocol](docs/experiment_protocol.md) defines the holdout and statistical analysis. The candidate TRL interface preserves episode ordering and rejects prompt forks. The private Modal rollout collector and fork-safe GPU training path are unqualified.
