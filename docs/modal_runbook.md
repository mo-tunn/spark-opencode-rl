# Modal CLI runbook

Use the installed Windows Python module because the standalone Scripts directory is outside PATH.

```powershell
$env:MODAL_PROFILE='metekizilcik'
python -m modal --version
python -m modal profile list
python -m modal app list --json
python -m modal billing report --for 'this month' --json
```

The verified account CLI was 1.4.1. The first login completed and the token verified against the Modal API. The profile and app list were then checked read only. Continue with the CLI and the existing credentials.

The billing report is workspace usage over completed intervals and supplies no available-credit field. On 2026-12-01 the operator attested 30 USD available. UI access was unavailable. Use that attestation with already reserved project spend deducted until a newer balance is observed.

Run the local budget calculation using the verified credit and committed amounts, with a resource rate that bounds the whole workload.

```powershell
$env:PYTHONPATH='src'
python -m spark_opencode_rl budget-check pilot --hourly-rate-ceiling 3
```

The example exits with code 2 when credit is absent. The working ceiling is 3.5 USD/hour for the combined four-core, 16 GiB L40S function and the bounded nested sandboxes. The CUDA function, disposable sandbox, endpoint and verifier have separate lifetimes. The trial provider listens behind a short-lived Modal TLS tunnel and OpenEnv session authorization. The task sandbox egress allowlist contains only the tunnel host, and the verifier runs offline in its own sandbox.

From PowerShell, after validating the model cache and the workspace image:

```powershell
$env:MODAL_PROFILE='metekizilcik'
$env:PYTHONPATH='src'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
python -m spark_opencode_rl.harbor_tasks
& .venv-broker/Scripts/python.exe -m modal run modal_workspace.py::preflight
& .venv-broker/Scripts/python.exe -m modal run modal_model_cache.py::warm
& .venv-broker/Scripts/python.exe -m modal run modal_sandbox_probe.py::preflight --workspace-image <image-id>
$env:SPARK_MODAL_STAGE='pilot'
$env:SPARK_MODAL_HARD_TIMEOUT='1950'
& .venv-broker/Scripts/python.exe -m modal run modal_app.py::launch --run-id <new-run-id> --workspace-image <image-id> --seconds 1840 --groups 3 --credit <verified-balance> --committed-total <spent> --committed-stage <stage-spent>
```

The entry point checks the launch against the stage ceiling. Each launch needs a new run ID, a current budget decision and currently verified image and inputs. Training requires a frozen verifier-qualification file and actual G3 proof. Evaluation additionally requires a committed checkpoint path.

The installed CLI documents these project operations once a project-controlled app ID or volume exists.

```powershell
python -m modal app logs <app-id> --follow
python -m modal container list --app-id <app-id> --json
python -m modal app stop <app-id>
python -m modal volume ls <volume-name> <run-path>
python -m modal volume get <volume-name> <remote-path> <local-path>
```

Persist the exact project app ID with the run manifest before monitoring. Never infer the target from any preexisting workspace application. Persistent checkpoints need a committed volume and local checksum reconciliation. PowerShell `scripts/modal-ops.ps1 -Action fetch -RunId <run-id>` fetches the final checksum inventory and downloads each named file, avoiding folder-transfer issues on Windows. Resume requires matching model, adapter, optimizer, RNG, data and run state. Only claim resume after a fresh process reload verifies the checkpoint.
