# Modal CLI runbook

Use the installed Windows Python module because the standalone Scripts directory is outside PATH.

```powershell
$env:MODAL_PROFILE='metekizilcik'
python -m modal --version
python -m modal profile list
python -m modal app list --json
python -m modal billing report --for 'this month' --json
```

The account was verified with CLI 1.4.1. The pinned broker CLI is 1.6.3. Continue with the CLI and existing `metekizilcik` credentials.

The billing report is workspace usage over completed intervals and supplies no available-credit field. On 2026-12-01 the operator attested 30 USD available. Reconcile posted usage and reservations against that attestation. A newer CLI usage report does not verify a fresh credit balance.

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
$env:SPARK_MODAL_HARD_TIMEOUT='<reconciled-hard-timeout-seconds>'
& .venv-broker/Scripts/python.exe -m modal run modal_app.py::launch --run-id <new-run-id> --workspace-image <image-id> --seconds <policy-seconds> --groups <group-count> --credit <verified-balance> --committed-total <spent> --committed-stage <stage-spent> --turn-limit 512 --full-precision-bf16-reduction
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

Persist the exact project app ID with the run manifest before monitoring. Never infer the target from any preexisting workspace application. Persistent checkpoints need a committed volume and local checksum reconciliation. PowerShell `scripts/modal-ops.ps1 -Action fetch -RunId <run-id>` fetches the final checksum inventory and downloads each named file, avoiding folder-transfer issues on Windows. `-ResumeFetch` verifies existing files and retrieves missing or damaged ones. Resume of training requires matching model, adapter, optimizer, RNG, data and run state. Only claim resume after a fresh process reload verifies the checkpoint.
