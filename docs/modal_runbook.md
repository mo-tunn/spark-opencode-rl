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

The billing report is workspace usage over completed intervals. It returned no completed intervals for the current month and supplies no available-credit field. The stage remains blocked until the verified available balance is supplied. No paid project app or container was created.

Run the local budget calculation using the verified credit and committed amounts, with a resource rate that bounds the whole workload.

```powershell
$env:PYTHONPATH='src'
python -m spark_opencode_rl budget-check pilot --hourly-rate-ceiling 3
```

The example exits with code 2 when credit is absent. The illustrative rate must be backed by the actual resource caps before launch. A calculated timeout is only one prerequisite. The pilot also requires a tested private broker connection, a bounded sandbox and verifier lifecycle, and actual token/log probability capture.

The installed CLI documents these project operations once a project-controlled app ID or volume exists.

```powershell
python -m modal app logs <app-id> --follow
python -m modal container list --app-id <app-id> --json
python -m modal app stop <app-id>
python -m modal volume ls <volume-name> <run-path>
python -m modal volume get <volume-name> <remote-path> <local-path>
```

Persist the exact project app ID with the run manifest before monitoring. Never infer the target from any preexisting workspace application. Persistent checkpoints need a committed volume and local checksum reconciliation. Resume requires matching model, adapter, optimizer, RNG, data and run state. These remote lifecycle paths are currently untested.
