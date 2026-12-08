"""Resume the sealed Step 31 checkpoint in the new Modal workspace."""

import json
import os
from pathlib import Path
from decimal import Decimal
import re
import subprocess

from modal_app import HARD_TIMEOUT, STAGE, app, check_launch, source_bundle_hashes, stage_job
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.harbor_tasks import verify_packaged_split
from spark_opencode_rl.model import REVISION

RUN = "train-20261205-modal31"
EVIDENCE = Path("artifacts/lightning-step31-preflight")
PARENT = Path("artifacts/train-20261205-fresh27-launch/launch.json")
INPUTS = Path(".cache/modal-step31")
OUT = Path("artifacts") / (RUN + "-launch")


@app.local_entrypoint()
def resume(workspace_image: str, prepare_only: bool = False):
    if (STAGE != "train" or os.environ.get("MODAL_PROFILE") != "theelamet10"
            or Path(os.environ["SPARK_MODAL_TASKS_ROOT"]).resolve() != (INPUTS / "tasks").resolve()
            or not re.fullmatch(r"im-[A-Za-z0-9]+", workspace_image)):
        raise ValueError("Unexpected workspace, stage or packaged input directory")
    for line in (INPUTS / "inputs.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hash_file(INPUTS / name.lstrip("*")) != digest:
            raise ValueError(f"Step 31 bundle member changed: {name}")
    parent = json.loads(PARENT.read_bytes())
    proof = json.loads((EVIDENCE / "checkpoint-reload.json").read_bytes())
    if (proof["base_revision"] != REVISION or proof["optimizer_step"] != 31
            or not all(proof[key] for key in ("separate_process_reload", "optimizer_loaded_on_cpu",
                                              "optimizer_lineage_verified", "cuda_rng_state_present"))
            or not proof["native_update"] or proof["later_uncheckpointed_update_steps"]):
        raise ValueError("Step 31 optimizer and native lineage are unverified")
    path = INPUTS / "tasks"
    audit = verify_packaged_split(path, hash_file(path / "input_manifest.json"), "train")
    if audit != json.loads((EVIDENCE / "training-input-audit.json").read_bytes()):
        raise ValueError("Candidate task bytes differ from audited Kaggle selection")
    tasks = json.loads((INPUTS / "tasks.json").read_bytes())
    if len(tasks) != 17 or tasks != [row["id"] for row in audit["tasks"]]:
        raise ValueError("Unexpected frozen task order")
    for relative, expected in {
        "artifacts/pilot-20261202h-launch/final-checkpoint-proof.json": parent["pilot_proof_sha256"],
        "artifacts/parity-diagnostic-20261203/parity-fix-probe-a-proof.json": parent["parity_proof_sha256"],
        "src/spark_opencode_rl/parity_attention.py": parent["parity_proof_lineage"]["attention_source_sha256"],
        "src/spark_opencode_rl/episode_grpo.py": parent["parity_proof_lineage"]["loss_scorer_source_sha256"],
    }.items():
        if hash_file(Path(relative)) != expected:
            raise ValueError(f"Previously passed GPU gate is not bound to {relative}")
    network = json.loads((OUT / "sandbox-preflight.json").read_bytes())
    if (network["workspace_image"] != workspace_image or network["pinned_opencode"] != "1.19.6"
            or not all(network[key] for key in ("allowlisted_tls", "unregistered_request_denied",
                                                "unrelated_egress_denied"))):
        raise ValueError("Modal sandbox gate did not pass")
    billing = json.loads((OUT / "billing-summary.json").read_bytes())
    committed = Decimal(billing["metered_cost"])
    cap_seconds = check_launch("train", HARD_TIMEOUT, "30", str(committed), str(committed))
    if HARD_TIMEOUT > cap_seconds:
        raise ValueError("Worker timeout exceeds the budget")
    files, digest = source_bundle_hashes()
    spec = parent | {
        "run_id": RUN, "workspace_image": workspace_image,
        "seconds": HARD_TIMEOUT - 90, "hard_timeout": HARD_TIMEOUT, "groups": len(tasks),
        "checkpoint": proof["checkpoint_path"], "resume": {key: proof[key] for key in (
            "optimizer_step", "adapter_sha256", "adapter_file_sha256", "training_state_sha256")},
        "checkpoint_proof_sha256": hash_file(EVIDENCE / "checkpoint-reload.json"),
        "start_group_index": 97, "max_groups_without_update": 8,
        "standalone_train_payload": True, "qualified_tasks": tasks, "qualification_tasks": tasks,
        "training_task_order": tasks, "fresh_train_manifest_sha256": audit["manifest_sha256"],
        "training_payload_sha256": audit["payload_sha256"], "screened_continuation": None,
        "candidate_audit_sha256": hash_file(EVIDENCE / "candidate-audit.json"),
        "prior_launch_sha256": hash_file(PARENT), "source_bundle_files": files,
        "source_bundle_sha256": digest, "launcher_sha256": hash_file(Path(__file__)),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": True, "available_credit_usd": "30", "credit_reserve_usd": "3",
        "credit_source": "operator-attestation", "committed_total_usd": str(committed),
        "committed_stage_usd": str(committed), "spend_remaining_credit": False,
    }
    atomic_write(OUT / ("preview.json" if prepare_only else "launch.json"), canonical_json(spec))
    if prepare_only:
        print(f"Verified {len(tasks)} tasks, Step 31, and {HARD_TIMEOUT}s hard timeout")
        return
    call = stage_job.spawn(spec)
    receipt = {"run_id": RUN, "app_id": app.app_id, "function_call_id": call.object_id}
    atomic_write(OUT / "spawn-receipt.json", canonical_json(receipt))
    print(json.dumps(receipt), flush=True)
