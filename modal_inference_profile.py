"""Run the capped inference profile after the current training app stops."""

import json
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import modal

from spark_opencode_rl.budget import Budget
from spark_opencode_rl.modal_cli import normalize_app_rows
from spark_opencode_rl.model import REVISION

app = modal.App("spark-opencode-rl-inference-profile")
TIMEOUT = 310
RUN_ID = re.compile(r"inference-profile-[a-z0-9][a-z0-9-]{5,44}")
CHECKPOINT = re.compile(r"train-[a-z0-9][a-z0-9-]{5,44}/checkpoints/\d{5}-\d{5}")
SCRIPT = "/opt/profile-spark-inference.py"
outputs = modal.Volume.from_name("spark-opencode-rl-runs-v1", create_if_missing=False)
weights = modal.Volume.from_name("spark-opencode-rl-model-v1", create_if_missing=False)

if modal.is_local():
    from modal_app import image

    profile_image = (
        image.add_local_file("modal_inference_profile.py", "/opt/modal_inference_profile.py")
        .add_local_file("scripts/profile-spark-inference.py", "/opt/scripts/profile-spark-inference.py")
        .add_local_file("scripts/profile-spark-inference.py", SCRIPT)
    )
else:
    profile_image = modal.Image.debian_slim()


@app.function(image=profile_image, gpu="L40S", cpu=(4, 4), memory=(16384, 16384), timeout=TIMEOUT,
              startup_timeout=180, retries=0, max_containers=1, scaledown_window=2,
              volumes={"/spark-runs": outputs, "/spark-model": weights})
def profile(run_id: str, proof: dict, narrow: bool = False, context_limit: int = 12288):
    checkpoint = proof["checkpoint_path"]
    if not RUN_ID.fullmatch(run_id) or not CHECKPOINT.fullmatch(checkpoint):
        raise ValueError("Invalid inference profile run or checkpoint")
    root = Path("/spark-runs") / run_id
    root.mkdir(exist_ok=False)
    report = root / "result.json"
    proof_path = root / "checkpoint-proof.json"
    proof_path.write_text(json.dumps(proof), encoding="utf-8")
    try:
        command = ["/opt/venv-policy/bin/python", SCRIPT, "--model", f"/spark-model/{REVISION}",
                   "--adapter", f"/spark-runs/{checkpoint}/adapter", "--proof", str(proof_path),
                   "--output", str(report), "--context-limit", str(context_limit)]
        if narrow:
            command.append("--narrow")
        subprocess.run(command, check=True, timeout=TIMEOUT - 25)
    finally:
        outputs.commit()
    return json.loads(report.read_bytes())


@app.local_entrypoint()
def launch(run_id: str, checkpoint_proof: str, credit: str = "", committed_total: str = "0",
           committed_stage: str = "0", operator_unmetered: bool = False,
           spend_remaining_credit: bool = False, narrow: bool = False, context_limit: int = 12288):
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Pass a unique inference-profile run ID")
    if context_limit not in {12288, 16384}:
        raise ValueError("Unsupported inference profile context")
    if operator_unmetered:
        if credit:
            raise ValueError("Choose either a credit attestation or an operator-authorized run without a credit cap")
    else:
        budget = Budget("train", Decimal(credit) if credit else None, Decimal(committed_total), Decimal(committed_stage),
                        Decimal("3.5"), cleanup_seconds=120, fixed_cost_ceiling=Decimal(".25"),
                        spend_remaining_credit=spend_remaining_credit)
        if budget.timeout_seconds() < TIMEOUT:
            raise ValueError("Training credit does not cover the capped inference profile")
    proof = json.loads(Path(checkpoint_proof).read_bytes())
    if (not CHECKPOINT.fullmatch(proof.get("checkpoint_path", "")) or proof.get("base_revision") != REVISION
            or not proof.get("optimizer_lineage_verified") or not proof.get("separate_process_reload")):
        raise ValueError("The inference profile requires an independently verified checkpoint")
    apps = normalize_app_rows(subprocess.check_output(
        [sys.executable, "-m", "modal", "app", "list", "--json"]))
    if any(row["description"].startswith("spark-opencode-rl") and int(row["tasks"]) for row in apps):
        raise ValueError("A Spark Modal app already has active tasks")
    print(f"{run_id} {app.app_id} timeout={TIMEOUT} operator_unmetered={operator_unmetered} "
          f"spend_remaining_credit={spend_remaining_credit}", flush=True)
    print(json.dumps(profile.remote(run_id, proof, narrow, context_limit)), flush=True)
