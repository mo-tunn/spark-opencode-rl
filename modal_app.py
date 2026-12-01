"""One bounded L40S runner for pilot, training, and matched evaluation."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import modal

from spark_opencode_rl.budget import Budget
from spark_opencode_rl.config import atomic_write, canonical_json
from spark_opencode_rl.model import REVISION

app = modal.App("spark-opencode-rl")
OUTPUT_VOLUME = "spark-opencode-rl-runs-v1"
RUN_ID = re.compile(r"(?:pilot|train|eval)-[a-z0-9][a-z0-9-]{5,44}")
MODEL_PATH = "/spark-model/" + REVISION
STAGE = os.environ.get("SPARK_MODAL_STAGE", "pilot")
HARD_TIMEOUT = int(os.environ.get("SPARK_MODAL_HARD_TIMEOUT", "2400"))
if STAGE not in ("pilot", "train", "eval") or not 60 <= HARD_TIMEOUT <= 20000:
    raise ValueError("Invalid stage or hard execution timeout")

outputs = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
weights = modal.Volume.from_name("spark-opencode-rl-model-v1", create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.12.12")
    .pip_install("uv==0.12.20")
    .add_local_file("pyproject.toml", remote_path="/opt/lock/pyproject.toml", copy=True)
    .add_local_file("uv.lock", remote_path="/opt/lock/uv.lock", copy=True)
    .run_commands(
        "cd /opt/lock && UV_PROJECT_ENVIRONMENT=/opt/venv-broker uv sync --frozen --only-group broker --no-install-project --python /usr/local/bin/python",
        "cd /opt/lock && UV_PROJECT_ENVIRONMENT=/opt/venv-policy uv sync --frozen --only-group policy --no-install-project --python /usr/local/bin/python",
        "/opt/venv-policy/bin/python -c 'import torch; from trl import GRPOTrainer; assert torch.version.cuda is not None; print(torch.__version__, torch.version.cuda)'",
    )
    .env({"PYTHONPATH": "/opt/source", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src/spark_opencode_rl", remote_path="/opt/source/spark_opencode_rl",
                   ignore=["**/__pycache__/**"])
    .add_local_dir(".cache/modal/tasks", remote_path="/opt/tasks")
)


def check_launch(stage: str, seconds: int, credit: str, spent: str, prior: str) -> int:
    return Budget(stage, Decimal(credit), Decimal(spent), Decimal(prior), Decimal("3.5"),
                  cleanup_seconds=120, fixed_cost_ceiling=Decimal(".25")).timeout_seconds()


@app.function(image=image, gpu="L40S", cpu=(4, 4), memory=(16384, 16384), timeout=HARD_TIMEOUT,
              startup_timeout=180, scaledown_window=2, max_containers=1,
              retries=0, volumes={"/spark-runs": outputs, "/spark-model": weights})
def stage_job(spec: dict) -> dict:
    from spark_opencode_rl.artifacts import create_checksums

    t0 = time.monotonic()
    run_id = spec["run_id"]
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid run ID")
    root = Path("/spark-runs") / run_id
    root.mkdir(exist_ok=False)
    atomic_write(root / "launch.json", canonical_json(spec))
    command = [
        "/opt/venv-policy/bin/python", "-m", "spark_opencode_rl.policy_job",
        "--stage", spec["stage"], "--run-id", run_id, "--workspace-image", spec["workspace_image"],
        "--sandbox-app", f"spark-opencode-rl-sb-{run_id}", "--seconds", str(spec["seconds"]),
        "--groups", str(spec["groups"]), "--output", str(root), "--model", MODEL_PATH,
        "--tasks", "/opt/tasks",
    ]
    if spec.get("checkpoint"):
        checkpoint_root = Path("/spark-runs") / spec["checkpoint"]
        command += ["--adapter", str(checkpoint_root / "adapter")]
        if spec["stage"] == "train":
            command += ["--resume-state", str(checkpoint_root / "training.pt")]
    outputs.commit()
    deadline = t0 + spec["seconds"] + 20
    status = {"run_id": run_id, "state": "failed"}
    try:
        with subprocess.Popen(command, start_new_session=True) as worker:
            while worker.poll() is None and time.monotonic() < deadline:
                status["state"] = "running"
                status["elapsed_seconds"] = time.monotonic() - t0
                atomic_write(root / "state.json", canonical_json(status))
                outputs.commit()
                time.sleep(8)
            if worker.poll() is None:
                import signal

                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait(timeout=5)
                status["state"] = "stopped_budget"
            else:
                status["state"] = "finished" if worker.returncode == 0 else "failed"
            status["policy_exit_code"] = worker.returncode
    finally:
        status["elapsed_seconds"] = time.monotonic() - t0
        status["resource_upper_bound_usd"] = status["elapsed_seconds"] * 3.5 / 3600
        atomic_write(root / "state.json", canonical_json(status))
        outputs.commit()
        create_checksums(root)
        outputs.commit()
    return status


@app.local_entrypoint()
def launch(run_id: str, workspace_image: str, seconds: int, credit: str = "",
           committed_total: str = "0", committed_stage: str = "0", groups: int = 2,
           checkpoint: str = ""):
    if not RUN_ID.fullmatch(run_id) or not run_id.startswith(STAGE + "-"):
        raise ValueError("Run ID must match the configured stage")
    if not re.fullmatch(r"im-[A-Za-z0-9]+", workspace_image) or groups < 1:
        raise ValueError("Expected a preflighted workspace image ID and positive group count")
    if checkpoint and not re.fullmatch(r"[a-z0-9-]+/checkpoints/\d{5}-\d{5}", checkpoint):
        raise ValueError("Checkpoint must point to a project run volume path")
    if STAGE == "eval" and not checkpoint:
        raise ValueError("Paired evaluation requires a real committed RL checkpoint")
    available = check_launch(STAGE, seconds, credit, committed_total, committed_stage)
    if seconds < 180 or seconds + 45 > HARD_TIMEOUT or HARD_TIMEOUT > available:
        raise ValueError(f"Execution/worker timeout exceeds budget. Maximum hard timeout {available} s")
    spec = {"run_id": run_id, "stage": STAGE, "workspace_image": workspace_image,
            "seconds": seconds, "hard_timeout": HARD_TIMEOUT, "groups": groups,
            "checkpoint": checkpoint, "credit_source": "operator-attestation",
            "available_credit_usd": credit, "hourly_upper_bound_usd": "3.5",
            "committed_total_usd": committed_total, "committed_stage_usd": committed_stage}
    print("Spark launch " + json.dumps(spec, sort_keys=True), flush=True)
    output = stage_job.remote(spec)
    print("Spark result " + json.dumps(output, sort_keys=True), flush=True)
