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
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file, load_toml
from spark_opencode_rl.harbor_tasks import verify_packaged_split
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
    from spark_opencode_rl.policy_job import append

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
            resume = spec["resume"]
            command += ["--resume-adapter-sha256", resume["adapter_sha256"],
                        "--resume-optimizer-step", str(resume["optimizer_step"]),
                        "--start-group-index", str(spec["start_group_index"]),
                        "--max-groups-without-update", str(spec["max_groups_without_update"])]
        if spec["stage"] == "eval":
            command += ["--expected-eval-adapter", spec["bf16_adapter_sha256"]]
    if spec.get("qualified_tasks"):
        selection = root / "qualified_tasks.json"
        atomic_write(selection, canonical_json(spec["qualified_tasks"]))
        command += ["--qualified-tasks", str(selection)]
    if spec.get("training_task_order"):
        order = root / "training-task-order.json"
        atomic_write(order, canonical_json(spec["training_task_order"]))
        command += ["--training-task-order", str(order)]
    if spec.get("replacement_seeds"):
        command += ["--replacement-seeds", str(spec["replacement_seeds"])]
    if spec.get("evaluation_task_ids"):
        selection = root / "evaluation-task-ids.json"
        atomic_write(selection, canonical_json(spec["evaluation_task_ids"]))
        command += ["--evaluation-task-ids", str(selection)]
    if spec.get("full_precision_bf16_reduction"):
        command.append("--full-precision-bf16-reduction")
    if spec.get("enable_thinking"):
        command.append("--enable-thinking")
    command += ["--reasoning-effort", spec.get("reasoning_effort", "high")]
    command += ["--episode-token-limit", str(spec.get("episode_token_limit", 4096))]
    command += ["--model-context-limit", str(spec.get("model_context_limit", 12288))]
    command += ["--opencode-context-limit", str(spec.get("opencode_context_limit", 12288))]
    command += ["--agent-timeout-seconds", str(spec.get("agent_timeout_seconds", 180))]
    command += ["--action-limit", str(spec.get("action_limit", 12))]
    if spec.get("disable_title"):
        command.append("--disable-title")
    if spec.get("pilot_task"):
        command += ["--pilot-task", spec["pilot_task"]]
    command += ["--turn-limit", str(spec.get("turn_limit", 768))]
    outputs.commit()
    deadline = t0 + spec["seconds"] + 20
    status = {"run_id": run_id, "state": "failed"}
    try:
        if spec.get("resume"):
            for relative, key in (("adapter/adapter_model.safetensors", "adapter_file_sha256"),
                                  ("training.pt", "training_state_sha256")):
                if hash_file(checkpoint_root / relative) != spec["resume"][key]:
                    raise ValueError("Remote resume bytes differ from the independently reloaded checkpoint")
        if spec.get("training_payload_sha256"):
            audit = verify_packaged_split(Path("/opt/tasks"), spec["split_sha256"], "train",
                                          spec.get("qualification_tasks") or spec["qualified_tasks"])
            if audit["payload_sha256"] != spec["training_payload_sha256"]:
                raise ValueError("Remote training task bytes differ from frozen qualification")
            atomic_write(root / "training-input-audit.json", canonical_json(audit))
        if spec["stage"] == "eval":
            if hash_file(checkpoint_root / "adapter" / "adapter_model.safetensors") != spec["adapter_file_sha256"]:
                status["failure"] = "Remote evaluation adapter differs from the locally reloaded checkpoint"
                return status
            try:
                audited = verify_packaged_split(Path("/opt/tasks"), spec["split_sha256"], "test",
                                                spec.get("evaluation_task_ids"))
                if audited["payload_sha256"] != spec["evaluation_payload_sha256"] or audited["task_count"] != spec["groups"]:
                    raise ValueError("Evaluation task payload differs from the local launch audit")
            except (OSError, ValueError) as error:
                status["failure"] = f"Evaluation input audit failed: {error}"
                return status
            atomic_write(root / "evaluation-input-audit.json", canonical_json(audited))
        with subprocess.Popen(command, start_new_session=True) as worker:
            while worker.poll() is None and time.monotonic() < deadline:
                status["state"] = "running"
                status["elapsed_seconds"] = time.monotonic() - t0
                atomic_write(root / "state.json", canonical_json(status))
                try:
                    sample = subprocess.check_output([
                        "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ], text=True, timeout=3).strip().split(", ")
                    gpu_fields = ("gpu_util_percent", "used_vram_mib", "total_vram_mib", "power_w", "temperature_c")
                    values = {field: None if value.startswith("[") else float(value)
                              for field, value in zip(gpu_fields, sample, strict=True)}
                except (OSError, ValueError, subprocess.SubprocessError):
                    values = {"missing_reason": "nvidia-smi sampling unavailable"}
                append(root / "telemetry_hardware.jsonl", values | {"elapsed_seconds": status["elapsed_seconds"]})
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
    except BaseException:
        status["state"] = "interrupted"
        raise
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
           checkpoint: str = "", pilot_proof: str = "", qualification: str = "",
           full_precision_bf16_reduction: bool = False, pilot_task: str = "", turn_limit: int = 768,
           checkpoint_proof: str = "", evaluation_task_ids: str = "",
           episode_token_limit: int = 4096, enable_thinking: bool = False,
           reasoning_effort: str = "high", model_context_limit: int = 12288,
           opencode_context_limit: int = 12288, agent_timeout_seconds: int = 180,
           action_limit: int = 12, disable_title: bool = False, main_training: bool = False):
    if not RUN_ID.fullmatch(run_id) or not run_id.startswith(STAGE + "-"):
        raise ValueError("Run ID must match the configured stage")
    if not re.fullmatch(r"im-[A-Za-z0-9]+", workspace_image) or groups < 1:
        raise ValueError("Expected a preflighted workspace image ID and positive group count")
    if turn_limit not in (512, 768, 2048, 4096, 8192) or episode_token_limit < turn_limit:
        raise ValueError("Invalid per-turn or per-episode generation budget")
    if (enable_thinking or main_training) and model_context_limit < opencode_context_limit + turn_limit:
        raise ValueError("Model context must fit the OpenCode prompt and a full generation turn")
    if reasoning_effort not in ("low", "high"):
        raise ValueError("Spark reasoning effort must be low or high")
    if not 180 <= agent_timeout_seconds <= 300 or not 12 <= action_limit <= 20:
        raise ValueError("Agent time or action limit is outside the supported range")
    if STAGE != "eval" and not main_training and (enable_thinking or agent_timeout_seconds != 180
                                                  or action_limit != 12 or disable_title):
        raise ValueError("Diagnostic runtime settings are eval only")
    config_path = Path("configs/diagnostic-eval.toml" if STAGE == "eval" and enable_thinking
                       else "configs/experiment.toml")
    training_profile = None
    training_runtime = None
    if main_training:
        if STAGE not in ("train", "pilot") or (STAGE == "train" and not checkpoint):
            raise ValueError("The main training profile requires a resumed train or its qualification")
        config_path = Path("configs/main-train.toml")
        training_profile = load_toml(config_path)
        frozen_rollout = training_profile["rollout"]
        training_runtime = {
            "turn_limit": turn_limit, "episode_token_limit": episode_token_limit,
            "model_context_limit": model_context_limit, "opencode_context_limit": opencode_context_limit,
            "agent_timeout_seconds": agent_timeout_seconds, "action_limit": action_limit,
            "disable_title": disable_title, "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "full_precision_bf16_reduction": full_precision_bf16_reduction,
            "replacement_seeds": frozen_rollout["replacement_seeds"],
        }
        if training_runtime != frozen_rollout:
            raise ValueError("Rollout settings differ from the frozen main training profile")
        if STAGE == "pilot":
            frozen_pilot = training_profile["qualification"]
            if (checkpoint or groups != frozen_pilot["groups"] or seconds != frozen_pilot["worker_seconds"]
                    or HARD_TIMEOUT != frozen_pilot["hard_timeout_seconds"]
                    or pilot_task.split(",") != frozen_pilot["tasks"]):
                raise ValueError("Qualification must match the frozen main training profile")
    if STAGE == "eval" and enable_thinking:
        config = load_toml(config_path)
        expected = config["paired_eval"]
        settings = {"turn_limit": turn_limit, "episode_token_limit": episode_token_limit,
                    "opencode_context_limit": opencode_context_limit, "model_context_limit": model_context_limit,
                    "reasoning_effort": reasoning_effort, "agent_timeout_seconds": agent_timeout_seconds,
                    "action_limit": action_limit, "disable_title": disable_title,
                    "worker_seconds": seconds, "hard_timeout_seconds": HARD_TIMEOUT, "task_count": groups}
        if (any(expected[key] != value for key, value in settings.items())
                or checkpoint != config["model"]["checkpoint"] or evaluation_task_ids):
            raise ValueError("Diagnostic settings must match the frozen full-schedule configuration")
    if checkpoint and not re.fullmatch(r"[a-z0-9-]+/checkpoints/\d{5}-\d{5}", checkpoint):
        raise ValueError("Checkpoint must point to a project run volume path")
    if STAGE == "eval" and not checkpoint:
        raise ValueError("Paired evaluation requires a real committed RL checkpoint")
    proof_sha256 = None
    qualification_sha256 = None
    if STAGE != "pilot":
        if not pilot_proof:
            raise ValueError("Main jobs require fetched pilot proof")
        evidence = json.loads(Path(pilot_proof).read_bytes())
        if not evidence.get("pilot_live_update_and_sync") or not evidence.get("separate_process_reload"):
            raise ValueError("Pilot has not demonstrated the update, native sync and checkpoint reload")
        if bool(evidence.get("full_precision_bf16_reduction")) != full_precision_bf16_reduction:
            raise ValueError("Numerical reduction setting differs from the qualified pilot")
        if STAGE == "train" and evidence.get("turn_limit", 768) != turn_limit:
            raise ValueError("Turn budget differs from the qualified pilot")
        if training_runtime and (evidence.get("training_runtime") != training_runtime
                                 or evidence.get("workspace_image") != workspace_image
                                 or evidence.get("config_sha256") != hash_file(config_path)):
            raise ValueError("The exact main training profile has not passed qualification")
        proof_sha256 = hash_file(Path(pilot_proof))
    split_path = Path("data/split_manifest.json")
    resolved = json.loads(split_path.read_bytes())
    split_sha256 = hash_file(split_path)
    checkpoint_proof_sha256 = None
    adapter_file_sha256 = None
    bf16_adapter_sha256 = None
    evaluation_payload_sha256 = None
    training_payload_sha256 = None
    resume = None
    continuation_settings = {}
    if STAGE == "eval":
        if not checkpoint_proof:
            raise ValueError("Evaluation requires a separately reloaded training checkpoint")
        proof_path = Path(checkpoint_proof)
        final = json.loads(proof_path.read_bytes())
        if (final.get("checkpoint_path") != checkpoint or final.get("producer_stage") != "train"
                or final.get("base_revision") != REVISION
                or not final.get("separate_process_reload") or not final.get("optimizer_loaded_on_cpu")
                or not final.get("optimizer_lineage_verified")
                or final.get("optimizer_step", 0) < 1 or final.get("split_sha256") != split_sha256
                or not all(re.fullmatch(r"[0-9a-f]{64}", final.get(key, ""))
                           for key in ("adapter_file_sha256", "bf16_adapter_sha256"))):
            raise ValueError("The checkpoint reload evidence does not match the frozen evaluation")
        checkpoint_proof_sha256 = hash_file(proof_path)
        adapter_file_sha256 = final["adapter_file_sha256"]
        bf16_adapter_sha256 = final["bf16_adapter_sha256"]
        all_test_ids = [row["id"] for row in resolved["tasks"] if row["split"] == "test"]
        selected_ids = json.loads(Path(evaluation_task_ids).read_bytes()) if evaluation_task_ids else all_test_ids
        if not isinstance(selected_ids, list) or not selected_ids or groups != len(selected_ids):
            raise ValueError("Evaluation group count must match a nonempty task-ID selection")
        audited = verify_packaged_split(Path(".cache/modal/tasks"), split_sha256, "test", selected_ids)
        evaluation_payload_sha256 = audited["payload_sha256"]
    if pilot_task:
        from spark_opencode_rl.harbor_tasks import SMOKE_TASK

        candidates = {SMOKE_TASK, *(row["id"] for row in resolved["tasks"] if row["split"] == "train")}
        requested = pilot_task.split(",")
        if STAGE != "pilot" or len(set(requested)) != len(requested) or set(requested) - candidates:
            raise ValueError("A pilot override must select a frozen training task")
    qualification_tasks = None
    if training_profile and STAGE == "pilot":
        qualification_tasks = [row["id"] for row in resolved["tasks"]
                               if row["split"] == "train" and row["id"] in requested]
        if len(qualification_tasks) != groups:
            raise ValueError("Qualification can use only frozen training tasks")
        training_payload_sha256 = verify_packaged_split(
            Path(".cache/modal/tasks"), split_sha256, "train", qualification_tasks)["payload_sha256"]
    qualified = []
    training_task_order = None
    if STAGE == "train":
        if not qualification:
            raise ValueError("Training requires verifier control qualification")
        tested = json.loads(Path(qualification).read_bytes())
        if tested["split_sha256"] != hash_file(split_path):
            raise ValueError("Qualification belongs to a different frozen split")
        accepted = {row["id"] for row in tested["records"]
                    if row["accepted"] and row["rewards"] == {"untouched": 0, "oracle": 1, "wrong": 0}}
        qualified = [row["id"] for row in resolved["tasks"]
                     if row["split"] == "train" and row["id"] in accepted]
        if not qualified:
            raise ValueError("No training task passed all verifier controls")
        qualification_sha256 = hash_file(Path(qualification))
        if checkpoint:
            runtime = {"parent_checkpoint": checkpoint, "scheduled_groups": groups}
            if training_profile:
                frozen = training_profile["continuation"]
                priority = frozen["priority_tasks"]
                if len(set(priority)) != len(priority) or set(priority) - set(qualified):
                    raise ValueError("Priority tasks must be a subset of the qualified training split")
                training_task_order = priority + [task_id for task_id in qualified if task_id not in priority]
            else:
                config_path = Path("configs/continuation-train.toml")
                frozen = load_toml(config_path)["continuation"]
                runtime.update({"turn_limit": turn_limit, "episode_token_limit": episode_token_limit,
                                "model_context_limit": model_context_limit,
                                "opencode_context_limit": opencode_context_limit,
                                "worker_seconds": seconds, "hard_timeout_seconds": HARD_TIMEOUT})
            if (any(frozen[key] != value for key, value in runtime.items()) or not checkpoint_proof
                    or len(qualified) != frozen["qualified_task_count"]):
                raise ValueError("Resume must match the frozen config and provide its checkpoint reload proof")
            proof_path = Path(checkpoint_proof)
            proof = json.loads(proof_path.read_bytes())
            if (proof["checkpoint_path"] != checkpoint or proof["producer_stage"] != "train"
                    or proof["base_revision"] != REVISION or proof["split_sha256"] != split_sha256
                    or proof["optimizer_step"] != int(checkpoint.rsplit("/", 1)[-1].split("-")[0])
                    or not all(proof.get(key) is True for key in ("separate_process_reload",
                        "optimizer_loaded_on_cpu", "optimizer_lineage_verified", "cpu_rng_restored", "cuda_rng_state_present"))):
                raise ValueError("Parent checkpoint does not have compatible reload evidence")
            resume = {key: proof[key] for key in ("optimizer_step", "adapter_sha256",
                                                   "adapter_file_sha256", "training_state_sha256")}
            if any(not re.fullmatch(r"[0-9a-f]{64}", value) for key, value in resume.items() if key != "optimizer_step"):
                raise ValueError("Resume proof is missing checkpoint digests")
            checkpoint_proof_sha256 = hash_file(proof_path)
            training_payload_sha256 = verify_packaged_split(Path(".cache/modal/tasks"), split_sha256,
                                                            "train", qualified)["payload_sha256"]
            continuation_settings = {key: frozen[key] for key in
                                     ("start_group_index", "max_groups_without_update")}
            continuation_settings["replacement_seeds"] = (
                training_runtime["replacement_seeds"] if training_runtime else frozen["replacement_seeds"])
    if training_runtime and STAGE == "pilot":
        continuation_settings["replacement_seeds"] = training_runtime["replacement_seeds"]
    budget_stage = "train" if main_training else STAGE
    available = check_launch(budget_stage, seconds, credit, committed_total, committed_stage)
    if seconds < 180 or seconds + 45 > HARD_TIMEOUT or HARD_TIMEOUT > available:
        raise ValueError(f"Execution/worker timeout exceeds budget. Maximum hard timeout {available} s")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    spec = {"run_id": run_id, "stage": STAGE, "workspace_image": workspace_image,
            "seconds": seconds, "hard_timeout": HARD_TIMEOUT, "groups": groups,
            "checkpoint": checkpoint, "credit_source": "operator-attestation",
            "git_revision": revision, "git_dirty": dirty,
            "split_sha256": split_sha256, "lock_sha256": hash_file(Path("uv.lock")),
            "config_sha256": hash_file(config_path),
            "qualified_tasks": qualified,
            "training_task_order": training_task_order,
            "qualification_tasks": qualification_tasks,
            "pilot_proof_sha256": proof_sha256,
            "qualification_sha256": qualification_sha256,
            "training_payload_sha256": training_payload_sha256,
            "resume": resume,
            "checkpoint_proof_sha256": checkpoint_proof_sha256,
            "adapter_file_sha256": adapter_file_sha256,
            "bf16_adapter_sha256": bf16_adapter_sha256,
            "evaluation_payload_sha256": evaluation_payload_sha256,
            "evaluation_task_ids": selected_ids if STAGE == "eval" else None,
            "full_precision_bf16_reduction": full_precision_bf16_reduction,
            "pilot_task": pilot_task,
            "turn_limit": turn_limit,
            "episode_token_limit": episode_token_limit,
            "model_context_limit": model_context_limit,
            "opencode_context_limit": opencode_context_limit,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "agent_timeout_seconds": agent_timeout_seconds,
            "action_limit": action_limit,
            "disable_title": disable_title,
            "training_runtime": training_runtime,
            "budget_stage": budget_stage,
            "available_credit_usd": credit, "hourly_upper_bound_usd": "3.5",
            "committed_total_usd": committed_total, "committed_stage_usd": committed_stage} | continuation_settings
    print("Spark launch " + json.dumps(spec, sort_keys=True), flush=True)
    output = stage_job.remote(spec)
    print("Spark result " + json.dumps(output, sort_keys=True), flush=True)
