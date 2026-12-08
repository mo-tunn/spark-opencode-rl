"""One bounded L40S runner for pilot, training, and matched evaluation."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import modal

from spark_opencode_rl.budget import RESERVE, Budget
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file, load_toml
from spark_opencode_rl.harbor_tasks import verify_packaged_split
from spark_opencode_rl.model import REVISION
from spark_opencode_rl.training_window import validate_window_config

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
    .add_local_dir(os.environ.get("SPARK_MODAL_TASKS_ROOT", ".cache/modal/tasks"), remote_path="/opt/tasks")
)


def check_launch(stage: str, seconds: int, credit: str, spent: str, prior: str, *,
                 spend_remaining_credit: bool = False) -> int:
    return Budget(stage, Decimal(credit), Decimal(spent), Decimal(prior), Decimal("3.5"),
                  cleanup_seconds=120, fixed_cost_ceiling=Decimal(".25"),
                  spend_remaining_credit=spend_remaining_credit).timeout_seconds()


def source_bundle_hashes() -> tuple[dict[str, str], str]:
    """Bind launch receipts to shipped Python, TOML, and Modal entrypoint sources."""
    root = Path(__file__).resolve().parent
    paths = [root / "modal_app.py", root / "modal_inference_profile.py", root / "pyproject.toml",
             root / "uv.lock", root / "scripts" / "resume-modal-training-detached.ps1",
             root / "scripts" / "profile-spark-inference.py",
             root / "scripts" / "start-full-train-pool-modal.py"]
    paths.extend(sorted((root / "src" / "spark_opencode_rl").rglob("*.py")))
    paths.extend(sorted((root / "configs").glob("*.toml")))
    relative = sorted({path.relative_to(root).as_posix(): path for path in paths if path.is_file()}.items())
    if not relative:
        raise ValueError("No source files were available for the launch provenance hash")
    entries = {name: hash_file(path) for name, path in relative}
    digest = hashlib.sha256()
    for name, _path in relative:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(entries[name]))
    return entries, digest.hexdigest()


def _host_telemetry():
    try:
        cpu = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if value.strip().split():
                meminfo[key] = int(value.strip().split()[0])
        total = meminfo.get("MemTotal")
        available = meminfo.get("MemAvailable")
        return {"cpu_total_ticks": sum(cpu), "cpu_idle_ticks": cpu[3] + (cpu[4] if len(cpu) > 4 else 0),
                "ram_total_mib": total / 1024 if total is not None else None,
                "ram_used_mib": (total - available) / 1024 if total is not None and available is not None else None}
    except (OSError, ValueError, IndexError):
        return {"missing_reason": "procfs host telemetry unavailable"}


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
    task_root = "/opt/tasks" if spec.get("standalone_train_payload") else (
        "/opt/tasks/fresh27" if spec.get("fresh_train_manifest_sha256") else "/opt/tasks")
    command = [
        "/opt/venv-policy/bin/python", "-m", "spark_opencode_rl.policy_job",
        "--stage", spec["stage"], "--run-id", run_id, "--workspace-image", spec["workspace_image"],
        "--sandbox-app", f"spark-opencode-rl-sb-{run_id}", "--seconds", str(spec["seconds"]),
        "--groups", str(spec["groups"]), "--output", str(root), "--model", MODEL_PATH,
        "--tasks", task_root,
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
    if spec.get("main_training"):
        command.append("--main-training")
    if spec.get("replacement_seeds"):
        command += ["--replacement-seeds", str(spec["replacement_seeds"])]
    if spec.get("evaluation_task_ids"):
        selection = root / "evaluation-task-ids.json"
        atomic_write(selection, canonical_json(spec["evaluation_task_ids"]))
        command += ["--evaluation-task-ids", str(selection)]
    if spec.get("full_precision_bf16_reduction"):
        command.append("--full-precision-bf16-reduction")
    command += ["--attention-backend", spec.get("attention_backend", "eager")]
    if spec.get("enable_thinking"):
        command.append("--enable-thinking")
    command += ["--reasoning-effort", spec.get("reasoning_effort", "high")]
    command += ["--rollout-concurrency", str(spec.get("rollout_concurrency", 1)),
                "--groups-per-update", str(spec.get("groups_per_update", 1)),
                "--inference-max-batch-size", str(spec.get("inference_max_batch_size", 1)),
                "--inference-backend", spec.get("inference_backend", "hf"),
                "--inference-batch-wait-ms", str(spec.get("inference_batch_wait_ms", 8.0))]
    if spec.get("adaptive_sampling"):
        command.append("--adaptive-sampling")
        for history_path in spec.get("adaptive_history_paths", []):
            command += ["--adaptive-history", history_path]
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
            fresh_digest = spec.get("fresh_train_manifest_sha256")
            audit = verify_packaged_split(Path(task_root),
                                          fresh_digest or spec["split_sha256"], "train",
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
        previous_host = _host_telemetry()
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
                if isinstance(values.get("gpu_util_percent"), (int, float)):
                    values["gpu_idle_percent"] = 100.0 - values["gpu_util_percent"]
                try:
                    phase = json.loads((root / "phase.json").read_bytes())
                    phase = {key: phase.get(key) for key in ("phase", "window_id", "group_ids")}
                except (OSError, ValueError):
                    phase = {"phase": "startup", "window_id": None, "group_ids": []}
                append(root / "telemetry_hardware.jsonl", values | {
                    "elapsed_seconds": status["elapsed_seconds"], **phase,
                })
                host = _host_telemetry()
                total_delta = host.get("cpu_total_ticks", 0) - previous_host.get("cpu_total_ticks", 0)
                idle_delta = host.get("cpu_idle_ticks", 0) - previous_host.get("cpu_idle_ticks", 0)
                cpu_percent = (100 * (1 - idle_delta / total_delta) if total_delta > 0 else None)
                append(root / "telemetry_host.jsonl", {
                    "elapsed_seconds": status["elapsed_seconds"], "cpu_util_percent": cpu_percent,
                    "ram_used_mib": host.get("ram_used_mib"), "ram_total_mib": host.get("ram_total_mib"),
                    **phase,
                    **({"missing_reason": host["missing_reason"]} if "missing_reason" in host else {}),
                })
                previous_host = host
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
           action_limit: int = 12, disable_title: bool = False, main_training: bool = False,
           main_resume_from: str = "", attention_backend: str = "eager", parity_proof: str = "",
           spend_remaining_credit: bool = False, spawn_detached: bool = False,
           rollout_concurrency: int = 1, inference_max_batch_size: int = 1,
           groups_per_update: int = 1,
           inference_batch_wait_ms: float = 8.0, adaptive_sampling: bool = False,
           adaptive_history_runs: str = "", prior_parity_proof: str = "",
           inference_backend: str = "hf", inference_profile_proof: str = "", operator_unmetered: bool = False,
           mixed_task_screen: str = "", approve_mixed_pilot_budget: bool = False, prepare_only: bool = False,
           waive_mixed_balance_check: bool = False, screened_continuation: str = "",
           approve_screened_budget: bool = False, screened_usage_limit: str = "",
           screened_billed_so_far: str = "", full_train_schedule: str = ""):
    if not RUN_ID.fullmatch(run_id) or not run_id.startswith(STAGE + "-"):
        raise ValueError("Run ID must match the configured stage")
    if main_resume_from and not (main_training and STAGE == "train"):
        raise ValueError("A sealed run continuation requires the main training profile")
    if spend_remaining_credit and not (STAGE == "train" and main_training and main_resume_from
                                       and attention_backend == "efficient_sdpa"):
        raise ValueError("Credit-only budgeting requires the qualified main continuation")
    if operator_unmetered and (not spend_remaining_credit or credit or inference_backend != "l40s_cached"):
        raise ValueError("A continuation without a credit cap requires explicit authorization and the qualified cached backend")
    if (approve_mixed_pilot_budget and not mixed_task_screen
            or approve_screened_budget and not screened_continuation
            or prepare_only and not (mixed_task_screen or screened_continuation or full_train_schedule)):
        raise ValueError("A separate budget or preflight requires its explicit screened schedule")
    if (bool(screened_usage_limit) != bool(screened_billed_so_far)
            or screened_usage_limit and (not screened_continuation or not approve_screened_budget or credit)):
        raise ValueError("Billed spending requires a separate approved workspace limit and recorded billed usage")
    if screened_continuation and (mixed_task_screen or not (
            STAGE == "train" and main_training and main_resume_from and checkpoint_proof
            and not (adaptive_sampling or spend_remaining_credit or operator_unmetered)
            and rollout_concurrency == 4 and groups_per_update == inference_max_batch_size == 1
            and inference_backend == "hf" and attention_backend == "efficient_sdpa")):
        raise ValueError("The screened continuation requires the verified four-slot serial-inference profile")
    if full_train_schedule and (screened_continuation or mixed_task_screen or not (
            STAGE == "train" and main_training and main_resume_from and checkpoint_proof
            and not adaptive_sampling and rollout_concurrency == 4 and groups_per_update == 1
            and attention_backend == "efficient_sdpa"
            and ((inference_backend == "hf" and inference_max_batch_size == 1)
                 or (inference_backend == "l40s_cached" and inference_max_batch_size in {2, 4})))):
        raise ValueError("The train-pool continuation requires the four-rollout main profile")
    if waive_mixed_balance_check and (not approve_mixed_pilot_budget or credit or prepare_only):
        raise ValueError("A balance waiver requires an explicitly approved five-task pilot and no balance claim")
    if mixed_task_screen and not (
        STAGE == "train" and main_training and main_resume_from and checkpoint_proof
        and not (adaptive_sampling or spend_remaining_credit or operator_unmetered)
        and rollout_concurrency == 4 and groups_per_update == inference_max_batch_size == 1
        and inference_backend == "hf" and attention_backend == "efficient_sdpa"
    ):
        raise ValueError("The five-task pilot requires the verified serial-inference continuation profile")
    if attention_backend not in {"eager", "efficient_sdpa"}:
        raise ValueError("Unknown attention backend")
    if inference_backend not in {"hf", "l40s_cached"}:
        raise ValueError("Unknown inference backend")
    try:
        validate_window_config(stage=STAGE, main_training=main_training,
                               groups_per_update=groups_per_update,
                               rollout_concurrency=rollout_concurrency,
                               inference_batch_size=inference_max_batch_size,
                               inference_backend=inference_backend)
    except ValueError as error:
        raise ValueError(f"Invalid rollout window or batch profile: {error}") from error
    if (inference_batch_wait_ms < 0 or (adaptive_sampling and STAGE != "train")):
        raise ValueError("Invalid rollout profiling or adaptive sampling settings")
    inherited_parent_launch = None
    if full_train_schedule:
        inherited_parent_launch = json.loads((Path(main_resume_from) / "launch.json").read_bytes())
        if (inherited_parent_launch.get("run_id") != Path(main_resume_from).name
                or inherited_parent_launch.get("stage") != "train"
                or not inherited_parent_launch.get("main_training")):
            raise ValueError("Full train-pool resume must inherit a sealed main-training run")
    parity_proof_sha256 = None
    parity_proof_lineage = None
    if attention_backend == "efficient_sdpa" and parity_proof:
        if not (main_training and STAGE in {"pilot", "train"}):
            raise ValueError("Shared attention requires the main profile and a passing L40S probe")
        parity_path = Path(parity_proof)
        probe = json.loads(parity_path.read_bytes())
        if probe.get("source_reconciliation"):
            origin = probe["source_reconciliation"]
            name = origin["raw_result_filename"]
            if Path(name).name != name or re.fullmatch(r"[a-zA-Z0-9_.-]+\.json", name) is None:
                raise ValueError("Invalid reconciled probe source filename")
            raw_path = parity_path.with_name(name)
            raw = json.loads(raw_path.read_bytes())
            comparable = {key: value for key, value in probe.items()
                          if key not in {"source_reconciliation", "attention_source_sha256"}}
            raw_comparable = {key: value for key, value in raw.items() if key != "attention_source_sha256"}
            if (hash_file(raw_path) != origin["raw_result_sha256"] or comparable != raw_comparable
                    or raw["attention_source_sha256"] != origin["original_decorator_source_sha256"]):
                raise ValueError("Source reconciliation changed the original GPU measurements")
        cases = probe.get("cases", [])
        labels = {"new_short_reject", "new_long_reject", "new_mid_reject", "new_accepted_control",
                  "fresh_unforced_decode"}
        if (probe.get("status") != "passed" or probe.get("backend") != attention_backend
                or probe.get("gpu") != "NVIDIA L40S" or probe.get("torch") != "2.8.0+cu128"
                or probe.get("acceptance") != "trl_loss_forward"
                or probe.get("attention_source_sha256") != hash_file(Path("src/spark_opencode_rl/parity_attention.py"))
                or probe.get("loss_scorer_source_sha256") != hash_file(Path("src/spark_opencode_rl/episode_grpo.py"))
                or not 0 <= probe.get("no_grad_replay_vs_loss_forward", {}).get("max_error", math.inf) <= 1e-4
                or len(cases) != len(labels) or {case["label"] for case in cases} != labels
                or not math.isfinite(probe["loss"]) or not 0 < probe["grad_norm"] < math.inf
                or any(not (0 <= case["rollout_vs_trl"]["mae"] <= .03
                            and 0 <= case["rollout_vs_trl"]["max_error"] <= .22) for case in cases)):
            raise ValueError("L40S report does not demonstrate parity through the shared attention loss path")
        parity_proof_sha256 = hash_file(parity_path)
    elif attention_backend == "efficient_sdpa" and inherited_parent_launch:
        lineage = inherited_parent_launch.get("parity_proof_lineage") or {}
        parent_digest = inherited_parent_launch.get("parity_proof_sha256")
        if (lineage.get("status") != "passed"
                or lineage.get("thresholds_unchanged") != {
                    "mae": 0.03, "max_error": 0.22, "replay_vs_loss_forward_max_error": 0.0001}
                or lineage.get("attention_source_sha256") != hash_file(Path("src/spark_opencode_rl/parity_attention.py"))
                or lineage.get("loss_scorer_source_sha256") != hash_file(Path("src/spark_opencode_rl/episode_grpo.py"))
                or lineage.get("fresh_parity_proof_sha256") != parent_digest
                or not re.fullmatch(r"[0-9a-f]{64}", parent_digest or "")):
            raise ValueError("Parent run does not contain matching, passed replay-parity evidence")
        parity_proof_sha256 = parent_digest
        parity_proof_lineage = lineage | {"inherited_from_run": inherited_parent_launch["run_id"]}
    elif attention_backend == "efficient_sdpa":
        raise ValueError("Shared attention requires a passing L40S probe or verified parent lineage")
    elif parity_proof:
        raise ValueError("A shared attention probe does not apply to eager attention")
    if not re.fullmatch(r"im-[A-Za-z0-9]+", workspace_image) or groups < 1:
        raise ValueError("Expected a preflighted workspace image ID and positive group count")
    if turn_limit not in (512, 768, 2048, 4096, 8192) or episode_token_limit < turn_limit:
        raise ValueError("Invalid per-turn or per-episode generation budget")
    if (enable_thinking or main_training) and model_context_limit < opencode_context_limit + turn_limit:
        raise ValueError("Model context must fit the OpenCode prompt and a full generation turn")
    if reasoning_effort not in ("low", "high"):
        raise ValueError("Spark reasoning effort must be low or high")
    extended_pool_timeout = bool(
        full_train_schedule and inherited_parent_launch.get("standalone_train_payload")
        and STAGE == "train" and inference_backend == "l40s_cached" and agent_timeout_seconds == 480
    )
    if (not (180 <= agent_timeout_seconds <= 300 or extended_pool_timeout)
            or not 12 <= action_limit <= 20):
        raise ValueError("Agent time or action limit is outside the supported range")
    if STAGE != "eval" and not main_training and (enable_thinking or agent_timeout_seconds != 180
                                                  or action_limit != 12 or disable_title):
        raise ValueError("Diagnostic runtime settings are eval only")
    config_path = Path("configs/diagnostic-eval.toml" if STAGE == "eval" and enable_thinking
                       else "configs/experiment.toml")
    training_profile = None
    training_runtime = None
    expected_parent_runtime = None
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
        expected_rollout = frozen_rollout
        if extended_pool_timeout:
            parent_runtime = inherited_parent_launch["training_runtime"]
            parent_timeout = parent_runtime["agent_timeout_seconds"]
            if parent_timeout not in {frozen_rollout["agent_timeout_seconds"], 480}:
                raise ValueError("Extended timeout requires the prior main train-pool runtime")
            expected_rollout = frozen_rollout | {"agent_timeout_seconds": 480}
            expected_parent_runtime = frozen_rollout | {"agent_timeout_seconds": parent_timeout}
            extended_context = {"model_context_limit": 16384, "opencode_context_limit": 14336}
            if (model_context_limit, opencode_context_limit) == (16384, 14336):
                expected_rollout |= extended_context
            if all(parent_runtime.get(key) == value for key, value in extended_context.items()):
                expected_parent_runtime |= extended_context
        if training_runtime != expected_rollout:
            raise ValueError("Rollout settings differ from the frozen main training profile")
        if expected_parent_runtime is None:
            expected_parent_runtime = training_runtime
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
        if inherited_parent_launch:
            evidence = inherited_parent_launch
            if (not re.fullmatch(r"[0-9a-f]{64}", evidence.get("pilot_proof_sha256", ""))
                    or evidence.get("training_runtime") != expected_parent_runtime
                    or evidence.get("workspace_image") != workspace_image
                    or evidence.get("config_sha256") != hash_file(Path("configs/main-train.toml"))
                    or evidence.get("parity_proof_sha256") != parity_proof_sha256
                    or not checkpoint_proof):
                raise ValueError("Parent run does not bind the qualified pilot to this main continuation")
            proof_sha256 = evidence["pilot_proof_sha256"]
        elif not pilot_proof:
            raise ValueError("Main jobs require fetched pilot proof")
        if not inherited_parent_launch:
            evidence = json.loads(Path(pilot_proof).read_bytes())
            if not evidence.get("pilot_live_update_and_sync") or not evidence.get("separate_process_reload"):
                raise ValueError("Pilot has not demonstrated the update, native sync and checkpoint reload")
            if bool(evidence.get("full_precision_bf16_reduction")) != full_precision_bf16_reduction:
                raise ValueError("Numerical reduction setting differs from the qualified pilot")
            if evidence.get("attention_backend", "eager") != attention_backend:
                raise ValueError("Attention backend differs from the native qualified pilot")
            if evidence.get("parity_proof_sha256") != parity_proof_sha256:
                if not prior_parity_proof or not parity_proof_sha256:
                    raise ValueError("Pilot and current parity probe differ; provide a verified probe lineage")
                from spark_opencode_rl.parity_lineage import verify_probe_lineage

                previous_path = Path(prior_parity_proof)
                previous_sha256 = hash_file(previous_path)
                current_path = Path(parity_proof)
                current_probe = json.loads(current_path.read_bytes())
                previous_probe = json.loads(previous_path.read_bytes())
                parity_proof_lineage = verify_probe_lineage(
                    previous_probe, current_probe, previous_sha256=previous_sha256,
                    current_sha256=parity_proof_sha256, pilot_sha256=hash_file(Path(pilot_proof)),
                    expected_previous_sha256=evidence["parity_proof_sha256"],
                    current_attention_sha256=hash_file(Path("src/spark_opencode_rl/parity_attention.py")),
                    current_scorer_sha256=hash_file(Path("src/spark_opencode_rl/episode_grpo.py")))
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
    prior_launch_sha256 = None
    screened_receipt = None
    screened_plan = load_toml(Path(screened_continuation)) if screened_continuation else None
    full_schedule = json.loads(Path(full_train_schedule).read_bytes()) if full_train_schedule else None
    schedule_digest = hash_file(Path(full_train_schedule)) if full_schedule else None
    continuing_pool = bool(full_schedule and inherited_parent_launch.get("standalone_train_payload"))
    fresh_digest = screened_plan.get("fresh_train_manifest_sha256") if screened_plan else None
    if continuing_pool:
        if (inherited_parent_launch.get("full_train_schedule_sha256") != schedule_digest
                or inherited_parent_launch.get("fresh_train_manifest_sha256") != full_schedule["task_manifest_sha256"]
                or inherited_parent_launch.get("qualification_sha256") != full_schedule["qualification_sha256"]
                or full_schedule["canonical_split_sha256"] != split_sha256):
            raise ValueError("The frozen training pool differs from the parent launch")
        fresh_digest = full_schedule["task_manifest_sha256"]
    elif full_schedule:
        if inference_backend != "hf":
            raise ValueError("Initial train-pool launch must use its qualified HF profile")
        from spark_opencode_rl.full_train_schedule import verify_full_train_schedule

        fresh_digest = verify_full_train_schedule(
            full_schedule, canonical_split=resolved,
            canonical_split_sha256=split_sha256, checkpoint=checkpoint,
            checkpoint_proof=json.loads(Path(checkpoint_proof).read_bytes()),
            parent_run=Path(main_resume_from).name,
        )
    if STAGE == "train":
        if not qualification and not full_schedule:
            raise ValueError("Training requires verifier control qualification")
        if full_schedule:
            qualified = list(full_schedule["task_ids"])
            training_task_order = qualified.copy()
            qualification_sha256 = full_schedule["qualification_sha256"]
        else:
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
                if not full_schedule and (len(set(priority)) != len(priority) or set(priority) - set(qualified)):
                    raise ValueError("Priority tasks must be a subset of the qualified training split")
                if not full_schedule:
                    training_task_order = priority + [task_id for task_id in qualified if task_id not in priority]
            else:
                config_path = Path("configs/continuation-train.toml")
                frozen = load_toml(config_path)["continuation"]
                runtime.update({"turn_limit": turn_limit, "episode_token_limit": episode_token_limit,
                                "model_context_limit": model_context_limit,
                                "opencode_context_limit": opencode_context_limit,
                                "worker_seconds": seconds, "hard_timeout_seconds": HARD_TIMEOUT})
            if ((not main_resume_from and any(frozen[key] != value for key, value in runtime.items()))
                    or not checkpoint_proof
                    or (not full_schedule and len(qualified) != frozen["qualified_task_count"])):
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
            if not full_schedule:
                training_payload_sha256 = verify_packaged_split(Path(".cache/modal/tasks"), split_sha256,
                                                                "train", qualified)["payload_sha256"]
            continuation_settings = {key: frozen[key] for key in
                                     ("start_group_index", "max_groups_without_update")}
            if main_resume_from:
                from spark_opencode_rl.artifacts import verify_checksums

                parent = Path(main_resume_from)
                verify_checksums(parent)
                prior_path = parent / "launch.json"
                prior = json.loads(prior_path.read_bytes())
                terminal = json.loads((parent / "state.json").read_bytes())
                prior_ids = prior["training_task_order"]
                prior_payload = training_payload_sha256
                if screened_plan:
                    if (not prior_ids or len(set(prior_ids)) != len(prior_ids)
                            or set(prior_ids) - set(qualified)
                            or not prior.get("screened_continuation" if fresh_digest else "mixed_task_pilot")
                            or prior.get("qualified_tasks") != [task for task in qualified if task in prior_ids]
                            or prior["run_id"] != screened_plan["parent_run"]):
                        raise ValueError("Screened continuation does not identify the sealed mixed pilot")
                    prior_payload = verify_packaged_split(Path(".cache/modal/tasks"), split_sha256,
                                                          "train", prior["qualified_tasks"])["payload_sha256"]
                source_checks = {
                    "run_identity": prior["run_id"] != run_id and prior["run_id"] == terminal["run_id"],
                    "stage": prior["stage"] == "train",
                    "terminal_state": terminal["state"] in {"interrupted", "stopped_budget", "finished"},
                    "config": prior["config_sha256"] == hash_file(config_path),
                    "workspace_image": prior["workspace_image"] == workspace_image,
                    "training_runtime": prior["training_runtime"] == expected_parent_runtime,
                    "split": prior["split_sha256"] == split_sha256,
                }
                if not (screened_plan or full_schedule):
                    source_checks.update({
                        "qualification": prior["qualification_sha256"] == qualification_sha256,
                        "training_payload": prior["training_payload_sha256"] == prior_payload,
                        "training_task_order": sorted(prior_ids) == sorted(qualified),
                    })
                if not all(source_checks.values()):
                    raise ValueError("Sealed source checks failed: " + ", ".join(
                        key for key, passed in source_checks.items() if not passed))
                saved_group = int(checkpoint.rsplit("-", 1)[-1])
                same_checkpoint = (prior.get("checkpoint") == checkpoint
                                   and prior.get("checkpoint_proof_sha256") == hash_file(proof_path)
                                   and prior.get("resume") == resume)
                if prior["run_id"] == proof["run_id"]:
                    steps_path = parent / "optimizer_steps.jsonl"
                    steps = [json.loads(line) for line in steps_path.read_bytes().splitlines()] if steps_path.exists() else []
                    if (not steps or steps[-1]["optimizer_step"] != proof["optimizer_step"]
                            or steps[-1]["group_id"] != f"g{saved_group:05d}"):
                        raise ValueError("Resume requires the latest verified checkpoint from the sealed run")
                elif not same_checkpoint:
                    raise ValueError("A no-update continuation may resume only its exact verified ancestor checkpoint")
                groups_path = parent / "groups.jsonl"
                if groups_path.is_file():
                    finished = [json.loads(line) for line in groups_path.read_bytes().splitlines()]
                else:
                    episodes_path = parent / "episodes.jsonl"
                    if terminal["state"] != "interrupted" or not episodes_path.is_file():
                        raise ValueError("A missing group log is valid only for an interrupted run with episodes")
                    expected_group = f"g{int(prior['start_group_index']):05d}"
                    attempts = [json.loads(line) for line in episodes_path.read_bytes().splitlines()]
                    if (any(row.get("group_id") != expected_group for row in attempts)
                            or sum(row.get("group_id") == expected_group and row.get("scored") is True
                                   for row in attempts) >= 4):
                        raise ValueError("Missing group log cannot be reconstructed as one incomplete group")
                    finished = []
                first = prior["start_group_index"]
                consumed = [f"g{first + i:05d}" for i in range(len(finished))]
                if ([g.get("group_id", g.get("group")) for g in finished] != consumed
                        or any(g.get("status") == "incomplete_budget" for g in finished[:-1])):
                    raise ValueError("Sealed groups do not form a contiguous schedule prefix")
                completed = len(finished) - bool(finished and finished[-1].get("status") == "incomplete_budget")
                start = first + completed
                if prior["run_id"] != proof["run_id"] and any(
                        group.get("updated") is not False
                        or group.get("optimizer_step") != proof["optimizer_step"]
                        for group in finished[:completed]):
                    raise ValueError("Ancestor checkpoint can resume only when the sealed child made no optimizer updates")
                if screened_plan:
                    from spark_opencode_rl.screened_continuation import verify_screened_schedule

                    if prior["run_id"] != proof["run_id"] or terminal["state"] != "finished" or saved_group >= start:
                        raise ValueError("A new screened schedule requires the sealed pilot's latest checkpoint")
                    if fresh_digest:
                        from spark_opencode_rl.screened_continuation import verify_fresh_schedule

                        training_task_order = verify_fresh_schedule(screened_plan, checkpoint, proof, resolved, prior)
                    else:
                        training_task_order = verify_screened_schedule(
                            screened_plan, checkpoint=checkpoint, proof=proof, qualified=qualified)
                    if (groups != len(training_task_order) or seconds != screened_plan["worker_seconds"]
                            or HARD_TIMEOUT != screened_plan["hard_timeout_seconds"]):
                        raise ValueError("Duration or group count differs from the reviewed schedule")
                    # Even the prior pilot's final incomplete group consumed its seed namespace.
                    start = int(prior["start_group_index"]) + len(finished)
                    qualified = (training_task_order if fresh_digest else
                                 [task for task in qualified if task in training_task_order])
                    training_payload_sha256 = verify_packaged_split(
                        Path(".cache/modal/tasks/fresh27" if fresh_digest else ".cache/modal/tasks"),
                        fresh_digest or split_sha256,
                                                                    "train", qualified)["payload_sha256"]
                    cap = Decimal(screened_plan["cap_usd"])
                    bound = Decimal("0.25") + Decimal("3.5") * (HARD_TIMEOUT + 120) / 3600
                    if not cap.is_finite() or not bound <= cap <= Decimal("7.50"):
                        raise ValueError("The proposed run exceeds the screened continuation cap")
                    screened_receipt = {
                        "plan_sha256": hash_file(Path(screened_continuation)),
                        "shortlist_sha256": screened_plan["shortlist_sha256"],
                        "screen_summary_sha256": screened_plan["screen_summary_sha256"],
                        "cap_usd": str(cap), "conservative_cost_usd": str(bound),
                        "minimum_verified_credit_usd": str(cap + (0 if fresh_digest else RESERVE)),
                        "budget_approved": approve_screened_budget,
                    }
                elif full_schedule:
                    task_root = Path(os.environ.get("SPARK_MODAL_TASKS_ROOT", ".cache/modal/tasks"))
                    if continuing_pool:
                        if (not prior_ids or prior_ids != qualified[-len(prior_ids):]
                                or len(prior_ids) != prior["groups"]
                                or prior["qualified_tasks"] != prior_ids
                                or saved_group >= start or groups != len(prior_ids) - completed
                                or groups < 1
                                or verify_packaged_split(task_root, fresh_digest, "train", prior_ids)["payload_sha256"]
                                   != prior["training_payload_sha256"]):
                            raise ValueError("Continuation must cover the unconsumed suffix of the frozen training pool")
                        training_task_order = prior_ids[completed:]
                        qualified = training_task_order.copy()
                    else:
                        if (prior["run_id"] != proof["run_id"] or terminal["state"] != "finished"
                                or saved_group >= start or groups != len(training_task_order)):
                            raise ValueError("Full train-pool schedule requires the parent's latest sealed checkpoint")
                        start = first + len(finished)
                    training_payload_sha256 = verify_packaged_split(
                        task_root, fresh_digest, "train", training_task_order)["payload_sha256"]
                else:
                    if saved_group >= start or not 0 < groups <= prior["groups"] - completed:
                        raise ValueError("Requested continuation exceeds the unconsumed schedule")
                    offset = completed % len(qualified)
                    training_task_order = prior_ids[offset:] + prior_ids[:offset]
                continuation_settings["start_group_index"] = start
                prior_launch_sha256 = hash_file(prior_path)
            continuation_settings["replacement_seeds"] = (
                training_runtime["replacement_seeds"] if training_runtime else frozen["replacement_seeds"])
    mixed_pilot_receipt = None
    if mixed_task_screen:
        pilot_path = Path("configs/mixed-task-pilot.toml")
        pilot = load_toml(pilot_path)
        screen_path = Path(mixed_task_screen)
        if hash_file(screen_path) != pilot["screen_sha256"]:
            raise ValueError("FP16 screening evidence differs from the frozen pilot")
        screen = json.loads(screen_path.read_bytes())
        requested = pilot["tasks"]
        if (checkpoint != pilot["checkpoint"] or Path(main_resume_from).name != proof["run_id"]
                or len(requested) != len(set(requested)) or set(requested) - set(qualified)
                or groups != len(requested) or seconds != pilot["worker_seconds"]
                or HARD_TIMEOUT != pilot["hard_timeout_seconds"]
                or screen["policy"] != f"{resume['optimizer_step']}:{resume['adapter_sha256']}"
                or screen["purpose"] != "exploratory_fp16_native_opencode_train_task_screen"):
            raise ValueError("The five-task plan differs from its checkpoint, schedule, or screen")
        mixed = set()
        for item in screen["tasks"]:
            episodes = item["episodes"]
            rewards = [episode.get("reward") for episode in episodes]
            if (len(episodes) == len({episode["seed"] for episode in episodes}) == 4
                    and set(rewards) == {0, 1} and item["group"] == "mixed"):
                mixed.add(item["task"])
        if set(requested) != mixed:
            raise ValueError("The pilot must use the five complete mixed groups")
        qualified = [task_id for task_id in qualified if task_id in mixed]
        training_task_order = requested
        training_payload_sha256 = verify_packaged_split(
            Path(".cache/modal/tasks"), split_sha256, "train", qualified)["payload_sha256"]
        ceiling = Decimal(pilot["pilot_cap_usd"])
        bound = Decimal("0.25") + Decimal("3.5") * (HARD_TIMEOUT + 120) / 3600
        if bound > ceiling:
            raise ValueError("The fixed pilot timeout does not fit its approved cap")
        mixed_pilot_receipt = {
            "screen_sha256": pilot["screen_sha256"], "config_sha256": hash_file(pilot_path),
            "cap_usd": str(ceiling), "conservative_cost_usd": str(bound),
            "minimum_verified_credit_usd": str(ceiling + RESERVE),
            "budget_approved": approve_mixed_pilot_budget,
            "balance_check_waived": waive_mixed_balance_check,
        }
    if training_runtime and STAGE == "pilot":
        continuation_settings["replacement_seeds"] = training_runtime["replacement_seeds"]
    inference_profile_sha256 = None
    if inference_backend == "l40s_cached":
        if not (STAGE == "train" and main_training and resume and full_precision_bf16_reduction
                and attention_backend == "efficient_sdpa" and inference_profile_proof):
            raise ValueError("Cached inference requires a resumed BF16 training run and a passing L40S profile")
        from spark_opencode_rl.inference_gate import verify_inference_profile

        profile_path = Path(inference_profile_proof)
        verify_inference_profile(json.loads(profile_path.read_bytes()), checkpoint=checkpoint,
                                 adapter_sha256=resume["adapter_sha256"], width=inference_max_batch_size,
                                 context_limit=model_context_limit)
        inference_profile_sha256 = hash_file(profile_path)
    elif inference_profile_proof:
        raise ValueError("An inference profile proof requires the cached inference backend")
    budget_stage = "train" if main_training else STAGE
    if prepare_only:
        available = HARD_TIMEOUT
    elif screened_receipt:
        if not approve_screened_budget or not (credit or screened_usage_limit):
            raise ValueError("Screened continuation requires approval and a verified credit or billed spending path")
        total, train = (Decimal(value) for value in (committed_total, committed_stage))
        if not all(value.is_finite() and value >= 0 for value in (total, train)) or train > total:
            raise ValueError("Invalid posted cost ledger")
        required = Decimal(screened_receipt["minimum_verified_credit_usd"])
        if screened_usage_limit:
            limit, billed = (Decimal(value) for value in (screened_usage_limit, screened_billed_so_far))
            if not all(value.is_finite() and value >= 0 for value in (limit, billed)) or limit - billed < required:
                raise ValueError("Workspace billed headroom must cover the reviewed run requirements")
            screened_receipt.update(workspace_usage_limit_usd=str(limit),
                                    posted_billed_usd=str(billed),
                                    required_headroom_with_reserve_usd=str(required))
        else:
            balance = Decimal(credit)
            if not balance.is_finite() or balance < required:
                raise ValueError("Verified credit must cover the approved run cap and preserved reserve")
        screened_receipt["approved_project_total_ceiling_usd"] = str(total + Decimal(screened_receipt["cap_usd"]))
        screened_receipt["approved_training_total_ceiling_usd"] = str(train + Decimal(screened_receipt["cap_usd"]))
        available = HARD_TIMEOUT
    elif approve_mixed_pilot_budget:
        if not waive_mixed_balance_check:
            if not credit:
                raise ValueError("The approved pilot requires a verified balance")
            verified = Decimal(credit)
            if (not verified.is_finite()
                    or verified < Decimal(mixed_pilot_receipt["minimum_verified_credit_usd"])):
                raise ValueError("The verified balance must cover the pilot cap and preserved reserve")
        available = HARD_TIMEOUT
    else:
        available = HARD_TIMEOUT if operator_unmetered else check_launch(
            budget_stage, seconds, credit, committed_total, committed_stage,
            spend_remaining_credit=spend_remaining_credit)
    if seconds < 180 or seconds + 45 > HARD_TIMEOUT or HARD_TIMEOUT > available:
        raise ValueError(f"Execution/worker timeout exceeds budget. Maximum hard timeout {available} s")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    tracked_diff = subprocess.check_output(["git", "diff", "--binary", "HEAD", "--"])
    dirty_diff_sha256 = hashlib.sha256(tracked_diff).hexdigest()
    source_hashes, source_bundle_sha256 = source_bundle_hashes()
    execution_profile = {
        "rollout_concurrency": rollout_concurrency,
        "groups_per_update": groups_per_update,
        "inference_max_batch_size": inference_max_batch_size,
        "inference_backend": inference_backend,
        "inference_batch_wait_ms": inference_batch_wait_ms,
    }
    execution_profile_sha256 = hashlib.sha256(canonical_json(execution_profile)).hexdigest()
    history_paths = []
    if adaptive_history_runs:
        if not adaptive_sampling:
            raise ValueError("Adaptive history runs require adaptive_sampling")
        for history_run in [part.strip() for part in adaptive_history_runs.split(",") if part.strip()]:
            if not re.fullmatch(r"train-[a-z0-9][a-z0-9-]{5,44}", history_run):
                raise ValueError("Adaptive history accepts only explicit train run IDs")
            history_paths.append(f"/spark-runs/{history_run}/episodes.jsonl")
    spec = {"run_id": run_id, "stage": STAGE, "workspace_image": workspace_image,
            "seconds": seconds, "hard_timeout": HARD_TIMEOUT, "groups": groups,
            "checkpoint": checkpoint,
            "credit_source": ("operator-waiver-capped-pilot" if waive_mixed_balance_check else
                              "operator-workspace-limit-and-cli-billed-cost" if screened_usage_limit else
                              "operator-unmetered" if operator_unmetered else "operator-attestation"),
            "git_revision": revision, "git_dirty": dirty,
            "dirty_diff_sha256": dirty_diff_sha256,
            "source_bundle_files": source_hashes,
            "source_bundle_sha256": source_bundle_sha256,
            "execution_profile_sha256": execution_profile_sha256,
            "split_sha256": split_sha256, "lock_sha256": hash_file(Path("uv.lock")),
            "config_sha256": hash_file(config_path),
            "qualified_tasks": qualified,
            "training_task_order": training_task_order,
            "mixed_task_pilot": mixed_pilot_receipt,
            "screened_continuation": screened_receipt,
            "qualification_tasks": qualification_tasks,
            "pilot_proof_sha256": proof_sha256,
            "qualification_sha256": qualification_sha256,
            "training_payload_sha256": training_payload_sha256,
            "fresh_train_manifest_sha256": fresh_digest,
            "standalone_train_payload": bool(full_schedule),
            "full_train_schedule_sha256": schedule_digest,
            "resume": resume,
            "checkpoint_proof_sha256": checkpoint_proof_sha256,
            "prior_launch_sha256": prior_launch_sha256,
            "adapter_file_sha256": adapter_file_sha256,
            "bf16_adapter_sha256": bf16_adapter_sha256,
            "evaluation_payload_sha256": evaluation_payload_sha256,
            "evaluation_task_ids": selected_ids if STAGE == "eval" else None,
            "full_precision_bf16_reduction": full_precision_bf16_reduction,
            "attention_backend": attention_backend, "parity_proof_sha256": parity_proof_sha256,
            "parity_proof_lineage": parity_proof_lineage,
            "pilot_task": pilot_task,
            "turn_limit": turn_limit,
            "episode_token_limit": episode_token_limit,
            "model_context_limit": model_context_limit,
            "opencode_context_limit": opencode_context_limit,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "agent_timeout_seconds": agent_timeout_seconds,
            "action_limit": action_limit,
            "rollout_concurrency": rollout_concurrency,
            "groups_per_update": groups_per_update,
            "inference_max_batch_size": inference_max_batch_size,
            "inference_backend": inference_backend,
            "inference_profile_sha256": inference_profile_sha256,
            "inference_batch_wait_ms": inference_batch_wait_ms,
            "adaptive_sampling": adaptive_sampling,
            "adaptive_history_paths": history_paths,
            "disable_title": disable_title,
            "training_runtime": training_runtime,
            "agent_timeout_override_seconds": agent_timeout_seconds if extended_pool_timeout else None,
            "main_training": main_training,
            "budget_stage": budget_stage,
            "spend_remaining_credit": spend_remaining_credit,
            "credit_reserve_usd": "0" if spend_remaining_credit or waive_mixed_balance_check or fresh_digest else "3",
            "available_credit_usd": None if operator_unmetered or waive_mixed_balance_check or screened_usage_limit else credit,
            "hourly_upper_bound_usd": "3.5",
            "committed_total_usd": committed_total, "committed_stage_usd": committed_stage} | continuation_settings
    if prepare_only:
        print("Spark local preflight " + json.dumps(spec, sort_keys=True), flush=True)
        return
    print("Spark launch " + json.dumps(spec, sort_keys=True), flush=True)
    if spawn_detached:
        call = stage_job.spawn(spec)
        print("Spark spawned " + json.dumps({
            "run_id": run_id,
            "function_call_id": call.object_id,
        }, sort_keys=True), flush=True)
        return
    output = stage_job.remote(spec)
    print("Spark result " + json.dumps(output, sort_keys=True), flush=True)
