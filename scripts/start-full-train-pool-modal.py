"""Freeze unused verifier-qualified train tasks and continue Step 41 on Modal."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from spark_opencode_rl.config import canonical_json, hash_file
from spark_opencode_rl.full_train_schedule import verify_full_train_schedule
from spark_opencode_rl.harbor_tasks import upload_inputs, verify_packaged_split

RUN = "train-20261205-pool100"
PARENT = "train-20261205-modal31"
CHECKPOINT = f"{PARENT}/checkpoints/00041-00113"
OUT = ROOT / "artifacts" / f"{RUN}-launch"
TASK_ROOT = ROOT / ".cache" / "modal" / "tasks" / "fresh41"
SOURCE = ROOT / "artifacts" / "kaggle-step19-tpu100"
PARENT_ROOT = ROOT / "artifacts" / "train-20261205-modal31-launch" / "status-after-stop" / PARENT
PROOF = ROOT / "artifacts" / "train-20261205-modal31-launch" / "checkpoint-proof-00041.json"


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_training_history(selection: list[dict], split: dict) -> dict:
    files = []
    used_ids: set[str] = set()
    candidates = []
    for path in (ROOT / "artifacts").glob("train-*"):
        if path.is_dir():
            candidates.extend(path.rglob("episodes.jsonl"))
            candidates.extend(path.rglob("verified-episodes.jsonl"))
            candidates.extend(path.rglob("live-episodes.jsonl"))
    for path in sorted(set(candidates)):
        try:
            rows = records(path)
        except (OSError, json.JSONDecodeError):
            continue
        files.append({"path": path.relative_to(ROOT).as_posix(), "sha256": hash_file(path)})
        used_ids.update(row["task_id"] for row in rows if row.get("task_id"))

    id_to_codebase = {row["id"]: row["codebase"] for row in split["tasks"]}
    for path in (ROOT / "artifacts").rglob("selection.json"):
        try:
            value = json.loads(path.read_bytes())
        except (OSError, json.JSONDecodeError):
            continue
        for key in ("task_selection", "tasks"):
            rows = value.get(key, []) if isinstance(value, dict) else []
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("id") and row.get("codebase"):
                        id_to_codebase[row["id"]] = row["codebase"]

    used_codebases = {id_to_codebase[task_id] for task_id in used_ids if task_id in id_to_codebase}
    used = {"source_files": files, "task_ids": sorted(used_ids), "codebases": sorted(used_codebases)}
    used["schema_version"] = 1
    return used


def write(path: Path, value: dict) -> None:
    path.write_bytes(canonical_json(value))


def main() -> None:
    os.chdir(ROOT)
    os.environ.update(
        MODAL_PROFILE="theelamet10",
        SPARK_MODAL_STAGE="train",
        SPARK_MODAL_HARD_TIMEOUT="20000",
        SPARK_MODAL_TASKS_ROOT=TASK_ROOT.relative_to(ROOT).as_posix(),
        PYTHONPATH=str(ROOT / "src"),
        PYTHONUTF8="1",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    if any((OUT / name).exists() for name in ("launch.json", "spawn-receipt.json", "function-call-id.txt")):
        raise FileExistsError(f"Refusing to reuse a launch directory that already contains a spawn receipt: {OUT}")

    split_path = ROOT / "data" / "split_manifest.json"
    split = json.loads(split_path.read_bytes())
    selection_path = SOURCE / "selection.json"
    qualification_path = SOURCE / "qualification.json"
    selected = json.loads(selection_path.read_bytes())["task_selection"]
    qualification = json.loads(qualification_path.read_bytes())
    selected_ids = [row["id"] for row in selected]

    task_manifest_path = OUT / "fresh-train-manifest.json"
    task_rows = [{key: row[key] for key in (
        "id", "codebase", "difficulty", "environment_sha256", "instruction_sha256",
        "source_split", "split", "task_config_sha256", "test_fingerprint", "type", "verifier_sha256")}
        for row in selected]
    write(task_manifest_path, {"schema_version": 1, "revision": split["revision"], "tasks": task_rows})

    heldout_path = ROOT / "artifacts" / "step19-interim-eval" / "validation-manifest.json"
    history_path = OUT / "training-history-audit.json"
    history = collect_training_history(selected, split)
    write(history_path, history)
    plan_path = OUT / "full-train-schedule.json"
    plan = {
        "schema_version": 1,
        "schedule_kind": "unused_verifier_qualified_train_pool",
        "parent_run": PARENT,
        "checkpoint": CHECKPOINT,
        "selection_path": selection_path.relative_to(ROOT).as_posix(),
        "selection_sha256": hash_file(selection_path),
        "qualification_path": qualification_path.relative_to(ROOT).as_posix(),
        "qualification_sha256": hash_file(qualification_path),
        "task_manifest_path": task_manifest_path.relative_to(ROOT).as_posix(),
        "task_manifest_sha256": hash_file(task_manifest_path),
        "training_history_path": history_path.relative_to(ROOT).as_posix(),
        "training_history_sha256": hash_file(history_path),
        "interim_validation_path": heldout_path.relative_to(ROOT).as_posix(),
        "interim_validation_sha256": hash_file(heldout_path),
        "canonical_split_sha256": hash_file(split_path),
        "task_ids": selected_ids,
    }
    write(plan_path, plan)
    verify_full_train_schedule(
        plan, canonical_split=split, canonical_split_sha256=hash_file(split_path),
        checkpoint=CHECKPOINT, checkpoint_proof=json.loads(PROOF.read_bytes()), parent_run=PARENT,
    )

    upload_inputs(ROOT / ".cache" / "dataset-lf", task_manifest_path, TASK_ROOT)
    payload = verify_packaged_split(TASK_ROOT, hash_file(task_manifest_path), "train", selected_ids)
    parent_launch = json.loads((PARENT_ROOT / "launch.json").read_bytes())
    app_rows = json.loads(subprocess.check_output(
        [sys.executable, "-m", "modal", "app", "list", "--limit", "100", "--json"], text=True))
    active = [row for row in app_rows if row["description"].startswith("spark-opencode-rl")
              and int(row["tasks"]) > 0]
    if active:
        raise RuntimeError(f"Spark Modal tasks are already active: {active}")

    import modal_app

    kwargs = {
        "run_id": RUN, "workspace_image": parent_launch["workspace_image"],
        "seconds": 19_900, "groups": len(selected_ids), "checkpoint": CHECKPOINT,
        "main_training": True,
        "main_resume_from": PARENT_ROOT.as_posix(), "checkpoint_proof": PROOF.relative_to(ROOT).as_posix(),
        "full_precision_bf16_reduction": True, "turn_limit": 2048, "episode_token_limit": 8192,
        "model_context_limit": 12288, "opencode_context_limit": 10240,
        "agent_timeout_seconds": 240, "action_limit": 16, "disable_title": True,
        "enable_thinking": False, "reasoning_effort": "high", "rollout_concurrency": 4,
        "groups_per_update": 1, "inference_max_batch_size": 1, "inference_backend": "hf",
        "attention_backend": "efficient_sdpa", "parity_proof": "",
        "qualification": "", "full_train_schedule": plan_path.relative_to(ROOT).as_posix(),
        "spend_remaining_credit": True, "credit": "30", "committed_total": "4.83292875",
        "committed_stage": "4.11231783", "prepare_only": True,
    }
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        modal_app.launch(**kwargs)
    preview = json.loads(output.getvalue().split("Spark local preflight ", 1)[1])
    if (preview["resume"]["optimizer_step"] != 41
            or preview["start_group_index"] != 114
            or preview["groups"] != 100
            or preview["training_payload_sha256"] != payload["payload_sha256"]
            or preview["fresh_train_manifest_sha256"] != hash_file(task_manifest_path)
            or preview["training_task_order"] != selected_ids):
        raise ValueError("Local preflight does not bind Step 41 to all 100 frozen train tasks")
    write(OUT / "launch-preview.json", preview)
    write(OUT / "training-input-audit.json", payload)
    billing = json.loads(subprocess.check_output(
        [sys.executable, "-m", "modal", "billing", "summary", "--for", "this month", "--json"], text=True))
    write(OUT / "billing-summary-before-launch.json", billing)
    with (OUT / "launcher-inputs.json").open("w", encoding="utf-8") as stream:
        json.dump(kwargs | {"prepare_only": False, "spawn_detached": True}, stream, indent=2)

    args = [sys.executable, "-m", "modal", "run", "--detach", "modal_app.py::launch"]
    for name, value in (kwargs | {"prepare_only": False, "spawn_detached": True}).items():
        flag = "--" + name.replace("_", "-")
        args.extend(([flag] if value else []) if isinstance(value, bool) else [flag, str(value)])
    with (OUT / "modal-cli-stdout.log").open("w", encoding="utf-8") as stdout, \
            (OUT / "modal-cli-stderr.log").open("w", encoding="utf-8") as stderr:
        result = subprocess.run(args, stdout=stdout, stderr=stderr, env=os.environ.copy())
    text = "\n".join([
        (OUT / "modal-cli-stdout.log").read_text(encoding="utf-8"),
        (OUT / "modal-cli-stderr.log").read_text(encoding="utf-8"),
    ])
    (OUT / "modal-cli-combined.log").write_text(text, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Modal launch failed before verified spawn; inspect {OUT / 'modal-cli-combined.log'}")
    launches = [json.loads(line.removeprefix("Spark launch ")) for line in text.splitlines()
                if line.startswith("Spark launch ")]
    spawns = [json.loads(line.removeprefix("Spark spawned ")) for line in text.splitlines()
              if line.startswith("Spark spawned ")]
    if len(launches) != 1 or len(spawns) != 1:
        raise RuntimeError("Detached Modal CLI did not return exactly one launch and spawn receipt")
    write(OUT / "launch.json", launches[0])
    write(OUT / "spawn-receipt.json", spawns[0])
    (OUT / "function-call-id.txt").write_text(spawns[0]["function_call_id"] + "\n", encoding="ascii")
    print(json.dumps({"run_id": RUN, "function_call_id": spawns[0]["function_call_id"],
                      "step": 41, "tasks": len(selected_ids), "next_group": 114}, sort_keys=True))


if __name__ == "__main__":
    main()
