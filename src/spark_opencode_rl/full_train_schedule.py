"""Validation for a frozen pool of unused, verifier-qualified train tasks."""

from __future__ import annotations

import json
from pathlib import Path

from .config import hash_file


def verify_full_train_schedule(plan: dict, *, canonical_split: dict,
                               canonical_split_sha256: str, checkpoint: str,
                               checkpoint_proof: dict, parent_run: str) -> str:
    """Fail closed unless every scheduled task is train-only, qualified, and unused."""

    def read(path_key: str, hash_key: str) -> dict:
        path = Path(plan[path_key])
        if hash_file(path) != plan[hash_key]:
            raise ValueError(f"Frozen training input changed: {path_key}")
        return json.loads(path.read_bytes())

    selection = read("selection_path", "selection_sha256")
    qualification = read("qualification_path", "qualification_sha256")
    task_manifest = read("task_manifest_path", "task_manifest_sha256")
    history = read("training_history_path", "training_history_sha256")
    heldout = read("interim_validation_path", "interim_validation_sha256")

    if (selection.get("dataset_revision") != canonical_split.get("revision")
            or selection.get("source_split_manifest_sha256") != canonical_split_sha256
            or plan.get("canonical_split_sha256") != canonical_split_sha256
            or plan.get("parent_run") != parent_run or plan.get("checkpoint") != checkpoint
            or checkpoint_proof.get("run_id") != parent_run
            or checkpoint_proof.get("checkpoint_path") != checkpoint
            or checkpoint_proof.get("producer_stage") != "train"
            or checkpoint_proof.get("base_revision") != "0e60633b345b19ba9f56ed1fda197acd271e8546"
            or checkpoint_proof.get("optimizer_step") != 41
            or not all(checkpoint_proof.get(key) is True for key in (
                "separate_process_reload", "optimizer_loaded_on_cpu", "optimizer_lineage_verified",
                "cpu_rng_restored", "cuda_rng_state_present"))):
        raise ValueError("Schedule is not bound to the verified Step 41 lineage")

    protected_rows = [row for row in canonical_split["tasks"] if row["split"] != "train"]
    protected_rows += heldout.get("tasks", [])
    protected_ids = {row["id"] for row in protected_rows}
    protected_codebases = {row["codebase"] for row in protected_rows}
    prior_ids = set(history.get("task_ids", []))
    prior_codebases = set(history.get("codebases", []))
    observed_ids: set[str] = set()
    for source in history.get("source_files", []):
        source_path = Path(source["path"])
        if source_path.is_absolute() or ".." in source_path.parts or hash_file(source_path) != source["sha256"]:
            raise ValueError("Training history evidence changed")
        for line in source_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("task_id"):
                    observed_ids.add(record["task_id"])
    if observed_ids != prior_ids:
        raise ValueError("Training history task IDs do not match their source ledgers")

    selected = selection.get("task_selection", [])
    if (len(selected) != 100 or len({row["id"] for row in selected}) != 100
            or len({row["codebase"] for row in selected}) != 100):
        raise ValueError("The frozen full-pool selection must contain 100 unique tasks and codebases")
    if len(task_manifest.get("tasks", [])) != len(selected):
        raise ValueError("Task payload manifest does not cover the complete frozen selection")

    expected_manifest_rows = []
    task_ids = []
    for selected_row, manifest_row in zip(selected, task_manifest["tasks"], strict=True):
        ident = selected_row["id"]
        controls = qualification.get(ident)
        if (selected_row.get("split") != "train"
                or selected_row.get("source_split") not in {"train", "new_train"}
                or ident in protected_ids or selected_row["codebase"] in protected_codebases
                or ident in prior_ids or selected_row["codebase"] in prior_codebases
                or not controls or controls.get("accepted") is not True
                or controls.get("rewards") != {"untouched": 0.0, "oracle": 1.0, "wrong": 0.0}):
            raise ValueError(f"Task is held out, previously trained, or not verifier-qualified: {ident}")
        expected = {key: selected_row[key] for key in (
            "id", "codebase", "difficulty", "environment_sha256", "instruction_sha256",
            "source_split", "split", "task_config_sha256", "test_fingerprint", "type", "verifier_sha256")}
        if manifest_row != expected:
            raise ValueError(f"Task payload row differs from the frozen source selection: {ident}")
        task_ids.append(ident)
        expected_manifest_rows.append(expected)

    if (plan.get("task_ids") != task_ids or task_manifest["tasks"] != expected_manifest_rows
            or len(qualification) < len(selected)):
        raise ValueError("Schedule, qualification and payload manifest do not match")
    return plan["task_manifest_sha256"]
