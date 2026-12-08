"""Validate a frozen task schedule against completed FP16 discovery evidence."""

from __future__ import annotations

import json
from pathlib import Path

from .config import hash_file


PRIORITY = ("complete_mixed", "partial_mixed", "success_and_timeout")


def verify_fresh_schedule(plan, checkpoint, proof, original_split, parent):
    def read(name, path=None):
        path = path or Path(plan[name])
        if hash_file(path) != plan[name + "_sha256"]:
            raise ValueError(f"Frozen fresh-screen artifact changed: {name}")
        return json.loads(path.read_bytes())

    selection = read("selection")
    screen = read("screen_summary")
    shortlist = read("shortlist")
    model = read("screen_model_receipt")
    controls = read("fresh_qualification")
    manifest = read("fresh_train_manifest", Path(".cache/modal/tasks/fresh27/input_manifest.json"))
    validation = read("interim_validation")
    source = parent["resume"]
    if (plan["checkpoint"] != checkpoint or proof["optimizer_step"] != 27
            or source["optimizer_step"] != 19 or model["source_policy"] != f"19:{source['adapter_sha256']}"
            or model["adapter_file_sha256"] != source["adapter_file_sha256"]
            or model["adapter_values_match_source_after_dtype_conversion"] is not True
            or not (screen["policy"] == shortlist["policy"] == model["policy"] == plan["fp16_policy"])
            or selection["source_split_manifest_sha256"] != proof["split_sha256"]
            or selection["validation_sha256"] != plan["interim_validation_sha256"]
            or selection["qualification_sha256"] != plan["fresh_qualification_sha256"]
            or selection["dataset_revision"] != original_split["revision"]
            or screen["selection_sha256"] != plan["selection_sha256"]
            or shortlist["screen_summary_sha256"] != plan["screen_summary_sha256"]
            or screen["planned"] != 200 or not 0 < screen["attempted"] <= 200):
        raise ValueError("Fresh discovery evidence does not bind to the verified parent lineage")

    protected = original_split["tasks"] + validation["tasks"]
    excluded_ids = {row["id"] for row in protected}
    excluded_bases = {row["codebase"] for row in protected}
    selected = selection["task_selection"]
    if len(selected) != 50 or len({row["codebase"] for row in selected}) != 50:
        raise ValueError("Unexpected fresh selection size")
    tasks = []
    for task, row in zip(selected, screen["tasks"], strict=True):
        ident = task["task_id"]
        if (ident != row["task"] or task["split"] != "train" or task["source_split"] not in {"train", "new_train"}
                or ident in excluded_ids or task["codebase"] in excluded_bases
                or [ep["seed"] for ep in task["episodes"]] != [ep["seed"] for ep in row["episodes"]]
                or len({ep["seed"] for ep in row["episodes"]}) != 4
                or not controls[ident]["accepted"]
                or controls[ident]["rewards"] != {"untouched": 0, "oracle": 1, "wrong": 0}):
            raise ValueError(f"Invalid fresh training candidate: {ident}")
        results = [ep["reward"] for ep in row["episodes"] if ep.get("reward") is not None]
        if set(results) == {0, 1}:
            tasks.append((ident, "complete_mixed" if len(results) == 4 else "partial_mixed"))
        elif 1 in results and any(ep.get("stop_reason") == "agent_timeout" and ep["seed"] != 3767387162
                                 for ep in row["episodes"]):
            tasks.append((ident, "success_and_timeout"))
    reported = [(row["task"], row["nomination_reason"]) for row in shortlist["tasks"]]
    requested = [ident for ident, _ in sorted(tasks, key=lambda pair: PRIORITY.index(pair[1]))]
    by_id = {row["id"]: row for row in selected}
    expected = [{key: by_id[ident][key] for key in row} for ident, row in zip(requested, manifest["tasks"], strict=True)]
    if not requested or tasks != reported or requested != plan["tasks"] or manifest["tasks"] != expected:
        raise ValueError("Fresh training schedule differs from verified nominations")
    return requested


def verify_screened_schedule(plan: dict, *, checkpoint: str, proof: dict,
                             qualified: list[str]) -> list[str]:
    shortlist_path, summary_path, model_path = (Path(plan[key]) for key in (
        "shortlist", "screen_summary", "screen_model_receipt"))
    if (hash_file(shortlist_path) != plan["shortlist_sha256"]
            or hash_file(summary_path) != plan["screen_summary_sha256"]
            or hash_file(model_path) != plan["screen_model_receipt_sha256"]):
        raise ValueError("Frozen candidate or discovery evidence changed")
    shortlist = json.loads(shortlist_path.read_bytes())
    screen = json.loads(summary_path.read_bytes())
    model = json.loads(model_path.read_bytes())
    if (plan["checkpoint"] != checkpoint or proof["optimizer_step"] != 19
            or screen["policy"] != plan["fp16_policy"] or shortlist["policy"] != screen["policy"]
            or model["policy"] != screen["policy"] or model["source_policy"] != proof["policy"]
            or model["adapter_file_sha256"] != proof["adapter_file_sha256"]
            or model["adapter_values_match_source_after_dtype_conversion"] is not True
            or shortlist["screen_summary_sha256"] != plan["screen_summary_sha256"]
            or screen["selection_sha256"] != plan["screen_selection_sha256"]
            or screen["attempted"] != screen["planned"] or screen["attempted"] != 164):
        raise ValueError("Discovery evidence does not bind to the completed step-19 screen")

    tasks = []
    for item in screen["tasks"]:
        episodes = item["episodes"]
        if len(episodes) != 4 or len({row["seed"] for row in episodes}) != 4:
            raise ValueError("Unexpected discovery seed inventory")
        rewards = {row.get("reward") for row in episodes if row.get("reward") is not None}
        if rewards == {0, 1}:
            reason = "complete_mixed" if item["group"] == "mixed" else "partial_mixed"
        elif 1 in rewards and any(row.get("stop_reason") == "agent_timeout" for row in episodes):
            reason = "success_and_timeout"
        else:
            continue
        tasks.append((item["task"], reason))
    reported = [(row["task"], row["nomination_reason"]) for row in shortlist["tasks"]]
    requested = [task for task, reason in sorted(tasks, key=lambda pair: PRIORITY.index(pair[1]))]
    if (tasks != reported or requested != plan["tasks"] or len(requested) != 18
            or len(set(requested)) != len(requested) or set(requested) - set(qualified)):
        raise ValueError("Schedule does not match the authorized discovery criteria and qualified train split")
    return requested
