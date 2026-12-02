"""Validate that a checkpoint descends from the recorded native updates."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .train import GROUP_SIZE, scheduled_group_seeds


def checkpoint_lineage(saved: dict, launch: dict, terminal: dict, steps: Sequence[dict],
                       groups: Sequence[dict], episodes: Sequence[dict]) -> dict:
    stage = launch["stage"]
    if stage not in ("pilot", "train") or saved["run_id"] != launch["run_id"]:
        raise ValueError("Checkpoint run identity differs from the update source")
    selected = saved["optimizer_step"]
    resume = launch.get("resume")
    replacements = launch.get("replacement_seeds", 0)
    group_records = {row["group_id"]: row for row in groups if row.get("updated")}
    if len(group_records) != len(steps):
        raise ValueError("Optimizer steps and updated groups differ in count")
    prior_after = None
    prior_group = -1
    matched = None
    for index, step in enumerate(steps):
        n = step["optimizer_step"]
        group = step["group_id"]
        before, after = step["adapter_sha256_before"], step["adapter_sha256_after"]
        group_number = re.fullmatch(r"g(\d{5})", group)
        if (not group_number or int(group_number[1]) <= prior_group or not step["updated"]
                or step["policy_version"] != f"{n - 1}:{before}" or before == after
                or not all(re.fullmatch(r"[0-9a-f]{64}", h) for h in (before, after))
                or not math.isfinite(step["loss"]) or not 0 < step["gradient_norm"] < math.inf
                or (index == 0 and not launch.get("checkpoint") and n != 1)
                or (index == 0 and resume and (n != resume["optimizer_step"] + 1
                    or before != resume["adapter_sha256"] or int(group_number[1]) < launch["start_group_index"]))
                or (index > 0 and (n != steps[index - 1]["optimizer_step"] + 1 or before != prior_after))
                or group_records.get(group) != step):
            raise ValueError(f"Broken optimizer or adapter lineage at {group}")
        scored = [row for row in episodes if row["group_id"] == group and row["scored"]]
        if len(scored) != 4:
            raise ValueError(f"Optimizer step {n} lacks four scored native episodes")
        tasks = {row["task_id"] for row in scored}
        start_states = {row["start_hash"] for row in scored}
        if len(tasks) != 1 or len(start_states) != 1 or not next(iter(start_states)):
            raise ValueError(f"Optimizer step {n} mixed tasks or starting states")
        if stage == "train" and {row.get("split") for row in scored} != {"train"}:
            raise ValueError(f"Optimizer step {n} used episodes outside the training split")
        task = next(iter(tasks))
        rewards = [row["reward"] for row in scored]
        seeds = scheduled_group_seeds(stage, group, task, launch["run_id"], replacements)
        positions = {f"{group}-{i}": seed for i, seed in enumerate(seeds)}
        accepted_ids = {row["episode_id"] for row in scored}
        expected_ids = [episode for episode in positions if episode in accepted_ids]
        if (rewards != step["rewards"] or set(rewards) != {0, 1}
                or {row["policy"] for row in scored} != {step["policy_version"]}
                or len(expected_ids) != GROUP_SIZE
                or [row["episode_id"] for row in scored] != expected_ids
                or any(row["seed"] != positions[row["episode_id"]] for row in scored)
                or sum(row["action_turns"] for row in scored) != step["training_rows"]):
            raise ValueError(f"Optimizer step {n} does not reconcile with its native episodes")
        if n == selected:
            if (saved["policy"] != f"{n}:{after}" or saved["adapter_sha256"] != after
                    or saved["group_index"] != int(group_number[1])):
                raise ValueError("Checkpoint disagrees with the optimizer step that produced it")
            matched = {"group_id": group, "task_id": task, "rewards": rewards,
                       "episode_ids": [row["episode_id"] for row in scored],
                       "source_policy": step["policy_version"], "loss": step["loss"],
                       "gradient_norm": step["gradient_norm"]}
        prior_after = after
        prior_group = int(group_number[1])
    if matched is None:
        raise ValueError("No native optimizer record produced the selected checkpoint")
    later = [step["optimizer_step"] for step in steps if step["optimizer_step"] > selected]
    if later and terminal["state"] != "stopped_budget":
        raise ValueError("A later optimizer step exists in the run")
    next_episode = next((row["episode_id"] for row in episodes
                         if row.get("scored") and row.get("policy") == saved["policy"]), None)
    return {"optimizer_lineage_verified": True, "native_update": matched, "next_scored_episode": next_episode,
            "later_uncheckpointed_update_steps": later}
