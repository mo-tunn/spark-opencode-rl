"""Validate that a checkpoint descends from the recorded native updates."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .train import GROUP_SIZE, scheduled_group_seeds


def _validate_group(group_id: str, task_id: str, policy: str, run_id: str, stage: str,
                    replacements: int, episodes: Sequence[dict], *, allow_extra: bool = False) -> list[dict]:
    scored = sorted(
        (row for row in episodes if row.get("group_id") == group_id and row.get("scored")),
        key=lambda row: int(row["episode_id"].rsplit("-", 1)[1]),
    )
    if len(scored) < GROUP_SIZE or (not allow_extra and len(scored) != GROUP_SIZE):
        raise ValueError(f"Updated group {group_id} lacks exactly four scored native episodes")
    scored = scored[:GROUP_SIZE]
    if ({row["task_id"] for row in scored} != {task_id}
            or len({row["start_hash"] for row in scored}) != 1
            or not scored[0]["start_hash"]):
        raise ValueError(f"Updated group {group_id} mixed tasks or starting states")
    if stage == "train" and {row.get("split") for row in scored} != {"train"}:
        raise ValueError(f"Updated group {group_id} used episodes outside the training split")
    seeds = scheduled_group_seeds(stage, group_id, task_id, run_id, replacements)
    positions = {f"{group_id}-{index}": seed for index, seed in enumerate(seeds)}
    accepted_ids = {row["episode_id"] for row in scored}
    expected_ids = [episode_id for episode_id in positions if episode_id in accepted_ids]
    if ({row["policy"] for row in scored} != {policy}
            or len(expected_ids) != GROUP_SIZE
            or [row["episode_id"] for row in scored] != expected_ids
            or any(row["seed"] != positions[row["episode_id"]] for row in scored)):
        raise ValueError(f"Updated group {group_id} does not reconcile with its scheduled episodes")
    return scored


def checkpoint_lineage(saved: dict, launch: dict, terminal: dict, steps: Sequence[dict],
                       groups: Sequence[dict], episodes: Sequence[dict]) -> dict:
    stage = launch["stage"]
    if stage not in ("pilot", "train") or saved["run_id"] != launch["run_id"]:
        raise ValueError("Checkpoint run identity differs from the update source")
    selected = saved["optimizer_step"]
    replacements = launch.get("replacement_seeds", 0)
    windowed = bool(steps and "window_groups" in steps[0])
    if any(("window_groups" in step) != windowed for step in steps):
        raise ValueError("A run cannot mix single-group and multi-group optimizer records")
    all_group_records = {row.get("group_id", row.get("group")): row for row in groups}
    if len(all_group_records) != len(groups):
        raise ValueError("A scheduled group has more than one final group record")
    updated_group_records = {key: row for key, row in all_group_records.items() if row.get("updated")}
    if not windowed and len(updated_group_records) != len(steps):
        raise ValueError("Optimizer steps and updated groups differ in count")

    prior_after = None
    prior_group = -1
    matched = None
    expected_updated_groups = set()
    for index, step in enumerate(steps):
        n = step["optimizer_step"]
        group_id = step["group_id"]
        before, after = step["adapter_sha256_before"], step["adapter_sha256_after"]
        group_number = re.fullmatch(r"g(\d{5})", group_id)
        if (not group_number or int(group_number[1]) <= prior_group or not step["updated"]
                or step["policy_version"] != f"{n - 1}:{before}" or before == after
                or not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (before, after))
                or not math.isfinite(step["loss"]) or not 0 < step["gradient_norm"] < math.inf
                or (index == 0 and not launch.get("checkpoint") and n != 1)
                or (index == 0 and launch.get("resume") and (
                    n != launch["resume"]["optimizer_step"] + 1
                    or before != launch["resume"]["adapter_sha256"]
                    or int(group_number[1]) < launch["start_group_index"]))
                or (index > 0 and (n != steps[index - 1]["optimizer_step"] + 1 or before != prior_after))):
            raise ValueError(f"Broken optimizer or adapter lineage at {group_id}")

        if windowed:
            window_ids = step["window_groups"]
            complete_ids = step["complete_group_ids"]
            contributors = step["contributing_groups"]
            group_stats = step["group_stats"]
            numbers = [int(re.fullmatch(r"g(\d{5})", item)[1]) if re.fullmatch(r"g(\d{5})", item)
                       else -1 for item in window_ids]
            if (not 1 <= len(window_ids) <= 4 or numbers != list(range(numbers[0], numbers[0] + len(numbers)))
                    or window_ids[-1] != group_id or complete_ids != list(group_stats)
                    or not set(complete_ids) <= set(window_ids)
                    or set(contributors) != {key for key, stats in group_stats.items()
                                             if not stats["zero_advantage_group"]}
                    or not contributors or set(contributors) - set(complete_ids)):
                raise ValueError(f"Invalid complete-group mapping in optimizer window {group_id}")
            window_rewards = {}
            window_episode_ids = []
            training_rows = 0
            effective_tokens = 0
            for current_id in window_ids:
                record = all_group_records.get(current_id)
                if record is None:
                    raise ValueError(f"Optimizer window {group_id} lacks group record {current_id}")
                if current_id not in group_stats:
                    if record.get("updated") or record.get("status") != "unscorable":
                        raise ValueError(f"Incomplete group {current_id} has an invalid window record")
                    continue
                stats = group_stats[current_id]
                if (record.get("optimizer_step") != n or record.get("policy_version") != step["policy_version"]
                        or record.get("updated") != (current_id in contributors)
                        or any(record.get(key) != value for key, value in stats.items())):
                    raise ValueError(f"Group record {current_id} differs from its optimizer window")
                task_id = stats["task_id"]
                scored = _validate_group(current_id, task_id, step["policy_version"], launch["run_id"],
                                         stage, replacements, episodes)
                rewards = [row["reward"] for row in scored]
                if rewards != stats["rewards"] or stats["zero_advantage_group"] != (len(set(rewards)) == 1):
                    raise ValueError(f"Reward or advantage record disagrees for group {current_id}")
                window_rewards[current_id] = rewards
                window_episode_ids.extend(row["episode_id"] for row in scored)
                if current_id in contributors:
                    training_rows += sum(row["action_turns"] for row in scored)
                    effective_tokens += stats["effective_loss_tokens"]
                if current_id in contributors:
                    expected_updated_groups.add(current_id)
            if (training_rows != step["training_rows"]
                    or effective_tokens != step["effective_loss_tokens"]):
                raise ValueError(f"Optimizer window {group_id} has inconsistent token or row totals")
            task_id = group_stats[contributors[-1]]["task_id"]
            if n == selected:
                expected_group_index = int(group_number[1])
                if (saved["policy"] != f"{n}:{after}" or saved["adapter_sha256"] != after
                        or saved["group_index"] != expected_group_index):
                    raise ValueError("Checkpoint disagrees with the optimizer window that produced it")
                matched = {"group_id": group_id, "window_groups": window_ids,
                           "contributing_groups": contributors, "tasks": {
                               key: group_stats[key]["task_id"] for key in contributors},
                           "rewards_by_group": {key: window_rewards[key] for key in contributors},
                           "episode_ids": window_episode_ids, "source_policy": step["policy_version"],
                           "loss": step["loss"], "gradient_norm": step["gradient_norm"]}
        else:
            if updated_group_records.get(group_id) != step:
                raise ValueError(f"Optimizer step {n} does not match its updated group record")
            scored = _validate_group(group_id, next(row["task_id"] for row in episodes
                if row.get("group_id") == group_id and row.get("scored")), step["policy_version"],
                launch["run_id"], stage, replacements, episodes, allow_extra=True)
            extra = sorted((row for row in episodes if row.get("group_id") == group_id and row.get("scored")),
                           key=lambda row: int(row["episode_id"].rsplit("-", 1)[1]))[GROUP_SIZE:]
            if extra:
                width = launch.get("rollout_concurrency")
                seeds = scheduled_group_seeds(stage, group_id, scored[0]["task_id"],
                                              launch["run_id"], replacements)
                seed_index = {f"{group_id}-{position}": position for position in range(len(seeds))}
                if ("inference_backend" in launch or width not in (2, 4)
                        or any(seed_index[row["episode_id"]] // width
                               != seed_index[scored[GROUP_SIZE - 1]["episode_id"]] // width for row in extra)):
                    raise ValueError(f"Optimizer step {n} has unexpected extra scored episodes")
            rewards = [row["reward"] for row in scored]
            if rewards != step["rewards"] or set(rewards) != {0, 1}:
                raise ValueError(f"Optimizer step {n} does not reconcile with its native rewards")
            if sum(row["action_turns"] for row in scored) != step["training_rows"]:
                raise ValueError(f"Optimizer step {n} has inconsistent training rows")
            expected_updated_groups.add(group_id)
            task_id = scored[0]["task_id"]
            if n == selected:
                if (saved["policy"] != f"{n}:{after}" or saved["adapter_sha256"] != after
                        or saved["group_index"] != int(group_number[1])):
                    raise ValueError("Checkpoint disagrees with the optimizer step that produced it")
                matched = {"group_id": group_id, "task_id": task_id, "rewards": rewards,
                           "episode_ids": [row["episode_id"] for row in scored],
                           "source_policy": step["policy_version"], "loss": step["loss"],
                           "gradient_norm": step["gradient_norm"]}
                if extra:
                    matched["unused_scored_episode_ids"] = [row["episode_id"] for row in extra]
        prior_after = after
        prior_group = int(group_number[1])

    if windowed and expected_updated_groups != set(updated_group_records):
        raise ValueError("Updated group records do not match the contributing optimizer windows")
    if matched is None:
        raise ValueError("No native optimizer record produced the selected checkpoint")
    later = [step["optimizer_step"] for step in steps if step["optimizer_step"] > selected]
    if later and terminal["state"] != "stopped_budget":
        raise ValueError("A later optimizer step exists in the run")
    next_episode = next((row["episode_id"] for row in episodes
                         if row.get("scored") and row.get("policy") == saved["policy"]), None)
    return {"optimizer_lineage_verified": True, "native_update": matched,
            "next_scored_episode": next_episode, "later_uncheckpointed_update_steps": later}
