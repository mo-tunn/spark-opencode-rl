"""Summarize sealed pilot and training runs without rerunning inference."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file


def records(root: Path, name: str) -> list[dict]:
    path = root / name
    return [json.loads(line) for line in path.read_bytes().splitlines() if line] if path.exists() else []


def reject_category(row: dict) -> str:
    reason = row.get("failure", "")
    if "Behavior replay mismatch" in reason:
        return "teacher_forced_logprob_parity"
    if reason.startswith("TimeoutExpired"):
        return "broker_process_timeout"
    if reason.startswith("CalledProcessError"):
        return "broker_process_failed"
    if reason.startswith("InvalidTrace"):
        return "invalid_trace_or_verifier"
    return "other_or_missing_failure"


def sampled_gpu_energy(hardware: list[dict]) -> dict:
    """Integrate adjacent valid NVML samples only; do not extrapolate."""
    seconds = watt_seconds = 0.0
    for a, b in zip(hardware, hardware[1:]):
        x, y = a.get("power_w"), b.get("power_w")
        delta = b["elapsed_seconds"] - a["elapsed_seconds"]
        if x is not None and y is not None and 0 < delta <= 30 and all(
            math.isfinite(value) and value >= 0 for value in (x, y)
        ):
            seconds += delta
            watt_seconds += delta * (x + y) / 2
    return {"nvml_sample_pair_energy_wh": watt_seconds / 3600 if seconds else None,
            "nvml_integrated_seconds": seconds if seconds else None}


def summarize(run: Path) -> dict:
    verify_checksums(run)
    launch = json.loads((run / "launch.json").read_bytes())
    state = json.loads((run / "state.json").read_bytes())
    episodes = records(run, "episodes.jsonl")
    scored = [row for row in episodes if row["scored"]]
    groups = records(run, "groups.jsonl")
    complete = [group for group in groups if "rewards" in group]
    optimizer = records(run, "optimizer_steps.jsonl")
    hardware = records(run, "telemetry_hardware.jsonl")
    rejections = Counter(reject_category(row) for row in episodes if not row["scored"])
    policy_result_path = run / "policy_result.json"
    policy_result = json.loads(policy_result_path.read_bytes()) if policy_result_path.is_file() else {}
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
    vram = [row["used_vram_mib"] for row in hardware if row.get("used_vram_mib") is not None]
    hist = {str(n): sum(sum(group["rewards"]) == n for group in complete) for n in range(5)}
    elapsed = state.get("elapsed_seconds")
    disposition = state["state"]
    if disposition == "running" and "resource_upper_bound_usd" in state:
        disposition = "interrupted_during_finalization"
    cumulative_passes = 0
    episode_points = []
    first_started = next((datetime.fromisoformat(row["attempt_started_utc"]) for row in episodes
                          if row.get("attempt_started_utc")), None)
    for index, episode in enumerate(scored, start=1):
        cumulative_passes += int(episode["reward"])
        tokens = episode.get("behavior_output_tokens")
        generation = episode.get("engine_generation_seconds")
        finished = (datetime.fromisoformat(episode["attempt_finished_utc"])
                    if episode.get("attempt_finished_utc") else None)
        episode_points.append({
            "episode_id": episode["episode_id"], "task_id": episode["task_id"],
            "scored_index": index, "reward": episode["reward"], "cumulative_pass_rate": cumulative_passes / index,
            "episode_seconds": episode.get("elapsed_seconds"), "generated_tokens": tokens,
            "seconds_since_first_attempt": (finished - first_started).total_seconds()
            if finished and first_started else None,
            "rolling_pass_rate_8": statistics.mean(row["reward"] for row in scored[max(0, index - 8):index]),
            "generated_tokens_per_engine_second": tokens / generation if tokens is not None and generation else None,
        })
    allocator_samples = [step["peak_allocated_vram_bytes"] for step in optimizer]
    if policy_result.get("peak_allocated_vram_bytes") is not None:
        allocator_samples.append(policy_result["peak_allocated_vram_bytes"])
    group_points = []
    valid_seen = 0
    for index, group in enumerate(groups, 1):
        rewards = group.get("rewards")
        valid_seen += rewards is not None
        group_points.append({"group_index": index, "group_id": group.get("group_id", group.get("group")),
                             "observed_valid_groups": valid_seen, "reward_mean": statistics.mean(rewards) if rewards else None,
                             "sample_reward_variance": statistics.variance(rewards) if rewards else None,
                             "status": "updated" if group.get("updated") else group.get("status", group.get("skip"))})
    return {
        "run_id": launch["run_id"], "stage": launch["stage"], "state": disposition,
        "checksums_sha256": hash_file(run / "checksums.sha256"),
        "hard_timeout_seconds": launch.get("hard_timeout"), "scheduled_groups": launch.get("groups"),
        "elapsed_seconds": elapsed, "estimated_upper_bound_usd": state.get("resource_upper_bound_usd"),
        "observed_episode_attempts": len(episodes), "scored_episodes": len(scored),
        "unscored_attempts_by_category": dict(rejections),
        "distinct_observed_episodes": len({row["episode_id"] for row in episodes if row.get("episode_id")}),
        "runtime_retry_attempts": sum(row.get("attempt", 0) > 0 for row in episodes),
        "scored_passes": sum(episode["reward"] for episode in scored),
        "valid_groups": len(complete), "mixed_groups": sum(hist[str(n)] for n in (1, 2, 3)),
        "success_count_per_group": hist, "optimizer_updates": len(optimizer),
        "scored_episodes_per_function_hour": len(scored) * 3600 / elapsed if elapsed else None,
        "valid_groups_per_function_hour": len(complete) * 3600 / elapsed if elapsed else None,
        "mixed_fraction_of_valid_groups": sum(hist[str(n)] for n in (1, 2, 3)) / len(complete) if complete else None,
        "estimated_upper_bound_usd_per_scored_episode": state["resource_upper_bound_usd"] / len(scored)
        if scored and state.get("resource_upper_bound_usd") is not None else None,
        "seconds_per_scored_episode_median": statistics.median([ep["elapsed_seconds"] for ep in scored])
        if scored else None,
        "peak_observed_vram_mib": max(vram) if vram else None,
        "peak_allocator_bytes": max(allocator_samples, default=None),
        **sampled_gpu_energy(hardware),
        "trainable_parameters": manifest.get("trainable_parameters"),
        "total_parameters": manifest.get("total_parameters"),
        "policy_result": policy_result or None,
        "prompt_forks": sum(row["fork"] for row in records(run, "trace_topology.jsonl")),
        "group_records": groups, "optimizer_records": optimizer, "hardware_records": hardware,
        "episode_points": episode_points, "group_points": group_points,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("reports/modal"))
    args = parser.parse_args()
    summaries = [summarize(run) for run in args.runs]
    atomic_write(args.output / "summary.json", canonical_json({"schema_version": 1, "runs": summaries}))
    for name, key, fields in (
        ("hardware.csv", "hardware_records", ("elapsed_seconds", "gpu_util_percent", "used_vram_mib",
                                              "total_vram_mib", "power_w", "temperature_c")),
        ("optimizer.csv", "optimizer_records", ("optimizer_step", "loss", "gradient_norm",
                                                 "training_rows", "seconds", "learning_rate")),
        ("episodes.csv", "episode_points", ("episode_id", "task_id", "scored_index", "reward",
                                           "cumulative_pass_rate", "episode_seconds", "generated_tokens",
                                           "generated_tokens_per_engine_second", "seconds_since_first_attempt",
                                           "rolling_pass_rate_8")),
        ("groups.csv", "group_points", ("group_index", "group_id", "status", "observed_valid_groups",
                                         "reward_mean", "sample_reward_variance")),
    ):
        output = io.StringIO(newline="")
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("run_id", *fields))
        for summary in summaries:
            for row in summary[key]:
                writer.writerow([summary["run_id"], *(row.get(field) for field in fields)])
        atomic_write(args.output / name, output.getvalue().encode())


if __name__ == "__main__":
    main()
