"""Summarize sealed pilot and training runs without rerunning inference."""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json


def records(root: Path, name: str) -> list[dict]:
    path = root / name
    return [json.loads(line) for line in path.read_bytes().splitlines() if line] if path.exists() else []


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
    vram = [row["used_vram_mib"] for row in hardware if row.get("used_vram_mib") is not None]
    hist = {str(n): sum(sum(group["rewards"]) == n for group in complete) for n in range(5)}
    elapsed = state.get("elapsed_seconds")
    disposition = state["state"]
    if disposition == "running" and "resource_upper_bound_usd" in state:
        disposition = "interrupted_during_finalization"
    return {
        "run_id": launch["run_id"], "stage": launch["stage"], "state": disposition,
        "elapsed_seconds": elapsed, "estimated_upper_bound_usd": state.get("resource_upper_bound_usd"),
        "observed_episode_attempts": len(episodes), "scored_episodes": len(scored),
        "scored_passes": sum(episode["reward"] for episode in scored),
        "valid_groups": len(complete), "mixed_groups": sum(hist[str(n)] for n in (1, 2, 3)),
        "success_count_per_group": hist, "optimizer_updates": len(optimizer),
        "seconds_per_scored_episode_median": statistics.median([ep["elapsed_seconds"] for ep in scored])
        if scored else None,
        "peak_observed_vram_mib": max(vram) if vram else None,
        "peak_allocator_bytes": max((step["peak_allocated_vram_bytes"] for step in optimizer), default=None),
        "prompt_forks": sum(row["fork"] for row in records(run, "trace_topology.jsonl")),
        "group_records": groups, "optimizer_records": optimizer, "hardware_records": hardware,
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
