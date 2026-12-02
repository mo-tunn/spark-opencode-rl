"""Combine disjoint, integrity-checked pieces of one frozen paired evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.evaluate import paired_summary


def read_table(path: Path) -> tuple[list[str], dict[str, dict[str, dict]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows: dict[str, dict[str, dict]] = {}
        for row in reader:
            task = row["task_id"]
            arms = rows.setdefault(task, {})
            arm = row["arm"]
            if arm not in ("base", "tuned") or arm in arms:
                raise ValueError("Duplicate or unexpected arm in evaluation task table")
            arms[arm] = row
    if not fields or any(set(arms) != {"base", "tuned"} for arms in rows.values()):
        raise ValueError("Task tables must include both arms for every scheduled task")
    return fields, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("continuation", type=Path)
    parser.add_argument("--initial-summary", type=Path, default=Path("reports/paired/summary.json"))
    parser.add_argument("--continuation-summary", type=Path, default=Path("reports/paired-continuation/summary.json"))
    parser.add_argument("--split", type=Path, default=Path("data/split_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/paired-complete"))
    args = parser.parse_args()

    for run in (args.initial, args.continuation):
        verify_checksums(run)
    first_launch = json.loads((args.initial / "launch.json").read_bytes())
    tail_launch = json.loads((args.continuation / "launch.json").read_bytes())
    first_summary = json.loads(args.initial_summary.read_bytes())
    tail_summary = json.loads(args.continuation_summary.read_bytes())
    split_sha = hash_file(args.split)
    frozen_ids = [row["id"] for row in json.loads(args.split.read_bytes())["tasks"] if row["split"] == "test"]
    missing = first_summary["missing"]

    invariant_fields = ("stage", "split_sha256", "checkpoint", "adapter_file_sha256", "bf16_adapter_sha256",
                        "workspace_image", "full_precision_bf16_reduction", "turn_limit")
    if (first_launch["stage"] != "eval" or tail_launch["stage"] != "eval"
            or any(first_launch.get(key) != tail_launch.get(key) for key in invariant_fields)
            or first_launch["split_sha256"] != split_sha
            or tail_launch.get("evaluation_task_ids") != missing
            or first_summary["not_reached_before_budget_cutoff"] != missing
            or tail_summary["paired_n"] != len(missing)
            or tail_summary["missing"]):
        raise ValueError("Continuation is not exactly the unscored suffix under the same policy and settings")

    fields_a, rows_a = read_table(args.initial_summary.with_name("tasks.csv"))
    fields_b, rows_b = read_table(args.continuation_summary.with_name("tasks.csv"))
    if fields_a != fields_b or list(rows_a) != frozen_ids or list(rows_b) != missing:
        raise ValueError("Evaluation pieces do not cover the frozen task schedule in order")
    combined: dict[str, dict[str, dict]] = {}
    for task in frozen_ids:
        source = rows_a[task] if rows_a[task]["base"]["reward"] and rows_a[task]["tuned"]["reward"] else rows_b.get(task)
        if source is None or any(not source[arm]["reward"] for arm in ("base", "tuned")):
            raise ValueError(f"Frozen task does not have a scored pair: {task}")
        combined[task] = source

    outcomes = {}
    for arm in ("base", "tuned"):
        outcomes[arm] = {}
        for task in frozen_ids:
            reward = float(combined[task][arm]["reward"])
            if reward not in (0.0, 1.0):
                raise ValueError(f"Unexpected binary reward for {task}/{arm}: {reward}")
            outcomes[arm][task] = int(reward)
    summary = paired_summary(frozen_ids, outcomes["base"], outcomes["tuned"], seed=20261202)
    if summary["ci95_pp"][0] > 0 and summary["mcnemar_p"] < 0.05:
        decision = "GO"
    elif summary["ci95_pp"][1] < 0 and summary["mcnemar_p"] < 0.05:
        decision = "NO-GO"
    else:
        decision = "INCONCLUSIVE"
    summary.update({"scientific_status": decision,
                    "split_sha256": split_sha, "checkpoint": first_launch["checkpoint"],
                    "bf16_adapter_sha256": first_launch["bf16_adapter_sha256"],
                    "source_runs": [first_launch["run_id"], tail_launch["run_id"]],
                    "source_task_table_sha256": [hash_file(args.initial_summary.with_name("tasks.csv")),
                                                 hash_file(args.continuation_summary.with_name("tasks.csv"))],
                    "repeat_policy": "Use initial scored pairs and fill only its unscored frozen suffix."})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "tasks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields_a, lineterminator="\n")
        writer.writeheader()
        for task in frozen_ids:
            for arm in ("base", "tuned"):
                writer.writerow(combined[task][arm])
    atomic_write(args.output / "summary.json", canonical_json(summary))
    print(canonical_json(summary).decode())


if __name__ == "__main__":
    main()
