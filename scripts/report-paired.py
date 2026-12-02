"""Read measured outputs from a fetched matched BF16 evaluation."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.episode_metrics import assistant_tool_counts
from spark_opencode_rl.evaluate import paired_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", type=Path, default=Path("data/split_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/paired"))
    args = parser.parse_args()
    verify_checksums(args.run)
    launch = json.loads((args.run / "launch.json").read_bytes())
    if launch["stage"] != "eval" or launch["split_sha256"] != hash_file(args.split):
        raise ValueError("Evaluation and frozen split do not match")
    status = json.loads((args.run / "state.json").read_bytes())
    tasks = [row["id"] for row in json.loads(args.split.read_bytes())["tasks"] if row["split"] == "test"]
    attempts = defaultdict(list)
    path = args.run / "episodes.jsonl"
    for line in path.read_bytes().splitlines() if path.is_file() else []:
        row = json.loads(line)
        arm = row["group_id"].rsplit("-", 1)[-1]
        if arm not in ("base", "tuned") or row["task_id"] not in tasks:
            raise ValueError("Unexpected arm or task in matched evaluation")
        if row["scored"]:
            if not row["policy"].startswith(arm + ":") or row["max_agent_seconds"] != 180:
                raise ValueError("Scored episode did not use the frozen arm or common 180 s cap")
            with gzip.open(args.run / "traces" / f"{row['episode_id']}.json.gz", "rb") as stream:
                counts = assistant_tool_counts(json.load(stream))
            row["assistant_tool_calls"] = sum(counts.values())
            row["assistant_tool_names"] = counts
        attempts[row["task_id"], arm].append(row)

    results = {"base": {}, "tuned": {}}
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["task_id", "arm", "reward", "missing_reason", "seed", "elapsed_seconds",
                     "action_turns", "assistant_tool_calls", "assistant_tool_names", "input_tokens",
                     "output_tokens", "finish_reason", "policy"])
    for task in tasks:
        for arm, values in results.items():
            runs = attempts[task, arm]
            scored = [row for row in runs if row["scored"]]
            if len(scored) > 1:
                raise ValueError("More than one scored attempt for an arm and task")
            record = scored[0] if scored else runs[-1] if runs else {}
            values[task] = record["reward"] if scored else None
            writer.writerow([task, arm, values[task], "" if scored else record.get("failure", "not attempted"),
                             record.get("seed"), record.get("elapsed_seconds"), record.get("action_turns"),
                             record.get("assistant_tool_calls"),
                             json.dumps(record["assistant_tool_names"]) if scored else None,
                             record.get("behavior_input_tokens"), record.get("behavior_output_tokens"),
                             record.get("finish_reason"), record.get("policy")])
        paired = (attempts[task, "base"], attempts[task, "tuned"])
        if paired[0] and paired[1] and ({a["seed"] for a in paired[0]} != {b["seed"] for b in paired[1]}):
            raise ValueError(f"Different seeds for matched task {task}")
    stats = paired_summary(tasks, **results, seed=20261202)
    stats.update({"run_id": launch["run_id"], "stage_state": status["state"],
                  "split_sha256": launch["split_sha256"], "checkpoint": launch["checkpoint"],
                  "invalid_tool_call_rate": None,
                  "invalid_tool_call_rate_missing_reason": "No consistent native tool status field in capture"})
    for subset, include in (
        ("paired", [task for task in tasks if all(results[arm][task] is not None for arm in results)]),
        ("both_pass", [task for task in tasks if all(results[arm][task] == 1 for arm in results)]),
    ):
        fields = {}
        for field in ("elapsed_seconds", "action_turns", "assistant_tool_calls",
                      "behavior_input_tokens", "behavior_output_tokens"):
            pairs = []
            for task in include:
                base, tuned = [next(x for x in attempts[task, arm] if x["scored"]).get(field)
                               for arm in ("base", "tuned")]
                if base is not None and tuned is not None:
                    pairs.append((base, tuned))
            count = len(pairs)
            fields[field] = {"paired_n": count,
                             "base": sum(a for a, _ in pairs) / count if count else None,
                             "tuned": sum(b for _, b in pairs) / count if count else None}
        stats[subset + "_efficiency_means"] = fields
    atomic_write(args.output / "summary.json", canonical_json(stats))
    atomic_write(args.output / "tasks.csv", table.getvalue().encode())
    print(canonical_json(stats).decode())


if __name__ == "__main__":
    main()
