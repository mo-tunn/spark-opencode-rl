"""Read measured outputs from a fetched matched BF16 evaluation."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.episode_metrics import assistant_tool_counts
from spark_opencode_rl.evaluate import paired_summary
from spark_opencode_rl.model import REVISION
from spark_opencode_rl.train import group_seeds


SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0,
            "frequency_penalty": 0.0, "presence_penalty": 0.0, "min_p": 0.0}


def observe_attempt(run: Path, row: dict, arm: str, manifest: dict, task: dict) -> dict:
    policy = f"base:{REVISION}" if arm == "base" else f"tuned:{manifest['bf16_adapter_sha256']}"
    agent_seconds = manifest.get("agent_timeout_seconds", 180)
    if (row["policy"] != policy or row["max_agent_seconds"] != agent_seconds
            or row["sandbox_timeout_seconds"] != agent_seconds + 75
            or row["split"] != "test" or row["start_hash"] != task["environment_sha256"]):
        raise ValueError("Scored episode did not use the frozen arm, task environment or runtime ceilings")
    episode_id = row["episode_id"]
    trace_path = run / "traces" / f"{episode_id}.json.gz"
    with gzip.open(trace_path, "rb") as stream:
        capture = json.load(stream)
    calls = capture["engine_calls"]
    turns = [t for t in capture["turns"] if t["role"] == "agent" and not t["discarded"]]
    verifier_path = run / "verifier" / f"{episode_id}.json"
    verifier_reward = (json.loads(verifier_path.read_bytes())["reward"] if verifier_path.is_file()
                       else capture.get("rewards", {}).get("reward"))
    if (capture["harness"] != "opencode" or capture["sandbox"] != "modal" or capture["capture_level"] != "tokens"
            or not calls or {call["policy"] for call in calls} != {policy} or not turns
            or row["reward"] != capture["reward"] or row["reward"] != verifier_reward
            or any(turn["sampling_params"] != SAMPLING for turn in turns)):
        raise ValueError(f"Scored trace fails frozen runtime, policy or reward checks: {episode_id}")
    input_tokens = [len(call["sample"]["prompt_ids"]) for call in calls]
    output_tokens = [len(call["sample"]["output_ids"]) for call in calls]
    if (sum(input_tokens) != row["behavior_input_tokens"] or sum(output_tokens) != row["behavior_output_tokens"]
            or sum(output_tokens) > manifest.get("max_episode_tokens", 4096)
            or max(output_tokens) > manifest["max_completion_tokens"]
            or any(i + o > manifest["max_context_tokens"] for i, o in zip(input_tokens, output_tokens, strict=True))):
        raise ValueError(f"Scored trace fails token totals or frozen runtime ceilings: {episode_id}")
    length_stops = sum(call["sample"]["stop"] == "length" for call in calls)
    if row.get("generation_calls_at_limit", length_stops) != length_stops:
        raise ValueError(f"Engine length stops differ from episode record: {episode_id}")
    for episode_key, manifest_key in (
        ("enable_thinking", "enable_thinking"), ("reasoning_effort", "reasoning_effort"),
        ("turn_token_limit", "max_completion_tokens"), ("episode_token_limit", "max_episode_tokens"),
    ):
        if (episode_key in row or "enable_thinking" in manifest) and row.get(episode_key) != manifest.get(manifest_key):
            raise ValueError(f"Episode settings differ from manifest: {episode_id}, {episode_key}")
    matched = set()
    for turn in turns:
        matching = [i for i, call in enumerate(calls) if i not in matched
                    and call["sample"]["prompt_ids"] == turn["prompt_token_ids"]
                    and call["sample"]["output_ids"] == turn["completion_token_ids"]
                    and call["sample"]["logprobs"] == turn["per_token_logps"]]
        if len(matching) != 1:
            raise ValueError(f"Action turn does not uniquely match an engine call: {episode_id}")
        matched.add(matching[0])
    action_length_stops = sum(calls[i]["sample"]["stop"] == "length" for i in matched)
    prompt_fingerprint = hashlib.sha256(canonical_json({k: turns[0][k] for k in
        ("prompt_token_ids", "request_messages", "request_tools", "sampling_params")})).hexdigest()
    counts = assistant_tool_counts(capture)
    patch = run / "patches" / f"{episode_id}.diff"
    return {"assistant_tool_calls": sum(counts.values()), "assistant_tool_names": counts,
            "initial_request_sha256": prompt_fingerprint, "trace_sha256": hash_file(trace_path),
            "patch_sha256": hash_file(patch) if patch.is_file() else None,
            "verifier_sha256": hash_file(verifier_path) if verifier_path.is_file() else None,
            "native_tool_status": capture.get("native_tool_status"),
            "engine_length_stops": length_stops,
            "action_length_stops": action_length_stops,
            "non_action_length_stops": length_stops - action_length_stops,
            "harness_budget_stops": capture.get("budget_stop_count"),
            "model_timeout": int(row.get("finish_reason") == "model_timeout")}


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
    test_entries = {row["id"]: row for row in json.loads(args.split.read_bytes())["tasks"] if row["split"] == "test"}
    full_schedule = list(test_entries)
    tasks = launch.get("evaluation_task_ids", full_schedule)
    if (not isinstance(tasks, list) or not tasks or len(tasks) != len(set(tasks))
            or set(tasks) - set(test_entries)
            or tasks != [task for task in full_schedule if task in set(tasks)]
            or len(tasks) != launch["groups"]):
        raise ValueError("Evaluation schedule is not an ordered subset of the frozen test split")
    manifest_path = args.run / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else None
    if manifest and (manifest["stage"] != "eval" or manifest["run_id"] != launch["run_id"]
            or "L40S" not in manifest["gpu"] or manifest["workspace_image"] != launch["workspace_image"]
            or manifest["revision"] != REVISION
            or manifest["lora_tensor_dtypes"] != ["torch.bfloat16"] or manifest["trainable_parameters"] != 0
            or manifest["bf16_reduced_precision_reduction"] is not False
            or manifest["bf16_adapter_sha256"] != launch["bf16_adapter_sha256"]):
        raise ValueError("Evaluation runtime manifest does not match the frozen BF16 experiment")
    runtime = {
        "max_completion_tokens": ("turn_limit", 512),
        "max_context_tokens": ("model_context_limit", 12288),
        "opencode_context_tokens": ("opencode_context_limit", 12288),
        "max_episode_tokens": ("episode_token_limit", 4096),
        "enable_thinking": ("enable_thinking", False),
        "reasoning_effort": ("reasoning_effort", "high"),
        "agent_timeout_seconds": ("agent_timeout_seconds", 180),
        "action_limit": ("action_limit", 12),
        "disable_title": ("disable_title", False),
    }
    if manifest and any(manifest.get(key, fallback) != launch.get(launch_key, fallback)
                        for key, (launch_key, fallback) in runtime.items()):
        raise ValueError("Evaluation runtime manifest differs from launch settings")
    audited_path = args.run / "evaluation-input-audit.json"
    if manifest:
        audited = json.loads(audited_path.read_bytes())
        digest = audited.pop("payload_sha256")
        expected_rows = [{key: test_entries[task][key] for key in ("id", "instruction_sha256", "task_config_sha256",
                         "environment_sha256", "verifier_sha256")} for task in tasks]
        if (digest != launch["evaluation_payload_sha256"] or digest != hashlib.sha256(canonical_json(audited)).hexdigest()
                or audited["split"] != "test" or audited["manifest_sha256"] != launch["split_sha256"]
                or audited["task_count"] != len(tasks) or audited["tasks"] != expected_rows):
            raise ValueError("Evaluation input receipt does not cover the frozen test schedule")
    progress = args.run / "progress.jsonl"
    budget_misses = []
    for line in progress.read_bytes().splitlines() if progress.is_file() else []:
        event = json.loads(line)
        if event["event"] == "eval_pair_budget_stop":
            missed = event["unstarted_task_ids"]
            if budget_misses or not missed or len(missed) > len(tasks) or missed != tasks[-len(missed):]:
                raise ValueError("Evaluation deadline did not report a suffix of the fixed schedule")
            budget_misses = missed
    attempts = defaultdict(list)
    path = args.run / "episodes.jsonl"
    for line in path.read_bytes().splitlines() if path.is_file() else []:
        row = json.loads(line)
        arm = row["group_id"].rsplit("-", 1)[-1]
        if arm not in ("base", "tuned") or row["task_id"] not in tasks:
            raise ValueError("Unexpected arm or task in matched evaluation")
        if row["task_id"] in budget_misses:
            raise ValueError("A task marked unstarted was attempted")
        if row["seed"] != group_seeds(20261202, row["task_id"])[0]:
            raise ValueError("Episode seed does not match the frozen task seed")
        if row["scored"]:
            row.update(observe_attempt(args.run, row, arm, manifest, test_entries[row["task_id"]]))
        attempts[row["task_id"], arm].append(row)

    results = {"base": {}, "tuned": {}}
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["task_id", "arm", "reward", "missing_reason", "seed", "elapsed_seconds",
                     "action_turns", "assistant_tool_calls", "assistant_tool_names", "input_tokens",
                     "output_tokens", "finish_reason", "policy", "initial_request_sha256", "trace_sha256",
                     "patch_sha256", "verifier_sha256", "native_tool_status", "engine_length_stops",
                     "action_length_stops", "non_action_length_stops", "harness_budget_stops"])
    for task in tasks:
        for arm, values in results.items():
            runs = attempts[task, arm]
            scored = [row for row in runs if row["scored"]]
            if len(scored) > 1:
                raise ValueError("More than one scored attempt for an arm and task")
            record = scored[0] if scored else runs[-1] if runs else {}
            values[task] = record["reward"] if scored else None
            missing_reason = "not reached before paired budget cutoff" if task in budget_misses else "not attempted"
            writer.writerow([task, arm, values[task], "" if scored else record.get("failure", missing_reason),
                             record.get("seed"), record.get("elapsed_seconds"), record.get("action_turns"),
                             record.get("assistant_tool_calls"),
                             json.dumps(record["assistant_tool_names"]) if scored else None,
                             record.get("behavior_input_tokens"), record.get("behavior_output_tokens"),
                             record.get("finish_reason"), record.get("policy"), record.get("initial_request_sha256"),
                             record.get("trace_sha256"), record.get("patch_sha256"), record.get("verifier_sha256"),
                             json.dumps(record["native_tool_status"]) if record.get("native_tool_status") is not None else None,
                             record.get("engine_length_stops"), record.get("action_length_stops"),
                             record.get("non_action_length_stops"), record.get("harness_budget_stops")])
        paired = (attempts[task, "base"], attempts[task, "tuned"])
        if paired[0] and paired[1] and ({a["seed"] for a in paired[0]} != {b["seed"] for b in paired[1]}):
            raise ValueError(f"Different seeds for matched task {task}")
        fingerprints = {row["initial_request_sha256"] for rows in paired for row in rows if row["scored"]}
        if len(fingerprints) > 1:
            raise ValueError(f"Initial prompt, tool schemas or sampling differed for matched task {task}")
    stats = paired_summary(tasks, **results, seed=20261202)
    stats.update({"run_id": launch["run_id"], "stage_state": status["state"],
                  "split_sha256": launch["split_sha256"], "checkpoint": launch["checkpoint"],
                  "evaluation_input_audit_sha256": hash_file(audited_path) if audited_path.is_file() else None,
                  "not_reached_before_budget_cutoff": budget_misses,
                  "runtime_manifest_sha256": hash_file(manifest_path) if manifest else None,
                  "bf16_adapter_sha256": launch.get("bf16_adapter_sha256"),
                  "checksums_sha256": hash_file(args.run / "checksums.sha256"),
                  "invalid_tool_call_rate": None,
                  "invalid_tool_call_rate_missing_reason": "OpenCode status=error does not distinguish invalid parameters from tool execution failures"})
    stats["runtime"] = {key: manifest.get(key, fallback) for key, (_, fallback) in runtime.items()} if manifest else None
    stats["stop_counts_scored"] = {}
    for arm in results:
        scored_rows = [row for task in tasks for row in attempts[task, arm] if row["scored"]]
        stats["stop_counts_scored"][arm] = {
            key: sum(row[key] for row in scored_rows) if scored_rows and all(
                row.get(key) is not None for row in scored_rows) else None
            for key in ("engine_length_stops", "action_length_stops", "non_action_length_stops",
                        "harness_budget_stops", "model_timeout")
        }
    for subset, include in (
        ("paired", [task for task in tasks if all(results[arm][task] is not None for arm in results)]),
        ("both_pass", [task for task in tasks if all(results[arm][task] == 1 for arm in results)]),
    ):
        fields = {}
        sampled = {arm: [next(x for x in attempts[task, arm] if x["scored"]) for task in include]
                   for arm in ("base", "tuned")}
        for field in ("elapsed_seconds", "action_turns", "assistant_tool_calls", "model_timeout",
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
        tool_stats = {}
        for arm, rows in sampled.items():
            types = Counter()
            for row in rows:
                types.update(row["assistant_tool_names"])
            turns = sum(row["action_turns"] for row in rows)
            tool_stats[arm] = {"episodes": len(rows), "action_turns": turns, "calls_by_type": dict(types),
                               "calls_per_action_turn": sum(types.values()) / turns if turns else None}
        stats[subset + "_tool_counts"] = tool_stats
        status_tasks = [task for task in include if all(next(
            row for row in attempts[task, arm] if row["scored"]
        ).get("native_tool_status") is not None for arm in ("base", "tuned"))]
        status_metrics = {}
        for arm in ("base", "tuned"):
            status_rows = [next(row for row in attempts[task, arm] if row["scored"])["native_tool_status"]
                           for task in status_tasks]
            errors = sum(row["error"] for row in status_rows)
            known = errors + sum(row["completed"] for row in status_rows)
            status_metrics[arm] = {"errors": errors if status_rows else None,
                                   "observed_terminal_calls": known if status_rows else None,
                                   "native_tool_error_rate": errors / known if known else None}
        stats[subset + "_native_tool_status"] = {"paired_n": len(status_tasks), **status_metrics}
    atomic_write(args.output / "summary.json", canonical_json(stats))
    atomic_write(args.output / "tasks.csv", table.getvalue().encode())
    print(canonical_json(stats).decode())


if __name__ == "__main__":
    main()
