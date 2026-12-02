"""Reconcile sealed capture records, evaluator rewards and group advantages."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.episode_metrics import assistant_tool_counts
from spark_opencode_rl.traces import Episode, PromptFork, Turn, check_group, prefix_rollout


def json_lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def replay_episode(run: Path, row: dict) -> tuple[Episode, dict]:
    episode_id = row["episode_id"]
    trace = run / "traces" / f"{episode_id}.json.gz"
    with gzip.open(trace, "rb") as stream:
        capture = json.load(stream)
    if capture["reward"] != row["reward"] or capture["capture_level"] != "tokens":
        raise ValueError(f"Trace reward or capture level differs for {episode_id}")
    reply_map = {}
    for call in capture["engine_calls"]:
        sample = call["sample"]
        signature = (tuple(sample["prompt_ids"]), tuple(sample["output_ids"]), tuple(sample["logprobs"]))
        reply_map.setdefault(signature, []).append(call)
    actions = []
    for turn in capture["turns"]:
        if turn["role"] != "agent" or turn["discarded"]:
            continue
        signature = (tuple(turn["prompt_token_ids"]), tuple(turn["completion_token_ids"]),
                     tuple(turn["per_token_logps"]))
        matches = reply_map.pop(signature)
        if len(matches) != 1 or matches[0]["policy"] != row["policy"] or not turn["trainable"]:
            raise ValueError(f"Engine identity or token provenance differs for {episode_id}")
        actions.append(Turn(matches[0]["engine_call_id"], row["policy"], "action", *signature,
                            tuple(turn["loss_mask"])))
    ep = Episode(episode_id, row["group_id"], row["task_id"], row.get("start_hash") or "smoke",
                 row["policy"], row["seed"], row["reward"], tuple(actions))
    if len(ep.action_turns(12288)) != row["action_turns"]:
        raise ValueError(f"Recorded action turn count differs for {episode_id}")
    try:
        prefix_rollout(ep, 12288)
        fork = False
    except PromptFork:
        fork = True
    parity = row.get("parity", [])
    if parity and len(parity) != len(actions):
        raise ValueError(f"Incomplete recorded teacher-forced parity for {episode_id}")
    if any(item["mae"] > .03 or item["max_error"] > .22 for item in parity):
        raise ValueError(f"Scored trajectory exceeds fixed parity gate for {episode_id}")
    verifier = run / "verifier" / f"{episode_id}.json"
    if verifier.is_file() and json.loads(verifier.read_bytes())["reward"] != row["reward"]:
        raise ValueError(f"Independent verifier reward differs for {episode_id}")
    tool_counts = assistant_tool_counts(capture)
    return ep, {
        "episode_id": episode_id, "group_id": row["group_id"], "task_id": row["task_id"],
        "policy": row["policy"], "reward": row["reward"], "seed": row["seed"],
        "action_turns": len(actions), "masked_action_tokens": sum(sum(t.loss_mask) for t in actions),
        "context_tokens_max": max(len(t.prompt) + len(t.completion) for t in actions),
        "trace_sha256": hash_file(trace), "prefix_fork": fork, "parity_turns": len(parity),
        "mae_max": max((item["mae"] for item in parity), default=None),
        "token_logprob_abs_error_max": max((item["max_error"] for item in parity), default=None),
        "verifier_sha256": hash_file(verifier) if verifier.is_file() else None,
        "assistant_tool_calls": sum(tool_counts.values()), "assistant_tool_names": tool_counts,
    }


def audit_run(run: Path) -> dict:
    verify_checksums(run)
    latest = json.loads((run / "launch.json").read_bytes())
    scored = []
    rejected = []
    for row in json_lines(run / "episodes.jsonl"):
        if row["scored"]:
            scored.append(replay_episode(run, row))
        else:
            rejected.append({"episode_id": row["episode_id"], "attempt": row["attempt"],
                             "reason": row.get("failure")})
    replayed = []
    for row in json_lines(run / "groups.jsonl"):
        if "rewards" not in row:
            continue
        episodes = tuple(ep for ep, _ in scored if ep.group_id == row["group_id"])
        check_group(episodes, 12288)
        rewards = [ep.reward for ep in episodes]
        if row["rewards"] != rewards:
            raise ValueError(f"Group reward differs for {row['group_id']}")
        mean = statistics.mean(rewards)
        sample_std = statistics.stdev(rewards)
        advantages = [(reward - mean) / (sample_std + 1e-4) for reward in rewards]
        if not all(math.isclose(a, b, abs_tol=1e-6)
                   for a, b in zip(advantages, row["advantages"], strict=True)):
            raise ValueError(f"Group advantages differ for {row['group_id']}")
        replayed.append({"group_id": row["group_id"], "task_id": episodes[0].task_id,
                         "rewards": rewards, "replayed_advantages": advantages,
                         "reward_sample_std": sample_std})
    return {"run_id": latest["run_id"], "reconciled_groups": replayed,
            "scored": [audit for _, audit in scored], "rejected": rejected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("reports/modal/trace_audit.json"))
    args = parser.parse_args()
    report = {"schema_version": 1, "runs": [audit_run(run) for run in args.runs]}
    atomic_write(args.output, canonical_json(report))


if __name__ == "__main__":
    main()
