"""Summarize matched seeds without converting unscored attempts to failures."""
import json
from math import comb
from statistics import mean, median

from kaggle_wsl_episode import VALIDATION_BASE, VALIDATION_SELECTION


def aggregate(episodes):
    scored = [row for row in episodes if row["reward"] in (0, 1)]
    passed = [row for row in scored if row["reward"] == 1]
    token_counts = [sum(call["usage"]["completion_tokens"] for call in row["calls"]) for row in scored]
    tools = [row["native_tool_events"] for row in scored]
    timeouts = sum(row.get("stop_reason") == "agent_timeout" for row in episodes)
    return {
        "attempts": len(episodes), "scored": len(scored), "passes": len(passed),
        "timeouts": timeouts,
        "other_unscored": len(episodes) - len(scored) - timeouts,
        "pass_at_1_scored": mean(row["reward"] for row in scored) if scored else None,
        "mean_tool_calls": mean(tools) if tools else None,
        "median_tool_calls": median(tools) if tools else None,
        "mean_output_tokens": mean(token_counts) if token_counts else None,
        "median_output_tokens": median(token_counts) if token_counts else None,
        "mean_wall_seconds": mean(row["elapsed_seconds"] for row in scored) if scored else None,
        "mean_output_tokens_among_passes": mean(
            sum(call["usage"]["completion_tokens"] for call in row["calls"]) for row in passed
        ) if passed else None,
        "mean_seconds_among_passes": mean(row["elapsed_seconds"] for row in passed) if passed else None,
    }


def main(output_root=VALIDATION_BASE):
    selection = json.loads(VALIDATION_SELECTION.read_bytes())
    source = output_root / "episodes.jsonl"
    episodes = [json.loads(line) for line in source.read_bytes().splitlines() if line] if source.exists() else []
    arms = ("base", "tuned")
    scored = {(row["task"], row["seed"], row["arm"]): row for row in episodes if row["reward"] in (0, 1)}
    timed_out = {(row["task"], row["seed"], row["arm"]) for row in episodes
                 if row.get("stop_reason") == "agent_timeout"}
    pairs = []
    joint_success = []
    pairs_timeout_as_fail = []
    rows = []
    full_vectors = []
    for task in selection["tasks"]:
        task_id = task["id"]
        rewards = {arm: [scored.get((task_id, seed, arm), {}).get("reward") for seed in task["seeds"]]
                   for arm in arms}
        task_pairs = [(a, b) for a, b in zip(*rewards.values(), strict=True) if a is not None and b is not None]
        pairs.extend(task_pairs)
        for seed in task["seeds"]:
            matched = [scored.get((task_id, seed, arm)) for arm in arms]
            if all(row is not None and row["reward"] == 1 for row in matched):
                joint_success.append(matched)
        for i, seed in enumerate(task["seeds"]):
            values = [0 if rewards[arm][i] is None and (task_id, seed, arm) in timed_out
                      else rewards[arm][i] for arm in arms]
            if None not in values:
                pairs_timeout_as_fail.append(values)
        complete = len(task_pairs) == 4
        if complete:
            full_vectors.append(rewards)
        rows.append({"task": task_id, "seeds": task["seeds"], "rewards": rewards,
                     "scored_pairs": len(task_pairs),
                     "pass_at_4": {arm: int(any(rewards[arm])) if complete else None for arm in arms},
                     "metrics": {arm: aggregate([row for row in episodes
                                                   if row["arm"] == arm and row["task"] == task_id])
                                 for arm in arms}})
    base_only = sum(a == 1 and b == 0 for a, b in pairs)
    tuned_only = sum(a == 0 and b == 1 for a, b in pairs)
    discordant = base_only + tuned_only
    result = {
        "precision": "FP16", "planned_pairs": 40, "scored_pairs": len(pairs),
        "fully_paired_tasks": len(full_vectors),
        "matched_pass_at_1_delta_pp": 100 * mean(b - a for a, b in pairs) if pairs else None,
        "matched_passes": {"base": sum(a for a, _ in pairs), "tuned": sum(b for _, b in pairs)},
        "matched_discordant_pairs": {"base_only": base_only, "tuned_only": tuned_only},
        "mcnemar_exact_seed_level_descriptive_p": min(1.0, 2 * sum(
            comb(discordant, i) for i in range(min(base_only, tuned_only) + 1)
        ) / 2**discordant) if pairs else None,
        "timeout_as_failure_sensitivity": {
            "matched_pairs": len(pairs_timeout_as_fail),
            "base_passes": sum(a for a, _ in pairs_timeout_as_fail),
            "tuned_passes": sum(b for _, b in pairs_timeout_as_fail),
        },
        "matched_pass_at_4": {arm: mean(int(any(r[arm])) for r in full_vectors) if full_vectors else None
                              for arm in arms},
        "joint_success_efficiency": {
            "pairs": len(joint_success),
            "arms": {arm: aggregate([pair[i] for pair in joint_success]) for i, arm in enumerate(arms)},
        },
        "metrics": {arm: aggregate([row for row in episodes if row["arm"] == arm]) for arm in arms},
        "tasks": rows,
    }
    dest = output_root / "paired-summary.json"
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
