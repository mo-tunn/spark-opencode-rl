"""Compare OpenCode behavior from completed FP16 validation receipts."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/step19-interim-eval/colab-fp16"
ARMS = ("base", "tuned")


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def measure(row):
    directory = RUN / row["folder"]
    tools = [event["part"] for event in jsonl(directory / "opencode.jsonl")
             if event["type"] == "tool_use"]
    inference = jsonl(directory / "inference.jsonl")
    if len(tools) != row["native_tool_events"]:
        raise ValueError(f"Tool event count differs from the receipt for {directory.name}")
    if row["reward"] is not None and len(inference) != len(row["calls"]):
        raise ValueError(f"Incomplete inference trace for {directory.name}")
    # Exclude descriptive arguments. Same commands or inputs can be repeated intentionally.
    signatures = [(tool["tool"], json.dumps({k: v for k, v in tool["state"].get("input", {}).items()
                                            if k != "description"}, sort_keys=True)) for tool in tools]
    seen = set()
    repeats = 0
    errors = Counter()
    command_failures = 0
    for key, tool in zip(signatures, tools, strict=True):
        repeats += key in seen
        seen.add(key)
        state = tool["state"]
        if state["status"] == "error":
            errors[tool["tool"]] += 1
        if tool["tool"] == "bash" and state.get("metadata", {}).get("exit") not in (None, 0):
            command_failures += 1
    output_tokens = sum(len(call["sample"]["output_ids"]) for call in inference)
    return {
        "task": row["task"], "seed": row["seed"], "arm": row["arm"], "reward": row["reward"],
        "folder": row["folder"], "wall_seconds": row["elapsed_seconds"],
        "tokens": output_tokens, "model_calls": len(inference), "tool_calls": len(tools),
        "tool_error_events": sum(errors.values()), "errors_by_tool": dict(errors),
        "tool_types": dict(Counter(t["tool"] for t in tools)),
        "nonzero_bash_exits": command_failures, "same_tool_input_repeats": repeats,
        "generation_seconds": sum(call["elapsed_seconds"] for call in inference),
        "prompt_tokens": sum(len(call["sample"]["prompt_ids"]) for call in inference),
    }


def combine(rows):
    totals = {key: sum(row[key] for row in rows) for key in (
        "tool_calls", "tool_error_events", "nonzero_bash_exits", "same_tool_input_repeats",
        "tokens", "model_calls", "prompt_tokens", "generation_seconds", "wall_seconds")}
    types, errors = Counter(), Counter()
    for row in rows:
        types.update(row["tool_types"])
        errors.update(row["errors_by_tool"])
    return {"episodes": len(rows), "totals": totals, "tool_types": dict(types), "errors_by_tool": dict(errors),
            "median_episode_tokens": median(row["tokens"] for row in rows),
            "mean_episode_tokens": mean(row["tokens"] for row in rows),
            "mean_wall_seconds": mean(row["wall_seconds"] for row in rows)}


def paired(rows):
    return {arm: combine([pair[arm] for pair in rows]) for arm in ARMS}


def main():
    source = jsonl(RUN / "episodes.jsonl")
    measured = [measure(row) for row in source if row.get("folder")]
    scored = [row for row in measured if row["reward"] in (0, 1)]
    by_seed = {}
    for row in scored:
        group = by_seed.setdefault((row["task"], row["seed"]), {})
        if row["arm"] in group:
            raise ValueError("Duplicate scored arm and seed")
        group[row["arm"]] = row
    matches = [pair for pair in by_seed.values() if set(pair) == set(ARMS)]
    both_pass = [pair for pair in matches if all(pair[arm]["reward"] == 1 for arm in ARMS)]
    result = {
        "attempts_with_native_trace": len(measured), "all_attempts": len(source),
        "all_attempts_descriptive": {arm: combine([r for r in measured if r["arm"] == arm]) for arm in ARMS},
        "common_scored": paired(matches), "both_pass": paired(both_pass),
        "both_pass_lower_tokens": sum(pair["tuned"]["tokens"] < pair["base"]["tokens"] for pair in both_pass),
        "both_pass_higher_tokens": sum(pair["tuned"]["tokens"] > pair["base"]["tokens"] for pair in both_pass),
        "both_pass_token_pairs": [{"task": pair["base"]["task"], "seed": pair["base"]["seed"],
                                   **{arm: pair[arm]["tokens"] for arm in ARMS}} for pair in both_pass],
        "episodes": measured,
    }
    (RUN / "opencode-adaptation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
