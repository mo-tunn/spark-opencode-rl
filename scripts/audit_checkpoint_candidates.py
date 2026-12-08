"""Audit saved training checkpoints and existing validation without model inference."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import comb, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import median
import json
import re

import torch
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MILESTONES = (3, 9, 16, 19, 27, 31, 41, 44, 49, 64)


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def checkpoint_paths():
    checkpoints = defaultdict(list)
    for path in ARTIFACTS.glob("train-*/**/checkpoints/*/manifest.json"):
        if re.fullmatch(r"\d{5}-\d{5}", path.parent.name):
            manifest = json.loads(path.read_bytes())
            checkpoints[manifest["optimizer_step"]].append((path.parent, manifest))
    if set(checkpoints) != set(range(1, 65)):
        raise ValueError("Expected all 64 checkpoints")
    for step, copies in sorted(checkpoints.items()):
        if len({manifest["policy"] for _, manifest in copies}) != 1:
            raise ValueError(f"Ambiguous policy at step {step}")
        yield min(copies, key=lambda item: len(str(item[0])))


def adapter(path, expected_hash):
    tensors = load_file(path / "adapter/adapter_model.safetensors")
    config = json.loads((path / "adapter/adapter_config.json").read_bytes())
    if config["r"] != 16 or config["lora_alpha"] != 32 or config["use_dora"] or config["use_rslora"]:
        raise ValueError(f"Unexpected adapter parameterization: {path}")
    digest = sha256()
    for name, tensor in sorted(tensors.items()):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite tensor in {path}: {name}")
        digest.update(name.encode() + b"\0" + str((tuple(tensor.shape), tensor.dtype)).encode() + b"\0")
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Adapter content hash differs: {path}")
    factors = {name: (2 * a.double(), tensors[name.replace(".lora_A.", ".lora_B.")].double())
               for name, a in tensors.items() if ".lora_A." in name}
    if len(tensors) != 2 * len(factors) or len(factors) != 168:
        raise ValueError(f"Incomplete LoRA factors: {path}")
    return factors


def inner(left, right):
    # <B1 A1, B2 A2>_F = sum((B1^T B2) * (A1 A2^T)).
    return sum(((b.T @ right[name][1]) * (a @ right[name][0].T)).sum().item()
               for name, (a, b) in left.items())


def distance(left_norm, right_norm, cross):
    return sqrt(max(0, left_norm + right_norm - 2 * cross))


def training_audit():
    early_tokens = Counter()
    for row in jsonl(ROOT / "reports/step-9-training-audit/episodes-through-step-9.jsonl"):
        if row["optimizer_step_using_episode"] is not None:
            early_tokens[row["optimizer_step_using_episode"]] += row["loss_tokens_used"]
    reference19, reference64 = [adapter(path, manifest["adapter_sha256"])
                                for path, manifest in checkpoint_paths() if manifest["optimizer_step"] in (19, 64)]
    norm19 = inner(reference19, reference19)
    norm64 = inner(reference64, reference64)
    previous = None
    previous_norm = 0
    previous_policy = None
    updates, runs = [], {}
    task_tokens = Counter()
    for path, manifest in checkpoint_paths():
        step = manifest["optimizer_step"]
        run = path.parent.parent
        if run not in runs:
            runtime = json.loads((run / "manifest.json").read_bytes())
            included = {row["episode_id"] for row in jsonl(run / "trace_topology.jsonl")}
            runs[run] = (runtime, jsonl(run / "optimizer_steps.jsonl"),
                         jsonl(run / "episodes.jsonl"), jsonl(run / "groups.jsonl"), included)
        runtime, optimizer, episodes, _, included = runs[run]
        [update] = [row for row in optimizer if row["optimizer_step"] == step and row["updated"]]
        group_eps = [row for row in episodes if row["group_id"] == update["group_id"] and row["scored"]
                     and row["episode_id"] in included]
        [task] = set(row["task_id"] for row in group_eps)
        if (len(group_eps) != 4 or len({row["seed"] for row in group_eps}) != 4
                or sorted(row["reward"] for row in group_eps) != sorted(update["rewards"])
                or len(set(update["rewards"])) != 2
                or {row["policy"] for row in group_eps} != {update["policy_version"]}
                or update["adapter_sha256_after"] != manifest["adapter_sha256"]
                or (previous_policy is not None and update["policy_version"] != previous_policy)):
            raise ValueError(f"Invalid update lineage or group at step {step}")
        tokens = update.get("effective_loss_tokens")
        if tokens is None and step <= 9:
            tokens = early_tokens[step]
        if tokens is None:
            tokens = sum(sum(turn["n"] for turn in row["parity"]) for row in group_eps)
        if tokens <= 0:
            raise ValueError(f"Missing effective tokens at step {step}")
        if not all(isfinite(update[k]) for k in ("gradient_norm", "loss", "learning_rate")):
            raise ValueError(f"Nonfinite optimizer metrics at step {step}")
        task_tokens[task] += tokens
        weights = adapter(path, manifest["adapter_sha256"])
        norm = inner(weights, weights)
        if norm <= 0:
            raise ValueError(f"Zero effective weight at step {step}")
        cross19 = inner(weights, reference19)
        cross64 = inner(weights, reference64)
        updates.append({
            "step": step, "checkpoint": path.relative_to(ROOT).as_posix(), "run": runtime["run_id"],
            "policy": manifest["policy"], "group": update["group_id"], "task": task,
            "rewards": update["rewards"], "effective_tokens": tokens, "cumulative_tokens": sum(task_tokens.values()),
            "cumulative_tasks": len(task_tokens), "task_token_effective_count": sum(task_tokens.values())**2 /
            sum(n**2 for n in task_tokens.values()), "gradient_norm": update["gradient_norm"], "loss": update["loss"],
            "learning_rate": update["learning_rate"], "clip_fraction": update["trl_row_mean_metrics"].get("clip_ratio/region_mean"),
            "context": runtime["max_context_tokens"], "output_per_call": runtime["max_completion_tokens"],
            "timeout_seconds": group_eps[0].get("max_agent_seconds"), "delta_frobenius": sqrt(norm),
            "distance_to_previous": distance(norm, previous_norm, inner(weights, previous) if previous else 0),
            "distance_to_19": distance(norm, norm19, cross19), "cosine_to_19": cross19 / sqrt(norm * norm19),
            "distance_to_64": distance(norm, norm64, cross64),
        })
        previous, previous_norm, previous_policy = weights, norm, manifest["policy"]

    phases = []
    start = 1
    for end in MILESTONES:
        block = updates[start - 1:end]
        phases.append({
            "first_step": start, "last_step": end, "effective_tokens": sum(r["effective_tokens"] for r in block),
            "distinct_update_tasks": len({r["task"] for r in block}),
            "median_gradient_norm": median(r["gradient_norm"] for r in block),
            "impacted_episode_passes": sum(sum(r["rewards"]) for r in block),
        })
        start = end + 1
    repeated = defaultdict(list)
    for runtime, _, episodes, groups, _ in runs.values():
        scored = defaultdict(list)
        for row in episodes:
            if row["scored"] and row["reward"] in (0, 1):
                scored[row["group_id"]].append(row)
        for group in groups:
            group_id = group.get("group_id", group.get("group"))
            eps = scored[group_id]
            if len(eps) != 4 or len({row["seed"] for row in eps}) != 4 or "rewards" not in group:
                continue
            first = eps[0]
            settings = ("max_context_tokens", "opencode_context_tokens", "max_completion_tokens",
                        "max_episode_tokens", "action_limit", "attention_backend", "inference_backend",
                        "inference_max_batch_size", "enable_thinking", "reasoning_effort", "disable_title")
            key = (first["task_id"], first["start_hash"], first["max_agent_seconds"],
                   *(runtime.get(setting) for setting in settings))
            repeated[key].append({"policy_step": int(first["policy"].split(":")[0]),
                                  "passes": sum(row["reward"] for row in eps), "group": group_id})
    repeats = [{"task": key[0], "groups": sorted(rows, key=lambda r: r["policy_step"])}
               for key, rows in repeated.items() if len({r["policy_step"] for r in rows}) > 1]
    run_counts = []
    for runtime, _, episodes, groups, _ in runs.values():
        outcomes = Counter("mixed_update" if row.get("updated") else
                           ("all_pass" if all(row["rewards"]) else "all_fail") if "rewards" in row
                           else row.get("status", "unknown") for row in groups)
        run_counts.append({"run": runtime["run_id"], "group_outcomes": dict(outcomes),
                           "scored_episodes": sum(row["scored"] for row in episodes), "attempts": len(episodes)})
    return updates, phases, repeats, run_counts


def valid_slots(step):
    path = ARTIFACTS / f"step{step}-interim-eval/colab-fp16/episodes.jsonl"
    output = defaultdict(dict)
    for row in jsonl(path):
        if row["reward"] in (0, 1) or row["stop_reason"] == "agent_timeout":
            key = row["task"], row["seed"]
            if row["arm"] in output[key]:
                raise ValueError(f"Duplicate outcome in Step {step}: {key}")
            output[key][row["arm"]] = row["reward"]
    return {key: pair for key, pair in output.items() if set(pair) == {"base", "tuned"}}


def paired_stats(pairs):
    task_deltas = defaultdict(list)
    for task, before, after in pairs:
        task_deltas[task].append(after - before)
    wins = sum(after > before for _, before, after in pairs)
    losses = sum(after < before for _, before, after in pairs)
    discordant = wins + losses
    clusters = [(sum(deltas), len(deltas)) for deltas in task_deltas.values()]
    random = Random(64)
    bootstrap = []
    for _ in range(30000):
        draw = random.choices(clusters, k=len(clusters))
        bootstrap.append(100 * sum(diff for diff, _ in draw) / sum(n for _, n in draw))
    bootstrap.sort()
    nonzero = [diff for diff, _ in clusters if diff]
    observed = abs(sum(nonzero))
    permuted = [abs(sum(diff * sign for diff, sign in zip(nonzero, signs, strict=True)))
                for signs in product((-1, 1), repeat=len(nonzero))]
    return {"pairs": len(pairs), "tasks": len(clusters), "before_passes": sum(b for _, b, _ in pairs),
            "after_passes": sum(a for _, _, a in pairs), "wins": wins, "losses": losses,
            "delta_pp": 100 * (wins - losses) / len(pairs),
            "task_cluster_bootstrap_95_pp": [bootstrap[750], bootstrap[29249]],
            "exact_task_sign_flip_p": sum(x >= observed for x in permuted) / len(permuted),
            "mcnemar_seed_level_descriptive_p": min(1, 2 * sum(comb(discordant, k)
                                                               for k in range(min(wins, losses) + 1)) / 2**discordant)}


def validation_audit():
    old, new = valid_slots(19), valid_slots(64)
    common = sorted(old.keys() & new.keys())
    results = {}
    for name, timeout_as_failure in (("scored_only", False), ("timeout_as_failure", True)):
        metrics = results[name] = {}
        for step, rows in ((19, old), (64, new)):
            metrics[str(step)] = paired_stats([(task, q["base"] or 0, q["tuned"] or 0)
                                              for (task, seed), q in rows.items()
                                              if timeout_as_failure or None not in q.values()])
        keys = [key for key in common if timeout_as_failure
                or (None not in old[key].values() and None not in new[key].values())]
        for arm in ("base", "tuned"):
            metrics[f"common_{arm}_step19_to_step64"] = paired_stats(
                [(key[0], old[key][arm] or 0, new[key][arm] or 0) for key in keys])
        for step, rows in ((19, old), (64, new)):
            metrics[f"common_step{step}_vs_base"] = paired_stats(
                [(key[0], rows[key]["base"] or 0, rows[key]["tuned"] or 0) for key in keys])
    return results


if __name__ == "__main__":
    torch.set_num_threads(2)
    updates, phases, repeats, run_counts = training_audit()
    result = {"checkpoints": updates, "phases": phases, "comparable_repeated_training_tasks": repeats,
              "run_counts": run_counts, "existing_validation": validation_audit(),
              "validation_source_sha256": {
                  step: sha256((ARTIFACTS / f"step{step}-interim-eval/colab-fp16/episodes.jsonl").read_bytes()).hexdigest()
                  for step in (19, 64)},
              "task_cluster_bootstrap": {"replicates": 30000, "seed": 64}}
    dest = ARTIFACTS / "checkpoint-selection-audit.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {dest} for {len(updates)} checkpoints. No model inference was run.")
