"""Train-split-only DAPO-inspired sampling over recent group outcomes."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict, deque
from pathlib import Path


class AdaptiveTaskSampler:
    """Prefer tasks that have recently produced mixed rewards, without exclusion."""

    def __init__(self, task_ids: list[str], *, seed: int, window_groups: int = 8,
                 minimum_weight: float = 0.15):
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError("Adaptive sampler requires unique qualified training task IDs")
        if not 2 <= window_groups <= 64 or not 0 < minimum_weight <= 1:
            raise ValueError("Invalid adaptive sampling bounds")
        self.task_ids = tuple(task_ids)
        self.seed = int(seed)
        self.window_groups = window_groups
        self.minimum_weight = minimum_weight
        self.groups: dict[str, deque[bool]] = defaultdict(lambda: deque(maxlen=window_groups))
        self.history_digest = hashlib.sha256(b"").hexdigest()

    def load_episodes(self, paths: list[Path]) -> dict:
        records: dict[tuple[str, str], list[float]] = defaultdict(list)
        digest = hashlib.sha256()
        task_set = set(self.task_ids)
        for path in paths:
            raw = path.read_bytes()
            digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(raw).digest())
            for line in raw.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if (row.get("split") != "train" or row.get("task_id") not in task_set
                        or row.get("scored") is not True or row.get("reward") not in (0, 1, 0.0, 1.0)):
                    continue
                group_id = row.get("group_id")
                if isinstance(group_id, str) and group_id:
                    records[(row["task_id"], f"{path.parent.name}:{group_id}")].append(float(row["reward"]))
        # Preserve caller-provided run and append order so the bounded windows
        # represent recent outcomes rather than lexicographic group IDs.
        for (task_id, _group_id), rewards in records.items():
            if len(rewards) == 4:
                self.groups[task_id].append(len(set(rewards)) > 1)
        self.history_digest = digest.hexdigest()
        return {"source_files": len(paths), "eligible_complete_groups": sum(map(len, self.groups.values())),
                "history_sha256": self.history_digest, "allowed_split": "train"}

    def weights(self) -> dict[str, float]:
        result = {}
        for task_id in self.task_ids:
            outcomes = self.groups.get(task_id, ())
            tied_fraction = (1.0 - sum(outcomes) / len(outcomes)) if outcomes else 0.0
            result[task_id] = 1.0 - tied_fraction * (1.0 - self.minimum_weight)
        return result

    def choose(self, group_id: str, *, exclude: set[str] | None = None) -> tuple[str, dict]:
        excluded = set(exclude or ())
        if excluded - set(self.task_ids):
            raise ValueError("Excluded task is outside the qualified training split")
        eligible = [task_id for task_id in self.task_ids if task_id not in excluded]
        if not eligible:
            raise ValueError("No eligible task remains for this update window")
        all_weights = self.weights()
        weights = {task_id: all_weights[task_id] for task_id in eligible}
        total = sum(weights.values())
        probabilities = {task: weight / total for task, weight in weights.items()}
        exclusion_digest = hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest()
        seed_bytes = hashlib.sha256(
            f"{self.seed}:{group_id}:{self.history_digest}:{exclusion_digest}".encode()
        ).digest()[:8]
        decision_seed = int.from_bytes(seed_bytes, "big")
        rng = random.Random(decision_seed)
        draw = rng.random() * total
        selected = eligible[-1]
        for task_id in eligible:
            draw -= weights[task_id]
            if draw < 0:
                selected = task_id
                break
        return selected, {"group_id": group_id, "task_id": selected,
                          "decision_seed": decision_seed,
                          "probability": probabilities[selected],
                          "task_count": len(self.task_ids),
                          "eligible_task_count": len(eligible),
                          "excluded_task_ids": sorted(excluded),
                          "history_sha256": self.history_digest,
                          "sampling_policy": "recent_group_mixed_reward_weight",
                          "allowed_split": "train"}

    def observe(self, task_id: str, rewards: list[float]) -> None:
        if task_id not in self.task_ids or len(rewards) != 4 or any(r not in (0, 1, 0.0, 1.0) for r in rewards):
            raise ValueError("Only complete four-episode training groups update sampler history")
        self.groups[task_id].append(len(set(rewards)) > 1)
