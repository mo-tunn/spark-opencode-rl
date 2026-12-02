from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def paired_summary(
    task_ids: Sequence[str],
    base: Mapping[str, int | None],
    tuned: Mapping[str, int | None],
    *,
    seed: int,
    replicates: int = 10_000,
) -> dict:
    expected = set(task_ids)
    if not task_ids or len(expected) != len(task_ids):
        raise ValueError("Expected unique, frozen task IDs")
    if (base.keys() | tuned.keys()) - expected or replicates < 1_000:
        raise ValueError("Unexpected task IDs or too few bootstrap replicates")
    outcomes = [(base.get(task), tuned.get(task)) for task in task_ids]
    if any(value not in (0, 1, None) for outcome in outcomes for value in outcome):
        raise ValueError("Outcomes must be binary or absent")
    pairs = [(a, b) for a, b in outcomes if a is not None and b is not None]
    missing = [task for task, (a, b) in zip(task_ids, outcomes, strict=True) if a is None or b is None]
    n = len(pairs)
    summary = {"intended_n": len(task_ids), "paired_n": n, "missing": missing,
               "coverage_fraction": n / len(task_ids),
               "scored_per_arm": {"base": sum(a is not None for a, _ in outcomes),
                                  "tuned": sum(b is not None for _, b in outcomes)}}
    if not pairs:
        return summary | {"base_success": None, "tuned_success": None, "delta_pp": None,
                          "ci95_pp": None, "mcnemar_p": None}
    differences = [b - a for a, b in pairs]
    base_only = differences.count(-1)
    tuned_only = differences.count(1)
    both_pass = pairs.count((1, 1))
    discordant = base_only + tuned_only
    p_value = min(1.0, 2 * sum(math.comb(discordant, k) for k in
                             range(min(base_only, tuned_only) + 1)) / 2**discordant)
    rng = random.Random(seed)
    bootstrap = sorted(100 * sum(rng.choices(differences, k=n)) / n for _ in range(replicates))
    return summary | {
        "base_success": both_pass + base_only, "tuned_success": both_pass + tuned_only,
        "base_pass_at_1": (both_pass + base_only) / n, "tuned_pass_at_1": (both_pass + tuned_only) / n,
        "delta_pp": 100 * sum(differences) / n,
        "ci95_pp": [bootstrap[math.floor(.025 * (replicates - 1))],
                    bootstrap[math.ceil(.975 * (replicates - 1))]],
        "mcnemar_p": p_value, "both_pass": both_pass, "both_fail": pairs.count((0, 0)),
        "base_only": base_only, "tuned_only": tuned_only,
        "bootstrap_seed": seed, "bootstrap_replicates": replicates,
        "missing_as_failure_sensitivity": {
            "intended_n": len(task_ids), "base_success": sum(a == 1 for a, _ in outcomes),
            "tuned_success": sum(b == 1 for _, b in outcomes),
            "delta_pp": 100 * sum((b == 1) - (a == 1) for a, b in outcomes) / len(task_ids),
        },
    }
