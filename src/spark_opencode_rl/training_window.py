"""Collect independent GRPO groups inside one immutable policy window."""

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

from .traces import Episode
from .train import GROUP_SIZE


@dataclass(frozen=True)
class GroupPlan:
    seeds: tuple[int, ...]
    collect: Callable[[int, int], Episode | None]


def validate_window_config(*, stage: str, main_training: bool, groups_per_update: int,
                           rollout_concurrency: int, inference_batch_size: int,
                           inference_backend: str) -> None:
    if groups_per_update not in (1, 2, 4):
        raise ValueError("A policy window can contain one to four complete GRPO groups")
    if rollout_concurrency not in (1, 2, 4, 8, 16):
        raise ValueError("Rollout concurrency must be 1, 2, 4, 8, or 16")
    if inference_batch_size not in (1, 2, 4, 8, 16) or inference_batch_size > rollout_concurrency:
        raise ValueError("Inference batch size must fit the bounded rollout concurrency")
    if rollout_concurrency > GROUP_SIZE * groups_per_update:
        raise ValueError("Rollout concurrency exceeds the active GRPO window capacity")
    if inference_backend not in ("hf", "l40s_cached"):
        raise ValueError("Unknown inference backend")
    if groups_per_update > 1 and (stage != "train" or not main_training):
        raise ValueError("Only main training can aggregate multiple GRPO groups per update")
    if groups_per_update > 1 and (
            rollout_concurrency != GROUP_SIZE * groups_per_update
            or inference_backend != "l40s_cached" or inference_batch_size < 2):
        raise ValueError("Multi-group updates require a full native training window and cached inference")
    if stage != "train" and groups_per_update != 1:
        raise ValueError("Only main training can aggregate multiple GRPO groups per update")


def collect_window(plans: list[GroupPlan], concurrency: int) -> tuple[list[list[Episode]], bool]:
    if not 1 <= len(plans) <= 4 or not 1 <= concurrency <= len(plans) * GROUP_SIZE:
        raise ValueError("Invalid rollout window size or concurrency")
    if any(len(plan.seeds) < GROUP_SIZE or len(set(plan.seeds)) != len(plan.seeds) for plan in plans):
        raise ValueError("Each rollout group needs at least four independent seeds")
    cursors = [0] * len(plans)
    active = [0] * len(plans)
    completed: list[dict[int, Episode]] = [{} for _ in plans]
    timed_out = False
    next_group = 0
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="spark-rollout") as pool:
        pending = {}
        while True:
            while not timed_out and len(pending) < concurrency:
                eligible = next((i for i in ((next_group + j) % len(plans) for j in range(len(plans)))
                                 if cursors[i] < len(plans[i].seeds)
                                 and len(completed[i]) + active[i] < GROUP_SIZE), None)
                if eligible is None:
                    break
                i = eligible
                slot = cursors[i]
                cursors[i] += 1
                active[i] += 1
                next_group = (i + 1) % len(plans)
                pending[pool.submit(plans[i].collect, slot, plans[i].seeds[slot])] = (i, slot)
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                i, slot = pending.pop(future)
                active[i] -= 1
                try:
                    result = future.result()
                except TimeoutError:
                    timed_out = True
                    continue
                if result is not None:
                    completed[i][slot] = result
    return [[rows[i] for i in sorted(rows)] for rows in completed], timed_out
