"""Synchronous TRL integration for qualified native episodes."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

from .model import adapter_hash
from .traces import Episode, InvalidTrace, check_group, prefix_rollout

GROUP_SIZE = 4
Collector = Callable[[str, str, str, tuple[int, ...]], tuple[Episode, ...]]


def group_seeds(seed: int, group: str, *, count: int = GROUP_SIZE) -> tuple[int, ...]:
    return tuple(int.from_bytes(hashlib.sha256(f"{seed}:{group}:{i}".encode()).digest()[:8], "big")
                 for i in range(count))


def scheduled_group_seeds(stage: str, group: str, task: str, run_id: str,
                          replacement_seeds: int = 0) -> tuple[int, ...]:
    if not 0 <= replacement_seeds <= 2:
        raise ValueError("Expected zero to two bounded replacement seeds")
    key = f"{stage}:{group}:{task}"
    if replacement_seeds:
        key = f"{key}:{run_id}"
    return group_seeds(20261201, key, count=GROUP_SIZE + replacement_seeds)


def rollout_rows(
    prompts: Sequence[str], episodes: tuple[Episode, ...], group_id: str, policy: str,
    seeds: tuple[int, ...], context_limit: int,
) -> dict:
    if len(prompts) != GROUP_SIZE or len(set(prompts)) != 1:
        raise InvalidTrace("TRL batch must contain one complete task group")
    check_group(episodes, context_limit)
    for episode, seed in zip(episodes, seeds, strict=True):
        if (episode.group_id, episode.task_id, episode.policy, episode.seed) != (
            group_id, prompts[0], policy, seed,
        ):
            raise InvalidTrace("Collector result differs from scheduled episode identity")
    rows = [prefix_rollout(episode, context_limit) for episode in episodes]
    return {key: [row[key] for row in rows] for key in rows[0]}


def trainer_for_collector(
    model, tokenizer, tasks: list[str], collect: Collector, output: Path, *, max_steps: int,
    context_limit: int = 12288, seed: int = 20261201,
):
    """Return the upstream trainer. The collector owns isolation, parity, and evidence."""
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    if not tasks or len(set(tasks)) != len(tasks) or max_steps < 1 or context_limit < 2:
        raise ValueError("An explicit step budget and unique qualified tasks are required")
    if model.device.type != "cuda":
        raise ValueError("This configuration requires a qualified GPU policy")

    def rollout(prompts, trainer):
        current = trainer.state.global_step
        policy = f"{current}:{adapter_hash(model)}"
        group = f"{current}:{prompts[0]}"
        seeds = group_seeds(seed, group)
        previous_mode = model.training
        try:
            model.eval()
            episodes = collect(prompts[0], group, policy, seeds)
        finally:
            model.train(previous_mode)
        return rollout_rows(prompts, episodes, group, policy, seeds, context_limit)

    def reward_verified(verified_reward, **kwargs):
        return verified_reward

    args = GRPOConfig(
        output_dir=str(output), max_steps=max_steps, seed=seed, data_seed=seed,
        per_device_train_batch_size=1, gradient_accumulation_steps=4, num_generations=4,
        num_iterations=1, learning_rate=1e-5, optim="adamw_torch", max_grad_norm=1.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_completion_length=context_limit, loss_type="grpo", scale_rewards="group", beta=0.0,
        temperature=1.0, top_p=1.0, top_k=0, bf16=True, use_vllm=False,
        save_strategy="steps", save_steps=5, logging_steps=1, report_to="none",
        remove_unused_columns=False,
    )
    return GRPOTrainer(
        model=model, processing_class=tokenizer, args=args,
        train_dataset=Dataset.from_dict({"prompt": tasks}), reward_funcs=reward_verified,
        rollout_func=rollout,
    )
