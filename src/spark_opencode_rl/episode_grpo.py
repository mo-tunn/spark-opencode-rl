"""Adapt independent native prompt paths to TRL's upstream GRPO loss."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .model import adapter_hash
from .traces import Episode, Turn, check_group


@dataclass(frozen=True)
class LossRow:
    episode_id: str
    turn: Turn
    advantage: float
    scale: float


def action_rows(episodes: tuple[Episode, ...], advantages: tuple[float, ...],
                context_limit: int) -> Iterator[LossRow]:
    """Each episode carries 1/G total weight regardless of its number of paths."""
    check_group(episodes, context_limit)
    for ep, advantage in zip(episodes, advantages, strict=True):
        if not math.isfinite(advantage):
            raise ValueError("Nonfinite episode advantage")
        actions = ep.action_turns(context_limit)
        counts = [sum(turn.loss_mask[len(turn.prompt):]) for turn in actions]
        total = sum(counts)
        for turn, count in zip(actions, counts, strict=True):
            yield LossRow(ep.episode_id, turn, advantage, count / (len(episodes) * total))


class EpisodeGRPO:
    def __init__(self, model, tokenizer, task_ids: list[str], output: Path, *,
                 context_limit: int = 12288, cpu_fixture: bool = False):
        import torch
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer

        self.torch = torch
        self.model = model
        self.context_limit = context_limit
        if not task_ids:
            raise ValueError("At least one task is required")
        if model.device.type != "cuda" and not cpu_fixture:
            raise ValueError("GPU is required for native online training")
        args = GRPOConfig(
            output_dir=str(output), per_device_train_batch_size=1,
            gradient_accumulation_steps=4, num_generations=4, num_iterations=1,
            loss_type="grpo", scale_rewards="group", learning_rate=1e-5, beta=0.0,
            temperature=1.0, top_p=1.0, top_k=0, importance_sampling_level="token",
            bf16=not cpu_fixture, use_cpu=cpu_fixture, use_vllm=False, report_to="none",
            gradient_checkpointing=False, remove_unused_columns=False,
        )
        self.trainer = GRPOTrainer(model=model, args=args, processing_class=tokenizer,
                                  train_dataset=Dataset.from_dict({"prompt": task_ids}),
                                  reward_funcs=lambda completions, **kw: [0.] * len(completions))
        if self.trainer.accelerator.num_processes != 1:
            raise ValueError("Episode-normalized integration requires one process")
        # Each call below produces one upstream row mean. Weighting and gradient
        # accumulation are explicit across all rows in the same complete group.
        self.trainer.current_gradient_accumulation_steps = 1
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.trainable, lr=1e-5)
        self.step = 0
        if not cpu_fixture:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def replay_loss_logprobs(self, sample) -> tuple[float, ...]:
        """Recompute a captured turn using the same scorer as the GRPO objective."""
        torch = self.torch
        ids = torch.tensor([sample.prompt_ids + sample.output_ids], device=self.model.device)
        was_training = self.model.training
        self.model.train()
        try:
            with torch.no_grad():
                scores, _, _ = self.trainer._get_per_token_logps_and_entropies(
                    self.model, ids, torch.ones_like(ids), len(sample.output_ids), compute_entropy=True,
                    compute_aux_loss=self.trainer.aux_loss_enabled,
                )
            return tuple(scores[0].float().tolist())
        finally:
            self.model.train(was_training)

    def advantages(self, episodes: tuple[Episode, ...]) -> tuple[float, ...]:
        from trl.trainer.utils import nanstd

        check_group(episodes, self.context_limit)
        # Exact synchronous GRPO group formula. The async trainer has a
        # different population standard deviation and needs Transformers v5.
        rewards = self.torch.tensor([ep.reward for ep in episodes], dtype=self.torch.float32)
        adv = (rewards - rewards.nanmean()) / (nanstd(rewards) + 1e-4)
        return tuple(adv.tolist())

    def update(self, episodes: tuple[Episode, ...]) -> dict:
        torch = self.torch
        adv = self.advantages(episodes)
        before = adapter_hash(self.model)
        processed_action_tokens = sum(
            sum(turn.loss_mask[len(turn.prompt):])
            for episode in episodes for turn in episode.action_turns(self.context_limit))
        effective_tokens = sum(
            sum(turn.loss_mask[len(turn.prompt):])
            for episode, advantage in zip(episodes, adv, strict=True) if advantage != 0
            for turn in episode.action_turns(self.context_limit))
        record = {"rewards": [ep.reward for ep in episodes], "advantages": adv,
                  "group_id": episodes[0].group_id, "policy_version": episodes[0].policy,
                  "adapter_sha256_before": before, "optimizer_step": self.step,
                  "processed_action_tokens": processed_action_tokens,
                  "effective_loss_tokens": effective_tokens,
                  "zero_advantage_group": not any(adv)}
        if not any(adv):
            return record | {"updated": False, "skip": "tied_rewards"}
        self.model.train()
        losses = []
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for row in action_rows(episodes, adv, self.context_limit):
                t = row.turn
                tensor = lambda values, dtype: torch.tensor([values], dtype=dtype, device=self.model.device)
                prompt = tensor(t.prompt, torch.long)
                completion = tensor(t.completion, torch.long)
                batch = {
                    "prompt_ids": prompt, "prompt_mask": torch.ones_like(prompt),
                    "completion_ids": completion, "completion_mask": torch.ones_like(completion),
                    "tool_mask": tensor(t.loss_mask[len(t.prompt):], torch.long),
                    "advantages": torch.tensor([row.advantage], dtype=torch.float32, device=self.model.device),
                    "old_per_token_logps": tensor(t.behavior_logprobs, torch.float32),
                }
                loss = self.trainer.compute_loss(self.model, batch) * row.scale
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite TRL policy loss")
                loss.backward()
                losses.append(loss.detach().item())
            norm = float(torch.nn.utils.clip_grad_norm_(self.trainable, 1.0, error_if_nonfinite=True))
            if norm <= 0:
                raise ValueError("Mixed rewards produced a zero adapter gradient")
            if any(param.grad is not None for param in self.model.parameters() if not param.requires_grad):
                raise ValueError("Frozen base parameter received a gradient")
            self.optimizer.step()
            self.step += 1
            after = adapter_hash(self.model)
            if before == after:
                raise ValueError("Optimizer did not change adapter weights")
            metrics = self.trainer._metrics["train"]
            means = {key: math.fsum(values) / len(values) for key, values in metrics.items()
                     if values and all(math.isfinite(value) for value in values)}
            metrics.clear()
            return record | {"updated": True, "optimizer_step": self.step,
                             "gradient_norm": norm, "loss": math.fsum(losses),
                             "adapter_sha256_after": after, "training_rows": len(losses),
                             "learning_rate": self.optimizer.param_groups[0]["lr"],
                             "trl_row_mean_metrics": means}
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval()
