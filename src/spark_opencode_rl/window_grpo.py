"""Accumulate upstream TRL GRPO losses across complete groups on one policy."""

import math

from .episode_grpo import EpisodeGRPO, action_rows
from .model import adapter_hash
from .traces import Episode, InvalidTrace


class WindowGRPO(EpisodeGRPO):
    def update_window(self, complete: list[tuple[Episode, ...]], window_groups: list[str]) -> dict:
        if not window_groups or len(window_groups) > 4 or len(set(window_groups)) != len(window_groups):
            raise ValueError("A training window must contain one to four unique scheduled groups")
        torch = self.torch
        before = adapter_hash(self.model)
        version = f"{self.step}:{before}"
        mixed = []
        stats = {}
        completed_ids = set()
        for group in complete:
            advantages = self.advantages(group)
            group_id = group[0].group_id
            if group[0].policy != version or group_id not in window_groups or group_id in completed_ids:
                raise InvalidTrace("Training window mixes policies or repeats a group")
            completed_ids.add(group_id)
            rows = list(action_rows(group, advantages, self.context_limit))
            tokens = sum(sum(row.turn.loss_mask[len(row.turn.prompt):]) for row in rows)
            stats[group_id] = {"group_id": group_id, "task_id": group[0].task_id,
                               "episode_ids": [ep.episode_id for ep in group],
                               "rewards": [ep.reward for ep in group], "advantages": advantages,
                               "training_rows": len(rows), "processed_action_tokens": tokens,
                               "effective_loss_tokens": tokens if any(advantages) else 0,
                               "zero_advantage_group": not any(advantages)}
            if any(advantages):
                mixed.append(group_id)
        result = {"group_id": window_groups[-1], "window_groups": window_groups,
                  "complete_group_ids": [group[0].group_id for group in complete],
                  "policy_version": version, "adapter_sha256_before": before,
                  "optimizer_step": self.step, "updated": False, "group_stats": stats,
                  "contributing_groups": mixed,
                  "effective_loss_tokens": sum(row["effective_loss_tokens"] for row in stats.values())}
        if not mixed:
            return result

        self.model.train()
        losses = []
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for group in complete:
                group_id = group[0].group_id
                if group_id not in mixed:
                    continue
                group_stats = stats[group_id]
                for row in action_rows(group, group_stats["advantages"], self.context_limit):
                    turn = row.turn
                    tensor = lambda values, dtype: torch.tensor([values], dtype=dtype, device=self.model.device)
                    prompt, completion = tensor(turn.prompt, torch.long), tensor(turn.completion, torch.long)
                    batch = {
                        "prompt_ids": prompt, "prompt_mask": torch.ones_like(prompt),
                        "completion_ids": completion, "completion_mask": torch.ones_like(completion),
                        "tool_mask": tensor(turn.loss_mask[len(turn.prompt):], torch.long),
                        "advantages": tensor([row.advantage], torch.float32),
                        "old_per_token_logps": tensor(turn.behavior_logprobs, torch.float32),
                    }
                    loss = self.trainer.compute_loss(self.model, batch) * (row.scale / len(complete))
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite TRL policy loss")
                    loss.backward()
                    losses.append(loss.detach())
            combined_loss = float(torch.stack(losses).sum().item())
            if not math.isfinite(combined_loss):
                raise ValueError("Nonfinite TRL policy loss")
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
            return result | {"updated": True, "optimizer_step": self.step, "gradient_norm": norm,
                             "loss": combined_loss, "adapter_sha256_after": after,
                             "training_rows": len(losses),
                             "learning_rate": self.optimizer.param_groups[0]["lr"],
                             "trl_row_mean_metrics": means}
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval()
