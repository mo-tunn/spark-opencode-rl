from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


class InvalidTrace(ValueError):
    """A trace that cannot be passed to the optimizer."""


class PromptFork(InvalidTrace):
    """A later turn used a different token prefix."""


@dataclass(frozen=True)
class Turn:
    call_id: str
    policy: str
    kind: Literal["action", "auxiliary"]
    prompt: tuple[int, ...]
    completion: tuple[int, ...]
    behavior_logprobs: tuple[float, ...]
    loss_mask: tuple[int, ...]

    def validate(self, context_limit: int) -> None:
        if not self.call_id or not self.policy or self.kind not in ("action", "auxiliary"):
            raise InvalidTrace("Missing call, policy or turn classification")
        tokens = self.prompt + self.completion
        if not self.prompt or not self.completion or len(tokens) > context_limit:
            raise InvalidTrace("Empty or overflowing token sequence")
        if any(type(token) is not int or not 0 <= token < 131072 for token in tokens):
            raise InvalidTrace("Invalid Spark token ID")
        if len(self.behavior_logprobs) != len(self.completion):
            raise InvalidTrace("Behavior log probabilities do not cover the completion")
        if any(not math.isfinite(value) or value > 0 for value in self.behavior_logprobs):
            raise InvalidTrace("Invalid behavior log probability")
        if len(self.loss_mask) != len(tokens) or any(value not in (0, 1) for value in self.loss_mask):
            raise InvalidTrace("Invalid mask shape or value")
        if any(self.loss_mask[:len(self.prompt)]):
            raise InvalidTrace("Prompt positions must be masked")
        if any(self.loss_mask) != (self.kind == "action"):
            raise InvalidTrace("Action label contradicts the loss mask")


@dataclass(frozen=True)
class Episode:
    episode_id: str
    group_id: str
    task_id: str
    start_hash: str
    policy: str
    seed: int
    reward: float | None
    turns: tuple[Turn, ...]

    def action_turns(self, context_limit: int) -> tuple[Turn, ...]:
        if not all((self.episode_id, self.group_id, self.task_id, self.start_hash, self.policy)):
            raise InvalidTrace("Missing episode provenance")
        if self.reward not in (0.0, 1.0):
            raise InvalidTrace("Episode has no verified binary reward")
        if len({turn.call_id for turn in self.turns}) != len(self.turns):
            raise InvalidTrace("Call IDs repeated within episode")
        actions = []
        for turn in self.turns:
            turn.validate(context_limit)
            if self.policy != turn.policy:
                raise InvalidTrace("Turn policy differs from episode policy")
            if turn.kind == "action":
                actions.append(turn)
        if not actions:
            raise InvalidTrace("Episode has no action turns")
        return tuple(actions)


def check_group(episodes: tuple[Episode, ...], context_limit: int) -> None:
    if len(episodes) != 4:
        raise InvalidTrace("Expected four complete episodes")
    if len({(ep.group_id, ep.task_id, ep.start_hash, ep.policy) for ep in episodes}) != 1:
        raise InvalidTrace("Episodes do not share group, task, initial state and policy")
    if len({ep.seed for ep in episodes}) != 4 or len({ep.episode_id for ep in episodes}) != 4:
        raise InvalidTrace("Episode IDs and seeds must be distinct")
    for episode in episodes:
        episode.action_turns(context_limit)


def prefix_rollout(episode: Episode, context_limit: int) -> dict:
    """Translate a lossless causal path into TRL's one row per episode shape."""
    actions = episode.action_turns(context_limit)
    initial_prompt = actions[0].prompt
    prefix = initial_prompt
    probabilities = []
    completion_mask = []
    for turn in actions:
        if turn.prompt[:len(prefix)] != prefix:
            raise PromptFork(f"Prompt fork at episode {episode.episode_id}, call {turn.call_id}")
        gap = len(turn.prompt) - len(prefix)
        # TRL requires a dense float tensor. These zeros occupy masked observation
        # positions only, and carry no behavior probability or loss.
        probabilities.extend([0.0] * gap)
        completion_mask.extend([0] * gap)
        probabilities.extend(turn.behavior_logprobs)
        completion_mask.extend(turn.loss_mask[len(turn.prompt):])
        prefix = turn.prompt + turn.completion
    return {
        "prompt_ids": list(initial_prompt),
        "completion_ids": list(prefix[len(initial_prompt):]),
        "logprobs": probabilities,
        "env_mask": completion_mask,
        "verified_reward": episode.reward,
        "episode_id": episode.episode_id,
        "policy_version": episode.policy,
    }


def parity(behavior: tuple[float, ...], replay: tuple[float, ...], mask: tuple[int, ...]) -> dict:
    if len(behavior) != len(replay) or len(mask) != len(behavior) or not any(mask):
        raise InvalidTrace("Parity requires aligned active token positions")
    active = [(a, b) for a, b, enabled in zip(behavior, replay, mask, strict=True) if enabled]
    if any(not math.isfinite(value) or value > 0 for pair in active for value in pair):
        raise InvalidTrace("Invalid parity measurement")
    errors = sorted(abs(a - b) for a, b in active)
    ratios = sorted(math.exp(max(-700, min(700, b - a))) for a, b in active)
    n = len(errors)
    mean_a = math.fsum(a for a, _ in active) / n
    mean_b = math.fsum(b for _, b in active) / n
    variance_a = math.fsum((a - mean_a) ** 2 for a, _ in active)
    variance_b = math.fsum((b - mean_b) ** 2 for _, b in active)
    correlation = (math.fsum((a - mean_a) * (b - mean_b) for a, b in active)
                   / math.sqrt(variance_a * variance_b)) if variance_a and variance_b else None
    p95 = math.ceil(.95 * n) - 1
    return {
        "n": n, "mae": math.fsum(errors) / n, "p95_error": errors[p95],
        "max_error": errors[-1], "correlation": correlation,
        "ratio_min": ratios[0], "ratio_p95": ratios[p95], "ratio_max": ratios[-1],
    }
