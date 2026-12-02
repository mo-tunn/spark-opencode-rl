"""Single-device policy process used by Modal's scoped runner."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import secrets
import subprocess
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .config import atomic_write, canonical_json
from .data import digest_tree
from .engine_http import PolicyEndpoint
from .episode_metrics import assistant_tool_counts
from .harbor_tasks import SMOKE_TASK
from .model import REVISION, adapter_hash, load_policy, replay_logprobs
from .provider import SparkChat
from .traces import Episode, InvalidTrace, Turn, check_group, parity
from .train import group_seeds, scheduled_group_seeds


class ReplayMismatch(InvalidTrace):
    """The captured policy failed the teacher-forced numerical gate."""


def append(path: Path, record: dict) -> None:
    with path.open("ab") as stream:
        stream.write(canonical_json(record))
        stream.flush()
        os.fsync(stream.fileno())


def collect(args, policy, endpoint: PolicyEndpoint, engine_url: str, row: dict, group_id: str,
            version: str, seed: int, index: int, *, only_score: bool = False):
    import torch

    episode_id = f"{group_id}-{index}"
    start = time.monotonic()
    full_episode_time = only_score or args.agent_timeout_seconds > 180
    required_seconds = args.agent_timeout_seconds + 105 if full_episode_time else 125
    if args.deadline - start < required_seconds:
        raise TimeoutError("Insufficient time for a fresh sandbox and teardown")
    agent_timeout = (args.agent_timeout_seconds if full_episode_time else
                     min(args.agent_timeout_seconds, int(args.deadline - start - 95)))
    sandbox_timeout = agent_timeout + 75
    episode = {"episode_id": episode_id, "group_id": group_id, "task_id": row["id"],
              "policy": version, "seed": seed, "split": row.get("split", "train_smoke"),
              "start_hash": row.get("environment_sha256", ""), "scored": False,
              "max_agent_seconds": agent_timeout, "sandbox_timeout_seconds": sandbox_timeout,
              "enable_thinking": args.enable_thinking,
              "reasoning_effort": args.reasoning_effort,
              "turn_token_limit": args.turn_limit,
              "episode_token_limit": args.episode_token_limit,
              "schema_version": 1}
    for attempt in range(2):
        record = episode.copy()
        record["attempt_started_utc"] = datetime.now(timezone.utc).isoformat()
        endpoint.begin(seed=seed, revision=version, token_budget=args.episode_token_limit)
        with tempfile.TemporaryDirectory(prefix="spark-harbor-") as directory:
            work = Path(directory)
            env = dict(os.environ, SPARK_ENGINE_URL=engine_url, SPARK_ENGINE_KEY=endpoint.key,
                       SPARK_CAPTURE_ADMIN=secrets.token_urlsafe(32),
                       SPARK_WORKSPACE_IMAGE=args.workspace_image, SPARK_TURN_LIMIT=str(args.turn_limit),
                       SPARK_CONTEXT_LIMIT=str(args.opencode_context_limit),
                       SPARK_ACTION_LIMIT=str(args.action_limit),
                       SPARK_DISABLE_TITLE="1" if args.disable_title else "0")
            command = [
                "/opt/venv-broker/bin/python", "-m", "spark_opencode_rl.broker", "modal-rollout",
                "--input", str(args.tasks / row["id"]), "--output", str(work),
                "--hub-app", args.sandbox_app, "--run-id", args.run_id,
                "--agent-timeout", str(agent_timeout), "--sandbox-timeout", str(sandbox_timeout),
            ]
            try:
                with (args.output / "run_logs" / f"{episode_id}-{attempt}.txt").open("wb") as log:
                    subprocess.run(command, env=env, timeout=min(sandbox_timeout + 30,
                                   max(5, int(args.deadline - time.monotonic() - 10))),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                capture = json.loads((work / "capture.json").read_bytes())
                record["attempt"] = attempt
                record["reward"] = capture.get("reward")
                record["capture_level"] = capture.get("capture_level")
                record["observed_model_calls"] = len(endpoint.replies)
                timeout_model = capture.get("exception_type") == "AgentTimeoutError" and record["reward"] == 0
                capture_fatal = any("[FATAL" in finding for finding in capture.get("findings", []))
                if (capture.get("rewards", {}).get("verifier_error")
                        or (not capture["ok"] and not timeout_model) or capture_fatal or record["reward"] not in (0, 1)
                        or not endpoint.replies or endpoint.failed_calls):
                    raise InvalidTrace(capture.get("error") or "Unscorable capture or verifier")

                valid_turns, audits = [], []
                used = set()
                for turn in capture["turns"]:
                    if turn["discarded"] or turn["role"] != "agent":
                        continue
                    if not turn["trainable"] or turn["loss_mask"] is None:
                        raise InvalidTrace("Action turn lost its capture fields")
                    prompt = tuple(turn["prompt_token_ids"])
                    completion = tuple(turn["completion_token_ids"])
                    behavior = tuple(turn["per_token_logps"])
                    response = [reply for reply in endpoint.replies if reply.request_id not in used
                                and (reply.sample.prompt_ids, reply.sample.output_ids, reply.sample.logprobs)
                                == (prompt, completion, behavior)]
                    if len(response) != 1 or response[0].policy != version:
                        raise InvalidTrace("Capture row does not identify one engine call on the current policy")
                    reply = response[0]
                    used.add(reply.request_id)
                    mask = tuple(turn["loss_mask"])
                    valid_turns.append(Turn(reply.request_id, version, "action", prompt, completion,
                                            behavior, mask))
                    if not only_score:
                        with torch.no_grad():
                            recomputed = tuple(replay_logprobs(policy, reply.sample).tolist())
                        stats = parity(behavior, recomputed, mask[len(prompt):])
                        if stats["mae"] > .03 or stats["max_error"] > .22:
                                raise ReplayMismatch(f"Behavior replay mismatch: {stats}")
                        audits.append(stats)
                if not valid_turns:
                    raise InvalidTrace("No action turn recovered")
                tool_counts = assistant_tool_counts(capture)
                record.update({"scored": True, "action_turns": len(valid_turns), "parity": audits,
                               "elapsed_seconds": time.monotonic() - start,
                               "attempt_finished_utc": datetime.now(timezone.utc).isoformat(),
                               "finish_reason": "model_timeout" if timeout_model else "graded",
                               "capture_trace_source": capture.get("trace_source"),
                               "assistant_tool_calls": sum(tool_counts.values()),
                               "tool_names": tool_counts,
                               "engine_generation_seconds": sum(r.elapsed_seconds for r in endpoint.replies),
                               "behavior_input_tokens": sum(len(r.sample.prompt_ids) for r in endpoint.replies),
                               "behavior_output_tokens": sum(len(r.sample.output_ids) for r in endpoint.replies)})
                record["generation_calls_at_limit"] = sum(r.sample.stop == "length" for r in endpoint.replies)
                capture["engine_calls"] = [
                    {"sample": asdict(reply.sample), "policy": reply.policy,
                     "engine_call_id": reply.request_id, "generation_seconds": reply.elapsed_seconds}
                    for reply in endpoint.replies
                ]
                atomic_write(args.output / "traces" / f"{episode_id}.json.gz",
                             gzip.compress(canonical_json(capture), mtime=0))
                verifier = work / "verifier.json"
                if verifier.exists():
                    atomic_write(args.output / "verifier" / f"{episode_id}.json", verifier.read_bytes())
                patch = work / "candidate.diff"
                if patch.exists():
                    atomic_write(args.output / "patches" / f"{episode_id}.diff", patch.read_bytes())
                append(args.output / "episodes.jsonl", record)
                print(f"episode {episode_id} reward={record['reward']} actions={len(valid_turns)}",
                      flush=True)
                return Episode(episode_id, group_id, row["id"], record["start_hash"] or "smoke",
                               version, seed, float(record["reward"]), tuple(valid_turns))
            except (InvalidTrace, subprocess.SubprocessError, OSError, ValueError) as error:
                record.update({"elapsed_seconds": time.monotonic() - start,
                               "failure": f"{type(error).__name__}: {error}", "scored": False,
                               "attempt_finished_utc": datetime.now(timezone.utc).isoformat(),
                               "attempt": attempt})
                if "capture" in locals():
                    record["generation_calls_at_limit"] = sum(r.sample.stop == "length" for r in endpoint.replies)
                    capture["engine_calls"] = [
                        {"sample": asdict(reply.sample), "policy": reply.policy,
                         "engine_call_id": reply.request_id, "generation_seconds": reply.elapsed_seconds}
                        for reply in endpoint.replies
                    ]
                    atomic_write(args.output / "traces" / f"{episode_id}-failed-{attempt}.json.gz",
                                 gzip.compress(canonical_json(capture), mtime=0))
                    del capture
                append(args.output / "episodes.jsonl", record)
                print(f"episode {episode_id} infrastructure or trace failure: {error}", flush=True)
                if (isinstance(error, ReplayMismatch) and args.replacement_seeds
                        or args.deadline - time.monotonic() < sandbox_timeout + 35):
                    break
    return None


def checkpoint(args, policy, trainer, group_index: int, version: str) -> Path:
    import torch

    target = args.output / "checkpoints" / f"{trainer.step:05d}-{group_index:05d}"
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp)
        policy.save_pretrained(staging / "adapter", safe_serialization=True)
        torch.save({"optimizer": trainer.optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(), "optimizer_step": trainer.step,
                    "group_index": group_index}, staging / "training.pt")
        atomic_write(staging / "manifest.json", canonical_json({"policy": version, "base_revision": REVISION,
                     "optimizer_step": trainer.step, "group_index": group_index,
                     "run_id": args.run_id, "adapter_sha256": adapter_hash(policy)}))
        staging.replace(target)
    return target


def run(args) -> None:
    import torch
    from peft import PeftModel
    from .episode_grpo import EpisodeGRPO
    from .model import prompt_ids, Sample

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run_logs").mkdir(exist_ok=True)
    torch.manual_seed(20261201)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("Expected one NVIDIA Ada GPU")
    gpu = torch.cuda.get_device_properties(0)
    if "L40S" not in gpu.name or not torch.cuda.is_bf16_supported():
        raise ValueError("Expected one NVIDIA L40S with BF16")
    if args.full_precision_bf16_reduction:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    policy, tokenizer = load_policy(args.model, "cuda", enable_lora=args.adapter is None)
    if args.adapter is not None:
        policy = PeftModel.from_pretrained(policy, args.adapter, is_trainable=args.stage == "train",
                                           autocast_adapter_dtype=args.stage == "train").eval()
    adapter_dtypes = {param.dtype for name, param in policy.named_parameters() if ".lora_" in name}
    eval_adapter_hash = None
    if args.stage == "eval":
        if adapter_dtypes != {torch.bfloat16}:
            raise ValueError("The loaded evaluation adapter must use BF16 parameter tensors")
        eval_adapter_hash = adapter_hash(policy)
        if eval_adapter_hash != args.expected_eval_adapter:
            raise ValueError("Loaded GPU adapter differs from the independently checked BF16 tensors")
    manifest = json.loads((args.tasks / "input_manifest.json").read_bytes())
    rows = [row for row in manifest["tasks"] if row["split"] == ("test" if args.stage == "eval" else "train")]
    if args.stage == "eval" and args.evaluation_task_ids:
        requested = json.loads(args.evaluation_task_ids.read_bytes())
        available = {row["id"] for row in rows}
        if (not isinstance(requested, list) or not requested
                or any(not isinstance(task_id, str) for task_id in requested)
                or len(requested) != len(set(requested)) or set(requested) - available
                or requested != [row["id"] for row in rows if row["id"] in set(requested)]):
            raise ValueError("Evaluation task IDs must be a unique, ordered subset of frozen test")
        by_id = {row["id"]: row for row in rows}
        rows = [by_id[task_id] for task_id in requested]
    if args.stage == "train":
        qualified = set(json.loads(args.qualified_tasks.read_bytes()))
        rows = [row for row in rows if row["id"] in qualified]
        if not rows or {row["id"] for row in rows} != qualified:
            raise ValueError("Training selection conflicts with the frozen train split")
        if args.training_task_order:
            order = json.loads(args.training_task_order.read_bytes())
            if len(order) != len(rows) or set(order) != qualified:
                raise ValueError("Training schedule must cover the qualified training split")
            by_id = {row["id"]: row for row in rows}
            rows = [by_id[task_id] for task_id in order]
    lock = {"stage": args.stage, "gpu": gpu.name, "revision": REVISION,
            "workspace_image": args.workspace_image, "run_id": args.run_id,
            "cuda": torch.version.cuda, "torch": torch.__version__,
            "max_context_tokens": args.model_context_limit,
            "opencode_context_tokens": args.opencode_context_limit,
            "max_completion_tokens": args.turn_limit,
            "max_episode_tokens": args.episode_token_limit,
            "agent_timeout_seconds": args.agent_timeout_seconds,
            "action_limit": args.action_limit,
            "disable_title": args.disable_title,
            "enable_thinking": args.enable_thinking,
            "reasoning_effort": args.reasoning_effort,
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "lora_tensor_dtypes": sorted(str(dtype) for dtype in adapter_dtypes),
            "bf16_adapter_sha256": eval_adapter_hash,
            "trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in policy.parameters())}
    atomic_write(args.output / "manifest.json", canonical_json(lock))
    endpoint = PolicyEndpoint(SparkChat(policy, tokenizer, revision="boot", turn_limit=args.turn_limit,
                                        context_limit=args.model_context_limit,
                                        enable_thinking=args.enable_thinking,
                                        reasoning_effort=args.reasoning_effort),
                              secrets.token_urlsafe(32))
    if args.stage == "eval":
        if len(rows) != args.groups:
            raise ValueError("Evaluation schedule differs from the checked holdout count")
        with endpoint.listen() as engine_url:
            minimum_pair_seconds = 2 * (args.agent_timeout_seconds + 105) + 30
            for index, row in enumerate(rows):
                if args.deadline - time.monotonic() < minimum_pair_seconds:
                    append(args.output / "progress.jsonl", {"event": "eval_pair_budget_stop",
                           "minimum_seconds_for_new_pair": minimum_pair_seconds,
                           "unstarted_task_ids": [item["id"] for item in rows[index:]]})
                    break
                to_seed = group_seeds(20261202, row["id"])[0]
                for arm in ("base", "tuned"):
                    context = policy.disable_adapter() if arm == "base" else nullcontext()
                    tag = "base:" + REVISION if arm == "base" else "tuned:" + eval_adapter_hash
                    with context:
                        try:
                            collect(args, policy, endpoint, engine_url, row, f"eval-{index:03d}-{arm}",
                                    tag, to_seed, 0, only_score=True)
                        except TimeoutError:
                            append(args.output / "episodes.jsonl", {
                                "group_id": f"eval-{index:03d}-{arm}", "seed": to_seed,
                                "task_id": row["id"], "scored": False,
                                "failure": "insufficient time for the common agent limit",
                            })
        return

    trainer = EpisodeGRPO(policy, tokenizer, [row["id"] for row in rows], args.output,
                          context_limit=args.model_context_limit)
    first_update = None
    if args.stage == "pilot":
        smoke_hash = digest_tree(args.tasks / SMOKE_TASK / "environment")
        rows = [{"id": SMOKE_TASK, "environment_sha256": smoke_hash}, *rows]
        if args.pilot_task:
            candidates = {row["id"]: row for row in rows}
            rows = [candidates[task_id] for task_id in args.pilot_task.split(",")]
    reference = Sample(prompt_ids(tokenizer, [{"role": "user", "content": "Say hello."}]),
                       (33,), (0.0,), "", "stop")
    start_version = 0
    if args.resume_state:
        state = torch.load(args.resume_state, map_location="cpu", weights_only=True)
        if (state["optimizer_step"] != args.resume_optimizer_step
                or state["group_index"] >= args.start_group_index
                or adapter_hash(policy) != args.resume_adapter_sha256 or not state["optimizer"]["state"]):
            raise ValueError("Loaded parent checkpoint disagrees with its independent reload proof")
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.step = state["optimizer_step"]
        start_version = args.start_group_index
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        atomic_write(args.output / "resume_receipt.json", canonical_json({
            "parent_policy": f"{trainer.step}:{adapter_hash(policy)}",
            "parent_group_index": state["group_index"], "start_group_index": start_version,
            "restored_optimizer_slots": len(trainer.optimizer.state), "rng_restored": True,
        }))
    torch.cuda.reset_peak_memory_stats()
    last_update_group = start_version - 1
    with endpoint.listen() as engine_url:
        for index in range(start_version, start_version + args.groups):
            if args.deadline - time.monotonic() < 250:
                break
            if args.max_groups_without_update and index - last_update_group > args.max_groups_without_update:
                append(args.output / "progress.jsonl", {"event": "training_no_recent_update",
                       "next_group_index": index, "last_update_group_index": last_update_group,
                       "limit": args.max_groups_without_update, "optimizer_step": trainer.step})
                break
            schedule_index = index - start_version if args.training_task_order else index
            row = rows[schedule_index % len(rows)]
            group = f"g{index:05d}"
            version = f"{trainer.step}:{adapter_hash(policy)}"
            seeds = scheduled_group_seeds(args.stage, group, row["id"], args.run_id, args.replacement_seeds)
            episodes = []
            stop_for_budget = False
            for i, seed in enumerate(seeds):
                try:
                    ep = collect(args, policy, endpoint, engine_url, row, group, version, seed, i)
                except TimeoutError as error:
                    append(args.output / "progress.jsonl", {"group_id": group, "task_id": row["id"],
                           "stop_reason": str(error), "complete_episodes": len(episodes)})
                    stop_for_budget = True
                    break
                if ep is None:
                    if not args.replacement_seeds:
                        break
                    if len(episodes) + len(seeds) - i - 1 < 4:
                        break
                    continue
                episodes.append(ep)
                if len(episodes) == 4:
                    break
            if len(episodes) != 4:
                append(args.output / "groups.jsonl", {"group": group, "task_id": row["id"],
                       "status": "incomplete_budget" if stop_for_budget else "unscorable",
                       "complete_episodes": len(episodes)})
                if stop_for_budget:
                    break
                continue
            check_group(tuple(episodes), args.model_context_limit)
            if args.stage == "pilot" and not any(len(ep.turns) >= 2 for ep in episodes):
                raise InvalidTrace("Pilot requires an actual multi-turn action trace")
            for ep in episodes:
                from .traces import prefix_rollout, PromptFork

                try:
                    prefix_rollout(ep, args.model_context_limit)
                    fork = False
                except PromptFork:
                    fork = True
                append(args.output / "trace_topology.jsonl", {"episode_id": ep.episode_id, "fork": fork})
            with torch.no_grad():
                before = replay_logprobs(policy, reference).item()
            start = time.monotonic()
            state = trainer.update(tuple(episodes))
            state["seconds"] = time.monotonic() - start
            state["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
            append(args.output / "groups.jsonl", state)
            if not state["updated"]:
                continue
            append(args.output / "optimizer_steps.jsonl", state)
            last_update_group = index
            after_version = f"{trainer.step}:{adapter_hash(policy)}"
            with torch.no_grad():
                after = replay_logprobs(policy, reference).item()
            target = checkpoint(args, policy, trainer, index, after_version)
            print(f"saved checkpoint {target.name} on actual update {trainer.step}", flush=True)
            first_update = {"checkpoint": str(target.relative_to(args.output)),
                            "policy_before": version, "policy_after": after_version,
                            "logprob_before": before, "logprob_after": after}
            if args.stage == "pilot":
                try:
                    follow = collect(args, policy, endpoint, engine_url, row, group + "-sync",
                                     after_version, seeds[0], 0)
                except TimeoutError as error:
                    follow = None
                    first_update["sync_failure"] = str(error)
                first_update["next_native_episode"] = follow.episode_id if follow else None
                first_update["next_native_policy"] = follow.policy if follow else None
                break
    result = {"optimizer_steps": trainer.step, "last_update": first_update,
              "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
              "pilot_live_update_and_sync": bool(first_update and
                  first_update.get("next_native_policy") == first_update["policy_after"] and
                  first_update["logprob_before"] != first_update["logprob_after"])}
    atomic_write(args.output / "policy_result.json", canonical_json(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "train", "eval"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workspace-image", required=True)
    parser.add_argument("--sandbox-app", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--resume-state", type=Path)
    parser.add_argument("--resume-adapter-sha256")
    parser.add_argument("--resume-optimizer-step", type=int)
    parser.add_argument("--start-group-index", type=int, default=0)
    parser.add_argument("--replacement-seeds", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--max-groups-without-update", type=int, default=0)
    parser.add_argument("--expected-eval-adapter")
    parser.add_argument("--qualified-tasks", type=Path)
    parser.add_argument("--training-task-order", type=Path)
    parser.add_argument("--evaluation-task-ids", type=Path)
    parser.add_argument("--full-precision-bf16-reduction", action="store_true")
    parser.add_argument("--pilot-task")
    parser.add_argument("--turn-limit", type=int, default=768, choices=(512, 768, 2048, 4096, 8192))
    parser.add_argument("--episode-token-limit", type=int, default=4096)
    parser.add_argument("--model-context-limit", type=int, default=12288)
    parser.add_argument("--opencode-context-limit", type=int, default=12288)
    parser.add_argument("--agent-timeout-seconds", type=int, default=180)
    parser.add_argument("--action-limit", type=int, default=12)
    parser.add_argument("--disable-title", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", choices=("low", "high"), default="high")
    args = parser.parse_args()
    args.deadline = time.monotonic() + args.seconds
    run(args)


if __name__ == "__main__":
    main()
