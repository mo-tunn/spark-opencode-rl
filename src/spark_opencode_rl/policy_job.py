"""Single-device policy process used by Modal's scoped runner."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import secrets
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .config import atomic_write, canonical_json
from .adaptive_sampling import AdaptiveTaskSampler
from .data import digest_tree
from .engine_http import PolicyEndpoint
from .episode_metrics import assistant_tool_counts
from .harbor_tasks import SMOKE_TASK
from .model import REVISION, adapter_hash, load_policy, replay_logprobs
from .provider import SparkChat
from .traces import Episode, InvalidTrace, Turn, check_group, parity
from .train import group_seeds, scheduled_group_seeds
from .training_window import GroupPlan, collect_window, validate_window_config

_APPEND_LOCK = threading.Lock()


class ReplayMismatch(InvalidTrace):
    """The captured policy failed the teacher-forced numerical gate."""


def collect_group_rollouts(collect_one, seeds: tuple[int, ...], concurrency: int):
    """Fill the free slots under one policy, admitting at most four usable episodes."""
    if concurrency not in (1, 2, 4) or len(seeds) < 4:
        raise ValueError("A GRPO group requires four seeds and concurrency 1, 2, or 4")
    completed = {}
    timed_out = False
    pending_seeds = iter(enumerate(seeds))
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="spark-rollout") as pool:
        futures = {}
        while True:
            while not timed_out and len(futures) < min(concurrency, 4 - len(completed)):
                next_seed = next(pending_seeds, None)
                if next_seed is None:
                    break
                index, seed = next_seed
                futures[pool.submit(collect_one, index, seed)] = index
            if not futures:
                break
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                index = futures.pop(future)
                try:
                    result = future.result()
                except TimeoutError:
                    timed_out = True
                    continue
                if result is not None:
                    completed[index] = result
    return [completed[index] for index in sorted(completed)], timed_out


def append(path: Path, record: dict) -> None:
    with _APPEND_LOCK:
        with path.open("ab") as stream:
            stream.write(canonical_json(record))
            stream.flush()
            os.fsync(stream.fileno())


def collect(args, policy, endpoint: PolicyEndpoint, engine_url: str, row: dict, group_id: str,
            version: str, seed: int, index: int, *, only_score: bool = False, replay_scorer=None):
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
        capture = None
        replay_seconds = 0.0
        record["attempt_started_utc"] = datetime.now(timezone.utc).isoformat()
        session = endpoint.begin(seed=seed, revision=version, token_budget=args.episode_token_limit,
                                 episode_id=episode_id)
        with tempfile.TemporaryDirectory(prefix="spark-harbor-") as directory:
            work = Path(directory)
            env = dict(os.environ, SPARK_ENGINE_URL=engine_url, SPARK_ENGINE_KEY=session.key,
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
            if qemu_broker := os.environ.get("SPARK_QEMU_BROKER"):
                command = [os.environ["SPARK_BROKER_PYTHON"], qemu_broker, str(args.tasks / row["id"]),
                           str(work), str(agent_timeout)]
            try:
                with (args.output / "run_logs" / f"{episode_id}-{attempt}.txt").open("wb") as log:
                    subprocess.run(command, env=env, timeout=min(sandbox_timeout + 30,
                                   max(5, int(args.deadline - time.monotonic() - 10))),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                capture = json.loads((work / "capture.json").read_bytes())
                record["attempt"] = attempt
                record["reward"] = capture.get("reward")
                record["capture_level"] = capture.get("capture_level")
                record["observed_model_calls"] = len(session.replies)
                if session.context_error is not None:
                    raise session.context_error
                timeout_model = capture.get("exception_type") == "AgentTimeoutError" and record["reward"] == 0
                capture_fatal = any("[FATAL" in finding for finding in capture.get("findings", []))
                if (capture.get("rewards", {}).get("verifier_error")
                        or (not capture["ok"] and not timeout_model) or capture_fatal or record["reward"] not in (0, 1)
                        or not session.replies or session.failed_calls):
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
                    response = [reply for reply in session.replies if reply.request_id not in used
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
                        with torch.no_grad(), endpoint.engine.compute_lock:
                            replay_started = time.perf_counter()
                            recomputed = (replay_scorer(reply.sample) if replay_scorer is not None else
                                          tuple(replay_logprobs(policy, reply.sample).tolist()))
                            replay_elapsed = time.perf_counter() - replay_started
                            replay_seconds += replay_elapsed
                        stats = parity(behavior, recomputed, mask[len(prompt):])
                        stats["replay_seconds"] = replay_elapsed
                        if stats["mae"] > .03 or stats["max_error"] > .22:
                                raise ReplayMismatch(f"Behavior replay mismatch: {stats}")
                        audits.append(stats)
                if not valid_turns:
                    raise InvalidTrace("No action turn recovered")
                tool_counts = assistant_tool_counts(capture)
                native_tool_metrics = capture.get("native_tool_status")
                record.update({"scored": True, "action_turns": len(valid_turns), "parity": audits,
                               "elapsed_seconds": time.monotonic() - start,
                               "attempt_finished_utc": datetime.now(timezone.utc).isoformat(),
                               "finish_reason": "model_timeout" if timeout_model else "graded",
                               "capture_trace_source": capture.get("trace_source"),
                               "assistant_tool_calls": sum(tool_counts.values()),
                               "tool_names": tool_counts,
                               "native_tool_metrics": native_tool_metrics,
                               "sandbox_initialization_seconds": capture.get("sandbox_initialization_seconds"),
                               "engine_generation_seconds": sum(r.elapsed_seconds for r in session.replies),
                               "inference_queue_wait_seconds": sum(r.queue_wait_seconds for r in session.replies),
                               "prompt_prefill_seconds": sum(r.prefill_seconds for r in session.replies),
                               "replay_seconds": replay_seconds,
                               "decode_seconds": sum(r.decode_seconds for r in session.replies),
                               "inference_batch_sizes": [r.batch_size for r in session.replies],
                               "generated_tokens_per_second": (
                                   sum(len(r.sample.output_ids) for r in session.replies) /
                                   max(1e-9, sum(r.prefill_seconds + r.decode_seconds
                                                for r in session.replies))),
                               "behavior_input_tokens": sum(len(r.sample.prompt_ids) for r in session.replies),
                               "behavior_output_tokens": sum(len(r.sample.output_ids) for r in session.replies)})
                record["generation_calls_at_limit"] = sum(r.sample.stop == "length" for r in session.replies)
                capture["engine_calls"] = [
                    {"sample": asdict(reply.sample), "policy": reply.policy,
                     "engine_call_id": reply.request_id, "generation_seconds": reply.elapsed_seconds,
                     "queue_wait_seconds": reply.queue_wait_seconds,
                     "prefill_seconds": reply.prefill_seconds, "decode_seconds": reply.decode_seconds,
                     "batch_size": reply.batch_size}
                    for reply in session.replies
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
                append(args.output / "episode_metrics.jsonl", {
                    "episode_id": episode_id, "policy_version": version,
                    "rollout_seconds": record["elapsed_seconds"],
                    "openenv_wall_seconds": capture.get("wall_s"),
                    "tool_metrics": native_tool_metrics,
                    "sandbox_initialization_seconds": capture.get("sandbox_initialization_seconds"),
                    "verifier_seconds": None,
                    "verifier_timing_note": "Harbor exposes reward outcome but not verifier phase timestamps",
                    "queue_wait_seconds": record["inference_queue_wait_seconds"],
                    "prefill_seconds": record["prompt_prefill_seconds"],
                    "replay_seconds": replay_seconds,
                    "decode_seconds": record["decode_seconds"], "scored": True,
                    "generated_tokens": record["behavior_output_tokens"],
                    "generated_tokens_per_second": record["generated_tokens_per_second"],
                    "rollout_concurrency_limit": args.rollout_concurrency,
                    "inference_max_batch_size": args.inference_max_batch_size,
                    "policy_staleness_groups": 0,
                })
                return Episode(episode_id, group_id, row["id"], record["start_hash"] or "smoke",
                               version, seed, float(record["reward"]), tuple(valid_turns))
            except (InvalidTrace, subprocess.SubprocessError, OSError, ValueError) as error:
                if session.context_error is not None:
                    error = session.context_error
                    record["context_overflow_prompt_tokens"] = error.prompt_tokens
                    record["model_context_limit"] = error.context_limit
                record.update({"elapsed_seconds": time.monotonic() - start,
                               "failure": f"{type(error).__name__}: {error}", "scored": False,
                               "attempt_finished_utc": datetime.now(timezone.utc).isoformat(),
                               "attempt": attempt})
                if isinstance(capture, dict):
                    record["generation_calls_at_limit"] = sum(r.sample.stop == "length" for r in session.replies)
                    capture["engine_calls"] = [
                        {"sample": asdict(reply.sample), "policy": reply.policy,
                         "engine_call_id": reply.request_id, "generation_seconds": reply.elapsed_seconds,
                         "queue_wait_seconds": reply.queue_wait_seconds,
                         "prefill_seconds": reply.prefill_seconds, "decode_seconds": reply.decode_seconds,
                         "batch_size": reply.batch_size}
                        for reply in session.replies
                    ]
                    atomic_write(args.output / "traces" / f"{episode_id}-failed-{attempt}.json.gz",
                                 gzip.compress(canonical_json(capture), mtime=0))
                    del capture
                append(args.output / "episodes.jsonl", record)
                append(args.output / "episode_metrics.jsonl", {
                    "episode_id": episode_id, "policy_version": version,
                    "rollout_seconds": record["elapsed_seconds"],
                    "queue_wait_seconds": sum(r.queue_wait_seconds for r in session.replies),
                    "prefill_seconds": sum(r.prefill_seconds for r in session.replies),
                    "decode_seconds": sum(r.decode_seconds for r in session.replies),
                    "replay_seconds": replay_seconds,
                    "verifier_seconds": None,
                    "verifier_timing_note": "Verifier phase timestamp not exposed by this Harbor result",
                    "parity_rejected": isinstance(error, ReplayMismatch),
                    "parity_rejection_reason": str(error) if isinstance(error, ReplayMismatch) else None,
                    "scored": False,
                })
                print(f"episode {episode_id} infrastructure or trace failure: {error}", flush=True)
                if (session.context_error is not None or isinstance(error, ReplayMismatch) and args.replacement_seeds
                        or args.deadline - time.monotonic() < sandbox_timeout + 35):
                    break
            finally:
                endpoint.end(session)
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


def _phase_gpu_metrics(output: Path, window_id: str) -> dict:
    path = output / "telemetry_hardware.jsonl"
    if not path.exists():
        return {}
    samples = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    result = {}
    for phase in ("rollout", "update", "checkpoint"):
        rows = [row for row in samples if row.get("window_id") == window_id and row.get("phase") == phase]
        metrics = {key: [row[key] for row in rows if isinstance(row.get(key), (int, float))]
                   for key in ("gpu_util_percent", "power_w", "used_vram_mib")}
        result[phase] = {
            "sample_count": len(rows),
            "mean_gpu_util_percent": (sum(metrics["gpu_util_percent"]) / len(metrics["gpu_util_percent"])
                                       if metrics["gpu_util_percent"] else None),
            "mean_power_w": (sum(metrics["power_w"]) / len(metrics["power_w"])
                             if metrics["power_w"] else None),
            "peak_vram_mib": max(metrics["used_vram_mib"], default=None),
        }
    return result


def _run_training_windows(args, policy, endpoint, trainer, rows, sampler, start_index, reference):
    import torch
    from functools import partial

    cursor = start_index
    last_update = start_index - 1
    version = f"{trainer.step}:{adapter_hash(policy)}"
    endpoint.engine.bind_revision(version)
    proof = None
    by_id = {row["id"]: row for row in rows}
    finish = start_index + args.groups
    with endpoint.listen() as url:
        while cursor < finish:
            first = cursor
            if args.deadline - time.monotonic() < args.agent_timeout_seconds + 225:
                break
            if args.max_groups_without_update and first - last_update > args.max_groups_without_update:
                append(args.output / "progress.jsonl", {"event": "training_no_recent_update",
                       "next_group_index": first, "last_update_group_index": last_update,
                       "optimizer_step": trainer.step, "limit": args.max_groups_without_update})
                break
            end = min(first + args.groups_per_update, finish)
            if args.max_groups_without_update:
                end = min(end, last_update + args.max_groups_without_update + 1)
            # After a shortened health window, the next iteration must use its actual cursor.
            window_ids = [f"g{i:05d}" for i in range(first, end)]
            chosen = []
            plans = []
            for index, group in enumerate(window_ids, start=first):
                if sampler is not None:
                    task_id, selection = sampler.choose(group, exclude={row["id"] for row in chosen})
                    append(args.output / "adaptive_sampling.jsonl", selection | {"policy_version": version})
                    row = by_id[task_id]
                else:
                    position = index - start_index if args.training_task_order else index
                    row = rows[position % len(rows)]
                chosen.append(row)
                seeds = scheduled_group_seeds(args.stage, group, row["id"], args.run_id, args.replacement_seeds)
                plans.append(GroupPlan(seeds, partial(collect, args, policy, endpoint, url, row, group, version,
                                                       replay_scorer=trainer.replay_loss_logprobs)))
            # GroupPlan passes (slot, seed), while collect takes (seed, slot).
            def for_window_slot(plan):
                return GroupPlan(plan.seeds, lambda slot, seed: plan.collect(seed, slot))

            plans = [for_window_slot(plan) for plan in plans]
            window_id = f"{window_ids[0]}-{window_ids[-1]}"
            started = time.monotonic()
            queue_request_start = endpoint.batch_metrics["requests"]
            atomic_write(args.output / "phase.json", canonical_json({
                "phase": "rollout", "window_id": window_id, "group_ids": window_ids,
                "started_monotonic": started,
            }))
            captures, timed_out = collect_window(plans, min(args.rollout_concurrency, 4 * len(plans)))

            complete = [tuple(group) for group in captures if len(group) == 4]
            for group in complete:
                check_group(group, args.model_context_limit)
                if sampler is not None:
                    sampler.observe(group[0].task_id, [ep.reward for ep in group])
                for ep in group:
                    from .traces import PromptFork, prefix_rollout

                    try:
                        prefix_rollout(ep, args.model_context_limit)
                        fork = False
                    except PromptFork:
                        fork = True
                    append(args.output / "trace_topology.jsonl", {"episode_id": ep.episode_id, "fork": fork})
            has_signal = any(len({ep.reward for ep in group}) > 1 for group in complete)
            can_update = args.deadline - time.monotonic() >= 90
            active_ids = window_ids[:len(captures)]
            atomic_write(args.output / "phase.json", canonical_json({
                "phase": "update", "window_id": window_id, "group_ids": active_ids,
                "started_monotonic": time.monotonic(),
            }))
            with endpoint.engine.compute_lock:
                before = None
                if has_signal and can_update:
                    with torch.no_grad():
                        before = replay_logprobs(policy, reference).item()
                update_started = time.monotonic()
                state = (trainer.update_window(complete, active_ids) if can_update and complete else {
                    "group_id": active_ids[-1], "window_groups": active_ids,
                    "complete_group_ids": [group[0].group_id for group in complete],
                    "group_stats": {}, "contributing_groups": [], "updated": False,
                    "optimizer_step": trainer.step, "effective_loss_tokens": 0,
                    "skip": "insufficient_budget_for_optimizer_update" if complete else "no_complete_group",
                })
                state["seconds"] = time.monotonic() - update_started
                if state["updated"]:
                    after_version = f"{trainer.step}:{state['adapter_sha256_after']}"
                    endpoint.engine.bind_revision(after_version)
                    with torch.no_grad():
                        after = replay_logprobs(policy, reference).item()
            elapsed = time.monotonic() - started
            queue = endpoint.batch_metrics
            window_batches = queue["batch_sizes"][queue_request_start:]
            state.update(rollout_and_update_seconds=elapsed, rollout_count=sum(map(len, captures)),
                         rollout_concurrency_limit=args.rollout_concurrency, policy_staleness_groups=0,
                         inference_queue=queue,
                         inference_queue_window={
                             "requests": len(window_batches), "batch_sizes": window_batches,
                             "mean_batch_size": sum(window_batches) / len(window_batches) if window_batches else 0.0,
                             "max_batch_size": max(window_batches, default=0),
                         },
                         groups_per_update=args.groups_per_update,
                         phase_gpu_metrics=_phase_gpu_metrics(args.output, window_id),
                         peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(),
                         effective_loss_tokens_per_gpu_hour=state["effective_loss_tokens"] * 3600 / elapsed,
                         effective_loss_tokens_per_usd_upper_bound=state["effective_loss_tokens"] * 3600 / (3.5 * elapsed))
            for group_id, row, episodes in zip(active_ids, chosen, captures, strict=True):
                stats = state["group_stats"].get(group_id)
                if stats is None:
                    append(args.output / "groups.jsonl", {"group": group_id, "task_id": row["id"],
                           "status": "unscorable" if len(episodes) != 4 else "complete_unconsumed_budget",
                           "updated": False, "optimizer_step": trainer.step,
                           "complete_episodes": len(episodes)})
                else:
                    append(args.output / "groups.jsonl", stats | {"policy_version": version,
                           "optimizer_step": trainer.step, "updated": group_id in state["contributing_groups"],
                           "window_end": window_ids[-1]})
            if state["updated"]:
                append(args.output / "optimizer_steps.jsonl", state)
                atomic_write(args.output / "phase.json", canonical_json({
                    "phase": "checkpoint", "window_id": window_id, "group_ids": active_ids,
                    "started_monotonic": time.monotonic(),
                }))
                checkpoint_group_index = first + len(active_ids) - 1
                target = checkpoint(args, policy, trainer, checkpoint_group_index, after_version)
                print(f"saved checkpoint {target.name} on actual update {trainer.step}", flush=True)
                proof = {"checkpoint": str(target.relative_to(args.output)), "policy_before": version,
                         "policy_after": after_version, "logprob_before": before, "logprob_after": after}
                version = after_version
                last_update = checkpoint_group_index
            cursor = first + len(active_ids)
            if timed_out or not can_update:
                append(args.output / "progress.jsonl", {"event": "training_window_stopped_at_budget",
                       "window_id": window_id, "group_ids": active_ids,
                       "complete_episodes": [len(group) for group in captures],
                       "optimizer_updated": bool(state.get("updated"))})
                break
            if end - first < args.groups_per_update:
                break
    atomic_write(args.output / "phase.json", canonical_json({"phase": "finished"}))
    metrics = endpoint.batch_metrics
    atomic_write(args.output / "inference_metrics.json", canonical_json(metrics))
    atomic_write(args.output / "policy_result.json", canonical_json({"optimizer_steps": trainer.step,
                 "last_update": proof, "inference_batch_metrics": metrics,
                 "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated()}))


def _run(args, attention_stack) -> None:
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
    if args.attention_backend == "efficient_sdpa":
        from .parity_attention import shared_attention

        attention_stack.enter_context(shared_attention(policy.get_base_model()))
    if args.inference_backend == "l40s_cached" and args.attention_backend != "efficient_sdpa":
        raise ValueError("Cached L40S inference requires shared SDPA")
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
    validate_window_config(stage=args.stage, main_training=args.main_training,
                           groups_per_update=args.groups_per_update,
                           rollout_concurrency=args.rollout_concurrency,
                           inference_batch_size=args.inference_max_batch_size,
                           inference_backend=args.inference_backend)
    lock = {"stage": args.stage, "gpu": gpu.name, "revision": REVISION,
            "main_training": args.main_training,
            "attention_backend": args.attention_backend,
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
            "rollout_concurrency": args.rollout_concurrency,
            "groups_per_update": args.groups_per_update,
            "inference_max_batch_size": args.inference_max_batch_size,
            "inference_backend": args.inference_backend,
            "inference_batch_wait_ms": args.inference_batch_wait_ms,
            "adaptive_sampling": args.adaptive_sampling,
            "adaptive_history_paths": [str(path) for path in args.adaptive_history],
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "lora_tensor_dtypes": sorted(str(dtype) for dtype in adapter_dtypes),
            "bf16_adapter_sha256": eval_adapter_hash,
            "trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in policy.parameters())}
    atomic_write(args.output / "manifest.json", canonical_json(lock))
    endpoint = PolicyEndpoint(SparkChat(policy, tokenizer, revision="boot", turn_limit=args.turn_limit,
                                        context_limit=args.model_context_limit,
                                        enable_thinking=args.enable_thinking,
                                        reasoning_effort=args.reasoning_effort,
                                        inference_backend=args.inference_backend),
                              secrets.token_urlsafe(32), max_batch_size=args.inference_max_batch_size,
                              max_queue_size=max(16, args.inference_max_batch_size * 4),
                              batch_wait_ms=args.inference_batch_wait_ms)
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

    Trainer = EpisodeGRPO
    if args.groups_per_update > 1:
        from .window_grpo import WindowGRPO

        Trainer = WindowGRPO
    trainer = Trainer(policy, tokenizer, [row["id"] for row in rows], args.output,
                      context_limit=args.model_context_limit)
    sampler = None
    if args.adaptive_sampling:
        if args.stage != "train":
            raise ValueError("Adaptive task sampling is restricted to the training split")
        import hashlib

        sampler = AdaptiveTaskSampler([row["id"] for row in rows],
                                      seed=int.from_bytes(hashlib.sha256(args.run_id.encode()).digest()[:8], "big"))
        history = sampler.load_episodes(args.adaptive_history)
        atomic_write(args.output / "adaptive_sampling_history.json", canonical_json(history))
    replay_scorer = trainer.replay_loss_logprobs if args.attention_backend == "efficient_sdpa" else None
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
    version = f"{trainer.step}:{adapter_hash(policy)}"
    endpoint.engine.bind_revision(version)
    if args.groups_per_update > 1:
        try:
            _run_training_windows(args, policy, endpoint, trainer, rows, sampler,
                                  start_version, reference)
        finally:
            endpoint.close()
        return
    with endpoint.listen() as engine_url:
        for index in range(start_version, start_version + args.groups):
            if args.deadline - time.monotonic() < 250:
                break
            if args.max_groups_without_update and index - last_update_group > args.max_groups_without_update:
                append(args.output / "progress.jsonl", {"event": "training_no_recent_update",
                       "next_group_index": index, "last_update_group_index": last_update_group,
                       "limit": args.max_groups_without_update, "optimizer_step": trainer.step})
                break
            group = f"g{index:05d}"
            schedule_index = index - start_version if args.training_task_order else index
            if sampler is not None:
                task_id, selection = sampler.choose(group)
                selection["policy_version"] = version
                row = next(item for item in rows if item["id"] == task_id)
                append(args.output / "adaptive_sampling.jsonl", selection)
            else:
                row = rows[schedule_index % len(rows)]
            seeds = scheduled_group_seeds(args.stage, group, row["id"], args.run_id, args.replacement_seeds)
            episodes = []
            stop_for_budget = False
            rollout_started = time.monotonic()
            def collect_one(index, seed):
                return collect(args, policy, endpoint, engine_url, row, group, version, seed, index,
                               replay_scorer=replay_scorer)

            episodes, stop_for_budget = collect_group_rollouts(
                collect_one, seeds, args.rollout_concurrency)
            if stop_for_budget:
                append(args.output / "progress.jsonl", {"group_id": group, "task_id": row["id"],
                       "stop_reason": "Rollout wave exceeded the remaining execution budget",
                       "complete_episodes": len(episodes)})
            if len(episodes) != 4:
                append(args.output / "groups.jsonl", {"group": group, "task_id": row["id"],
                       "status": "incomplete_budget" if stop_for_budget else "unscorable",
                       "complete_episodes": len(episodes)})
                if stop_for_budget:
                    break
                continue
            check_group(tuple(episodes), args.model_context_limit)
            if sampler is not None:
                sampler.observe(row["id"], [ep.reward for ep in episodes])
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
            with endpoint.engine.compute_lock:
                before = None
                if len({ep.reward for ep in episodes}) > 1:
                    with torch.no_grad():
                        before = replay_logprobs(policy, reference).item()
                start = time.monotonic()
                state = trainer.update(tuple(episodes))
                state["seconds"] = time.monotonic() - start
                if state["updated"]:
                    after_version = f"{trainer.step}:{state['adapter_sha256_after']}"
                    endpoint.engine.bind_revision(after_version)
                    with torch.no_grad():
                        after = replay_logprobs(policy, reference).item()
            state["rollout_and_update_seconds"] = time.monotonic() - rollout_started
            state["rollout_count"] = len(episodes)
            state["rollout_concurrency_limit"] = args.rollout_concurrency
            state["inference_queue"] = endpoint.batch_metrics
            state["policy_staleness_groups"] = 0
            state["effective_loss_tokens_per_gpu_hour"] = (
                state.get("effective_loss_tokens", 0) /
                max(state["rollout_and_update_seconds"] / 3600, 1e-9))
            state["effective_loss_tokens_per_usd_upper_bound"] = (
                state.get("effective_loss_tokens", 0) /
                max(state["rollout_and_update_seconds"] / 3600 * 3.5, 1e-9))
            state["rollout_throughput_per_hour"] = (
                len(episodes) / max(state["rollout_and_update_seconds"] / 3600, 1e-9))
            state["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
            append(args.output / "groups.jsonl", state)
            if not state["updated"]:
                continue
            append(args.output / "optimizer_steps.jsonl", state)
            last_update_group = index
            target = checkpoint(args, policy, trainer, index, after_version)
            print(f"saved checkpoint {target.name} on actual update {trainer.step}", flush=True)
            first_update = {"checkpoint": str(target.relative_to(args.output)),
                            "policy_before": version, "policy_after": after_version,
                            "logprob_before": before, "logprob_after": after}
            version = after_version
            if args.stage == "pilot":
                try:
                    follow = collect(args, policy, endpoint, engine_url, row, group + "-sync",
                                     after_version, seeds[0], 0, replay_scorer=replay_scorer)
                except TimeoutError as error:
                    follow = None
                    first_update["sync_failure"] = str(error)
                first_update["next_native_episode"] = follow.episode_id if follow else None
                first_update["next_native_policy"] = follow.policy if follow else None
                break
    result = {"optimizer_steps": trainer.step, "last_update": first_update,
              "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
              "inference_batch_metrics": endpoint.batch_metrics,
              "pilot_live_update_and_sync": bool(first_update and
                  first_update.get("next_native_policy") == first_update["policy_after"] and
                  first_update["logprob_before"] != first_update["logprob_after"])}
    atomic_write(args.output / "policy_result.json", canonical_json(result))
    atomic_write(args.output / "inference_metrics.json", canonical_json(endpoint.batch_metrics))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "train", "eval"), required=True)
    parser.add_argument("--main-training", action="store_true")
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
    parser.add_argument("--attention-backend", choices=("eager", "efficient_sdpa"), default="eager")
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
    parser.add_argument("--groups-per-update", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--rollout-concurrency", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--inference-max-batch-size", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--inference-backend", choices=("hf", "l40s_cached"), default="hf")
    parser.add_argument("--inference-batch-wait-ms", type=float, default=8.0)
    parser.add_argument("--adaptive-sampling", action="store_true")
    parser.add_argument("--adaptive-history", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.deadline = time.monotonic() + args.seconds
    run(args)


def run(args) -> None:
    with ExitStack() as attention_stack:
        _run(args, attention_stack)


if __name__ == "__main__":
    main()
