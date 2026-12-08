"""Compare matched Spark inference workloads on a single Modal L40S."""

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel

from spark_opencode_rl import model as spark
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.episode_grpo import EpisodeGRPO
from spark_opencode_rl.fast_decode import MAX_CACHED_PROMPT_TOKENS, prefill_batches, sample_cached
from spark_opencode_rl.inference_gate import THRESHOLDS, inference_source_hashes, verify_inference_profile
from spark_opencode_rl.parity_attention import shared_attention
from spark_opencode_rl.traces import parity

CONTEXT = 12288
CAP = 32
WIDTHS = (4, 16)
SEEDS = (113, 229, 127, 233)


def _sample_nvml(stop, samples, errors):
    command = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
               "--format=csv,noheader,nounits"]
    while not stop.is_set():
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=3)
            values = [value.strip() for value in result.stdout.strip().split(",")]
            if len(values) != 4 or any(value.upper() == "N/A" for value in values):
                raise ValueError(f"Unexpected nvidia-smi sample: {result.stdout.strip()}")
            samples.append({"gpu_util_percent": float(values[0]), "used_vram_mib": float(values[1]),
                            "total_vram_mib": float(values[2]), "power_w": float(values[3])})
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
        stop.wait(1.0)


def _summarize_nvml(samples, errors):
    if not samples:
        return {"sample_count": 0, "error": errors[-1] if errors else "No NVML samples collected"}
    def mean(field):
        return sum(row[field] for row in samples) / len(samples)
    return {"sample_count": len(samples), "mean_gpu_util_percent": mean("gpu_util_percent"),
            "peak_gpu_util_percent": max(row["gpu_util_percent"] for row in samples),
            "zero_gpu_util_samples": sum(row["gpu_util_percent"] == 0 for row in samples),
            "mean_used_vram_gib": mean("used_vram_mib") / 1024,
            "peak_used_vram_gib": max(row["used_vram_mib"] for row in samples) / 1024,
            "peak_used_vram_percent": 100 * max(row["used_vram_mib"] for row in samples) /
            max(row["total_vram_mib"] for row in samples),
            "mean_power_w": mean("power_w"), "peak_power_w": max(row["power_w"] for row in samples)}


def _workloads(tokenizer, context_limit):
    texts = (
        'Fix the Python repository bug described below. Read the source, make a patch, and verify it. ' * 420,
        'Implement and test the requested Python change. Preserve existing behavior outside the bug. '
        * (1030 if context_limit > CONTEXT else 760),
    )
    short, long = [(tokenizer.bos_token_id, *tokenizer.encode(text, add_special_tokens=False)) for text in texts]
    long = long[:context_limit - CAP]
    if max(len(short), len(long)) + CAP > context_limit:
        raise ValueError("Profile prompt exceeds the pinned context limit")
    return {
        "identical": [short[:MAX_CACHED_PROMPT_TOKENS]] * 4,
        "long-identical": [long] * 4,
        "nearby": [short[:7168], long[:7424], short[:7680], long[:7936]],
        "uneven": [short, long, short[:2048], long[:2560]],
    }


def _measure(policy, tokenizer, prompts, seeds, width, context_limit):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    samples = [None] * len(prompts)
    accelerated = [False] * len(prompts)
    batches = []
    telemetry_stop = threading.Event()
    telemetry_samples, telemetry_errors = [], []
    telemetry_thread = threading.Thread(target=_sample_nvml,
                                       args=(telemetry_stop, telemetry_samples, telemetry_errors), daemon=True)
    telemetry_thread.start()
    try:
        for start in range(0, len(prompts), width or 1):
            end = min(start + (width or 1), len(prompts))
            block = prompts[start:end]
            for indices in prefill_batches(list(map(len, block)), ["profile"] * len(block),
                                           max_cached_prompt_tokens=MAX_CACHED_PROMPT_TOKENS):
                batches.append(len(indices))
                if len(indices) == 1:
                    index = start + indices[0]
                    samples[index] = spark.sample(policy, tokenizer, prompts[index], seed=seeds[index],
                                                  max_new_tokens=CAP, context_limit=context_limit)
                    continue
                result = sample_cached(policy, tokenizer, [block[i] for i in indices],
                                       seeds=[seeds[start + i] for i in indices],
                                       max_new_tokens=[CAP] * len(indices), context_limit=context_limit)
                for index, row in zip(indices, result, strict=True):
                    samples[start + index] = row
                    accelerated[start + index] = True
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    finally:
        telemetry_stop.set()
        telemetry_thread.join(timeout=3)
    tokens = sum(len(row.output_ids) for row in samples)
    peak_allocated = torch.cuda.max_memory_allocated()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    return samples, {"seconds": elapsed, "output_tokens": tokens, "tokens_per_second": tokens / elapsed,
                     "accelerated_rows": accelerated,
                     "prefill_seconds": sum(row.prefill_seconds for row in samples),
                     "decode_seconds": sum(row.decode_seconds for row in samples),
                     "batch_sizes": batches, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                     "total_vram_bytes": total_memory,
                     "peak_allocated_vram_percent": 100.0 * peak_allocated / total_memory,
                     "nvml": _summarize_nvml(telemetry_samples, telemetry_errors)}


def _backward_probe(scorer, policy, sample):
    prompt = torch.tensor([sample.prompt_ids], device=policy.device)
    output = torch.tensor([sample.output_ids], device=policy.device)
    batch = {
        "prompt_ids": prompt, "prompt_mask": torch.ones_like(prompt),
        "completion_ids": output, "completion_mask": torch.ones_like(output),
        "tool_mask": torch.ones_like(output),
        "advantages": torch.ones(1, device=policy.device),
        "old_per_token_logps": torch.tensor([sample.logprobs], device=policy.device),
    }
    torch.cuda.reset_peak_memory_stats()
    policy.train()
    try:
        loss = scorer.trainer.compute_loss(policy, batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite extended-context loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(scorer.trainable, 1.0, error_if_nonfinite=True)
        return {"sequence_tokens": prompt.numel() + output.numel(), "loss": loss.item(),
                "gradient_norm": norm.item(), "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    finally:
        scorer.optimizer.zero_grad(set_to_none=True)
        policy.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--narrow", action="store_true", help="Measure widths 2 and 4 under one GRPO group.")
    parser.add_argument("--context-limit", type=int, choices=(CONTEXT, 16384), default=CONTEXT)
    args = parser.parse_args()
    widths = (2, 4) if args.narrow else WIDTHS
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA L40S":
        raise ValueError("The profile requires exactly one L40S")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    proof = json.loads(args.proof.read_bytes())
    if hash_file(args.adapter / "adapter_model.safetensors") != proof["adapter_file_sha256"]:
        raise ValueError("Profile adapter bytes differ from the checkpoint proof")
    base, tokenizer = spark.load_policy(args.model, "cuda", enable_lora=False)
    policy = PeftModel.from_pretrained(base, args.adapter, is_trainable=True).eval()
    digest = spark.adapter_hash(policy)
    if digest != proof["adapter_sha256"]:
        raise ValueError("Profile policy differs from the checkpoint proof")
    report = {"schema_version": 5, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "base_revision": spark.REVISION, "checkpoint": proof["checkpoint_path"],
              "adapter_sha256": digest, "source_hashes": inference_source_hashes(),
              "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
              "vram_utilization_basis": "peak PyTorch allocated bytes; not NVML device-wide usage",
              "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
              "token_cap": CAP, "context_limit": args.context_limit,
              "thresholds": THRESHOLDS, "cases": [], "status": "running"}
    atomic_write(args.output, canonical_json(report))
    with shared_attention(base), TemporaryDirectory() as temp:
        scorer = EpisodeGRPO(policy, tokenizer, ["inference-profile"], Path(temp),
                             context_limit=args.context_limit)
        policy.eval()
        workloads = _workloads(tokenizer, args.context_limit)
        spark.sample(policy, tokenizer, workloads["identical"][0][:1024], seed=101,
                     max_new_tokens=4, context_limit=args.context_limit)
        try:
            sample_cached(policy, tokenizer, [workloads["identical"][0][:1024]],
                          seeds=[101], max_new_tokens=[4], context_limit=args.context_limit)
        except (RuntimeError, ValueError) as error:
            report["cached_warmup_error"] = f"{type(error).__name__}: {error}"
        for index, (name, prompts) in enumerate(workloads.items()):
            profile_prompts = prompts * (max(widths) // len(prompts))
            profile_seeds = [SEEDS[row % len(SEEDS)] + 7919 * (row // len(SEEDS))
                             for row in range(len(profile_prompts))]
            case = {"id": name, "prompt_tokens": list(map(len, profile_prompts)), "measurements": {}}
            captures = {}
            report["cases"].append(case)
            order = (0, *widths)
            for width in order if index % 2 == 0 else reversed(order):
                mode = f"cached_{width}" if width else "hf"
                result = {}
                try:
                    samples, result = _measure(policy, tokenizer, profile_prompts, profile_seeds, width,
                                               args.context_limit)
                    result["trl_parity"] = [parity(row.logprobs, scorer.replay_loss_logprobs(row),
                                                   (1,) * len(row.output_ids)) for row in samples]
                    captures[mode] = samples
                except (RuntimeError, ValueError) as error:
                    result["error"] = f"{type(error).__name__}: {error}"
                    torch.cuda.empty_cache()
                case["measurements"][mode] = result
                atomic_write(args.output, canonical_json(report))
            if "hf" in captures:
                for mode, rows in captures.items():
                    if mode == "hf":
                        continue
                    evidence = case["measurements"][mode]
                    baseline = case["measurements"]["hf"]
                    evidence["fallback_matches_reference"] = [None if accelerated else (
                        left.prompt_ids == right.prompt_ids and left.output_ids == right.output_ids
                        and left.logprobs == right.logprobs and left.stop == right.stop
                        and evidence["trl_parity"][i] == baseline["trl_parity"][i])
                        for i, (accelerated, left, right) in enumerate(zip(
                            evidence["accelerated_rows"], rows, captures["hf"], strict=True))]
                if args.context_limit > CONTEXT and name == "long-identical":
                    for sample, audit in zip(captures["hf"], baseline["trl_parity"], strict=True):
                        if all(0 <= audit[key] <= limit for key, limit in THRESHOLDS.items()):
                            report["long_context_backward"] = _backward_probe(scorer, policy, sample)
                            break

    report["status"] = "finished"
    report["widths"] = {}
    for width in widths:
        try:
            verify_inference_profile(report, checkpoint=proof["checkpoint_path"], adapter_sha256=digest,
                                     width=width, context_limit=args.context_limit)
        except ValueError as error:
            report["widths"][str(width)] = {"passed": False, "reason": str(error)}
        else:
            peak_percent = max(
                case["measurements"][f"cached_{width}"]["peak_allocated_vram_percent"]
                for case in report["cases"]
            )
            report["widths"][str(width)] = {
                "passed": True,
                "peak_allocated_vram_percent": peak_percent,
                "meets_80_percent_vram_observation_target": peak_percent >= 80.0,
            }
    atomic_write(args.output, canonical_json(report))
    print(canonical_json(report).decode(), flush=True)


if __name__ == "__main__":
    main()
