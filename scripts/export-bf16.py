"""Merge the matched evaluation adapter locally after the sealed BF16 comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

from spark_opencode_rl.artifacts import create_checksums, verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.model import REVISION, SNAPSHOT_HASHES, Sample, adapter_hash, load_policy, prompt_ids, replay_logprobs


PINNED_ASSETS = ("chat_template.jinja", "config.json", "configuration_spark.py", "generation_config.json",
                 "modeling_spark.py", "tokenizer_config.json", "tokenizer.json")
PROBES = (("Say hello in one phrase.", "Hello there!"),
          ("What is two plus two?", "The answer is four."),
          ("Explain what a list is in one sentence.", "A list stores an ordered collection."))
MERGE_LIMITS = {"mae": .03, "max_error": .10}


def require_completed_comparison(results: Path, artifacts: Path) -> tuple[dict, Path]:
    result = json.loads(results.read_bytes())
    proof, paired = result["checkpoint"], result["paired"]
    run = result["training"]["run_id"]
    evaluation = paired["run_id"]
    match = re.fullmatch(r"(train-[a-z0-9][a-z0-9-]{5,44})/(checkpoints/\d{5}-\d{5})", proof["checkpoint_path"])
    if (not match or match[1] != run or not re.fullmatch(r"eval-[a-z0-9][a-z0-9-]{5,44}", evaluation)
            or paired["paired_n"] < 1 or paired["stage_state"] not in ("finished", "stopped_budget")
            or paired["bf16_adapter_sha256"] != proof["bf16_adapter_sha256"] or proof["base_revision"] != REVISION
            or proof["producer_stage"] != "train" or not proof["separate_process_reload"]
            or result["main_modal_resources_closed"] is not True):
        raise ValueError("Local export requires the sealed paired BF16 comparison and CLI-confirmed Modal teardown")
    sources = [(run, result["training"]["checksums_sha256"]), (evaluation, paired["checksums_sha256"])]
    if tail := paired.get("continuation"):
        if not re.fullmatch(r"eval-[a-z0-9][a-z0-9-]{5,44}", tail["run_id"]) or tail["stage_state"] != "finished":
            raise ValueError("Export requires a sealed evaluation continuation")
        sources.append((tail["run_id"], tail["checksums_sha256"]))
    for name, digest in sources:
        source = artifacts / name
        verify_checksums(source)
        if hash_file(source / "checksums.sha256") != digest:
            raise ValueError("Export source run differs from the final comparison")
    checkpoint = artifacts / match[0]
    if hash_file(checkpoint / "adapter/adapter_model.safetensors") != proof["adapter_file_sha256"]:
        raise ValueError("Training adapter differs from the sealed final comparison")
    return proof, checkpoint


def compare_rows(before: list[list[float]], after: list[list[float]]) -> dict:
    errors = [abs(x - y) for a, b in zip(before, after, strict=True) for x, y in zip(a, b, strict=True)]
    if not errors or any(not math.isfinite(error) for error in errors):
        raise ValueError("Empty or nonfinite deterministic export probe")
    return {"tokens": len(errors), "mae": math.fsum(errors) / len(errors), "max_error": max(errors)}


def probe_rows(model, tokenizer) -> tuple[list[dict], list[list[float]]]:
    import torch

    inputs, logps = [], []
    for instruction, completion in PROBES:
        prompt = prompt_ids(tokenizer, [{"role": "user", "content": instruction}])
        target = tuple(tokenizer.encode(completion, add_special_tokens=False))
        with torch.inference_mode():
            distribution = replay_logprobs(model, Sample(prompt, target, (), completion, "length")).tolist()
        inputs.append({"instruction": instruction, "completion": completion, "prompt_ids": list(prompt),
                       "target_ids": list(target)})
        logps.append(distribution)
    return inputs, logps


def check_static_assets(model: Path) -> dict:
    hashes = {name: hash_file(model / name) for name in PINNED_ASSETS}
    if any(hashes[name] != SNAPSHOT_HASHES[name] for name in PINNED_ASSETS):
        raise ValueError("Export changed pinned architecture, tokenizer or chat template bytes")
    return hashes


def check_model(model) -> int:
    import torch

    if ({p.dtype for p in model.parameters()} != {torch.bfloat16}
            or any(".lora_" in name for name, _ in model.named_parameters())
            or model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr()):
        raise ValueError("Merged export did not preserve BF16 Spark and its tied embeddings")
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("reports/main_results.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", type=Path, default=Path(".cache/upstream/model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reload-proof", type=Path, help="Fresh-process verification; write proof outside --output")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(args.artifacts.resolve()):
        raise ValueError("Use a new merge directory inside artifacts/")
    proof, checkpoint = require_completed_comparison(args.results, args.artifacts)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(8)
    model_path = args.output / "model"
    report_path = args.output / "merge.json"
    if args.reload_proof:
        if args.reload_proof.resolve().is_relative_to(args.output.resolve()):
            raise ValueError("Write reload proof outside the sealed merge directory")
        verify_checksums(args.output)
        report = json.loads(report_path.read_bytes())
        if (not report["parity_pass"] or report["adapter_file_sha256"] != proof["adapter_file_sha256"]
                or report["comparison_sha256"] != hash_file(args.results)):
            raise ValueError("Merged checkpoint proof differs from the final comparison")
        check_static_assets(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, local_files_only=True,
                    use_safetensors=True, dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cpu"}).eval()
        if check_model(model) != report["parameters"]:
            raise ValueError("Reload changed the parameter count")
        inputs, logps = probe_rows(model, tokenizer)
        reload_difference = compare_rows(report["merged_logprobs"], logps)
        if inputs != report["probes"] or reload_difference["max_error"] > 1e-6:
            raise ValueError("Merged artifact did not reproduce its prompts and deterministic log probabilities")
        atomic_write(args.reload_proof, canonical_json({"schema_version": 1, "separate_process_reload": True,
            "export_checksums_sha256": hash_file(args.output / "checksums.sha256"),
            "comparison_sha256": report["comparison_sha256"], "logprob_difference": reload_difference}))
        return

    args.output.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(args.output).free < 12 * 1024**3:
        raise ValueError("Optional export needs at least 12 GiB of working disk space")
    base, tokenizer = load_policy(args.model, "cpu", enable_lora=False)
    model = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=False,
                                      autocast_adapter_dtype=False, device_map={"": "cpu"}).eval()
    if adapter_hash(model) != proof["bf16_adapter_sha256"]:
        raise ValueError("Local PEFT BF16 tensors differ from the evaluated adapter")
    inputs, before = probe_rows(model, tokenizer)
    with torch.no_grad():
        merged = model.merge_and_unload(safe_merge=True).eval()
    parameters = check_model(merged)
    after_inputs, after = probe_rows(merged, tokenizer)
    comparison = compare_rows(before, after)
    parity = inputs == after_inputs and all(comparison[key] <= bound for key, bound in MERGE_LIMITS.items())
    report = {"schema_version": 1, "base_revision": REVISION, "checkpoint": proof["checkpoint_path"],
              "adapter_file_sha256": proof["adapter_file_sha256"], "comparison_sha256": hash_file(args.results),
              "torch": torch.__version__, "parameters": parameters, "dtype": "torch.bfloat16", "probes": inputs,
              "unmerged_logprobs": before, "merged_logprobs": after, "merge_difference": comparison,
              "merge_limits": MERGE_LIMITS, "parity_pass": parity}
    atomic_write(report_path, canonical_json(report))
    if not parity:
        raise ValueError("Merged BF16 failed the optional export parity thresholds; proof is retained")
    merged.save_pretrained(model_path, safe_serialization=True, max_shard_size="2GB")
    for name in PINNED_ASSETS:
        shutil.copyfile(args.model / name, model_path / name)
    check_static_assets(model_path)
    create_checksums(args.output)


if __name__ == "__main__":
    main()
