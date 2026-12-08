"""Verify the adapter and training checkpoint in a fresh process."""

import argparse
import gzip
import json
import math
from pathlib import Path

import torch
from peft import PeftModel

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.lineage import checkpoint_lineage
from spark_opencode_rl.model import REVISION, adapter_hash, load_policy, prompt_ids, replay_logprobs, Sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", type=Path, default=Path(".cache/upstream/model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-result", type=Path)
    args = parser.parse_args()
    run = args.checkpoint.parent.parent
    verify_checksums(run)
    launch = json.loads((run / "launch.json").read_bytes())
    saved = json.loads((args.checkpoint / "manifest.json").read_bytes())
    if (saved["base_revision"] != REVISION or saved["optimizer_step"] < 1
            or saved["run_id"] != launch["run_id"] or launch["stage"] not in ("pilot", "train")):
        raise ValueError("Checkpoint does not identify the pinned base and a true update")
    records = lambda name: [json.loads(line) for line in (run / name).read_bytes().splitlines()]
    episodes = records("episodes.jsonl")
    lineage = checkpoint_lineage(saved, launch, json.loads((run / "state.json").read_bytes()),
                                 records("optimizer_steps.jsonl"), records("groups.jsonl"), episodes)
    rng = torch.load(args.checkpoint / "training.pt", map_location="cpu", weights_only=True)
    if rng["optimizer_step"] != saved["optimizer_step"] or not rng["optimizer"]["state"]:
        raise ValueError("Checkpoint optimizer does not match the declared update")
    if not rng["torch_rng"].numel() or not rng["cuda_rng"].numel():
        raise ValueError("Checkpoint has an empty RNG state")
    policy, tokenizer = load_policy(args.model, "cpu", enable_lora=False)
    loaded = PeftModel.from_pretrained(policy, args.checkpoint / "adapter", is_trainable=True,
                                       device_map={"": "cpu"}).eval()
    reloaded_hash = adapter_hash(loaded)
    if reloaded_hash != saved["adapter_sha256"]:
        raise ValueError("Actual reloaded adapter differs from its committed hash")
    optimizer = torch.optim.AdamW([param for param in loaded.parameters() if param.requires_grad], lr=1e-5)
    optimizer.load_state_dict(rng["optimizer"])
    if not optimizer.state or not all(
        param.shape == slot["exp_avg"].shape == slot["exp_avg_sq"].shape
        and torch.isfinite(slot["exp_avg"]).all() and torch.isfinite(slot["exp_avg_sq"]).all()
        for param, slot in optimizer.state.items()
    ):
        raise ValueError("Optimizer slots are incompatible with the loaded adapter")
    torch.set_rng_state(rng["torch_rng"])
    prompt = prompt_ids(tokenizer, [{"role": "user", "content": "Say hello."}])
    probe = Sample(prompt, (33,), (0.0,), "", "stop")
    with torch.no_grad():
        with loaded.disable_adapter():
            base_probe = replay_logprobs(loaded, probe).item()
        tuned_probe = replay_logprobs(loaded, probe).item()
        for name, param in loaded.named_parameters():
            if ".lora_" in name:
                param.data = param.data.to(torch.bfloat16)
        eval_adapter_hash = adapter_hash(loaded)
        bf16_probe = replay_logprobs(loaded, probe).item()
    if not all(map(math.isfinite, (base_probe, tuned_probe, bf16_probe))):
        raise ValueError("A checkpoint probe log probability is not finite")
    record = {"schema_version": 1, "run_id": saved["run_id"], "optimizer_step": saved["optimizer_step"],
              "base_revision": REVISION, "separate_process_reload": True,
              "optimizer_loaded_on_cpu": True, "cpu_rng_restored": True,
              "cuda_rng_state_present": True, "base_probe_logprob_cpu": base_probe,
              "adapter_probe_logprob_cpu": tuned_probe,
              "bf16_adapter_probe_logprob_cpu": bf16_probe, "bf16_adapter_sha256": eval_adapter_hash,
              "adapter_sha256": reloaded_hash, "policy": saved["policy"],
              "producer_stage": launch["stage"], "split_sha256": launch["split_sha256"],
              "checkpoint_path": f"{saved['run_id']}/{args.checkpoint.relative_to(run).as_posix()}",
              "adapter_file_sha256": hash_file(args.checkpoint / "adapter" / "adapter_model.safetensors"),
              "training_state_sha256": hash_file(args.checkpoint / "training.pt"), **lineage}
    if args.pilot_result:
        if args.pilot_result.resolve() != (run / "policy_result.json").resolve():
            raise ValueError("Pilot result must belong to the sealed checkpoint run")
        evidence = json.loads(args.pilot_result.read_bytes())
        update = evidence.get("last_update") or {}
        if (not evidence.get("pilot_live_update_and_sync") or update.get("policy_after") != saved["policy"]
                or update.get("next_native_policy") != saved["policy"]
                or update.get("checkpoint") != args.checkpoint.relative_to(run).as_posix()):
            raise ValueError("Pilot evidence does not prove the reloaded policy was used by the next native episode")
        logits = (update["logprob_before"], update["logprob_after"])
        if not all(map(math.isfinite, logits)) or logits[0] == logits[1]:
            raise ValueError("Expected a finite policy change on the deterministic pilot probe")
        episode_id = update["next_native_episode"]
        next_episodes = [ep for ep in episodes if (ep["episode_id"] == episode_id and ep["scored"])]
        if len(next_episodes) != 1 or next_episodes[0]["policy"] != saved["policy"]:
            raise ValueError("No scored post-update episode belongs to the reloaded policy")
        next_trace = run / "traces" / f"{episode_id}.json.gz"
        with gzip.open(next_trace, "rb") as stream:
            captured = json.load(stream)
        calls = captured["engine_calls"]
        if not calls or {call["policy"] for call in calls} != {saved["policy"]}:
            raise ValueError("The sealed OpenCode capture does not identify the reloaded policy")
        record["pilot_live_update_and_sync"] = True
        record["next_native_episode"] = episode_id
        record["next_native_trace_sha256"] = hash_file(next_trace)
        record["full_precision_bf16_reduction"] = bool(launch.get("full_precision_bf16_reduction"))
        worker_manifest = json.loads((run / "manifest.json").read_bytes())
        attention_backend = launch.get("attention_backend", "eager")
        if worker_manifest.get("attention_backend", "eager") != attention_backend:
            raise ValueError("Native pilot worker used an unexpected attention backend")
        record["attention_backend"] = attention_backend
        record["parity_proof_sha256"] = launch.get("parity_proof_sha256")
        record["turn_limit"] = int(launch.get("turn_limit", 768))
        if launch.get("training_runtime"):
            record["training_runtime"] = launch["training_runtime"]
            record["workspace_image"] = launch["workspace_image"]
            record["config_sha256"] = launch["config_sha256"]
    atomic_write(args.output, canonical_json(record))
    print(canonical_json(record).decode())


if __name__ == "__main__":
    main()
