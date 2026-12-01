"""Verify the adapter and training checkpoint in a fresh process."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.model import REVISION, adapter_hash, load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", type=Path, default=Path(".cache/upstream/model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-result", type=Path)
    args = parser.parse_args()
    saved = json.loads((args.checkpoint / "manifest.json").read_bytes())
    if saved["base_revision"] != REVISION or saved["optimizer_step"] < 1:
        raise ValueError("Checkpoint does not identify the pinned base and a true update")
    rng = torch.load(args.checkpoint / "training.pt", map_location="cpu", weights_only=True)
    if rng["optimizer_step"] != saved["optimizer_step"] or not rng["optimizer"]["state"]:
        raise ValueError("Checkpoint optimizer does not match the declared update")
    policy, _ = load_policy(args.model, "cpu", enable_lora=False)
    loaded = PeftModel.from_pretrained(policy, args.checkpoint / "adapter", is_trainable=False).eval()
    reloaded_hash = adapter_hash(loaded)
    if reloaded_hash != saved["adapter_sha256"]:
        raise ValueError("Actual reloaded adapter differs from its committed hash")
    record = {"schema_version": 1, "run_id": saved["run_id"], "optimizer_step": saved["optimizer_step"],
              "base_revision": REVISION, "separate_process_reload": True,
              "adapter_sha256": reloaded_hash, "policy": saved["policy"],
              "adapter_file_sha256": hash_file(args.checkpoint / "adapter" / "adapter_model.safetensors"),
              "training_state_sha256": hash_file(args.checkpoint / "training.pt")}
    if args.pilot_result:
        evidence = json.loads(args.pilot_result.read_bytes())
        update = evidence.get("last_update") or {}
        if not evidence.get("pilot_live_update_and_sync") or update.get("policy_after") != saved["policy"]:
            raise ValueError("Pilot evidence does not prove the reloaded policy was used by the next native episode")
        record["pilot_live_update_and_sync"] = True
        record["next_native_episode"] = update["next_native_episode"]
        launch = json.loads((args.pilot_result.parent / "launch.json").read_bytes())
        record["full_precision_bf16_reduction"] = bool(launch.get("full_precision_bf16_reduction"))
        record["turn_limit"] = int(launch.get("turn_limit", 768))
    atomic_write(args.output, canonical_json(record))
    print(canonical_json(record).decode())


if __name__ == "__main__":
    main()
