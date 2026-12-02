"""Smoke-test AdamW state continuity from a sealed checkpoint without new training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from spark_opencode_rl.artifacts import verify_checksums
from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.model import REVISION, adapter_hash, load_policy


def once(checkpoint: Path, snapshot: Path, manifest: dict) -> dict:
    import torch
    from peft import PeftModel

    policy, _ = load_policy(snapshot, "cpu", enable_lora=False)
    adapted = PeftModel.from_pretrained(policy, checkpoint / "adapter", is_trainable=True,
                                        device_map={"": "cpu"}).eval()
    before = adapter_hash(adapted)
    if before != manifest["adapter_sha256"]:
        raise ValueError("Reloaded trainable adapter differs from checkpoint identity")
    state = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=True)
    params = [p for p in adapted.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    optimizer.load_state_dict(state["optimizer"])
    slots = [(p, optimizer.state[p]) for p in params if p in optimizer.state]
    if (state["optimizer_step"] != manifest["optimizer_step"] or not slots
            or not state["cuda_rng"].numel() or not state["torch_rng"].numel()):
        raise ValueError("Optimizer or randomness state is missing")
    original_steps = [int(slot["step"].item()) for _, slot in slots]
    torch.set_rng_state(state["torch_rng"])
    rng_probe = hashlib.sha256(torch.rand(8).numpy().tobytes()).hexdigest()
    # No samples or objective. Zero gradients exercise the resumed momentum and weight decay.
    for param, _slot in slots:
        param.grad = torch.zeros_like(param)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    next_steps = [int(slot["step"].item()) for _, slot in slots]
    if next_steps != [step + 1 for step in original_steps]:
        raise ValueError("Resumed AdamW slot counters did not advance exactly once")
    after = adapter_hash(adapted)
    if after == before or any(not torch.isfinite(param).all() for param, _slot in slots):
        raise ValueError("Restored AdamW did not apply a finite update")
    return {"adapter_before_sha256": before, "after_zero_gradient_step_sha256": after,
            "cpu_rng_probe_sha256": rng_probe, "optimizer_slots": len(slots),
            "counter_min_max_before": [min(original_steps), max(original_steps)],
            "counter_min_max_after": [min(next_steps), max(next_steps)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", type=Path, default=Path(".cache/upstream/model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    run = args.checkpoint.parent.parent
    if args.output.resolve().is_relative_to(run.resolve()):
        raise ValueError("Write the resume smoke result outside the sealed run")
    verify_checksums(run)
    manifest = json.loads((args.checkpoint / "manifest.json").read_bytes())
    if manifest["base_revision"] != REVISION or manifest["optimizer_step"] < 1:
        raise ValueError("Resume smoke requires the pinned base and a real learned checkpoint")
    if args.worker:
        import torch

        torch.set_num_threads(8)
        print(canonical_json(once(args.checkpoint, args.model, manifest) | {"torch": torch.__version__}).decode(), end="")
        return

    command = [sys.executable, str(Path(__file__).resolve()), str(args.checkpoint), "--model", str(args.model),
               "--output", str(args.output), "--worker"]
    first, second = (json.loads(subprocess.check_output(command, timeout=240)) for _ in range(2))
    if first != second:
        raise ValueError("Two CPU reloads disagreed on resumed optimizer or randomness state")
    data = {"schema_version": 1, "run_id": manifest["run_id"], "checkpoint": args.checkpoint.name,
            "training_state_sha256": hash_file(args.checkpoint / "training.pt"),
            "checkpoint_inventory_sha256": hash_file(run / "checksums.sha256"),
            "device": "cpu", "identical_reloads": 2, "separate_processes": True,
            "cuda_rng_restored": False, "applied_experimental_training": False, **first}
    atomic_write(args.output, canonical_json(data))
    print(canonical_json(data).decode(), end="")


if __name__ == "__main__":
    main()
