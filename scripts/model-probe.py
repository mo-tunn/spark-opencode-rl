"""Probe the pinned full model. This is a numerical check outside GRPO."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel

from spark_opencode_rl.config import atomic_write, canonical_json, hash_file
from spark_opencode_rl.model import adapter_hash, load_policy, prompt_ids, replay_logprobs, sample
from spark_opencode_rl.traces import parity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.manual_seed(20261201)
    policy, tokenizer = load_policy(args.snapshot, "cpu")
    trainable = [param for param in policy.parameters() if param.requires_grad]
    prompt = prompt_ids(tokenizer, [{"role": "user", "content": "What is 2 plus 2? Answer briefly."}])
    generated = sample(policy, tokenizer, prompt, seed=20261201, max_new_tokens=4, context_limit=64)
    with torch.no_grad():
        before = replay_logprobs(policy, generated)
    measures = parity(generated.logprobs, tuple(before.tolist()), (1,) * len(generated.output_ids))
    initial = adapter_hash(policy)
    optimizer = torch.optim.AdamW(trainable, lr=1e-5)
    loss = -replay_logprobs(policy, generated).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    if not float(norm) > 0 or any(param.grad is not None for param in policy.parameters()
                                  if not param.requires_grad):
        raise ValueError("Expected real LoRA gradients and a frozen base")
    optimizer.step()
    updated = adapter_hash(policy)
    with torch.no_grad():
        after = replay_logprobs(policy, generated)
    if initial == updated:
        raise ValueError("Adapter bytes did not change")
    adapter_dir = args.output / "adapter"
    policy.save_pretrained(adapter_dir, safe_serialization=True)
    trainable_count = sum(p.numel() for p in trainable)
    all_count = sum(p.numel() for p in policy.parameters())
    del optimizer, policy, trainable
    base, _ = load_policy(args.snapshot, "cpu", enable_lora=False)
    loaded = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False).eval()
    with torch.no_grad():
        reloaded = replay_logprobs(loaded, generated)
    if not torch.equal(after, reloaded) or adapter_hash(loaded) != updated:
        raise ValueError("Reload changed the adapter or its behavior")
    record = {
        "kind": "local_bf16_numeric_probe_not_grpo",
        "device": "cpu",
        "trainable_params": trainable_count,
        "total_params": all_count,
        "gradient_norm": float(norm),
        "initial_adapter_sha256": initial,
        "updated_adapter_sha256": updated,
        "sampled_ids": generated.output_ids,
        "prompt_ids": generated.prompt_ids,
        "behavior_logprobs": generated.logprobs,
        "replay_logprobs": before.tolist(),
        "changed_target_logprob_abs_max": (after - before).abs().max().item(),
        "parity": measures,
        "reload_exact": True,
        "adapter_file_sha256": hash_file(adapter_dir / "adapter_model.safetensors"),
    }
    atomic_write(args.output / "probe.json", canonical_json(record))
    print(canonical_json(record).decode())


if __name__ == "__main__":
    main()
