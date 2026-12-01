"""Exercise the real pinned TRL loss with short, explicitly synthetic trace inputs."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from spark_opencode_rl.config import atomic_write, canonical_json
from spark_opencode_rl.episode_grpo import EpisodeGRPO
from spark_opencode_rl.traces import Episode, Turn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(20261201)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    base = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=16,
                           vocab_size=128, n_positions=32, use_cache=False,
                           embd_pdrop=0, attn_pdrop=0, resid_pdrop=0,
                           eos_token_id=1, pad_token_id=2, bos_token_id=0))
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["c_attn"],
                                           fan_in_fan_out=True, task_type="CAUSAL_LM")).eval()
    trainer = EpisodeGRPO(model, tokenizer, ["fixture"], args.output, context_limit=32, cpu_fixture=True)
    episodes = []
    for index in range(4):
        distinct = [((3, 4), (9 + index,)), ((3, 33, 4), (21 + index, 25 + index))][:1 + index % 2]
        turns = []
        for j, (prompt, completion) in enumerate(distinct):
            ids = torch.tensor([prompt + completion])
            with torch.no_grad():
                logits = model(ids).logits[0, len(prompt)-1:-1].float().log_softmax(-1)
                values = tuple(logits.gather(-1, torch.tensor(completion).unsqueeze(-1))[:, 0].tolist())
            turns.append(Turn(str(j), "v1", "action", prompt, completion, values,
                              (0,) * len(prompt) + (1,) * len(completion)))
        episodes.append(Episode(str(index), "group", "fixture", "same", "v1", index,
                                index % 2, tuple(turns)))
    result = trainer.update(tuple(episodes))
    assert result["updated"] and result["optimizer_step"] == 1 and result["training_rows"] == 6
    assert result["advantages"][0] < 0 < result["advantages"][1]
    tied = trainer.update(tuple(replace(ep, reward=0.) for ep in episodes))
    assert not tied["updated"] and tied["advantages"] == (0., 0., 0., 0.)
    atomic_write(args.output / "contract.json", canonical_json(
        {"kind": "synthetic_trace_real_upstream_loss_cpu", "mixed": result, "tied": tied}
    ))
    print("Upstream GRPO backward, fork weighting, mixed and tied group behavior verified")


if __name__ == "__main__":
    main()
