from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .config import hash_file
from .traces import InvalidTrace

REPOSITORY = "XHToken/Spark-X2.6-1.7B"
REVISION = "0e60633b345b19ba9f56ed1fda197acd271e8546"
TARGETS = ("q_k_v_proj", "g_proj", "out_proj", "gate_proj", "up_proj", "down_proj")
SNAPSHOT_HASHES = {
    "chat_template.jinja": "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929",
    "config.json": "16aa5d3619d0d893e7157f2499675430844eb7b383c80ecc1b3e8e8928a75d52",
    "configuration_spark.py": "02218597240490f490659b184052db940b08163ff9c3af7b7e59323f6f963722",
    "generation_config.json": "804a5276a9d237600688267dd2bf6f9d4129ec21faf417f870d5d52b32ad9e6c",
    "modeling_spark.py": "9cf0d1ad2b54b9f7088792779ddd8b5cb4d4fe63bfea054da7f2dd16362bcaf4",
    "model.safetensors.index.json": "cc2b212985f5d0469bf926903e4bd7ee81856687baa0c6c6b55ff200d4cdc63f",
    "tokenizer_config.json": "57b385dcc2ad031aef4a3786e97cd9a832ecb839cb27ed2cd829d627c90e1bfd",
    "tokenizer.json": "710cce15cf3565674c499f9413997c6e8101f2bdd96245cff8f0311fb501248c",
    "model-00001-of-00002.safetensors": "4461aaca4cac9b394ed951697e95a6da3c8952ed5976bbc162c5b085bdc0924a",
    "model-00002-of-00002.safetensors": "aea734125f5ac9c460847b33836977fe6afa68861b2d687f82bfe7d2b544d699",
}


@dataclass(frozen=True)
class Sample:
    prompt_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    text: str
    stop: str
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0


def verify_snapshot(snapshot: Path) -> None:
    for name, digest in SNAPSHOT_HASHES.items():
        if hash_file(snapshot / name) != digest:
            raise ValueError(f"Spark snapshot differs from pinned bytes: {name}")


def load_policy(snapshot: Path, device: str, *, enable_lora: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_snapshot(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="eager", device_map={"": device},
    )
    matching = [(name, module) for name, module in model.named_modules()
                if name.rsplit(".", 1)[-1] in TARGETS]
    for target in TARGETS:
        layers = [module for name, module in matching if name.rsplit(".", 1)[-1] == target]
        if len(layers) != model.config.num_hidden_layers or any(
            not isinstance(layer, torch.nn.Linear) for layer in layers
        ):
            raise ValueError(f"Unexpected Spark LoRA map for {target}")
    model.requires_grad_(False)
    if enable_lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0,
            bias="none", target_modules=list(TARGETS),
        ))
        trainable = [name for name, tensor in model.named_parameters() if tensor.requires_grad]
        if len(trainable) != 2 * len(matching) or any(".lora_" not in name for name in trainable):
            raise ValueError("Unexpected trainable parameters")
    return model.eval(), tokenizer


def prompt_ids(tokenizer, messages: list[dict], tools: list[dict] | None = None, *,
               enable_thinking: bool = False, reasoning_effort: str = "high") -> tuple[int, ...]:
    if reasoning_effort not in {"low", "high"}:
        raise ValueError("Spark reasoning_effort must be low or high")
    normalized = []
    for message in messages:
        message = dict(message)
        calls = []
        for call in message.get("tool_calls") or []:
            function = dict(call["function"])
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise InvalidTrace("Spark tool arguments must be JSON objects")
            calls.append(dict(call, function=dict(function, arguments=arguments)))
        if calls:
            message["tool_calls"] = calls
        normalized.append(message)
    return tuple(tokenizer.apply_chat_template(
        normalized, tools=tools, add_generation_prompt=True,
        enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
    ))


def sample(model, tokenizer, prompt: tuple[int, ...], *, seed: int, max_new_tokens: int,
           context_limit: int) -> Sample:
    import torch
    from transformers import GenerationConfig

    if not prompt or max_new_tokens < 1 or max_new_tokens + len(prompt) > context_limit:
        raise InvalidTrace("Generation would exceed the context limit")
    if model.training:
        raise ValueError("Policy must be in eval mode during sampling")
    input_ids = torch.tensor([prompt], device=model.device)
    generation = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True, output_scores=True, use_cache=True,
    )
    cuda_devices = [model.device.index or 0] if model.device.type == "cuda" else []
    started = time.perf_counter()
    timing = _FirstLogitsTimer(started)
    with torch.inference_mode(), torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.default_generators[cuda_devices[0]].manual_seed(seed)
        output = model.generate(input_ids, generation_config=generation, use_model_defaults=False,
                                attention_mask=torch.ones_like(input_ids), logits_processor=[timing])
        generated = output.sequences[0, len(prompt):]
        if len(output.scores) != len(generated) or not len(generated):
            raise InvalidTrace("Generation scores are missing or misaligned")
        logprobs = _sampled_logprobs(output.scores, generated)
        tokens = tuple(generated.tolist())
    stop = "stop" if tokens[-1] == tokenizer.eos_token_id else "length"
    visible_tokens = tokens[:-1] if stop == "stop" else tokens
    elapsed = time.perf_counter() - started
    prefill = max(0.0, timing.first_logits_at - started) if timing.first_logits_at else elapsed
    return Sample(prompt, tokens, logprobs, tokenizer.decode(visible_tokens), stop,
                  prefill, max(0.0, elapsed - prefill))


def _sampled_logprobs(scores, generated) -> tuple[float, ...]:
    """Read sampled logprobs from HF generation scores with one host transfer."""
    import torch

    # Bound the temporary full-vocabulary tensors even for long completions.
    chunk_size = 32
    selected = []
    for start in range(0, len(scores), chunk_size):
        end = min(start + chunk_size, len(scores))
        logits = torch.cat(scores[start:end], dim=0).float()
        token_ids = generated[start:end].unsqueeze(-1)
        selected.append(logits.log_softmax(dim=-1).gather(-1, token_ids).squeeze(-1))
    return tuple(torch.cat(selected).tolist())


class _FirstLogitsTimer:
    """Observe the first post-prefill logits without changing their values."""

    def __init__(self, started: float):
        self.started = started
        self.first_logits_at: float | None = None

    def __call__(self, _input_ids, scores):
        if self.first_logits_at is None:
            self.first_logits_at = time.perf_counter()
        return scores


def sample_batch(model, tokenizer, prompts: list[tuple[int, ...]], *, seeds: list[int],
                 max_new_tokens: list[int], context_limit: int) -> list[Sample]:
    """Seed-isolated cached decoding for a dynamically assembled microbatch.

    The HF continuous-batching path depends on paged-attention model hooks that
    the pinned Spark remote-code implementation does not expose. This explicit
    dense-cache microbatch keeps one RNG per request and returns each sampled
    token's probability from the exact batched logits used for sampling.
    """
    import torch

    size = len(prompts)
    if size < 2 or len(seeds) != size or len(max_new_tokens) != size:
        raise ValueError("Batched sampling requires at least two aligned requests")
    if model.training:
        raise ValueError("Policy must be in eval mode during sampling")
    if any(not p or n < 1 or len(p) + n > context_limit
           for p, n in zip(prompts, max_new_tokens, strict=True)):
        raise InvalidTrace("Batched generation exceeds the configured context limit")
    device = model.device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Batched prompts require a pad or EOS token ID")
    width = max(map(len, prompts))
    input_ids = torch.full((size, width), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((size, width), dtype=torch.long, device=device)
    prompt_lengths = torch.tensor([len(p) for p in prompts], dtype=torch.long, device=device)
    for row, prompt in enumerate(prompts):
        start = width - len(prompt)
        input_ids[row, start:] = torch.tensor(prompt, dtype=torch.long, device=device)
        attention_mask[row, start:] = 1
    position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)
    generators = [torch.Generator(device=device).manual_seed(int(seed)) for seed in seeds]
    output_ids: list[list[int]] = [[] for _ in prompts]
    output_logprobs: list[list[torch.Tensor]] = [[] for _ in prompts]
    active = [True] * size
    pad_token = torch.full((1,), pad_id, dtype=torch.long, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        prefill_result = model(input_ids=input_ids, attention_mask=attention_mask,
                               position_ids=position_ids,
                               cache_position=torch.arange(width, device=device),
                               logits_to_keep=1, use_cache=True)
        prefill_seconds = time.perf_counter() - started
        past_key_values = prefill_result.past_key_values
        logits = prefill_result.logits[:, -1, :].float()
        for step in range(max(max_new_tokens)):
            sampled = []
            for row in range(size):
                if not active[row]:
                    sampled.append(pad_token)
                    continue
                row_logits = logits[row]
                row_logprobs = torch.log_softmax(row_logits, dim=-1)
                token = torch.multinomial(row_logprobs.exp(), 1, generator=generators[row])
                sampled.append(token)
                output_logprobs[row].append(row_logprobs.gather(0, token))

            next_tokens = torch.cat(sampled)
            next_active = active.copy()
            for row, token in enumerate(next_tokens.tolist()):
                if not active[row]:
                    continue
                output_ids[row].append(token)
                if token == tokenizer.eos_token_id or len(output_ids[row]) >= max_new_tokens[row]:
                    next_active[row] = False
            if not any(next_active):
                break
            attention_mask = torch.cat((attention_mask, torch.tensor(
                [next_active], dtype=torch.long, device=device).T), dim=1)
            position_ids = (prompt_lengths + torch.tensor(
                [len(ids) - 1 for ids in output_ids], dtype=torch.long, device=device)).unsqueeze(1)
            decoded = model(input_ids=next_tokens.unsqueeze(1), attention_mask=attention_mask,
                            position_ids=position_ids,
                            cache_position=torch.tensor([width + step], device=device),
                            past_key_values=past_key_values, logits_to_keep=1, use_cache=True)
            past_key_values = decoded.past_key_values
            logits = decoded.logits[:, -1, :].float()
            active = next_active
        captured_logprobs = [tuple(torch.cat(row).tolist()) if row else () for row in output_logprobs]
    decode_seconds = max(0.0, time.perf_counter() - started - prefill_seconds)
    results = []
    for prompt, tokens, logprobs in zip(prompts, output_ids, captured_logprobs, strict=True):
        if not tokens or len(tokens) != len(logprobs):
            raise InvalidTrace("Batched generation scores are missing or misaligned")
        stop = "stop" if tokens[-1] == tokenizer.eos_token_id else "length"
        visible = tokens[:-1] if stop == "stop" else tokens
        results.append(Sample(tuple(prompt), tuple(tokens), logprobs,
                              tokenizer.decode(visible), stop,
                              prefill_seconds / size, decode_seconds / size))
    return results


def replay_logprobs(model, sample: Sample):
    """Compute log probabilities from the exact causal prefix and sampled IDs."""
    import torch

    ids = torch.tensor([sample.prompt_ids + sample.output_ids], device=model.device)
    count = len(sample.output_ids)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   logits_to_keep=count + 1, use_cache=False).logits[0, :-1]
    targets = ids[0, -count:]
    return logits.float().log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def adapter_hash(model) -> str:
    import torch
    from peft import get_peft_model_state_dict

    digest = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model).items()):
        cpu = tensor.detach().contiguous().cpu()
        digest.update(name.encode() + b"\0")
        digest.update(str((tuple(cpu.shape), cpu.dtype)).encode() + b"\0")
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
