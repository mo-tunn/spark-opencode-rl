"""Bounded, fixed-shape Spark sampling for exploratory PyTorch/XLA inference."""

import math
import random
import time

import torch
from transformers.cache_utils import Cache, StaticLayer

from .model import Sample
from .traces import InvalidTrace

PREFILL_CHUNK = 128


def causal_masks(keys, positions, dtype, window):
    distance = positions[:, None] - keys[None, :]
    floor = torch.finfo(dtype).min
    return {
        'full_attention': torch.where(distance >= 0, 0., floor).to(dtype)[None, None],
        'sliding_attention': torch.where((distance >= 0) & (distance < window), 0., floor).to(dtype)[None, None],
    }


def sample_static(model, tokenizer, prompt, *, seed, max_new_tokens, context_limit, synchronize):
    if (model.training or not prompt or max_new_tokens < 1 or len(prompt) + max_new_tokens > context_limit
            or context_limit % PREFILL_CHUNK):
        raise InvalidTrace('Static decoder requires eval mode and a chunk-aligned context budget')
    dtype = next(model.parameters()).dtype
    device = model.device
    pad = tokenizer.pad_token_id
    rng = random.Random(seed)
    capacity = min(context_limit, max(256, 1 << (len(prompt) + max_new_tokens - 1).bit_length()))
    cache = Cache(layers=[StaticLayer(capacity) for _ in model.config.layer_types])
    keys = torch.arange(capacity, dtype=torch.long, device=device)
    chunk_offsets = torch.arange(PREFILL_CHUNK, dtype=torch.long, device=device)
    window = model.config.sliding_window

    def forward(data, positions, keep):
        return model(input_ids=data, cache_position=positions, attention_mask=causal_masks(keys, positions, dtype, window),
                     past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0, -1].float()

    started = time.perf_counter()
    tokens, scores = [], []
    with torch.inference_mode():
        for start in range(0, len(prompt), PREFILL_CHUNK):
            chunk = prompt[start:start + PREFILL_CHUNK]
            data = torch.tensor([chunk + (pad,) * (PREFILL_CHUNK - len(chunk))], device=device)
            positions = chunk_offsets + torch.tensor(start, device=device)
            index = torch.tensor([len(chunk) - 1], device=device)
            logits = forward(data, positions, index)
            synchronize()
        prefill = time.perf_counter() - started
        for step in range(max_new_tokens):
            logprobs = logits.log_softmax(0)
            draw = torch.tensor(rng.random(), dtype=torch.float32, device=device)
            token = (logprobs.exp().cumsum(0) < draw).sum().clamp_max(logits.shape[-1] - 1)
            score = logprobs.gather(0, token.reshape(1))[0]
            received = torch.stack((token.float(), score)).cpu().tolist()
            token_id, logprob = int(received[0]), received[1]
            if not math.isfinite(logprob) or logprob > 0:
                raise InvalidTrace('TPU generation returned a nonfinite or invalid log probability')
            tokens.append(token_id)
            scores.append(logprob)
            if token_id == tokenizer.eos_token_id or step + 1 == max_new_tokens:
                break
            positions = torch.tensor([len(prompt) + step], device=device)
            logits = forward(token.reshape(1, 1), positions, 1)
    stopped = tokens[-1] == tokenizer.eos_token_id
    return Sample(prompt, tuple(tokens), tuple(scores), tokenizer.decode(tokens[:-1] if stopped else tokens),
                  'stop' if stopped else 'length', prefill, time.perf_counter() - started - prefill)
