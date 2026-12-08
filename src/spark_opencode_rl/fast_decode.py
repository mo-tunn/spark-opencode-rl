"""Bounded cached Spark decode for an immutable policy on one L40S."""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F
from transformers.cache_utils import Cache, DynamicLayer, DynamicSlidingWindowLayer

from .model import Sample
from .parity_attention import _sdpa_attention
from .traces import InvalidTrace

BACKEND = "l40s_cached"
EOS_POLL_STEPS = 4
MAX_PREFILL_TOKENS = 131072
MAX_PAD_SPREAD = 1024
MAX_CACHED_PROMPT_TOKENS = 8192


class AppendLayer(DynamicLayer):
    """Grow the visible prefix without copying the existing full-attention KV."""

    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity

    def _allocate(self, keys, values):
        self.key_buffer = keys.new_empty((*keys.shape[:-2], self.capacity, keys.shape[-1]))
        self.value_buffer = values.new_empty((*values.shape[:-2], self.capacity, values.shape[-1]))

    def update(self, key_states, value_states, cache_kwargs=None):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        if end > self.capacity:
            raise InvalidTrace("Decode exceeded its reserved KV capacity")
        if not self.is_initialized:
            self.lazy_initialization(key_states)
            self._allocate(key_states, value_states)
        self.key_buffer[..., start:end, :].copy_(key_states)
        self.value_buffer[..., start:end, :].copy_(value_states)
        self.keys = self.key_buffer[..., :end, :]
        self.values = self.value_buffer[..., :end, :]
        return self.keys, self.values

    def batch_repeat_interleave(self, repeats):
        if not self.is_initialized or self.keys.shape[0] != 1:
            raise InvalidTrace("Shared prefill requires one populated KV row")
        # Materialize independent writable rows before any sample is decoded.
        keys = self.keys.expand(repeats, -1, -1, -1)
        values = self.values.expand(repeats, -1, -1, -1)
        self._allocate(keys, values)
        length = keys.shape[-2]
        self.keys = self.key_buffer[..., :length, :].copy_(keys)
        self.values = self.value_buffer[..., :length, :].copy_(values)


def _group_query_heads(query, key):
    # With one query position, grouped heads share its mask. Treat the
    # heads per KV head as independent query rows to avoid replicating K/V.
    return query.reshape(query.shape[0], key.shape[1], -1, query.shape[-1])


def _decode_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0., **kwargs):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if (query.shape[-2] != 1 or dropout or module.num_key_value_groups == 1
            or (attention_mask is not None and attention_mask.shape[1:3] != (1, 1))):
        return _sdpa_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
    if attention_mask is not None:
        width = key.shape[-2]
        attention_mask = attention_mask[..., :width]
        if width % 8 or attention_mask.stride(-1) != 1 or attention_mask.stride(-2) % 8:
            attention_mask = F.pad(attention_mask.contiguous(), (0, -width % 8))[..., :width]
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        result = F.scaled_dot_product_attention(_group_query_heads(query, key), key, value,
                                                attn_mask=attention_mask, scale=scaling)
    return result.reshape(query.shape), None


@contextmanager
def _decode_kernel(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    implementation = sys.modules[type(base).__module__]
    original = implementation.eager_attention_forward
    if original is not _sdpa_attention:
        raise ValueError("Cached L40S decode requires the qualified shared SDPA backend")
    implementation.eager_attention_forward = _decode_attention
    try:
        yield
    finally:
        implementation.eager_attention_forward = original


def prefill_batches(lengths: list[int], revisions: list[str], *,
                    max_cached_prompt_tokens: int | None = None) -> list[list[int]]:
    """Coalesce similar lengths while bounding padded prefill work per forward."""
    batches: list[list[int]] = []
    for index, width in enumerate(lengths):
        if max_cached_prompt_tokens is not None and width > max_cached_prompt_tokens:
            batches.append([index])
            continue
        for batch in batches:
            if max_cached_prompt_tokens is not None and lengths[batch[0]] > max_cached_prompt_tokens:
                continue
            lo = min(width, *(lengths[i] for i in batch))
            hi = max(width, *(lengths[i] for i in batch))
            if (revisions[batch[0]] == revisions[index] and hi - lo <= MAX_PAD_SPREAD
                    and hi * (len(batch) + 1) <= MAX_PREFILL_TOKENS):
                batch.append(index)
                break
        else:
            batches.append([index])
    return batches


def sample_cached(model, tokenizer, prompts: list[tuple[int, ...]], *, seeds: list[int],
                  max_new_tokens: list[int], context_limit: int) -> list[Sample]:
    """Generate exact sampled IDs and logprobs with independent per-row RNGs."""
    size = len(prompts)
    if not size or size > 16 or len(seeds) != size or len(max_new_tokens) != size:
        raise InvalidTrace("Cached decode requires one to sixteen aligned requests")
    if model.training or any(not p or n < 1 or len(p) + n > context_limit
                             for p, n in zip(prompts, max_new_tokens, strict=True)):
        raise InvalidTrace("Cached decode requires eval mode and bounded prompts")
    device = model.device
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    if pad is None:
        raise InvalidTrace("Tokenizer must supply a padding or EOS token")

    width = max(map(len, prompts))
    steps = max(max_new_tokens)
    shared = size > 1 and all(prompt == prompts[0] for prompt in prompts[1:])
    prefill_prompts = prompts[:1] if shared else prompts
    capacity = width + steps - 1
    lengths = torch.tensor([len(p) for p in prompts], dtype=torch.long, device=device)
    limits = torch.tensor(max_new_tokens, dtype=torch.long, device=device)
    prefill_ids = torch.tensor([(pad,) * (width - len(p)) + p for p in prefill_prompts], device=device)
    positions = torch.arange(capacity, device=device)
    mask = torch.zeros((size, capacity), dtype=torch.long, device=device)
    mask[:, :width] = positions[:width] >= (width - lengths[:, None])
    prefill_mask = mask[:len(prefill_prompts), :width]
    prefill_positions = (prefill_mask.cumsum(dim=1) - 1).clamp_min(0)
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    cache = Cache(layers=[DynamicSlidingWindowLayer(model.config.sliding_window)
                          if kind == "sliding_attention" else AppendLayer(capacity)
                          for kind in model.config.layer_types])
    if any(kind not in ("sliding_attention", "full_attention") for kind in model.config.layer_types):
        raise InvalidTrace("Unsupported Spark KV cache layout")
    token_buffer = torch.empty((steps, size), dtype=torch.long, device=device)
    probability_buffer = torch.empty((steps, size), dtype=torch.float32, device=device)
    active = torch.ones(size, dtype=torch.bool, device=device)
    started = time.perf_counter()
    cuda = device.type == "cuda"
    if cuda:
        start_gpu, prefill_gpu = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start_gpu.record()
    with torch.inference_mode(), (_decode_kernel(model) if cuda else nullcontext()):
        logits = model(input_ids=prefill_ids, attention_mask=prefill_mask, position_ids=prefill_positions,
                       cache_position=positions[:width], logits_to_keep=1, past_key_values=cache,
                       use_cache=True).logits[:, -1, :]
        if shared:
            cache.batch_repeat_interleave(size)
            logits = logits.expand(size, -1)
        if cuda:
            prefill_gpu.record()
        prefill = time.perf_counter() - started
        for step in range(steps):
            # A finished row can eventually have no visible keys in the sliding
            # window. Its dummy draws must remain finite and never enter capture.
            logprobs = logits.float().masked_fill(~active[:, None], 0.).log_softmax(dim=-1)
            probs = logprobs.exp()
            drawn = torch.cat([torch.multinomial(probs[row], 1, generator=generator)
                               for row, generator in enumerate(generators)])
            token_buffer[step] = torch.where(active, drawn, pad)
            probability_buffer[step] = logprobs.gather(1, drawn[:, None]).squeeze(1)
            active = active & (step + 1 < limits)
            if eos is not None:
                active = active & drawn.ne(eos)
            if step + 1 == steps or ((step + 1) % EOS_POLL_STEPS == 0 and not active.any().item()):
                break
            mask[:, width + step] = active
            logits = model(input_ids=token_buffer[step, :, None], attention_mask=mask[:, :width + step + 1],
                           position_ids=(lengths + step)[:, None], cache_position=positions[width + step:width + step + 1],
                           past_key_values=cache, logits_to_keep=1, use_cache=True).logits[:, -1, :]
        ids_by_row = token_buffer[:step + 1].T.tolist()
        scores_by_row = probability_buffer[:step + 1].T.tolist()
    if cuda:
        prefill = start_gpu.elapsed_time(prefill_gpu) / 1000
    elapsed = time.perf_counter() - started
    samples = []
    for prompt, ids, scores, limit in zip(prompts, ids_by_row, scores_by_row, max_new_tokens, strict=True):
        ids = ids[:limit]
        stopped = eos is not None and eos in ids
        if stopped:
            ids = ids[:ids.index(eos) + 1]
        samples.append(Sample(prompt, tuple(ids), tuple(scores[:len(ids)]),
                              tokenizer.decode(ids[:-1] if stopped else ids), "stop" if stopped else "length",
                              prefill / size, max(0.0, elapsed - prefill) / size))
    return samples
