"""Candidate shared attention path for Spark sampling, replay, and backprop."""

from contextlib import contextmanager
import sys


def _sdpa_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0., **kwargs):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    key = key.repeat_interleave(module.num_key_value_groups, dim=1)
    value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    if attention_mask is not None:
        size = key.size(-2)
        attention_mask = attention_mask[..., :size]
        # Efficient SDPA requires the bias rows to have an aligned stride, even
        # for decode steps where the logical KV length is not a multiple of 8.
        if size % 8 or attention_mask.stride(-1) != 1 or attention_mask.stride(-2) % 8:
            attention_mask = F.pad(attention_mask.contiguous(), (0, -size % 8))[..., :size]
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        result = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                                dropout_p=dropout, scale=scaling)
    return result, None


@contextmanager
def shared_attention(base_model):
    """Select one backend explicitly; a missing efficient kernel fails closed."""
    if type(base_model).__name__ != 'Spark2_5ForCausalLM':
        raise ValueError('Expected the pinned Spark implementation')
    implementation = sys.modules[type(base_model).__module__]
    original = implementation.eager_attention_forward
    if original.__module__ != implementation.__name__:
        raise ValueError('Spark attention was already replaced')
    implementation.eager_attention_forward = _sdpa_attention
    try:
        yield
    finally:
        implementation.eager_attention_forward = original
