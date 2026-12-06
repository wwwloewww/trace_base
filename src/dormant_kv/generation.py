"""Shared native-cache generation for Qwen3, Llama-3.1 and Qwen2.5.

HF advances cache_position and the attention mask, but leaves caller-provided
position_ids unchanged. Derive positions from the growing mask on every token.
During inference, native checkpoint layers must not discard past_key_values.
"""
from contextlib import contextmanager
import torch


def normalize_generation_inputs(prepared):
    """Copy an initial HF generation request without persisting position_ids."""
    prepared = dict(prepared)
    prepared.pop('position_ids', None)
    cache = prepared.get('past_key_values')
    if cache is not None and prepared.get('cache_position') is None:
        ids = prepared['input_ids']
        offset = cache.get_seq_length()
        # input_ids contain only the new prompt, not virtual cached slots.
        prepared['cache_position'] = torch.arange(offset, offset + ids.shape[1], device=ids.device)
    return prepared


def prepare_generation_inputs(input_ids, attention_mask=None, *, prefix=None):
    """Prepare bare or native-KV/LoRA inputs; supports left-padded batches."""
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    prepared = (prefix.prepare_generation(input_ids, attention_mask) if prefix is not None
                else {'input_ids': input_ids, 'attention_mask': attention_mask, 'use_cache': True})
    return normalize_generation_inputs(prepared)


def policy_generation_inputs(policy, ids):
    """Preserve legacy prepare_turn metadata, including routed-prefix callers."""
    prepared, metadata = policy.prepare_turn(ids)
    return normalize_generation_inputs(prepared), metadata


def generation_inputs(policy, ids):
    """Backward-compatible W2 helper returning just the prepared request."""
    return policy_generation_inputs(policy, ids)[0]


@contextmanager
def inference_checkpointing_disabled(model):
    """Restore all checkpoint flags even when generation raises an exception."""
    states = [(module, module.gradient_checkpointing) for module in model.modules()
              if hasattr(module, 'gradient_checkpointing')]
    try:
        for module, _ in states:
            module.gradient_checkpointing = False
        yield
    finally:
        for module, value in states:
            module.gradient_checkpointing = value


def generate_with_cache(model, **kwargs):
    """Run inference without disabling subsequent checkpointed training."""
    with torch.inference_mode(), inference_checkpointing_disabled(model):
        return model.generate(**normalize_generation_inputs(kwargs))
