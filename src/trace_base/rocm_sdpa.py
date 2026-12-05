"""Use HF's explicit KV-head expansion for ROCm efficient SDPA.

ROCm efficient SDPA requires matching query/key head counts. Preserve the
upstream mask and causal logic; only disable its native enable_gqa shortcut.
Call only inside explicitly efficient teacher/cache worker processes.
"""
def enable_explicit_kv_repeat():
    from transformers.integrations import sdpa_attention
    if not hasattr(sdpa_attention, 'use_gqa_in_sdpa'):
        raise RuntimeError('Unsupported Transformers SDPA GQA dispatch interface')
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False
