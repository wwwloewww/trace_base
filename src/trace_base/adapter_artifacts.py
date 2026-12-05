"""Load checked D5 adapter artifacts, optionally composing skills without updates."""
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from .soft_prompt import FrozenSoftPrompt
from .kv_prefix import FrozenKVPrefix
from .lora import FrozenLoRA


def load_d5_adapters(backbone, tokenizer, artifacts):
    """artifacts is an ordered list of (path, expected training identity).

    Composition preserves order for input/KV prefixes. LoRA uses concatenated
    low-rank factors, exactly representing the sum of the two rank updates.
    Backbones must already be verified against the pinned student manifest.
    """
    if not artifacts:
        raise ValueError('at least one adapter artifact required')
    states=[]
    carrier=None
    for path,identity in artifacts:
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            meta=handle.metadata()
        if not isinstance(meta,dict) or meta != {'identity':identity,'carrier':meta.get('carrier'),'format':'d5-adapter-v1'}:
            raise ValueError('adapter identity or format mismatch')
        if carrier is not None and meta['carrier'] != carrier:
            raise ValueError('cannot combine different carrier types')
        carrier=meta['carrier']
        state=load_file(str(path))
        if not state or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()):
            raise ValueError('adapter tensors must be finite FP32')
        states.append(state)
    if any(set(s)!=set(states[0]) for s in states):
        raise ValueError('adapter parameter names differ')
    if carrier=='soft_prompt':
        if set(states[0]) != {'prompt'}:
            raise ValueError('invalid soft prompt state')
        combined={'prompt':torch.cat([s['prompt'] for s in states],dim=0)}
        adapter=FrozenSoftPrompt(backbone,len(combined['prompt']),seed=17,
            special_token_ids=tokenizer.all_special_ids,
            system_header_ids=tokenizer.encode('<|im_start|>system\n',add_special_tokens=False))
    elif carrier=='kv_prefix':
        if set(states[0]) != {'keys','values'}:
            raise ValueError('invalid KV prefix state')
        combined={k:torch.cat([s[k] for s in states],dim=-2) for k in ('keys','values')}
        adapter=FrozenKVPrefix(backbone,combined['keys'].shape[-2])
    elif carrier=='lora':
        combined={}
        for name in states[0]:
            if not name.endswith(('lora_a','lora_b')):
                raise ValueError('unexpected LoRA state tensor')
            combined[name]=torch.cat([s[name] for s in states],dim=0 if name.endswith('lora_a') else 1)
        ranks={tensor.shape[0] for name,tensor in combined.items() if name.endswith('lora_a')}
        if len(ranks)!=1:
            raise ValueError('inconsistent composed LoRA ranks')
        rank=ranks.pop()
        # D5's frozen LoRA protocol is alpha/rank = 32/16 = 2.
        adapter=FrozenLoRA(backbone,rank=rank,alpha=2*rank)
    else:
        raise ValueError('unknown D5 carrier')
    parameters={name:p for name,p in adapter.named_parameters() if p.requires_grad}
    if set(parameters)!=set(combined):
        raise ValueError('artifact does not match instantiated adapter')
    with torch.no_grad():
        for name,parameter in parameters.items():
            if parameter.shape != combined[name].shape:
                raise ValueError('adapter tensor shape mismatch')
            parameter.copy_(combined[name].to(parameter.device))
    adapter.eval()
    return adapter
