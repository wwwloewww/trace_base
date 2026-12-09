"""Per-layer native-GQA KV prefixes with checkpoint-safe training caches."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache


def concatenate_static_kv(states):
    """Concatenate already positioned static key/value blocks in slot order."""
    states = list(states)
    if not states:
        raise ValueError("At least one static KV block is required")
    shape = states[0]["keys"].shape
    for state in states:
        if set(state) != {"keys", "values"}:
            raise ValueError("Expected only static keys and values")
        keys, values = state["keys"], state["values"]
        if (keys.ndim != 4 or values.shape != keys.shape or keys.shape[:2] != shape[:2]
                or keys.shape[-1] != shape[-1] or keys.shape[2] < 1):
            raise ValueError("Incompatible static KV dimensions")
    return {key: torch.cat([state[key] for state in states], dim=2) for key in ("keys", "values")}


class ReadOnlyPrefixCache(DynamicCache):
    """Expose prefix + current keys without mutating during recomputation."""
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        return (torch.cat((layer.keys, key_states), dim=-2),
                torch.cat((layer.values, value_states), dim=-2))


class CheckpointDecoder(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.attention_type = getattr(layer, 'attention_type', 'full_attention')
        self.enabled = False

    def forward(self, hidden_states, **kwargs):
        # Calling forward directly avoids the native checkpoint dispatcher,
        # which otherwise drops past_key_values and silently loses the prefix.
        if self.enabled and torch.is_grad_enabled():
            return checkpoint(self.layer.forward, hidden_states,
                              use_reentrant=False, **kwargs)
        return self.layer.forward(hidden_states, **kwargs)


class KVPrefix(nn.Module):
    carrier_type = 'kv_prefix'

    def __init__(self, backbone, slots):
        super().__init__()
        if backbone.config.model_type not in {'qwen3', 'llama', 'qwen2'} or slots < 1:
            raise ValueError('positive Qwen3, Llama or Qwen2 KV prefix required')
        layer_types = getattr(backbone.config, 'layer_types', None)
        if layer_types and any(t != 'full_attention' for t in layer_types):
            raise ValueError('sliding attention prefix not implemented')
        self.backbone = backbone
        backbone.requires_grad_(False)
        backbone.eval()
        backbone.gradient_checkpointing_disable()
        if any(isinstance(layer, CheckpointDecoder) for layer in backbone.model.layers):
            raise ValueError('backbone already owns a KV prefix wrapper')
        backbone.model.layers = nn.ModuleList([CheckpointDecoder(layer) for layer in backbone.model.layers])
        self.slots = slots
        # Historical callers retain the nominal-context guard. A protocol
        # already evaluating full longer prompts can opt into the unchanged HF
        # position computation; this does not modify RoPE or the model config.
        self.allow_context_extrapolation = False

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def enable_gradient_checkpointing(self):
        for layer in self.backbone.model.layers:
            layer.enabled = True

    @property
    def generation_prefix_length(self):
        return self.slots

    def prepare_generation(self,input_ids,attention_mask):
        return {'input_ids':input_ids,
                'attention_mask':torch.cat((attention_mask.new_ones((len(input_ids),self.slots)),attention_mask),dim=-1),
                'position_ids':(attention_mask.long().cumsum(-1)-1).clamp_min(0)+self.slots,
                'past_key_values':self.prefix_cache(len(input_ids),writable=True),'use_cache':True}

    def prefix_cache(self, batch_size, *, writable=False, additional=()):
        states = [module.materialize() for module in (self, *additional)]
        reference = states[0]["keys"]
        for state in states[1:]:
            shape = state["keys"].shape
            if shape[:2] != reference.shape[:2] or shape[-1] != reference.shape[-1]:
                raise ValueError('incompatible prefix dimensions')
        dtype = self.backbone.get_input_embeddings().weight.dtype
        keys = torch.cat([state["keys"] for state in states], dim=-2).to(dtype)
        values = torch.cat([state["values"] for state in states], dim=-2).to(dtype)
        cache_type = DynamicCache if writable else ReadOnlyPrefixCache
        cache = cache_type(config=self.backbone.config)
        # Populate using the normal mutating API before switching to read-only.
        for layer in range(keys.shape[0]):
            DynamicCache.update(cache,keys[layer][None].expand(batch_size,-1,-1,-1),
                         values[layer][None].expand(batch_size,-1,-1,-1),layer)
        return cache

    def hidden_states(self, input_ids, attention_mask, *, additional=()):
        if input_ids.shape != attention_mask.shape:
            raise ValueError('input and mask shape mismatch')
        slots = self.slots+sum(m.slots for m in additional)
        if input_ids.shape[1]+slots > self.backbone.config.max_position_embeddings and not getattr(self,'allow_context_extrapolation',False):
            raise ValueError('prefix plus sequence exceeds native context')
        mask = torch.cat((attention_mask.new_ones((len(input_ids),slots)),attention_mask),dim=-1)
        positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)+slots
        return self.backbone.model(input_ids=input_ids,attention_mask=mask,position_ids=positions,
            past_key_values=self.prefix_cache(len(input_ids),additional=additional),
            use_cache=False).last_hidden_state

    def forward(self, input_ids, attention_mask, *, additional=()):
        return self.backbone.lm_head(self.hidden_states(input_ids,attention_mask,additional=additional))


class FrozenKVPrefix(KVPrefix):
    def __init__(self, backbone, slots=16, *, seed=17):
        super().__init__(backbone, slots)
        config = backbone.config
        shape = (config.num_hidden_layers, config.num_key_value_heads, slots,
                 getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads))
        generator = torch.Generator().manual_seed(seed)
        device = backbone.get_input_embeddings().weight.device
        self.keys = nn.Parameter((torch.randn(shape, generator=generator) * .02).to(device))
        self.values = nn.Parameter((torch.randn(shape, generator=generator) * .02).to(device))

    def adapter_state(self):
        return {"keys": self.keys, "values": self.values}

    def materialize(self):
        return self.adapter_state()
