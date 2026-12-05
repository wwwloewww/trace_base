"""Fit a KV residual over a neutral prompt cache or a frozen parent module."""

import torch
from torch import nn

from trace_base.kv_prefix import KVPrefix


NEUTRAL_PROMPT = (
    "<|im_start|>user\n"
    "Complete the household task.\n"
    "Recent steps: none.\n"
    "Current observation: you are in a room.\n"
    "Available commands: listed in each state.<|im_end|>\n"
)


def neutral_prompt_ids(tokenizer, slots):
    token_ids = tokenizer.encode(NEUTRAL_PROMPT, add_special_tokens=False)
    if len(token_ids) != slots or token_ids[0] != tokenizer.convert_tokens_to_ids("<|im_start|>"):
        raise ValueError(f"Expected a legal Qwen3 chat prefix of exactly {slots} tokens")
    return token_ids


class ResidualKVPrefix(KVPrefix):
    def __init__(self, backbone, prompt_ids=None, *, freeze_sink=False, base_state=None):
        if (prompt_ids is None) == (base_state is None):
            raise ValueError("Choose either one neutral prompt or one frozen parent KV checkpoint")
        if base_state is None:
            if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
                raise ValueError("Expected one neutral prompt with shape [1, slots]")
            super().__init__(backbone, prompt_ids.shape[1])
            with torch.no_grad():
                cache = self.backbone.model(input_ids=prompt_ids, use_cache=True).past_key_values
                keys = torch.stack([layer.keys[0] for layer in cache.layers])
                values = torch.stack([layer.values[0] for layer in cache.layers])
        else:
            config = backbone.config
            weight = backbone.get_input_embeddings().weight
            shape = (config.num_hidden_layers, config.num_key_value_heads, 32, config.head_dim)
            if set(base_state) != {'keys', 'values'} or any(v.shape != shape or v.dtype != weight.dtype for v in base_state.values()):
                raise ValueError("Invalid frozen 32-slot parent cache")
            super().__init__(backbone, 32)
            keys, values = (base_state[key].detach().to(weight.device).clone() for key in ('keys', 'values'))
        self.register_buffer("initial_keys", keys)
        self.register_buffer("initial_values", values)
        self.freeze_sink = freeze_sink
        if freeze_sink:
            self.delta_keys_content = nn.Parameter(torch.zeros_like(self.initial_keys[:, :, 1:], dtype=torch.float32))
            self.delta_values_content = nn.Parameter(torch.zeros_like(self.initial_values[:, :, 1:], dtype=torch.float32))
        else:
            self.delta_keys = nn.Parameter(torch.zeros_like(self.initial_keys, dtype=torch.float32))
            self.delta_values = nn.Parameter(torch.zeros_like(self.initial_values, dtype=torch.float32))

    def adapter_state(self):
        if self.freeze_sink:
            return {"delta_keys_content": self.delta_keys_content, "delta_values_content": self.delta_values_content}
        return {"delta_keys": self.delta_keys, "delta_values": self.delta_values}

    def materialize(self):
        if self.freeze_sink:
            return {name: torch.cat((base[:, :, :1], (base[:, :, 1:] + delta).to(base.dtype)), dim=2)
                    for name, base, delta in (("keys", self.initial_keys, self.delta_keys_content),
                                              ("values", self.initial_values, self.delta_values_content))}
        return {
            "keys": (self.initial_keys + self.delta_keys).to(self.initial_keys.dtype),
            "values": (self.initial_values + self.delta_values).to(self.initial_values.dtype),
        }
