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

_DOMAIN_TEXT = {
    'alfworld': (NEUTRAL_PROMPT.split('user\n', 1)[1].split('<|im_end|>', 1)[0],
                 'Complete the household task.', 'Household'),
    'webshop': ('Assist with the WebShop shopping task. Use page observations and available actions. '
                'Follow the user requirements and choose valid actions very carefully.',
                'Complete the shopping task.', 'Shopping'),
    'bfcl': ('Complete the tool-use task. Choose valid functions and arguments using the supplied schemas.',
             'Use the supplied tools.', 'Tools'),
    'deepplanning': ('Complete the planning task. Query available evidence and satisfy the user constraints.',
                     'Complete the planning task.', 'Planning'),
    'scienceworld': ('Complete the science task. Use observations and available actions to follow the instructions.',
                     'Complete the science task.', 'Science'),
}


def neutral_prompt_ids(tokenizer, slots=32, domain='alfworld', *, model_type=None):
    """Build an exact-budget, complete user chat turn without cutting headers.

    Qwen's historical 32-token ALFWorld/WebShop strings are preserved. Other
    budgets/families use domain-neutral text and ordinary-text suffixes, never
    padding IDs or truncated special tokens. Impossible budgets fail explicitly.
    """
    if type(slots) is not int or slots < 1 or domain not in _DOMAIN_TEXT:
        raise ValueError('Positive integer slots and a supported neutral domain required')
    if model_type is not None and model_type not in {'qwen3', 'qwen2', 'llama'}:
        raise ValueError('Unsupported neutral chat model family')

    def special(token):
        value = tokenizer.convert_tokens_to_ids(token)
        return (value is not None and value != tokenizer.unk_token_id
                and tokenizer.encode(token, add_special_tokens=False) == [value])

    llama = all(special(t) for t in ('<|begin_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>'))
    qwen = all(special(t) for t in ('<|im_start|>', '<|im_end|>'))
    if (model_type == 'llama' or model_type is None and llama) and llama:
        opening = '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'
        closing = '<|eot_id|>';start = '<|begin_of_text|>'
    elif model_type != 'llama' and qwen:
        opening = '<|im_start|>user\n';closing = '<|im_end|>\n';start = '<|im_start|>'
    else:
        raise ValueError('Tokenizer does not expose the required family chat control tokens')

    def encode(body):
        return tokenizer.encode(opening + body + closing, add_special_tokens=False)

    states = {}
    for body in _DOMAIN_TEXT[domain]:
        ids = encode(body)
        if len(ids) == slots:
            assert len(ids) == slots and ids[0] == tokenizer.convert_tokens_to_ids(start)
            return ids
        if len(ids) < slots:
            states.setdefault(len(ids), body)
    # Dynamic programming over token budgets, re-tokenizing complete turns to
    # account for BPE boundaries. Every suffix is ordinary neutral prose.
    suffixes = (' Use available actions.', ' Follow the instructions.', ' Observe carefully.',
                ' Proceed carefully.', ' Proceed.', ' Ready.', ' Proceed', ' OK')
    for size in range(min(states, default=slots), slots):
        if size not in states:
            continue
        for suffix in suffixes:
            body = states[size] + suffix;ids = encode(body);length = len(ids)
            if length == slots:
                assert len(ids) == slots and ids[0] == tokenizer.convert_tokens_to_ids(start)
                return ids
            if size < length < slots:
                states.setdefault(length, body)
    raise ValueError(f'Cannot fit a complete {domain} neutral chat turn into {slots} tokens')


class _FrozenResidualSum(torch.autograd.Function):
    """Preserve the parent's zero bits while retaining d(base+delta)/d(delta)=1."""
    @staticmethod
    def forward(ctx, base, delta):
        ctx.delta_dtype = delta.dtype
        summed = (base + delta).to(base.dtype)
        # IEEE -0 + +0 yields +0. A zero residual must keep the parent's bits.
        return torch.where(delta == 0, base, summed)

    @staticmethod
    def backward(ctx, grad):
        return None, grad.to(ctx.delta_dtype)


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
            if (set(base_state) != {'keys', 'values'}
                    or any(not isinstance(v, torch.Tensor) or v.ndim != 4 for v in base_state.values())):
                raise ValueError('Expected keys/values parent tensors with four dimensions')
            slots = base_state['keys'].shape[2]
            head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
            shape = (config.num_hidden_layers, config.num_key_value_heads, slots, head_dim)
            if slots < 1 or any(v.shape != shape or v.dtype != weight.dtype for v in base_state.values()):
                raise ValueError('Invalid frozen parent cache dimensions or dtype')
            super().__init__(backbone, slots)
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
            return {name: torch.cat((base[:, :, :1], _FrozenResidualSum.apply(base[:, :, 1:], delta)), dim=2)
                    for name, base, delta in (("keys", self.initial_keys, self.delta_keys_content),
                                              ("values", self.initial_values, self.delta_values_content))}
        return {
            "keys": _FrozenResidualSum.apply(self.initial_keys, self.delta_keys),
            "values": _FrozenResidualSum.apply(self.initial_values, self.delta_values),
        }
