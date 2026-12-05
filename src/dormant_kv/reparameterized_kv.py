"""Train Qwen3 KV prefixes through the backbone's frozen key/value projections."""

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from trace_base.kv_prefix import KVPrefix


class ReparameterizedKVPrefix(KVPrefix):
    def __init__(self, backbone, slots, *, width=512, seed=17):
        super().__init__(backbone, slots)
        config = backbone.config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.key_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        embedding = backbone.get_input_embeddings().weight
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.slot_embeddings = nn.Parameter(torch.randn(slots, width, dtype=torch.float32) * 0.02)
            self.mlp = nn.Sequential(
                nn.Linear(width, width, dtype=torch.float32),
                nn.Tanh(),
                nn.Linear(width, self.num_layers * self.hidden_size, dtype=torch.float32, bias=False),
            )
        self.slot_embeddings = nn.Parameter(self.slot_embeddings.to(embedding.device))
        self.mlp.to(embedding.device)

    def adapter_state(self):
        return {"slot_embeddings": self.slot_embeddings, **dict(self.mlp.named_parameters(prefix="mlp"))}

    def materialize(self):
        embedding = self.backbone.get_input_embeddings().weight
        hidden = self.mlp(self.slot_embeddings).reshape(1, self.slots, self.num_layers, self.hidden_size)
        hidden = hidden.to(embedding.dtype)
        positions = torch.arange(self.slots, device=hidden.device).unsqueeze(0)
        cos, sin = self.backbone.model.rotary_emb(hidden[:, :, 0], positions)
        shape = (1, self.slots, self.key_heads, self.head_dim)
        keys, values = [], []
        for index, decoder in enumerate(self.backbone.model.layers):
            layer = decoder.layer
            attention = layer.self_attn
            normalized = layer.input_layernorm(hidden[:, :, index])
            key = attention.k_norm(attention.k_proj(normalized).reshape(shape)).transpose(1, 2)
            _, rotated_key = apply_rotary_pos_emb(key, key, cos, sin)
            keys.append(rotated_key.squeeze(0))
            values.append(attention.v_proj(normalized).reshape(shape).transpose(1, 2).squeeze(0))
        return {"keys": torch.stack(keys), "values": torch.stack(values)}
