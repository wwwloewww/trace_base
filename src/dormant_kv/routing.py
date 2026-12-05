"""Content-key-only routing loss evaluated on frozen post-RoPE contexts."""

import random

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def content_mass(query, real_keys, initial_keys, content_delta, scale):
    """Return the mean last-query mass over heads, differentiating only content_delta."""
    query = query.detach().float()
    real_keys = real_keys.detach().float()
    grouped = query.reshape(real_keys.shape[1], -1, query.shape[-1])
    prompt_scores = grouped @ real_keys[0].transpose(-1, -2)
    initial_keys = initial_keys.detach().float()
    sink_scores = grouped @ initial_keys[:, :1].transpose(-1, -2)
    content_keys = initial_keys[:, 1:] + content_delta
    content_scores = grouped @ content_keys.transpose(-1, -2)
    weights = torch.softmax(torch.cat((sink_scores, content_scores, prompt_scores), dim=-1) * scale, dim=-1)
    return weights[..., 1:content_delta.shape[1] + 1].sum(-1).mean()


class DormantRoute:
    def __init__(self, policy, prefix, negative_pools, lambda_dorm, lambda_wake, tau_wake):
        self.policy = policy
        self.prefix = prefix
        self.negative_pools = tuple(negative_pools)
        self.lambda_dorm = lambda_dorm
        self.lambda_wake = lambda_wake
        self.tau_wake = tau_wake

    def alpha(self, prompt):
        prefix = self.prefix
        native_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
        masses = []

        def capture(layer, query, key, value, mask, *args, **kwargs):
            # The decoder itself is detached. Only the explicit FP32 residual keys
            # in the recomputed attention receive gradients.
            with torch.enable_grad():
                i = layer.layer_idx
                masses.append(content_mass(query[:, :, -1:, :], key[:, :, prefix.slots:, :],
                                           prefix.initial_keys[i], prefix.delta_keys_content[i], layer.scaling))
            return native_sdpa(layer, query, key, value, mask, *args, **kwargs)

        ALL_ATTENTION_FUNCTIONS.register("sdpa", capture)
        try:
            with torch.no_grad():
                ids = self.policy.encode(prompt, False)
                prefix.hidden_states(ids.input_ids, ids.attention_mask)
        finally:
            ALL_ATTENTION_FUNCTIONS.register("sdpa", native_sdpa)
        if len(masses) != prefix.initial_keys.shape[0]:
            raise ValueError("Expected last-position routing mass from every decoder layer")
        return torch.stack(masses).mean()

    def __call__(self, prompt, seed):
        rng = random.Random(seed)
        positive = self.alpha(prompt)
        negative = torch.stack([self.alpha(rng.choice(pool)) for pool in self.negative_pools]).mean()
        loss = self.lambda_dorm * negative + self.lambda_wake * torch.relu(self.tau_wake - positive)
        return loss, positive.detach(), negative.detach()
