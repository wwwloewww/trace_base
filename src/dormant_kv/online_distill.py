"""SDFT forward KL on the current student's exact generated token sequence."""

import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace


def completion_forward_kl(
    student: nn.Module,
    teacher: nn.Module,
    student_prompt: torch.Tensor,
    teacher_prompt: torch.Tensor,
    completion: torch.Tensor,
    *,
    temperature: float = 1.0,
    skip_tokens: int = 0,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate one unpadded example, retaining all vocabulary probabilities."""
    if temperature <= 0 or not 0 <= skip_tokens < completion.numel():
        raise ValueError("Temperature must be positive and at least one generated token must be scored")
    if any(tokens.ndim != 1 or not tokens.numel() for tokens in (student_prompt, teacher_prompt, completion)):
        raise ValueError("Expected nonempty one-dimensional prompt and completion token IDs")

    def log_probs(model, prompt):
        # The logit predicting y[0] is at the last position in the prompt.
        inputs = torch.cat((prompt, completion[:-1])).unsqueeze(0)
        logits = model(
            input_ids=inputs, use_cache=False, logits_to_keep=completion.numel() - skip_tokens
        ).logits.float()
        return F.log_softmax(logits / temperature, dim=-1)

    with torch.no_grad():
        targets = log_probs(teacher, teacher_prompt)
    predictions = log_probs(student, student_prompt)
    per_token = F.kl_div(predictions, targets, reduction="none", log_target=True).sum(dim=-1)
    if token_weights is not None:
        if (token_weights.ndim != 1 or token_weights.numel() != completion.numel() - skip_tokens
                or not torch.isfinite(token_weights).all() or (token_weights < 0).any()):
            raise ValueError('Token weights must match all scored completion positions')
        # Divide by the original token count, never sum(weights): otherwise
        # an entirely unclosed 0.05-weight completion would lose attenuation.
        per_token = per_token * token_weights.to(per_token)
    return per_token.mean()


class EMALinear(nn.Module):
    """Teacher projection tracking EMA of the effective student weight in FP32."""

    def __init__(self, frozen_base: nn.Linear):
        super().__init__()
        self.base = frozen_base
        self.register_buffer("delta", torch.zeros_like(frozen_base.weight, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(x, self.delta.to(x.dtype))

    @torch.no_grad()
    def update(self, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float, alpha: float = 0.01):
        if not 0 < alpha <= 1:
            raise ValueError("EMA mixing coefficient must be in (0, 1]")
        # Updating A and B independently would track a different effective weight.
        self.delta.addmm_(lora_b.float(), lora_a.float(), beta=1 - alpha, alpha=alpha * scale)


class PrefixLogits(nn.Module):
    """Apply the ordinary frozen per-layer prefix to the unchanged SDFT loss."""

    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix

    def forward(self, input_ids, *, use_cache, logits_to_keep):
        if use_cache:
            raise ValueError("SDFT scoring requires the read-only KV cache")
        hidden = self.prefix.hidden_states(input_ids, torch.ones_like(input_ids))
        return SimpleNamespace(logits=self.prefix.backbone.lm_head(hidden[:, -logits_to_keep:]))
