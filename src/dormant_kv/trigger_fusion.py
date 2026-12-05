"""Train-only trigger prototypes and deterministic fixed-length KV fusion."""

from time import monotonic

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache

from .baseline import QwenPolicy


@torch.no_grad()
def prompt_vector(model, ids):
    """Pool all real prompt tokens from a bare, cache-free decoder forward."""
    mask = ids.attention_mask.unsqueeze(-1)
    hidden = model.model(input_ids=ids.input_ids, attention_mask=ids.attention_mask,
                         use_cache=False).last_hidden_state.float()
    return F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)


def centered_feature(vector, background):
    return F.normalize(vector.float() - background.float(), dim=-1)


def trigger_weights(feature, prototypes, thresholds, beta):
    logits = (feature @ prototypes.T - thresholds) / beta
    return torch.softmax(torch.cat((logits.new_zeros((*logits.shape[:-1], 1)), logits), dim=-1), dim=-1)


def truncated_boltzmann(margins, beta):
    """Softmax over the null channel and strictly positive margins only."""
    logits = (margins / beta).masked_fill(margins <= 0, -torch.inf)
    null = logits.new_zeros((*logits.shape[:-1], 1))
    return torch.softmax(torch.cat((null, logits), dim=-1), dim=-1)


def pu_active_weights(logits, threshold, beta):
    """Assign null only to an empty set, with no dilution of active modules."""
    active = logits.sigmoid() > threshold
    awake = active.any(dim=-1, keepdim=True)
    scores = (logits / beta).masked_fill(~active, -torch.inf)
    weights = torch.where(awake, scores, 0).softmax(dim=-1).masked_fill(~active, 0)
    return torch.cat(((~awake).to(weights.dtype), weights), dim=-1)


def pu_prompt_features(model, ids):
    hidden = model.model(input_ids=ids.input_ids, attention_mask=ids.attention_mask,
                         use_cache=False).last_hidden_state.float()
    mask = ids.attention_mask.bool()
    positions = mask.long().cumsum(1)

    def pool(which):
        return (hidden * which.unsqueeze(-1)).sum(1) / which.sum(1, keepdim=True)

    full = pool(mask)
    head = pool(mask & (positions <= 64))
    tail = pool(mask & (positions == positions[:, -1:]))
    combined = F.normalize(torch.cat([F.normalize(block, dim=1) for block in (head, tail, full)], dim=1), dim=1)
    return full, combined, F.normalize(pool(mask & (positions <= 48)), dim=1)


def pooled_prompt_features(model, ids):
    hidden = model.model(input_ids=ids.input_ids, attention_mask=ids.attention_mask,
                         use_cache=False).last_hidden_state.float()
    mask = ids.attention_mask.bool()
    full = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    head_mask = mask & (mask.long().cumsum(1) <= 32)
    head = (hidden * head_mask.unsqueeze(-1)).sum(1) / head_mask.sum(1, keepdim=True)
    mixed = F.normalize(F.normalize(head, dim=-1) + F.normalize(full, dim=-1), dim=-1)
    return full, mixed


def fit_ridge_zca(background):
    """Use the thin Gram eigensystem for an exact regularized ZCA operator."""
    mu = background.mean(0)
    x = (background - mu) / (len(background) - 1) ** .5
    eigenvalues, vectors = torch.linalg.eigh(x @ x.T)
    return mu, vectors.T @ x, eigenvalues.clamp_min(0)


def zca_gain(eigenvalues, ridge):
    root = ridge ** .5
    scale = (eigenvalues + ridge).sqrt()
    return -1 / (root * scale * (root + scale))


def whiten_features(features, mu, basis, gain, ridge):
    centered = features.float() - mu
    return F.normalize(centered / ridge ** .5 + ((centered @ basis.T) * gain) @ basis, dim=-1)


def fuse_cache(base, residuals, weights):
    """Reduce in canonical module-ID order for bitwise FP32 permutation invariance."""
    if residuals.keys() != weights.keys():
        raise ValueError("Expected one fusion weight per mounted residual")
    fused = {key: tensor.float().clone() for key, tensor in base.items()}
    for module in sorted(residuals):
        for key, value in fused.items():
            value.add_(residuals[module][key].float() * weights[module])
    return fused


def sparse_cache(base, residuals, weights):
    active = {module: weight for module, weight in weights.items() if weight > 0}
    if not active:
        return base, base
    state = fuse_cache(base, {m: residuals[m] for m in active}, active)
    return state, {key: value.to(base[key].dtype) for key, value in state.items()}


def pu_cache(base, residuals, checkpoint_caches, weights):
    single = [m for m, w in weights.items() if w == 1.0]
    if len(single) == 1 and sum(w > 0 for w in weights.values()) == 1:
        exact = checkpoint_caches[single[0]]
        return exact, exact
    return sparse_cache(base, residuals, weights)


def equal_cache_bits(left, right):
    return all(torch.equal(left[key].contiguous().view(torch.uint8), right[key].contiguous().view(torch.uint8))
               for key in right)


class FusionPolicy(QwenPolicy):
    def __init__(self, model_dir, checkpoint):
        super().__init__(model_dir)
        self.model.requires_grad_(False)
        self.torch.set_float32_matmul_precision("highest")
        tensors = load_file(checkpoint, device=str(self.model.device))
        self.modules_in_order = sorted({name.split(".")[1] for name in tensors if name.startswith("module.")})
        self.base = {key: tensors[f"base.{key}"] for key in ("keys", "values")}
        shape = tuple(self.base["keys"].shape)
        if not self.modules_in_order or shape != (36, 8, 32, 128) or self.base["values"].shape != shape:
            raise ValueError("Invalid fixed 32-slot fusion cache")
        self.residuals = {m: {k: tensors[f"module.{m}.{k}"] for k in self.base} for m in self.modules_in_order}
        self.pu = "pu.pooling" in tensors
        self.pooling = int(tensors["pu.pooling"]) if self.pu else (
            int(tensors["sparse.pooling"]) if "sparse.pooling" in tensors else None)
        if self.pu:
            self.background = tensors["pu.background"]
            self.linear_weights = torch.stack([tensors[f"module.{m}.u"] for m in self.modules_in_order])
            self.biases = torch.stack([tensors[f"module.{m}.b"] for m in self.modules_in_order])
            self.threshold = float(tensors["pu.threshold"])
            self.checkpoint_caches = {m: {k: tensors[f"module.{m}.exact_{k}"] for k in self.base}
                                      for m in self.modules_in_order}
        elif self.pooling is None:
            self.background = tensors["background"]
        else:
            self.zca = (tensors["sparse.mu"], tensors["sparse.basis"], tensors["sparse.gain"],
                        float(tensors["sparse.ridge"]))
        if not self.pu:
            self.prototypes = torch.stack([tensors[f"module.{m}.prototype"] for m in self.modules_in_order])
            self.thresholds = torch.stack([tensors[f"module.{m}.threshold"] for m in self.modules_in_order])
        self.beta = float(tensors["beta"])

    def prepare_turn(self, ids):
        device = self.model.device
        torch.cuda.synchronize(device)
        start = monotonic()
        if self.pu:
            raw = pu_prompt_features(self.model, ids)[self.pooling]
            feature = F.normalize(raw.double() - self.background, dim=-1)
        elif self.pooling is None:
            feature = centered_feature(prompt_vector(self.model, ids), self.background)
        else:
            feature = whiten_features(pooled_prompt_features(self.model, ids)[self.pooling], *self.zca)
        torch.cuda.synchronize(device)
        feature_seconds = monotonic() - start
        slots = self.base["keys"].shape[2]
        if self.pu:
            weights = pu_active_weights(feature @ self.linear_weights.T + self.biases, self.threshold, self.beta)[0]
            state, fused = pu_cache(self.base, self.residuals, self.checkpoint_caches,
                                    dict(zip(self.modules_in_order, weights[1:].tolist(), strict=True)))
        elif self.pooling is None:
            weights = trigger_weights(feature, self.prototypes, self.thresholds, self.beta)[0]
            state = fuse_cache(self.base, self.residuals, dict(zip(self.modules_in_order, weights[1:], strict=True)))
            fused = {key: value.to(self.base[key].dtype) for key, value in state.items()}
        else:
            weights = truncated_boltzmann(feature @ self.prototypes.T - self.thresholds, self.beta)[0]
            state, fused = sparse_cache(self.base, self.residuals, dict(zip(self.modules_in_order, weights[1:].tolist(), strict=True)))
        exact_init = equal_cache_bits(fused, self.base)
        relative_delta = (sum((state[key].float() - self.base[key].float()).square().sum() for key in state)
                          / sum(self.base[key].float().square().sum() for key in state)).sqrt()
        cache = DynamicCache(config=self.model.config)
        for layer in range(fused["keys"].shape[0]):
            cache.update(fused["keys"][layer][None], fused["values"][layer][None], layer)
        scalars = weights.tolist()
        return {
            "input_ids": ids.input_ids,
            "attention_mask": torch.cat((ids.attention_mask.new_ones((1, slots)), ids.attention_mask), -1),
            "position_ids": (ids.attention_mask.long().cumsum(-1) - 1).clamp_min(0) + slots,
            "cache_position": torch.arange(slots, slots + ids.input_ids.shape[1], device=device),
            "past_key_values": cache, "use_cache": True,
        }, {"fusion_weights": dict(zip(self.modules_in_order, scalars[1:], strict=True)),
            "fusion_null_weight": scalars[0], "extra_forward_seconds": feature_seconds,
            "fusion_slots": slots, "fusion_exact_init": exact_init,
            "fusion_relative_delta_l2": float(relative_delta)}
