"""Measure exact selected-query attention on the native Qwen3 GQA cache."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from trace_base.kv_prefix import KVPrefix

from .baseline import QwenPolicy


@torch.no_grad()
def measure_attention(prefix, input_ids, prompt_length, positions, *, block_size=32, groups=None):
    """Return attention masses by cache group, followed by prompt and generated context."""
    widths = tuple(groups) if groups is not None else (1, block_size - 1) * 4
    slots = sum(widths)
    if prefix.slots != slots or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("The probe expects one sequence and a matching prefix partition")
    positions = torch.as_tensor(positions, device=input_ids.device, dtype=torch.long)
    if not (0 < prompt_length <= input_ids.shape[1] and positions.numel()):
        raise ValueError("Expected a nonempty prompt and selected query positions")
    native_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    layers = {}

    def record(module, query, key, value, attention_mask, *args, **kwargs):
        if key.shape[-2] != slots + input_ids.shape[1] or query.shape[-2] != input_ids.shape[1]:
            raise ValueError("Unexpected cached attention dimensions")
        heads_per_group, remainder = divmod(query.shape[1], key.shape[1])
        if remainder or not math.isclose(module.scaling, query.shape[-1] ** -0.5):
            raise ValueError("Unexpected GQA head layout or score scale")
        q = query.index_select(-2, positions).float()
        k = key.repeat_interleave(heads_per_group, dim=1).float()
        allowed = torch.arange(key.shape[-2], device=key.device)[None, :] <= (slots + positions[:, None])
        if attention_mask is None:
            raise ValueError("The cached forward must provide its causal mask")
        mask = attention_mask[..., :key.shape[-2]].expand(1, -1, query.shape[-2], -1)
        mask = mask.index_select(-2, positions)
        observed = mask if mask.dtype == torch.bool else mask == 0
        if not torch.equal(observed, allowed.expand_as(observed)):
            raise ValueError("Native SDPA mask disagrees with the expected prefix-offset mask")
        weights = torch.softmax((q @ k.transpose(-1, -2) * module.scaling).masked_fill(~allowed, -torch.inf), dim=-1)
        prefix_masses = torch.stack([group.sum(-1) for group in weights[..., :slots].split(widths, dim=-1)], dim=-1)
        prompt = weights[..., slots:slots + prompt_length].sum(-1, keepdim=True)
        generated = weights[..., slots + prompt_length:].sum(-1, keepdim=True)
        layers[module.layer_idx] = torch.cat((prefix_masses, prompt, generated), dim=-1).mean((0, 1))
        return native_sdpa(module, query, key, value, attention_mask, *args, **kwargs)

    # Keep the native SDPA forward and mask dispatch. Only observe its inputs in this single-process probe.
    ALL_ATTENTION_FUNCTIONS.register("sdpa", record)
    try:
        prefix.hidden_states(input_ids, torch.ones_like(input_ids))
    finally:
        ALL_ATTENTION_FUNCTIONS.register("sdpa", native_sdpa)
    count = prefix.backbone.config.num_hidden_layers
    if set(layers) != set(range(count)):
        raise ValueError("Attention probe did not observe every decoder layer")
    result = torch.stack([layers[index] for index in range(count)])
    torch.testing.assert_close(result.sum(-1), torch.ones_like(result[..., 0]), atol=2e-6, rtol=0)
    return result


class StaticProbePrefix(KVPrefix):
    """Swap frozen diagnostic caches of different lengths on one loaded backbone."""

    def __init__(self, backbone, state):
        super().__init__(backbone, state["keys"].shape[2])
        self.register_buffer("keys", None)
        self.register_buffer("values", None)
        self.load_cache(state)

    def load_cache(self, state):
        keys, values = state["keys"], state["values"]
        if keys.shape != values.shape or keys.ndim != 4:
            raise ValueError("Invalid static diagnostic cache")
        self.slots = keys.shape[2]
        self.keys = keys.to(self.backbone.device)
        self.values = values.to(self.backbone.device)

    def materialize(self):
        return {"keys": self.keys, "values": self.values}


@torch.no_grad()
def run_shared_sink(args):
    cases = [json.loads(line) for line in args.observations.read_text().splitlines()]
    torch.set_float32_matmul_precision("highest")
    policy = QwenPolicy(args.model_dir)
    shared = load_file(args.model_dir / "shared.safetensors")
    prefix = StaticProbePrefix(policy.model, shared)
    variants = [("shared", shared, (1, 31, 31, 31, 31))]
    if args.shared_reference != "none":
        widths = (1, 31) if args.shared_reference == "single" else (1, 31, 31, 31, 31)
        variants.append((args.shared_reference, load_file(args.model_dir / f"{args.shared_reference}.safetensors"),
                         widths))
    eos = policy.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    args.output.mkdir(parents=True, exist_ok=False)
    for variant, state, widths in variants:
        prefix.load_cache(state)
        with (args.output / f"{variant}.jsonl").open("x") as handle:
            for case in cases:
                prompt = policy.encode(case["prompt"], False).input_ids
                response = case["token_ids"]
                if response and response[-1] in eos:
                    response = response[:-1]
                length = prompt.shape[1]
                ids = torch.cat((prompt, prompt.new_tensor([response])), dim=1)
                action_count = len(response) if case["parsed_action"] else 0
                masses = measure_attention(prefix, ids, length, range(length - 1, length + action_count),
                                           groups=widths)
                result = {key: case[key] for key in ("task_id", "family", "scope", "turn_index")}
                result.update(prompt_tokens=length, action_tokens=action_count, decision=masses[:, 0].tolist(),
                              action=masses[:, 1:].mean(1).tolist() if action_count else None)
                handle.write(json.dumps(result) + "\n")


@torch.no_grad()
def run_shared_preflight(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    cases = [json.loads(line) for line in args.observations.read_text().splitlines()]
    samples = {}
    for case in cases:
        if case["scope"] == "initial":
            samples.setdefault(case["family"], case)
    if len(samples) != 4:
        raise ValueError("Expected an initial state for each of the four families")
    policy = QwenPolicy(args.model_dir)
    initial = load_file(args.model_dir / "shared.safetensors")
    mean = load_file(args.model_dir / "mean.safetensors")
    if any(not torch.equal(initial[key][:, :, 1:], mean[key][:, :, 1:]) for key in initial):
        raise ValueError("The mean-sink control changed the content slots")
    reverse = {}
    for key, value in initial.items():
        content = value[:, :, 1:].unflatten(2, (4, 31)).flip(2).flatten(2, 3)
        reverse[key] = torch.cat((value[:, :, :1], content), dim=2)
    prefix = StaticProbePrefix(policy.model, initial)
    torch.set_float32_matmul_precision("highest")
    rows = []
    for precision, dtype in (("bf16_native", torch.bfloat16), ("fp32_math", torch.float32)):
        policy.model.to(dtype=dtype)
        for family, case in samples.items():
            ids = policy.encode(case["prompt"], False).input_ids
            logits = {}
            configurations = [("init", initial), ("mean", mean)]
            if precision == "fp32_math":
                configurations.append(("reverse", reverse))
            for name, state in configurations:
                prefix.load_cache(state)
                with sdpa_kernel(SDPBackend.MATH) if precision == "fp32_math" else nullcontext():
                    hidden = prefix.hidden_states(ids, torch.ones_like(ids))
                    logits[name] = policy.model.lm_head(hidden[:, -1]).float()
            for name, candidate in logits.items():
                if name == "init":
                    continue
                base = logits["init"]
                error = (candidate - base).abs().flatten()
                result = {"family": family, "task_id": case["task_id"], "precision": precision,
                          "candidate": name, "max_abs_error": float(error.max()),
                          "mean_abs_error": float(error.mean()), "p99_abs_error": float(error.quantile(.99)),
                          "init_top1": int(base.argmax()), "candidate_top1": int(candidate.argmax())}
                if name == "reverse":
                    result.update(atol=0.002, rtol=0.0002, outside_tolerance=int(
                        (~torch.isclose(base, candidate, atol=0.002, rtol=0.0002)).sum()))
                rows.append(result)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "shared-sink-preflight.json").write_text(json.dumps(rows, indent=2) + "\n")


@torch.no_grad()
def run(args):
    cases = [json.loads(line) for line in args.observations.read_text().splitlines()]
    policy = QwenPolicy(args.model_dir, kv_checkpoint=args.model_dir / "concat.safetensors")
    if (policy.model.config.num_hidden_layers, policy.model.config.num_attention_heads,
            policy.model.config.num_key_value_heads, policy.model.config.head_dim) != (36, 32, 8, 128):
        raise ValueError("Expected the frozen Qwen3-8B GQA architecture")
    targets = policy.prefix.adapter_state()
    eos = policy.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    args.output.mkdir(parents=True, exist_ok=False)
    prepared = []
    for case in cases:
        response = case["token_ids"]
        if response and response[-1] in eos:
            response = response[:-1]
        prompt = policy.encode(case["prompt"], False).input_ids
        prepared.append((case, prompt, response))
    first = prepared[0][1]
    mask = torch.ones_like(first)
    expected = policy.model.lm_head(policy.prefix.hidden_states(first, mask)[:, -1]).float()
    for parameter in targets.values():
        parameter.copy_(parameter.unflatten(2, (4, 32)).flip(2).flatten(2, 3))
    reversed_logits = policy.model.lm_head(policy.prefix.hidden_states(first, mask)[:, -1]).float()
    atol, rtol = 0.03125, 0.016
    close = torch.isclose(expected, reversed_logits, atol=atol, rtol=rtol)
    (args.output / "permutation.json").write_text(json.dumps({
        "task_id": prepared[0][0]["task_id"], "dtype": "BF16", "atol": atol, "rtol": rtol,
        "matches": bool(close.all()), "outside_tolerance": int((~close).sum()),
        "max_abs_logit_error": float((expected - reversed_logits).abs().max()),
    }, indent=2) + "\n")
    for variant in ("concat", "initx4"):
        state = load_file(args.model_dir / f"{variant}.safetensors")
        for name, target in targets.items():
            target.copy_(state[name])
        with (args.output / f"{variant}.jsonl").open("x") as handle:
            for case, prompt, reply in prepared:
                length = prompt.shape[1]
                ids = torch.cat((prompt, prompt.new_tensor([reply])), dim=1)
                # Use actual generated action-reply tokens (including markup), but exclude EOS and unparsed replies.
                action_count = len(reply) if case["parsed_action"] else 0
                positions = list(range(length - 1, length + action_count))
                masses = measure_attention(policy.prefix, ids, length, positions)
                if variant == "initx4":
                    blocks = masses[..., :8].unflatten(-1, (4, 2))
                    torch.testing.assert_close(blocks, blocks[..., :1, :].expand_as(blocks), atol=2e-7, rtol=0)
                result = {key: case[key] for key in ("task_id", "family", "scope", "turn_index")}
                result.update(prompt_tokens=length, action_tokens=action_count,
                              decision=masses[:, 0].tolist(),
                              action=masses[:, 1:].mean(1).tolist() if action_count else None)
                handle.write(json.dumps(result) + "\n")


@torch.no_grad()
def run_precision_check(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    cases = [json.loads(line) for line in args.observations.read_text().splitlines()]
    representatives = {}
    for case in cases:
        if case["scope"] == "initial":
            representatives.setdefault(case["family"], case)
    if len(representatives) != 4:
        raise ValueError("One initial prompt for each task family is required")
    path = args.model_dir / "concat.safetensors"
    policy = QwenPolicy(args.model_dir, kv_checkpoint=path)
    forward = load_file(path)
    reverse = {key: value.unflatten(2, (4, 32)).flip(2).flatten(2, 3) for key, value in forward.items()}
    torch.set_float32_matmul_precision("highest")
    results = []
    for name, dtype, math_only, atol, rtol in (
        ("bf16_native", torch.bfloat16, False, 0.03125, 0.016),
        ("bf16_math", torch.bfloat16, True, 0.03125, 0.016),
        ("fp32_math", torch.float32, True, 0.002, 0.0002),
    ):
        policy.model.to(dtype=dtype)
        for family, case in representatives.items():
            ids = policy.encode(case["prompt"], False).input_ids
            logits = []
            for state in (forward, reverse):
                for key, parameter in policy.prefix.adapter_state().items():
                    parameter.copy_(state[key])
                with sdpa_kernel(SDPBackend.MATH) if math_only else nullcontext():
                    hidden = policy.prefix.hidden_states(ids, torch.ones_like(ids))
                    logits.append(policy.model.lm_head(hidden[:, -1]).float())
            a, b = logits
            error = (a - b).abs().flatten()
            close = torch.isclose(a, b, atol=atol, rtol=rtol)
            results.append({"mode": name, "task_id": case["task_id"], "family": family,
                            "atol": atol, "rtol": rtol, "max_abs_error": float(error.max()),
                            "mean_abs_error": float(error.mean()), "p99_abs_error": float(error.quantile(.99)),
                            "outside_tolerance": int((~close).sum()), "vocabulary_size": a.numel(),
                            "same_argmax": int(a.argmax()) == int(b.argmax())})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "permutation-precision.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared-reference", choices=("single", "dormant", "none"), default="single")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--precision-check", action="store_true")
    mode.add_argument("--shared-sink", action="store_true")
    mode.add_argument("--shared-preflight", action="store_true")
    args = parser.parse_args()
    if args.shared_sink:
        run_shared_sink(args)
    elif args.shared_preflight:
        run_shared_preflight(args)
    elif args.precision_check:
        run_precision_check(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
