"""Train-only ALFWorld last-query and stage-matched ZCA diagnostics."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .baseline import QwenPolicy
from .calibrate_fusion import FAMILIES


RIDGES = (0.01, 0.1)
TEMPERATURES = (0.02, 0.03, 0.05)
POOLS = ('full', 'task_history_observation')
RULES = {'p20_p85': (.20, .85), 'p15_p90': (.15, .90)}
COUNTS = {'Clean': 49, 'Heat': 43, 'Cool': 47, 'PickTwo': 43}


def read_verified(folder, filename, digest):
    raw = (folder / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Input digest mismatch: {filename}')
    return [json.loads(line) for line in raw.splitlines()]


def tokenize(policy, cases):
    prompts = [case['prompt'] for case in cases]
    texts = [policy.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
             tokenize=False, add_generation_prompt=True, enable_thinking=False) for prompt in prompts]
    starts = torch.tensor([text.index(prompt) for text, prompt in zip(texts, prompts, strict=True)])
    stops = starts + torch.tensor([prompt.rindex('\nAvailable commands:\n') for prompt in prompts])
    ids = policy.tokenizer(texts, padding=True, return_offsets_mapping=True, add_special_tokens=False,
                           return_tensors='pt')
    offsets = ids.pop('offset_mapping')
    retained = (offsets[..., 0] >= starts[:, None]) & (offsets[..., 1] <= stops[:, None])
    retained &= (offsets[..., 1] > offsets[..., 0]) & ids.attention_mask.bool()
    if not retained.any(dim=1).all():
        raise ValueError('Empty task/history/observation token span')
    return ids.to(policy.model.device), retained.to(policy.model.device)


@contextmanager
def observe_attention(record):
    native = ALL_ATTENTION_FUNCTIONS['sdpa']

    def wrapped(layer, query, key, value, mask, *args, **kwargs):
        record(layer, query, key)
        return native(layer, query, key, value, mask, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS.register('sdpa', wrapped)
    try:
        yield
    finally:
        ALL_ATTENTION_FUNCTIONS.register('sdpa', native)


def gather_last(query, last):
    return query.transpose(1, 2)[torch.arange(query.size(0), device=query.device), last]


def attention_masses(query, key, allowed, scale, slots):
    groups = key.shape[1]
    grouped = query.reshape(query.shape[0], groups, -1, query.shape[-1]).float()
    scores = torch.einsum('bgnd,bgtd->bgnt', grouped, key.float()).flatten(1, 2)
    scores = scores * scale
    weights = torch.softmax(scores.masked_fill(~allowed[:, None, :], -torch.inf), dim=-1)
    content = weights[..., 1:slots].unflatten(-1, (len(FAMILIES), 31)).sum(-1)
    return content


def batch_features(policy, cases, prefix=None):
    ids, retained = tokenize(policy, cases)
    mask = ids.attention_mask
    last = mask.sum(-1) - 1
    recorded = {}
    slots = 0 if prefix is None else prefix['keys'].shape[2]
    allowed = torch.cat((mask.new_ones((len(cases), slots)), mask), dim=-1).bool()
    model = policy.model.model

    def record(layer, query, key):
        q = gather_last(query, last)
        if prefix is None:
            recorded[layer.layer_idx] = q.flatten(1).float()
        else:
            if key.shape[-2] != allowed.shape[-1]:
                raise ValueError('Unexpected post-RoPE full key length')
            recorded[layer.layer_idx] = attention_masses(q, key, allowed, layer.scaling, slots)

    with observe_attention(record):
        if prefix is None:
            hidden = model(**ids, use_cache=False).last_hidden_state.float()
        else:
            cache = DynamicCache(config=policy.model.config)
            for layer, (key, value) in enumerate(zip(prefix['keys'], prefix['values'], strict=True)):
                cache.update(key[None].expand(len(cases), -1, -1, -1),
                             value[None].expand(len(cases), -1, -1, -1), layer)
            positions = torch.arange(slots, slots + mask.shape[-1], device=mask.device)
            model(input_ids=ids.input_ids, attention_mask=allowed.long(),
                  position_ids=positions.expand(len(cases), -1), past_key_values=cache, use_cache=True)
    if set(recorded) != set(range(policy.model.config.num_hidden_layers)):
        raise ValueError('Post-RoPE capture must cover all decoder layers')
    observed = torch.stack([recorded[layer] for layer in sorted(recorded)], dim=1).cpu()
    if prefix is not None:
        return observed
    pooled = [((hidden * span.unsqueeze(-1)).sum(1) / span.sum(1, keepdim=True)).cpu()
              for span in (mask.bool(), retained)]
    return observed, torch.stack(pooled, dim=1), ids.input_ids.gather(1, last[:, None]).flatten().cpu()


def collect(policy, cases, batch_size, prefix=None):
    order = sorted(range(len(cases)), key=lambda index: len(cases[index]['prompt']))
    chunks = []
    for start in range(0, len(cases), batch_size):
        batch = [cases[index] for index in order[start:start + batch_size]]
        observed = batch_features(policy, batch, prefix)
        chunks.append((observed,) if prefix is not None else observed)
    restore = torch.tensor(order).argsort()
    return tuple(torch.cat(parts)[restore] for parts in zip(*chunks, strict=True))


def regularized_whiten(background, samples, ridges=RIDGES):
    """Apply exact ridge ZCA via the background Gram eigensystem."""
    mu = background.mean(0)
    x = (background - mu) / ((len(background) - 1) ** .5)
    eigenvalues, vectors = torch.linalg.eigh(x @ x.T)
    basis = vectors.T @ x
    centered = torch.cat((background - mu, samples - mu))
    low_rank = centered @ basis.T
    for ridge in ridges:
        base = ridge ** .5
        roots = (eigenvalues.clamp_min(0) + ridge).sqrt()
        gain = -1 / (base * roots * (base + roots))
        transformed = F.normalize(centered / base + (low_rank * gain) @ basis, dim=1)
        yield ridge, transformed[:len(background)], transformed[len(background):]


def own_prototype(features):
    total = features.sum(0)
    loo = F.normalize(total - features, dim=1)
    return F.normalize(total, dim=0), (features * loo).sum(1).clamp(-1, 1)


def prototype_scores(features, labels):
    result = torch.empty((len(features), len(FAMILIES)))
    for i in range(len(FAMILIES)):
        own = labels == i
        prototype, scores = own_prototype(features[own])
        result[:, i] = (features @ prototype).clamp(-1, 1)
        result[own, i] = scores
    return result


def classification(predicted, labels):
    confusion = torch.bincount(labels * len(FAMILIES) + predicted,
                               minlength=len(FAMILIES) ** 2).reshape(len(FAMILIES), -1)
    return {'accuracy': float((predicted == labels).float().mean()), 'confusion': confusion.tolist()}


def query_metrics(features, labels):
    similarity = (features @ features.T).clamp(-1, 1)
    diagonal = torch.eye(len(labels), dtype=torch.bool)
    same = labels[:, None] == labels
    positive = float(similarity[same & ~diagonal].mean())
    negative = float(similarity[~same].mean())
    nearest = similarity.masked_fill(diagonal, -torch.inf).argmax(1)
    return {'prototype': classification(prototype_scores(features, labels).argmax(1), labels),
            'nearest_neighbor': classification(labels[nearest], labels),
            'within_cosine': positive, 'between_cosine': negative, 'sep': positive - negative}


def calibrate(background, features, labels):
    scores = torch.empty((len(labels), len(FAMILIES)))
    thresholds = {name: [] for name in RULES}
    for i in range(len(FAMILIES)):
        own = labels == i
        prototype, loo = own_prototype(features[own])
        bg = (background @ prototype).clamp(-1, 1)
        scores[:, i] = (features @ prototype).clamp(-1, 1)
        scores[own, i] = loo
        cap = torch.nextafter(torch.quantile(loo, .50), loo.new_tensor(-torch.inf))
        for name, (pos, neg) in RULES.items():
            proposed = .5 * (torch.quantile(loo, pos) + torch.quantile(bg, neg))
            value = torch.minimum(cap, proposed)
            thresholds[name].append({'threshold': float(value), 'positive_p50': float(torch.quantile(loo, .50)),
                                     'unclipped': float(proposed)})
    for rule, records in thresholds.items():
        threshold = scores.new_tensor([r['threshold'] for r in records])
        for beta in TEMPERATURES:
            logits = (scores - threshold) / beta
            logits = torch.cat((logits.new_zeros((len(logits), 1)), logits), dim=1)
            weights = logits.softmax(1)
            families = []
            for i in range(len(FAMILIES)):
                own = labels == i
                others = [j for j in range(len(FAMILIES)) if j != i]
                removed = logits[own][:, [0, *[j + 1 for j in others]]].softmax(1)[:, 0]
                families.append({'mean_weights': weights[own, 1:].mean(0).tolist(),
                                 'null_weight': float(weights[own, 0].mean()),
                                 'removed_null': float(removed.mean()),
                                 'removed_null_ge_80': float((removed >= .80).float().mean())})
            target = min(f['mean_weights'][i] for i, f in enumerate(families))
            off = max(w for i, f in enumerate(families) for j, w in enumerate(f['mean_weights']) if i != j)
            null = min(f['removed_null'] for f in families)
            yield {'rule': rule, 'beta': beta, 'thresholds': records, 'families': families,
                   'min_target': target, 'max_off': off, 'min_removed_null': null,
                   'targets_met': target >= .80 and off < .05 and null >= .80}


def share_sink(model_dir, checkpoints, device):
    states = []
    for family in FAMILIES:
        path = model_dir / f'{family.lower()}.safetensors'
        if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoints[family]['sha256']:
            raise ValueError(f'Checkpoint hash changed for {family}')
        states.append(load_file(path))
    prefix = {}
    for key in ('keys', 'values'):
        sink = states[0][key][:, :, :1]
        if any(s[key].shape != (36, 8, 32, 128) or s[key].dtype != torch.bfloat16
               or not torch.equal(s[key][:, :, :1], sink) for s in states):
            raise ValueError('Expected BF16 checkpoints sharing frozen sink slot 0')
        prefix[key] = torch.cat([sink, *[s[key][:, :, 1:] for s in states]], dim=2).to(device)
    return prefix


def attention_summary(masses, labels):
    def matrices(values):
        absolute = torch.stack([values[labels == i].mean(0) for i in range(len(FAMILIES))])
        conditional = absolute / absolute.sum(-1, keepdim=True).clamp_min(1e-30)
        return {'absolute': absolute.tolist(), 'conditional': conditional.tolist(),
                'conditional_top_module_accuracy': float((values.argmax(1) == labels).float().mean())}

    per_layer = masses.mean(2)
    activity = masses.sum(-1).mean(0)
    top = activity.flatten().topk(12).indices
    active = [(int(index) // masses.shape[2], int(index) % masses.shape[2]) for index in top]
    active_by_sample = masses.flatten(1, 2).index_select(1, top)
    return {'layers': [matrices(per_layer[:, i]) for i in range(per_layer.shape[1])],
            'all_layers': matrices(per_layer.mean(1)), 'layers_24_35': matrices(per_layer[:, 24:36].mean(1)),
            'top_active_heads': {'heads': active, **matrices(active_by_sample.mean(1))}}


@torch.inference_mode()
def run(args):
    started = monotonic()
    spec = json.loads(args.spec.read_text())
    if spec['split'] != 'train' or spec['gpus'] != 1:
        raise ValueError('Gate 2-Probe is train-only and single-GPU')
    folder = args.spec.parent
    background = read_verified(folder, 'background.jsonl', spec['background_sha256'])
    cases = []
    for f, expected in COUNTS.items():
        group = read_verified(folder, f'{f.lower()}.jsonl', spec['cohorts'][f])
        if len(group) != expected or any(r['family'] != f for r in group):
            raise ValueError(f'Unexpected frozen cohort for {f}')
        cases.extend({'task_id': r['task_id'], 'step': r['step'], 'family': f, 'prompt': r['student_prompt']} for r in group)
    if (len(background) != 256 or len({(r['task_id'], r['step']) for r in background}) != 256
            or any(set(r) != {'task_id', 'step', 'prompt'} or r['step'] < 2 for r in background)
            or {r['task_id'] for r in cases} & {r['task_id'] for r in background}):
        raise ValueError('Expected 256 unique, anonymous multi-step background states on disjoint tasks')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or 'MI308X' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected one visible MI308X')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(8)
    policy = QwenPolicy(args.model_dir)
    policy.model.requires_grad_(False)
    policy.tokenizer.padding_side = 'right'
    cfg = policy.model.config
    if (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) != (36, 32, 8, 128):
        raise ValueError('Unexpected Qwen3-8B architecture')
    first, _ = tokenize(policy, cases[:1])
    torch.testing.assert_close(first.input_ids, policy.encode(cases[0]['prompt'], False).input_ids)
    labels = torch.tensor([FAMILIES.index(r['family']) for r in cases])
    queries, pooled, last = collect(policy, cases + background, 8)
    print('Captured bare features', queries.shape, flush=True)
    prefix = share_sink(args.model_dir, spec['checkpoints'], policy.model.device)
    masses, = collect(policy, cases, 8, prefix)
    if not torch.isfinite(masses).all() or float(masses.sum(-1).max()) > 1.00001:
        raise ValueError('Invalid native attention mass')
    print('Captured checkpoint content masses', masses.shape, flush=True)
    n = len(cases)
    layers = []
    for i in range(cfg.num_hidden_layers):
        samples, backgrounds = queries[:n, i], queries[n:, i]
        passes = {'cosine': query_metrics(F.normalize(samples, dim=1), labels)}
        for ridge, _, feature in regularized_whiten(backgrounds, samples):
            passes[f'zca_{ridge:g}'] = query_metrics(feature, labels)
        layers.append(passes)
    gates = []
    for i, name in enumerate(POOLS):
        for ridge, bg, feature in regularized_whiten(pooled[n:, i], pooled[:n, i]):
            gates.extend({'pooling': name, 'ridge': ridge, **row} for row in calibrate(bg, feature, labels))
    result = {'split': 'train', 'spec': spec, 'family_order': FAMILIES,
              'device': torch.cuda.get_device_name(), 'visible_gpus': torch.cuda.device_count(),
              'positive_count': n, 'background_count': len(background),
              'positive_steps': {f: [r['step'] for r in cases if r['family'] == f] for f in FAMILIES},
              'background_steps': [r['step'] for r in background],
              'last_token_ids': sorted(set(last[:n].tolist())),
              'query_layers': layers, 'attention': attention_summary(masses, labels),
              'fusion_candidates': gates, 'targets_met': any(g['targets_met'] for g in gates),
              'seconds': monotonic() - started}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'gate2-probe.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
