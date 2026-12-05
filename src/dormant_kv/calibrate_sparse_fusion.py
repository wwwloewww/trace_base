"""Calibrate sparse 32-slot fusion with the frozen train-only Gate 2-Probe cohorts."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .baseline import QwenPolicy
from .calibrate_fusion import FAMILIES
from .trigger_fusion import (equal_cache_bits, fit_ridge_zca, pooled_prompt_features, sparse_cache,
                             truncated_boltzmann, whiten_features, zca_gain)


COUNTS = {'Clean': 49, 'Heat': 43, 'Cool': 47, 'PickTwo': 43}
POOLS = ('full', 'head32_plus_full')
RIDGES = (.05, .10, .20)
THRESHOLDS = ((.80, .55), (.85, .55), (.85, .60), (.90, .60))
TEMPERATURES = (.01, .02)
BACKGROUND_SHA = '0d70198d64eaf668f8a01ffb7402ef99d7d9ba284b41ee9c791827104e4dbc15'


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Input digest mismatch: {path.name}')
    return raw


def read_rows(folder, name, digest):
    return [json.loads(line) for line in verified_bytes(folder / name, digest).splitlines()]


def get_inputs(spec, folder):
    if (spec['split'], spec['gpus'], spec['background_sha256']) != ('train', 1, BACKGROUND_SHA):
        raise ValueError('Expected one MI308X and the frozen Gate 2-Probe background')
    background = read_rows(folder, 'background.jsonl', BACKGROUND_SHA)
    cohorts = {f: read_rows(folder, f'{f.lower()}.jsonl', spec['cohorts'][f]['sha256']) for f in FAMILIES}
    positives = {row['task_id'] for cohort in cohorts.values() for row in cohort}
    if (len(background) != 256 or len({(r['task_id'], r['step']) for r in background}) != 256
            or any(r['step'] < 2 or set(r) != {'task_id', 'prompt', 'step'} for r in background)
            or len(positives) != 94 or positives & {r['task_id'] for r in background}):
        raise ValueError('Unexpected frozen training cohorts or overlap')
    for f, cohort in cohorts.items():
        if len(cohort) != COUNTS[f] or any(r['family'] != f or r['terminal_reward'] != 1 for r in cohort):
            raise ValueError(f'Invalid frozen training examples for {f}')
    return background, cohorts


def prompt_features(policy, prompts, batch_size=8):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    chunks = []
    for i in range(0, len(order), batch_size):
        batch = [[{'role': 'user', 'content': prompts[j]}] for j in order[i:i + batch_size]]
        ids = policy.tokenizer.apply_chat_template(batch, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, padding=True, return_dict=True,
                                                  return_tensors='pt').to(policy.model.device)
        chunks.append(torch.stack(pooled_prompt_features(policy.model, ids), dim=1).cpu())
    return torch.cat(chunks)[torch.tensor(order).argsort()]


def loto_scores(features, task_ids):
    """Every example of the held task is excluded from its prototype."""
    tasks = list(dict.fromkeys(task_ids))
    if len(tasks) < 2:
        raise ValueError('LOTO requires distinct training task IDs')
    scores = features.new_empty(len(features))
    for task in tasks:
        held = torch.tensor([name == task for name in task_ids], device=features.device)
        prototype = F.normalize(features[~held].mean(0), dim=0)
        scores[held] = features[held] @ prototype
    return scores.clamp(-1, 1)


def describe_module(features, task_ids, background):
    prototype = F.normalize(features.mean(0), dim=0)
    return {'prototype': prototype, 'positive': loto_scores(features, task_ids),
            'negative': (background @ prototype).clamp(-1, 1)}


def make_scores(modules, features):
    columns = []
    starts = [0]
    for family in FAMILIES:
        own = modules[family]['positive']
        starts.append(starts[-1] + len(own))
    for family, start, stop in zip(FAMILIES, starts[:-1], starts[1:], strict=True):
        spec = modules[family]
        scores = (features @ spec['prototype']).clamp(-1, 1)
        scores[start:stop] = spec['positive']
        columns.append(scores)
    return torch.stack(columns, dim=1), {f: slice(a, b) for f, a, b in zip(FAMILIES, starts[:-1], starts[1:], strict=True)}


def module_threshold(module, q_bg, alpha):
    background = torch.quantile(module['negative'], q_bg)
    positive = torch.quantile(module['positive'], .50)
    return {'threshold': float(torch.maximum(background, alpha * positive)),
            'background_quantile': float(background), 'positive_loto_median': float(positive),
            'positive_floor': float(alpha * positive)}


def threshold_gate(min_target, max_off, min_removed_null):
    return min_target >= .80 and max_off < .05 and min_removed_null >= .80


def select_candidate(candidates):
    """Freeze the highest worst-family wake among passing rows, then lowest spill."""
    passing = [row for row in candidates if row['targets_met']]
    return min(passing, key=lambda r: (-r['min_target'], r['max_off'], -r['min_removed_null']), default=None)


def cache_exact_fraction(base, residuals, mounted, weights):
    exact = 0
    for row in weights.tolist():
        _, cache = sparse_cache(base, residuals, dict(zip(mounted, row, strict=True)))
        exact += cache is base or equal_cache_bits(cache, base)
    return exact / len(weights)


def evaluate(scores, family_ranges, thresholds, beta, base, residuals):
    margins = scores - scores.new_tensor([thresholds[f]['threshold'] for f in FAMILIES])
    weights = truncated_boltzmann(margins, beta)
    rows = {}
    for column, (family, indices) in enumerate(family_ranges.items()):
        kept = [i for i in range(len(FAMILIES)) if i != column]
        mounted = [FAMILIES[i] for i in kept]
        removed = truncated_boltzmann(margins[indices][:, kept], beta)
        null_only = ~(margins[indices][:, kept] > 0).any(1)
        if not torch.equal(removed[:, 0] == 1, null_only) or torch.count_nonzero(removed[null_only, 1:]):
            raise ValueError('Inactive set must map to exact null')
        rows[family] = {
            'states': len(removed), 'mean_weights': dict(zip(FAMILIES, weights[indices, 1:].mean(0).tolist())),
            'null_weight': float(weights[indices, 0].mean()),
            'removed_null_weight': float(removed[:, 0].mean()),
            'removed_null_only_fraction': float(null_only.float().mean()),
            'removed_exact_init_fraction': cache_exact_fraction(base, residuals, mounted, removed[:, 1:]),
        }
    target = min(row['mean_weights'][f] for f, row in rows.items())
    off = max(weight for f, row in rows.items() for module, weight in row['mean_weights'].items() if module != f)
    null = min(row['removed_null_weight'] for row in rows.values())
    return {'families': rows, 'min_target': target, 'max_off': off, 'min_removed_null': null,
            'targets_met': threshold_gate(target, off, null)}


def checkpoint_tensors(folder, spec, device):
    initial = folder / 'initial.safetensors'
    verified_bytes(initial, spec['initial_sha256'])
    base = load_file(initial, device=str(device))
    residuals = {}
    for family in FAMILIES:
        path = folder / f'{family.lower()}.safetensors'
        verified_bytes(path, spec['cohorts'][family]['checkpoint_sha256'])
        state = load_file(path, device=str(device))
        if any(v.dtype != torch.bfloat16 or v.shape != (36, 8, 32, 128)
               or state[k].dtype != v.dtype or state[k].shape != v.shape for k, v in base.items()):
            raise ValueError(f'Unexpected Gate 1B-final checkpoint geometry for {family}')
        residuals[family] = {k: state[k].float() - v.float() for k, v in base.items()}
    return base, residuals


def export_assets(output, base, residuals, lock, modules, zca):
    mu, basis, gain, _ = zca
    tensors = {'sparse.pooling': torch.tensor(POOLS.index(lock['pooling'])),
               'sparse.mu': mu, 'sparse.basis': basis, 'sparse.gain': gain,
               'sparse.ridge': torch.tensor(lock['ridge'], dtype=torch.float64),
               'beta': torch.tensor(lock['beta'], dtype=torch.float64)}
    tensors.update({f'base.{key}': value.cpu() for key, value in base.items()})
    for family in FAMILIES:
        prefix = f'module.{family}'
        tensors.update({f'{prefix}.{key}': value.cpu() for key, value in residuals[family].items()})
        tensors[f'{prefix}.prototype'] = modules[family]['prototype']
        tensors[f'{prefix}.threshold'] = torch.tensor(lock['thresholds'][family]['threshold'], dtype=torch.float32)
    artifacts = {}
    for stage, exported in (('full', tensors), ('hot', {k: v for k, v in tensors.items() if not k.startswith('module.Heat.')})):
        path = output / f'fusion-{stage}.safetensors'
        save_file(exported, path)
        artifacts[stage] = hashlib.sha256(path.read_bytes()).hexdigest()
    return artifacts


@torch.inference_mode()
def run(args):
    start = monotonic()
    spec = json.loads(args.spec.read_text())
    background, cohorts = get_inputs(spec, args.spec.parent)
    if torch.cuda.device_count() != 1 or 'MI308X' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected one visible MI308X')
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('highest')
    policy = QwenPolicy(args.model_dir)
    policy.model.requires_grad_(False)
    policy.tokenizer.padding_side = 'right'
    base, residuals = checkpoint_tensors(args.model_dir, spec, policy.model.device)
    positives = [row for members in cohorts.values() for row in members]
    pooled = prompt_features(policy, [r['prompt'] for r in background] + [r['student_prompt'] for r in positives])
    print('Pooled frozen bare backbone features', pooled.shape, flush=True)
    results = []
    assets = {}
    for index, pooling in enumerate(POOLS):
        bg, cohort = pooled[:len(background), index], pooled[len(background):, index]
        mu, basis, eigenvalues = fit_ridge_zca(bg)
        for ridge in RIDGES:
            gain = zca_gain(eigenvalues, ridge)
            zca = (mu, basis, gain, ridge)
            white_bg, white_cohort = whiten_features(bg, *zca), whiten_features(cohort, *zca)
            split = white_cohort.split([len(rows) for rows in cohorts.values()])
            modules = {f: describe_module(features, [row['task_id'] for row in cohorts[f]], white_bg)
                       for f, features in zip(cohorts, split, strict=True)}
            assets[(pooling, ridge)] = modules, zca
            scores, ranges = make_scores(modules, white_cohort)
            for q_bg, alpha in THRESHOLDS:
                thresholds = {f: module_threshold(m, q_bg, alpha) for f, m in modules.items()}
                for beta in TEMPERATURES:
                    metrics = evaluate(scores, ranges, thresholds, beta, base, residuals)
                    results.append({'pooling': pooling, 'ridge': ridge, 'q_bg': q_bg, 'alpha': alpha,
                                    'beta': beta, 'thresholds': thresholds, **metrics})
            print(pooling, ridge, 'completed', flush=True)
    lock = select_candidate(results)
    args.output.mkdir(parents=True, exist_ok=False)
    artifacts = export_assets(args.output, base, residuals, lock, *assets[(lock['pooling'], lock['ridge'])]) if lock else {}
    output = {'split': 'train', 'holdout_unit': 'task_id', 'device': torch.cuda.get_device_name(),
              'visible_gpus': torch.cuda.device_count(), 'positive_count': len(positives),
              'positive_unique_tasks': len({r['task_id'] for r in positives}), 'background_count': len(background),
              'inputs': spec, 'candidates': results, 'locked': lock, 'targets_met': lock is not None,
              'artifact_sha256': artifacts, 'seconds': monotonic() - start,
              'selection_rule': 'max min_target, min max_off, max min_removed_null, grid order; passing configurations only'}
    (args.output / 'calibration.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
