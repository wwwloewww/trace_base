"""Freeze independently calibrated trigger prototypes using official train prompts only."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .alfworld_env import Episode, Game
from .baseline import QwenPolicy, make_prompt
from .trigger_fusion import centered_feature, prompt_vector, trigger_weights


FAMILIES = ('Clean', 'Cool', 'Heat', 'PickTwo')
TEMPERATURES = (0.01, 0.02, 0.03, 0.05)
THRESHOLDS = ('positive_p10', 'midpoint_p15_p75', 'background_median_iqr')


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def features(policy, prompts):
    return torch.cat([prompt_vector(policy.model, policy.encode(prompt, False)) for prompt in prompts])


def initial_background(directory, ids):
    prompts = []
    for task in ids:
        filename = directory / 'train' / task / 'game.tw-pddl'
        episode = Episode(Game(task, '', filename), 50)
        try:
            state = episode.reset()
            goal = state.observation.rsplit('Your task is to:', 1)[-1].strip()
            prompts.append(make_prompt(goal, state, []))
        finally:
            episode.close()
    return prompts


@torch.no_grad()
def describe_module(policy, source, digest, count, background, background_features):
    # Extraction only receives this module's positive file and the shared unlabeled features.
    if file_sha(source) != digest:
        raise ValueError(f'Train input digest mismatch for {source.name}')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != count or any(row['terminal_reward'] != 1 for row in rows):
        raise ValueError(f'Invalid positive cohort {source.name}')
    own = centered_feature(features(policy, (row['student_prompt'] for row in rows)), background)
    prototype = F.normalize(own.mean(0), dim=0)
    positive = own @ prototype
    negative = background_features @ prototype
    p75 = torch.quantile(negative, .75)
    thresholds = {
        'positive_p10': torch.quantile(positive, .10),
        'midpoint_p15_p75': .5 * (torch.quantile(positive, .15) + p75),
        'background_median_iqr': torch.quantile(negative, .50) + 1.5 * (p75 - torch.quantile(negative, .25)),
    }
    return prototype, thresholds, own


def train_check(positives, prototypes, thresholds, beta):
    families = {}
    for index, family in enumerate(FAMILIES):
        weights = trigger_weights(positives[family], prototypes, thresholds, beta)
        remaining = [j for j in range(len(FAMILIES)) if j != index]
        removed = trigger_weights(positives[family], prototypes[remaining], thresholds[remaining], beta)
        families[family] = {'samples': weights.shape[0],
                            'target': float(weights[:, index + 1].mean()),
                            'other': {FAMILIES[j]: float(weights[:, j + 1].mean()) for j in remaining},
                            'removed_null': float(removed[:, 0].mean()),
                            'removed_null_ge_80': float((removed[:, 0] >= .80).float().mean())}
    bounds = {'min_target': min(x['target'] for x in families.values()),
              'max_off': max(max(x['other'].values()) for x in families.values()),
              'min_removed_null': min(x['removed_null'] for x in families.values())}
    # The selection rule is fixed before any evaluation: minimize the largest normalized shortfall.
    error = max(0., (.80 - bounds['min_target']) / .80, (bounds['max_off'] - .05) / .05,
                (.80 - bounds['min_removed_null']) / .80)
    return {'families': families, **bounds, 'max_normalized_shortfall': error}


@torch.no_grad()
def run(args):
    spec = json.loads(args.spec.read_text())
    if spec['split'] != 'train' or len(spec['background_ids']) != 128 or len(set(spec['background_ids'])) != 128:
        raise ValueError('Expected the frozen 128-state train-only background cohort')
    initial = args.model_dir / 'initial.safetensors'
    if file_sha(initial) != spec['initial_sha256']:
        raise ValueError('Initial KV hash mismatch')
    base = load_file(initial)
    policy = QwenPolicy(args.model_dir)
    policy.model.requires_grad_(False)
    torch.set_float32_matmul_precision('highest')
    args.output.mkdir(parents=True, exist_ok=False)
    prompts = initial_background(args.data_dir, spec['background_ids'])
    vectors = features(policy, prompts)
    bg = vectors.mean(0)
    bg_features = centered_feature(vectors, bg)
    (args.output / 'background-prompts.jsonl').write_text(''.join(json.dumps({'task_id': task, 'prompt': prompt}) + '\n'
                                                                for task, prompt in zip(spec['background_ids'], prompts)))
    artifacts, train_positives = {}, {}
    for family in FAMILIES:
        source = spec['cohorts'][family]
        proto, thresholds, own = describe_module(policy, args.spec.parent / source['filename'], source['sha256'],
                                                 source['count'], bg, bg_features)
        artifacts[family] = (proto, thresholds)
        train_positives[family] = own
        print({'module': family, 'positive_count': len(own)}, flush=True)
    prototypes = torch.stack([artifacts[f][0] for f in FAMILIES])
    choices = []
    for rule in THRESHOLDS:
        margins = torch.stack([artifacts[f][1][rule] for f in FAMILIES])
        for beta in TEMPERATURES:
            checks = train_check(train_positives, prototypes, margins, beta)
            choices.append({'rule': rule, 'beta': beta, **checks})
    locked = min(choices, key=lambda x: (x['max_normalized_shortfall'], -x['min_target'], x['max_off'],
                                         abs(x['beta'] - .03), THRESHOLDS.index(x['rule'])))
    locked['targets_met'] = locked['min_target'] >= .80 and locked['max_off'] < .05 and locked['min_removed_null'] >= .80
    tensors = {f'base.{key}': value for key, value in base.items()}
    tensors['background'] = bg.cpu()
    tensors['beta'] = torch.tensor(locked['beta'], dtype=torch.float32)
    for f in FAMILIES:
        name = f'{f.lower()}.safetensors'; source = args.model_dir / name
        if file_sha(source) != spec['cohorts'][f]['checkpoint_sha256']:
            raise ValueError(f'Static checkpoint mismatch for {f}')
        state = load_file(source)
        for key, value in base.items():
            if state[key].shape != (36, 8, 32, 128) or value.shape != state[key].shape:
                raise ValueError(f'Unexpected static KV dimensions for {f}')
            full = state[key].float() - value.float()
            tensors[f'module.{f}.{key}'] = full
        tensors[f'module.{f}.prototype'] = artifacts[f][0].cpu()
        tensors[f'module.{f}.threshold'] = artifacts[f][1][locked['rule']].cpu()
    full = args.output / 'fusion-full.safetensors'
    hot = args.output / 'fusion-hot.safetensors'
    save_file(tensors, full)
    save_file({k: v for k, v in tensors.items() if not k.startswith('module.Heat.')}, hot)
    (args.output / 'calibration.json').write_text(json.dumps({'split': 'train', 'inputs': spec,
        'locked': locked, 'candidates': choices, 'module_thresholds': {f: float(tensors[f'module.{f}.threshold']) for f in FAMILIES},
        'artifact_sha256': {'full': file_sha(full), 'hot': file_sha(hot)}}, indent=2) + '\n')
    print(locked, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output-dir', dest='output', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
