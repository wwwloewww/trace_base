"""Package the single-card, training-only Gate 2-Probe with verified inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess

from prepare_alfworld_baseline import bind_transfer, write_json


COUNTS = {'Clean': 49, 'Heat': 43, 'Cool': 47, 'PickTwo': 43}
OSS_PREFIX = 'visual-intelligence/example-namespace/trace-base/alfworld/kv-gate2-probe/assets'


def read(path):
    return json.loads(path.read_text())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def background_candidates(source, train, excluded):
    candidates = []
    traces = {}
    for shard in sorted(source.glob('w[0-9][0-9]')):
        plan = read(shard / 'plan.json')
        status = read(shard / 'status.json')
        output = shard / 'retrieved/output'
        boot = read(output / 'bootstrap-status.json')
        if plan['split'] != 'train' or plan['stage'] != 'collect' or status['stage'] != 'finished':
            raise ValueError(f'Expected official train collection shard: {shard.name}')
        if status['attempt_id'] != boot['attempt_id'] or status['exit_code'] != 0 or boot['exit_code'] != 0:
            raise ValueError(f'Unverified collector archive: {shard.name}')
        for path in sorted((output / 'smoke').glob('*/*.json')):
            raw = path.read_bytes()
            observation = json.loads(raw)
            task = observation['task_id']
            if task in excluded:
                continue
            if task in traces or task not in plan['game_ids'] or not (train / task / 'game.tw-pddl').is_file():
                raise ValueError('Background archive has a non-training, mismatched or duplicate task')
            roots = [a for a in observation['attempts'] if a['parent'] is None and a['depth'] == 0]
            if len(roots) != 1 or roots[0]['task_id'] != task:
                raise ValueError('Expected one original root attempt per task')
            traces[task] = sha(raw)
            for step, turn in enumerate(roots[0]['turns']):
                if step >= 2:
                    candidates.append({'task_id': task, 'step': step, 'prompt': turn['prompt']})
    return candidates, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--run-id', default='trace-alfworld-gate2-probe')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    runs = repo / 'runs/alfworld'
    train = repo / 'work/alfworld-assets/json_2.1.1/train'
    previous = runs / 'kv-gate1b-final'
    training = runs / 'kv-gate2bb/train-dormant-lr003'
    gates = read(training / 'training-gates.json')
    manifest = read(previous / 'freeze-manifest.json')
    excluded, cohorts, checkpoints, assets, frozen = set(), {}, {}, {}, {}
    for family, count in COUNTS.items():
        filename = f'{family.lower()}.jsonl'
        raw = (previous / 'frozen' / filename).read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != count or any(r['family'] != family or not (train / r['task_id'] / 'game.tw-pddl').is_file() for r in rows):
            raise ValueError(f'Unexpected frozen train cohort for {family}')
        gate = gates[family]
        if sha(raw) != manifest['families'][family]['sha256'] or sha(raw) != gate['cohort_sha256']:
            raise ValueError(f'Frozen cohort provenance mismatch for {family}')
        path = Path(gate['checkpoint'])
        plan = read(training / f'w-{family.lower()}' / 'plan.json')
        if (plan['split'], plan['lr_keys'], gate['lr_keys'], path.name) != (
                'train', .03, .03, 'kv-prefix-step-000016.safetensors') or sha(path.read_bytes()) != gate['sha256']:
            raise ValueError(f'Checkpoint provenance mismatch for {family}')
        cohorts[family] = sha(raw)
        frozen[filename] = raw
        excluded.update(r['task_id'] for r in rows)
        checkpoints[family] = {k: gate[k] for k in ('sha256', 'task_id', 'kl_last4', 'lr_keys')}
        key = f'{OSS_PREFIX}/{gate["sha256"]}/kv-prefix.safetensors'
        subprocess.run(['/usr/local/bin/ossutil', 'cp', '-f', str(path), f'oss://trace-example-bucket/{key}'],
                       check=True, capture_output=True)
        assets[f'{family.lower()}.safetensors'] = {'object_key': key, 'sha256': gate['sha256'], 'size': path.stat().st_size}

    candidates, traces = background_candidates(runs / 'rollback-gate1-v1', train, excluded)
    background = random.Random(17).sample(candidates, 256)
    raw = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in background).encode()
    spec = {'split': 'train', 'gpus': 1, 'seed': 17, 'cohorts': cohorts, 'checkpoints': checkpoints,
            'background_source': 'rollback-gate1-v1', 'background_sha256': sha(raw),
            'background_pool_size': len(candidates), 'background_pool_tasks': len(traces),
            'positive_unique_tasks': len(excluded), 'background_sample_unique_tasks': len({r['task_id'] for r in background})}
    bundle = args.run_dir / 'bundle'
    bundle.mkdir(parents=True, exist_ok=False)
    for name, data in frozen.items():
        (bundle / name).write_bytes(data)
    (bundle / 'background.jsonl').write_bytes(raw)
    write_json(bundle / 'probe.json', spec)
    write_json(args.run_dir / 'background-provenance.json',
               [{'task_id': r['task_id'], 'step': r['step'], 'root_archive_sha256': traces[r['task_id']]}
                for r in background])
    shutil.copytree(repo / 'src/dormant_kv', bundle / 'src/dormant_kv', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(repo / 'scripts/nebula/mi308x_oss_bootstrap.py', bundle / 'bootstrap.py')
    launcher = bundle / 'scripts/nebula/mi308x_smoke.py'
    launcher.parent.mkdir(parents=True)
    launcher.write_text('''from argparse import ArgumentParser
from pathlib import Path
from dormant_kv.gate2_probe import run

parser = ArgumentParser()
parser.add_argument("--repo-dir", type=Path, required=True)
parser.add_argument("--model-dir", type=Path, required=True)
parser.add_argument("--output-dir", dest="output", type=Path, required=True)
parser.add_argument("--api-base-url")
args = parser.parse_args()
args.spec = args.repo_dir / "probe.json"
run(args)
''')
    write_json(bundle / 'cluster.json', {'worker': {'cpu': 1600, 'gpu': 100, 'memory': 98304}})
    plan = {**spec, 'run_id': args.run_id, 'bundle': str(bundle.resolve())}
    bind_transfer(repo, bundle, plan, assets)
    write_json(args.run_dir / 'plan.json', plan)
    print(f'Prepared one MI308X, 182 positives, 256/ {len(candidates)} root prompts, train only', flush=True)


if __name__ == '__main__':
    main()
