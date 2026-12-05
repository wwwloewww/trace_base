"""Prepare the train-only Gate 2C-v2 LOTO job on one MI308X."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from prepare_alfworld_baseline import bind_transfer, write_json


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--run-id', default='trace-alfworld-gate2c-v2-calibration')
    parser.add_argument('--gate', choices=('sparse','pu'), default='sparse')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    root = repo / 'runs/alfworld'
    probe = root / 'kv-gate2-probe/diagnostic/w00/bundle'
    prepared = read(probe/'probe.json')
    final = root / 'kv-gate1b-final'
    files = {}
    background = (probe/'background.jsonl').read_bytes()
    digest = hashlib.sha256(background).hexdigest()
    if digest != prepared['background_sha256'] or not digest.startswith('0d70198d'):
        raise ValueError('Gate 2-Probe background digest mismatch')
    files['background.jsonl'] = background
    assets = {'initial.safetensors':read(final/'eval-init/kv-asset.json')}
    cohorts, positive_ids = {}, set()
    families = ('Clean','Cool','Heat','PickTwo')
    for f in families:
        lower = f.lower()
        name = f'{lower}.jsonl'
        raw = (probe/name).read_bytes()
        original = (final/'frozen'/name).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if raw != original or sha != prepared['cohorts'][f]:
            raise ValueError(f'Frozen positive cohort mismatch: {f}')
        files[name] = raw
        rows = [json.loads(line) for line in raw.splitlines()]
        own = {r['task_id'] for r in rows}
        if positive_ids & own:
            raise ValueError('A training task cannot belong to two families')
        positive_ids.update(own)
        asset = read(final/f'eval-{lower}/kv-asset.json')
        train = read(final/f'train-{lower}/gate.json')
        if asset['sha256'] != train['checkpoints']['16']:
            raise ValueError(f'Expected Gate 1B-final Step 16: {f}')
        assets[f'{lower}.safetensors'] = asset
        cohorts[f] = {'sha256':sha,'count':len(rows),'checkpoint_sha256':asset['sha256']}
    bg_ids = {json.loads(line)['task_id'] for line in background.splitlines()}
    if len(positive_ids) != 94 or bg_ids & positive_ids:
        raise ValueError('Training cohort overlap or task count mismatch')
    spec = {'split':'train','gpus':1,'background_sha256':digest,'cohorts':cohorts,
            'initial_sha256':assets['initial.safetensors']['sha256'],
            'positive_task_ids':sorted(positive_ids),'background_ids':sorted(bg_ids)}
    bundle = args.run_dir / 'bundle'
    bundle.mkdir(parents=True,exist_ok=False)
    for name, raw in files.items():
        (bundle/name).write_bytes(raw)
    write_json(bundle/'probe.json',spec)
    shutil.copytree(repo/'src/dormant_kv',bundle/'src/dormant_kv',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(repo/'scripts/nebula/mi308x_oss_bootstrap.py',bundle/'bootstrap.py')
    launcher = bundle/'scripts/nebula/mi308x_smoke.py'
    launcher.parent.mkdir(parents=True)
    launcher.write_text('''from argparse import ArgumentParser
from pathlib import Path
from dormant_kv.CALIBRATION_MODULE import run

parser = ArgumentParser()
parser.add_argument("--repo-dir", type=Path, required=True)
parser.add_argument("--model-dir", type=Path, required=True)
parser.add_argument("--output-dir", dest="output", type=Path, required=True)
parser.add_argument("--api-base-url")
args = parser.parse_args()
args.spec = args.repo_dir / "probe.json"
run(args)
'''.replace('CALIBRATION_MODULE',f'calibrate_{args.gate}_fusion'))
    write_json(bundle/'cluster.json',{'worker':{'cpu':1600,'gpu':100,'memory':98304}})
    plan = {**spec,'run_id':args.run_id,'bundle':str(bundle.resolve()),'stage':f'{args.gate}-fusion-calibrate'}
    bind_transfer(repo,bundle,plan,assets)
    write_json(args.run_dir/'plan.json',plan)
    print('Packed identical Gate 2-Probe train inputs on one MI308X')


if __name__ == '__main__':
    main()
