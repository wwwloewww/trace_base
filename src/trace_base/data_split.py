"""Freeze official Retail IDs with conservative training/development grouping.

Privileged preparation code only: task scenarios never become agent-visible context.
Test scoring criteria are never read; official test membership remains unchanged.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from .contracts import validate_splits
from .storage import canonical, digest

COMMIT = '768f3d8fe8528b4f32a5096f9ed008ae50f48ead'


def normalize(text):
    return re.sub(r'\W+', ' ', text.lower()).strip()


def scenario_keys(task, db):
    instructions = task['user_scenario']['instructions']
    text = canonical(instructions)
    normalized = ' ' + normalize(text) + ' '
    keys = set()
    if isinstance(instructions, dict) and instructions.get('known_info'):
        keys.add('known:' + normalize(instructions['known_info']))
    keys.add('scenario:' + normalize(text))
    for order in re.findall(r'#W\d+', text):
        keys.add('order:' + order)
        if order in db['orders']:
            keys.add('user:' + db['orders'][order]['user_id'])
    for uid, user in db['users'].items():
        name = user.get('name', {})
        full_name = normalize(name.get('first_name', '') + ' ' + name.get('last_name', ''))
        if (full_name and ' ' + full_name + ' ' in normalized) or (user.get('email') and user['email'].lower() in text.lower()):
            keys.add('user:' + uid)
    return keys


def connected_groups(task_keys):
    parents = {tid: tid for tid in task_keys}
    def find(tid):
        while tid != parents[tid]:
            parents[tid] = parents[parents[tid]]
            tid = parents[tid]
        return tid
    owners = {}
    for tid in sorted(task_keys):
        for key in sorted(task_keys[tid]):
            if key in owners:
                parents[find(tid)] = find(owners[key])
            owners[key] = tid
    groups = defaultdict(list)
    for tid in sorted(task_keys):
        groups[find(tid)].append(tid)
    return list(groups.values())


def choose_validation(groups, size, seed):
    groups = sorted(groups, key=lambda g: tuple(g))
    random.Random(seed).shuffle(groups)
    choices = {0: []}
    for group in groups:
        for count, selected in list(choices.items()):
            new_count = count + len(group)
            if new_count <= size and new_count not in choices:
                choices[new_count] = selected + group
    if size not in choices:
        raise ValueError('exact validation size impossible without splitting families; explicit protocol revision required')
    return sorted(choices[size], key=int)


def prepare(checkout, output, seed=17):
    checkout, output = Path(checkout), Path(output)
    revision = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != COMMIT:
        raise ValueError('unexpected benchmark revision')
    data_dir = checkout / 'data/tau2/domains/retail'
    files = {name: (data_dir / name).read_bytes() for name in ('tasks.json', 'split_tasks.json', 'db.json', 'policy.md')}
    splits, db = json.loads(files['split_tasks.json']), json.loads(files['db.json'])
    tasks = {task['id']: task for task in json.loads(files['tasks.json'])}
    if len(splits['train']) != 74 or len(splits['test']) != 40 or set(splits['train']) & set(splits['test']):
        raise ValueError('official split mismatch')
    # Group train candidates by scenario identity only; no reward or model outcome.
    keys = {tid: scenario_keys(tasks[tid], db) for tid in splits['train']}
    groups = connected_groups(keys)
    validation = choose_validation(groups, 20, seed)
    training = sorted(set(splits['train']) - set(validation), key=int)
    manifest = {'train_diagnose': training, 'train_demo': training,
                'validation': validation, 'test': splits['test']}
    validate_splits(manifest)
    train_keys = set().union(*(keys[tid] for tid in training))
    val_keys = set().union(*(keys[tid] for tid in validation))
    if train_keys & val_keys:
        raise ValueError('scenario family leakage')
    # Audit official test scenario/entity overlap without reading its expected actions.
    overlap = [tid for tid in splits['test'] if scenario_keys(tasks[tid], db) & (train_keys | val_keys)]
    result = {'schema_version': 1, 'benchmark_commit': revision, 'seed': seed,
              'grouping_rule': 'connected components of normalized scenario/known-info, named customer/email, referenced order and owner',
              'splits': manifest, 'train_diagnose_demo_overlap_explicit': True,
              'family_groups': [{'id': digest(sorted(g))[:16], 'task_ids': g} for g in groups],
              'official_test_scenario_overlap_ids': overlap,
              'limitations': ['Official train/test split is preserved; entity overlap does not imply disjoint scenario families across official test.',
                              'Grouping is conservative entity/lexical matching, not a guarantee of semantic template disjointness.',
                              'Test scenario metadata accessed only by offline overlap auditor; not sent to teaching or diagnosis models.'],
              'files': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    result['manifest_hash'] = digest(result)
    if output.exists() and json.loads(output.read_text()) != result:
        raise ValueError('refusing to overwrite a different frozen manifest')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return {'counts': {key: len(value) for key, value in manifest.items()}, 'families': len(groups),
            'official_test_overlap_count': len(overlap), 'manifest_hash': result['manifest_hash']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkout', default='work/upstream/tau2-bench')
    parser.add_argument('--output', default='manifests/retail_v1.json')
    args = parser.parse_args()
    print(json.dumps(prepare(args.checkout, args.output), indent=2))


if __name__ == '__main__':
    main()
