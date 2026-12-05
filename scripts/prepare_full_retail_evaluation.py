"""Freeze a 114-task student grid and reuse identity-matched validation reports."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from trace_base.cli import load_config
from trace_base.full_retail import make_schedule, validate_schedule
from trace_base.prompt_artifact import describe_candidate_prompt
from trace_base.storage import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('config', 'candidate-prompt', 'source', 'output', 'prefix'):
        p.add_argument('--' + arg, required=True)
    args = p.parse_args()
    config = load_config(args.config)
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    candidate = Path(args.candidate_prompt)
    weights = json.loads(Path('manifests/student_weights.json').read_text())
    description = describe_candidate_prompt(candidate, config, weights)
    artifact, prompt_hash = description['artifact_id'], description['tensor_sha256']
    source = Path(args.source)
    old = json.loads((source / 'schedule.json').read_text())
    if (old['config_hash'] != digest(config) or old['manifest_hash'] != manifest['manifest_hash']
            or old['artifact_identity'] != artifact or old['split'] != 'validation'):
        raise ValueError('source protocol differs; cannot reuse')
    old_rows = {(r['task_id'], r['seed'], r['arm']): r for r in old['episodes']}
    if len(old_rows) != len(old['episodes']):
        raise ValueError('duplicate source grid')
    schedule = make_schedule(manifest, config, artifact, args.prefix)
    copies, reuse = [], []
    for row in schedule['episodes']:
        previous = old_rows.get((row['task_id'], row['seed'], row['arm']))
        if previous is None:
            continue
        path = source / (previous['episode_id'] + '.json')
        report = json.loads(path.read_text())
        ep, trajectory = report['episode'], report['trajectory']
        identity = ep['identity']
        executor = identity['executor_identity']
        prompt = row['arm'] == 'prompt'
        if (ep['mock'] or ep['producer_role'] != 'student' or ep['split'] != 'validation'
                or ep['task_id'] != row['task_id'] or identity['seed'] != row['seed']
                or identity['manifest_hash'] != manifest['manifest_hash']
                or executor['model_id'] != config['student']['model_id']
                or executor['revision'] != config['student']['revision']
                or executor['max_context'] != config['student']['max_context']
                or executor['use_prompt'] is not prompt
                or executor['module_ids'] != ([artifact] if prompt else [])
                or executor['prompt_sha256'] != (prompt_hash if prompt else None)
                or executor['decoding'] != 'greedy' or executor['max_new_tokens'] != 1024
                or identity['limits'] != [40, 80, 1200]
                or trajectory['trajectory_id'] != previous['episode_id']
                or trajectory['benchmark_score'] is None or ep['evaluation'] is None):
            raise ValueError('source trajectory identity or scoring mismatch: ' + str(path))
        row['episode_id'] = previous['episode_id']
        copies.append(path)
        reuse.append({'episode_id': row['episode_id'], 'source': str(path),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    validate_schedule(schedule, manifest, config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for path in copies:
        shutil.copy2(path, output / path.name)
    (output / 'schedule.json').write_text(json.dumps(schedule, indent=2) + '\n')
    (output / 'reuse.json').write_text(json.dumps(reuse, indent=2) + '\n')
    print(json.dumps({'tasks': 114, 'scheduled': len(schedule['episodes']),
                      'reused': len(reuse), 'remaining': len(schedule['episodes']) - len(reuse)}))


if __name__ == '__main__':
    main()
