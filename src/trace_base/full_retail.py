"""Full Retail evaluation grid, preserving original task provenance."""
from .storage import digest


def task_splits(manifest):
    result = {}
    pools = manifest.get('source_splits', manifest['splits'])
    for split in ('train_demo', 'validation', 'test'):
        for task in pools[split]:
            if task in result:
                raise ValueError('overlapping source task pools')
            result[task] = split
    if len(result) != 114:
        raise ValueError('full Retail requires all 114 unique tasks')
    return result


def validate_schedule(schedule, manifest, config):
    sources = task_splits(manifest)
    if (schedule['split'] != 'full_retail'
            or schedule['manifest_hash'] != manifest['manifest_hash']
            or schedule['config_hash'] != digest(config)):
        raise ValueError('full Retail schedule identity mismatch')
    expected = {(task, seed, arm) for task in sources
                for seed in config['evaluation']['episode_seeds'] for arm in ('bare', 'prompt')}
    rows = schedule['episodes']
    actual = {(r['task_id'], r['seed'], r['arm']) for r in rows}
    if (actual != expected or len(rows) != len(expected)
            or len({r['episode_id'] for r in rows}) != len(rows)
            or any(r['source_split'] != sources[r['task_id']] for r in rows)):
        raise ValueError('incomplete, duplicate or relabeled full Retail grid')


def make_schedule(manifest, config, artifact, prefix):
    rows = [{'task_id': task, 'source_split': split, 'seed': seed, 'arm': arm,
             'episode_id': f'{prefix}-{arm}-t{task}-s{seed}'}
            for task, split in sorted(task_splits(manifest).items(), key=lambda item: int(item[0]))
            for seed in config['evaluation']['episode_seeds'] for arm in ('bare', 'prompt')]
    result = {'split': 'full_retail', 'scope': 'full_benchmark_includes_teacher_training_task_pool',
              'config_hash': digest(config), 'manifest_hash': manifest['manifest_hash'],
              'artifact_identity': artifact, 'episodes': rows}
    validate_schedule(result, manifest, config)
    return result
