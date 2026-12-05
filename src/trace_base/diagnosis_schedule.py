"""Frozen training-only bare-student episode schedule; not an execution result."""
import re

from .contracts import validate_splits
from .storage import digest


def build_schedule(config, manifest, schedule_id):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', schedule_id):
        raise ValueError('simple schedule identity required')
    validate_splits(manifest['splits'], protocol=manifest.get('data_protocol', 'held_out'))
    if digest({k: v for k, v in manifest.items() if k != 'manifest_hash'}) != manifest['manifest_hash']:
        raise ValueError('manifest integrity mismatch')
    if manifest['benchmark_commit'] != config['benchmark']['revision']:
        raise ValueError('benchmark revision mismatch')
    tasks = manifest['splits']['train_diagnose']
    seeds = config['evaluation']['episode_seeds']
    expected_tasks = 114 if manifest.get('data_protocol') == 'same_task_full_retail_v1' else 54
    if len(tasks) != expected_tasks or seeds != [101, 102, 103]:
        raise ValueError('diagnosis task count differs from protocol or seeds differ from 101/102/103')
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', task) for task in tasks):
        raise ValueError('unsupported task identity')
    rows = [{'episode_id': f'{schedule_id}-t{task}-s{seed}', 'task_id': task,
             'seed': seed, 'split': 'train_diagnose'} for task in tasks for seed in seeds]
    result = {'schema_version': 1, 'schedule_id': schedule_id,
        'scope': 'planned_bare_student_diagnosis_not_execution_evidence',
        'manifest_hash': manifest['manifest_hash'], 'config_hash': digest(config),
        'student': config['student'], 'use_prompt': False, 'module_ids': [],
        'phase': 'diagnosis', 'episode_count': len(rows), 'episodes': rows}
    return {**result, 'schedule_hash': digest(result)}
