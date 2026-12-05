"""Summarize full Retail progress without treating missing episodes as failures."""
import argparse
import json
from pathlib import Path

from trace_base.cli import load_config
from trace_base.evaluation import paired_summary
from trace_base.full_retail import task_splits, validate_schedule


def summarize(root, config):
    root = Path(root)
    schedule = json.loads((root / 'schedule.json').read_text())
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    validate_schedule(schedule, manifest, config)
    sources = task_splits(manifest)
    seeds = config['evaluation']['episode_seeds']
    maps, missing, unscored = {'bare': {}, 'prompt': {}}, [], []
    for row in schedule['episodes']:
        path = root / (row['episode_id'] + '.json')
        if not path.exists():
            missing.append(row['episode_id']); continue
        report = json.loads(path.read_text())
        episode, trajectory = report['episode'], report['trajectory']
        identity = episode['identity']['executor_identity']
        prompt = row['arm'] == 'prompt'
        if (trajectory['trajectory_id'] != row['episode_id']
                or episode['task_id'] != row['task_id'] or trajectory['task_id'] != row['task_id']
                or trajectory['seed'] != row['seed'] or episode['identity']['seed'] != row['seed']
                or episode['mock'] or episode['producer_role'] != 'student'
                or episode['identity']['manifest_hash'] != manifest['manifest_hash']
                or identity['use_prompt'] is not prompt
                or identity['module_ids'] != ([schedule['artifact_identity']] if prompt else [])
                or identity['model_id'] != config['student']['model_id']
                or identity['revision'] != config['student']['revision']
                or identity['max_context'] != config['student']['max_context']):
            raise ValueError('report differs from scheduled student: ' + str(path))
        score = trajectory['benchmark_score']
        if score is None:
            unscored.append(row['episode_id']); continue
        if type(score) not in (float, int) or score not in (0, 1):
            raise ValueError('binary native Retail score required')
        evaluation = episode.get('evaluation')
        if evaluation is None or evaluation['reward_info']['reward'] != score:
            raise ValueError('trajectory score differs from evaluator')
        maps[row['arm']][row['task_id'], row['seed']] = score
    complete_tasks = {task for task in sources if all(
        (task, seed) in maps[arm] for seed in seeds for arm in maps)}
    groups = {'all_tasks': set(sources), **{split: {t for t, s in sources.items() if s == split}
              for split in ('train_demo', 'validation', 'test')}}
    coverage_path = root / 'training-task-coverage.json'
    if coverage_path.exists():
        coverage = json.loads(coverage_path.read_text())
        seen = set(coverage['trained_task_ids'])
        if not seen <= set(sources): raise ValueError('training coverage outside benchmark')
        groups.update(accepted_demonstration_tasks=seen,
                      no_accepted_demonstration_tasks=set(sources) - seen)
    summaries = {}
    for name, tasks in groups.items():
        completed = tasks & complete_tasks
        summaries[name] = {'planned_tasks': len(tasks), 'complete_tasks': len(completed),
            'complete': completed == tasks,
            'paired_completed_task_subset': paired_summary(maps['bare'], maps['prompt'],
                sorted(completed), seeds) if completed else None}
    return {'scope': 'full_114_task_same_benchmark_evaluation_progress',
        'artifact_identity': schedule['artifact_identity'], 'planned_episodes': len(schedule['episodes']),
        'complete': not missing and not unscored, 'missing': missing, 'unscored': unscored,
        'scored_by_arm': {arm: len(rows) for arm, rows in maps.items()},
        'successes_by_arm': {arm: sum(rows.values()) for arm, rows in maps.items()},
        'complete_pairs': len(set(maps['bare']) & set(maps['prompt'])), 'groups': summaries,
        'interpretation': 'Incomplete subsets are progress only; no-demonstration coverage is not proof of unseen-task generalization.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--config', required=True)
    args = p.parse_args()
    report = summarize(args.root, load_config(args.config))
    path = Path(args.root) / 'full-retail-summary.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('complete', 'planned_episodes', 'scored_by_arm', 'complete_pairs')}))


if __name__ == '__main__':
    main()
