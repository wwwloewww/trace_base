"""Collect the frozen task-pool, two-seed teacher-B schedule for one real package."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

from trace_base.cli import load_config
from trace_base.demo_data import check_behaviors
from trace_base.storage import Store, digest


def schedule_for(task_ids, prefix):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', prefix) or len(task_ids) != len(set(task_ids)):
        raise ValueError('unique tasks and simple batch prefix required')
    return [{'task_id': t, 'seed': seed, 'episode_id': f'{prefix}-t{t}-s{seed}'}
            for t in sorted(task_ids, key=int) for seed in (101, 102)]


def validate_behavior(package, behavior):
    if (not behavior or behavior.get('capability_id') != package['capability_id']
            or set(behavior.get('checks', {})) != set(package['observable_behavior_checks'])):
        raise ValueError('freeze matching behavior criteria before collecting demonstrations')
    if behavior.get('evaluator'):
        from trace_base.behavior_judge import validate_spec
        validate_spec(behavior)
        return
    for rules in behavior['checks'].values():
        check_behaviors([], rules)  # Validate supported rules without inventing evidence.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package-stage', required=True)
    p.add_argument('--behavior-stage', required=True)
    p.add_argument('--generic-control', action='store_true',
                   help='E1: retain package only as admission reference; never send it to B')
    p.add_argument('--batch-id', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--config', default='configs/pilot_16k.toml')
    p.add_argument('--ledger', default='runs/pilot16k/state.sqlite')
    p.add_argument('--prices', default='manifests/api_unpriced_authorization.json')
    p.add_argument('--workers', type=int, choices=range(1, 109), default=4)
    args = p.parse_args()
    config = load_config(args.config)
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    rows = schedule_for(manifest['splits']['train_demo'], args.batch_id)
    from trace_base.contracts import validate_splits
    validate_splits(manifest['splits'], protocol=manifest.get('data_protocol', 'held_out'))
    expected_tasks = 114 if manifest.get('data_protocol') == 'same_task_full_retail_v1' else 54
    if len(rows) != expected_tasks * 2:
        raise ValueError('teaching schedule differs from declared task-pool protocol')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = Store(args.ledger, config, False)
        try:
            package = store.stage(args.package_stage)
            if (not package or package.get('mock') is not False or args.package_stage !=
                    f'teaching:{package["package_id"]}:v{package["version"]}:package'):
                raise ValueError('real immutable teacher-A package required')
            behavior = store.stage(args.behavior_stage)
            validate_behavior(package, behavior)
            if behavior.get('evaluator'):
                from trace_base.behavior_judge import validate_spec
                validate_spec(behavior, config)
            batch_identity = {
                'package_stage': args.package_stage, 'package_hash': digest(package),
                'behavior_stage': args.behavior_stage, 'behavior_hash': digest(behavior),
                'config_hash': digest(config), 'schedule': rows}
            if args.generic_control:
                batch_identity['generic_control'] = True
            store.save_stage('teacher-batch:' + args.batch_id, batch_identity, args.package_stage)
        finally:
            store.db.close()

        def execute(row):
            report = root / (row['episode_id'] + '.json')
            if not report.exists():
                command = [sys.executable, 'scripts/run_retail_smoke.py', '--config', args.config,
                    '--ledger', args.ledger, '--prices', args.prices, '--phase', 'candidates',
                    '--task-id', row['task_id'],
                    '--seed', str(row['seed']), '--episode-id', row['episode_id'], '--output', str(report)]
                if not args.generic_control:
                    command.extend(['--package-stage', args.package_stage])
                log = root / (row['episode_id'] + '.log')
                with log.open('ab') as stream:
                    try:
                        subprocess.run(command, stdout=stream, stderr=stream,
                                       timeout=config['api'].get('teacher_episode_seconds', 1200) + 300)
                    except subprocess.TimeoutExpired:
                        return {**row, 'status': 'timeout_requires_reconciliation'}
            if not report.exists():
                return {**row, 'status': 'missing_report_requires_reconciliation'}
            result = json.loads(report.read_text())
            if (result['episode_id'] != row['episode_id'] or result['seed'] != row['seed']
                    or result['package_stage'] != (None if args.generic_control else args.package_stage)
                    or result['episode']['task_id'] != row['task_id']):
                raise ValueError('existing teacher report identity mismatch')
            return {**row, 'status': 'reported', 'evaluated': result['episode']['evaluation'] is not None,
                    'termination': result['episode']['termination']}

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(execute, rows))
        summary = {'scope': 'teacher_collection_not_admitted_demos_or_learning',
                   'package_stage': args.package_stage, 'generic_control': args.generic_control, 'results': results}
        pending = root / 'summary.json.pending'
        pending.write_text(json.dumps(summary, indent=2) + '\n')
        pending.replace(root / 'summary.json')
        print(json.dumps({'scheduled': len(rows), 'reported': sum(r['status'] == 'reported' for r in results),
                          'evaluated': sum(r.get('evaluated', False) for r in results)}))


if __name__ == '__main__':
    main()
