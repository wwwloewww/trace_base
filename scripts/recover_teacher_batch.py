"""One fresh attempt per interrupted teacher episode; preserve original evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from trace_base.cli import load_config
from trace_base.storage import Store


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'ledger', 'prices', 'source', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--source-summary', help='Explicit interrupted subset; source locks and reports stay in --source')
    p.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    config = load_config(args.config)
    source, output = Path(args.source), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((Path(args.source_summary) if args.source_summary else source / 'summary.json').read_text())
    if summary.get('generic_control') or not summary.get('package_stage'):
        raise ValueError('only the active knowledge-package group may be recovered')
    rows = [r for r in summary['results'] if r['status'] == 'missing_report_requires_reconciliation']
    with (output / 'batch.lock').open('a') as batch_lock:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def execute(row):
            original = row['episode_id']
            retry = original + '-infra-retry1'
            report = output / (retry + '.json')
            with (source / (original + '.lock')).open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {'original_episode_id': original, 'status': 'source_active'}
                if (source / (original + '.json')).exists():
                    return {'original_episode_id': original, 'status': 'source_report_exists'}
                store = Store(args.ledger, config, False)
                try:
                    started = store.stage('episode:' + original + ':started')
                    if not started or store.stage('episode:' + original + ':result') or store.stage('episode:' + original + ':trajectory'):
                        return {'original_episode_id': original, 'status': 'requires_cached_result_recovery'}
                    if started['task_id'] != row['task_id'] or started['seed'] != row['seed']:
                        raise ValueError('source identity mismatch')
                    plan = {'original_episode_id': original, 'retry_episode_id': retry,
                            'task_id': row['task_id'], 'seed': row['seed'],
                            'package_stage': summary['package_stage'],
                            'policy': 'one_fresh_infrastructure_retry_preserve_original_usage',
                            'report': str(report)}
                    store.save_stage('recovery:' + original + ':infra-retry1', plan)
                    if not report.exists() and store.stage('episode:' + retry + ':started'):
                        return {**plan, 'status': 'retry_interrupted_requires_reconciliation'}
                finally:
                    store.db.close()
                if not report.exists():
                    command = [sys.executable, 'scripts/run_retail_smoke.py', '--config', args.config,
                        '--ledger', args.ledger, '--prices', args.prices, '--phase', 'candidates',
                        '--task-id', row['task_id'], '--seed', str(row['seed']), '--episode-id', retry,
                        '--package-stage', summary['package_stage'], '--output', str(report)]
                    with (output / (retry + '.log')).open('ab') as log:
                        try:
                            subprocess.run(command, stdout=log, stderr=log,
                                           timeout=config['api'].get('teacher_episode_seconds', 1200) + 300)
                        except subprocess.TimeoutExpired:
                            return {**plan, 'status': 'retry_timeout_requires_reconciliation'}
                result = {**plan, 'status': 'reported' if report.exists() else 'missing_report_requires_reconciliation'}
                if report.exists():
                    d = json.loads(report.read_text())
                    if d['episode_id'] != retry or d['seed'] != row['seed'] or d['episode']['task_id'] != row['task_id']:
                        raise ValueError('retry report identity mismatch')
                    result['termination'] = d['episode']['termination']
                (output / (retry + '-mapping.json')).write_text(json.dumps(result, indent=2) + '\n')
                print(json.dumps(result), flush=True)
                return result

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(execute, rows))
        (output / 'summary.json').write_text(json.dumps({'results': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
