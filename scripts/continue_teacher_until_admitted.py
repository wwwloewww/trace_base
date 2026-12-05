"""Supplement matched train-demo tasks until the unchanged admission criteria pass."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from trace_base.cli import load_config
from trace_base.storage import Store, digest


def next_rows(tasks, schedule, prefix, round_number, accepted):
    covered = {str(row['task_id']) for row in accepted}
    used = {(str(row['task_id']), row['seed']) for row in schedule}
    rows = []
    for task in sorted(tasks, key=lambda t: (str(t) in covered, int(t))):
        task = str(task)
        seed = 103
        while (task, seed) in used:
            seed += 1
        rows.append({'task_id': task, 'seed': seed,
                     'episode_id': f'{prefix}-r{round_number}-t{task}-s{seed}'})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ['config', 'training-config', 'ledger', 'source-batch', 'output', 'prefix', 'prices']:
        p.add_argument('--' + arg, required=True)
    p.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    args = p.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'continuation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = load_config(args.config)
    store = Store(args.ledger, config, False)
    source = store.stage('teacher-batch:' + args.source_batch)
    if not source or source.get('generic_control') or source['config_hash'] != digest(config):
        raise ValueError('matching completed knowledge-package batch required')
    package = store.stage(source['package_stage'])
    assert digest(package) == source['package_hash']
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    tasks = sorted(set(map(str, package['matched_task_ids'])) & set(map(str, manifest['splits']['train_demo'])), key=int)
    if len(tasks) < config['teaching']['min_unique_tasks']:
        raise ValueError('package has insufficient eligible tasks; package revision required')
    base = list(source['schedule'])
    for row in base:
        if store.stage('episode:' + row['episode_id'] + ':result') is None:
            raise ValueError('source batch must finish before supplementing')
    store.db.close()
    # An explicitly frozen empty source bootstraps a new protocol from its package.
    round_number = 0 if base else 1
    accepted = []
    while True:
        round_root = root / f'round-{round_number:04d}'; round_root.mkdir(exist_ok=True)
        batch_id = f'{args.prefix}-cumulative-r{round_number}'
        store = Store(args.ledger, config, False)
        try:
            if round_number:
                plan_path = round_root / 'schedule.json'
                if plan_path.exists():
                    rows = json.loads(plan_path.read_text())
                else:
                    rows = next_rows(tasks, base, args.prefix, round_number, accepted)
                    plan_path.write_text(json.dumps(rows, indent=2) + '\n')
                base += rows
            else:
                rows = []
            batch = {**source, 'schedule': base, 'supplemental_source_batch': args.source_batch}
            store.save_stage('teacher-batch:' + batch_id, batch, source['package_stage'])
        finally:
            store.db.close()

        def execute(row):
            report = round_root / (row['episode_id'] + '.json')
            if report.exists():
                return
            local = Store(args.ledger, config, False)
            try:
                if local.stage('episode:' + row['episode_id'] + ':started') is not None:
                    raise ValueError('interrupted request needs reconciliation before replay')
            finally:
                local.db.close()
            cmd = [sys.executable, 'scripts/run_retail_smoke.py', '--config', args.config,
                   '--ledger', args.ledger, '--prices', args.prices, '--phase', 'candidates',
                   '--task-id', row['task_id'], '--seed', str(row['seed']),
                   '--episode-id', row['episode_id'], '--output', str(report),
                   '--package-stage', source['package_stage']]
            with report.with_suffix('.log').open('ab') as log:
                result = subprocess.run(cmd, stdout=log, stderr=log, check=False,
                               timeout=config['api'].get('teacher_episode_seconds', 7200) + 300)
            if not report.exists():
                raise ValueError(f'missing supplemental episode report (exit {result.returncode})')
            # A recorded infrastructure failure exits nonzero but is still a
            # completed attempt. Keep it in the batch; admission excludes it.
            # Unrecorded crashes still require reconciliation before replay.
            local = Store(args.ledger, config, False)
            try:
                recorded = local.stage('episode:' + row['episode_id'] + ':result')
                if recorded is None or recorded != json.loads(report.read_text())['episode']:
                    raise ValueError('supplemental report differs from persisted result')
            finally:
                local.db.close()

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(execute, rows))
        admission = round_root / 'training-inputs/admission.json'
        if not admission.exists():
            cmd = [sys.executable, 'scripts/evaluate_teacher_behaviors.py', '--batch-id', batch_id,
                   '--config', args.config, '--ledger', args.ledger, '--prices', args.prices,
                   '--workers', '2', '--repair-invalid']
            with (round_root / 'behavior.log').open('ab') as log:
                subprocess.run(cmd, stdout=log, stderr=log, check=True)
            cmd = [sys.executable, 'scripts/prepare_prompt_training.py', '--config', args.config,
                   '--training-config', args.training_config, '--ledger', args.ledger,
                   '--batch-id', batch_id, '--output', str(admission.parent)]
            with (round_root / 'admission.log').open('ab') as log:
                result = subprocess.run(cmd, stdout=log, stderr=log)
            if result.returncode not in (0, 2) or not admission.exists():
                raise ValueError('admission failed; inspect round log')
        data = json.loads(admission.read_text()); accepted = data['accepted']
        progress = {'status': data['status'], 'round': round_number,
                    'accepted': len(accepted), 'unique_tasks': data['unique_tasks'],
                    'batch_id': batch_id, 'admission': str(admission), 'generated_schedule_size': len(base)}
        (root / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
        print(json.dumps(progress), flush=True)
        if data['status'] == 'ready':
            return
        if data['status'] != 'insufficient_demonstrations':
            raise ValueError('non-count admission issue needs resolution, not more sampling')
        round_number += 1


if __name__ == '__main__':
    main()
