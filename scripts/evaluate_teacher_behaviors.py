"""Evaluate completed B trajectories with criteria frozen before collection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
from trace_base.behavior_judge import evaluate
from trace_base.cli import load_config
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.storage import Store, digest


def evaluate_row(job):
    if len(job) == 6:
        job = (*job, False)
    ledger, config, key, price, behavior_stage, row, repair_invalid = job
    store = Store(ledger, config, False)
    try:
        ep = store.stage('episode:' + row['episode_id'] + ':result')
        if ep is None:
            return {'episode_id': row['episode_id'], 'status': 'waiting'}
        if ep['task_id'] != row['task_id'] or ep['identity']['seed'] != row['seed']:
            raise ValueError('episode schedule mismatch')
        evaluator = store.stage(behavior_stage)['evaluator']
        provider = Bailian(config['api']['base_url'], key, evaluator['model'], price,
            store, 'candidates', timeout=1800 if evaluator.get('enable_thinking') else config['api']['timeout_seconds'],
            enable_thinking=evaluator.get('enable_thinking', False), reasoning_effort=evaluator.get('reasoning_effort'),
            max_retries=config['api']['max_retries'], default_input_token_limit=None)
        try:
            evaluate(provider, store, behavior_stage, row['episode_id'], config, repair_invalid=repair_invalid)
        except ValueError as exc:
            return {'episode_id': row['episode_id'], 'status': 'failed',
                    'error_type': type(exc).__name__}
        return {'episode_id': row['episode_id'], 'status': 'evaluated'}
    finally:
        store.db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-id', required=True)
    p.add_argument('--config', default='configs/pilot_16k.toml')
    p.add_argument('--ledger', default='runs/pilot16k/state.sqlite')
    p.add_argument('--prices', default='manifests/api_unpriced_authorization.json')
    p.add_argument('--workers', type=int, choices=range(1, 33), default=8)
    p.add_argument('--qwen4-xhigh', action='store_true', help='Rescore with Qwen4-Max xhigh and unchanged behavior criteria')
    p.add_argument('--highest-reasoning', action='store_true', help='Rescore under a new batch identity, preserving frozen criteria')
    p.add_argument('--repair-invalid', action='store_true',
                   help='Allow three additional cached, JSON-mode format repairs for invalid judgments only')
    args = p.parse_args()
    config = load_config(args.config)
    # Lock one batch across invocations. Each process owns its SQLite connection
    # and provider; provider deadlines use signals and cannot run in threads.
    lock_path = Path(args.ledger).parent / ('behavior-' + digest(args.batch_id) + '.lock')
    lock = lock_path.open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    store = Store(args.ledger, config, False)
    try:
        batch = store.stage('teacher-batch:' + args.batch_id)
        if not batch or batch['config_hash'] != digest(config):
            raise ValueError('frozen batch required')
        spec = store.stage(batch['behavior_stage'])
        if digest(spec) != batch['behavior_hash']:
            raise ValueError('behavior identity mismatch')
        if args.highest_reasoning or args.qwen4_xhigh:
            original_stage = batch['behavior_stage']
            suffix = ':qwen4-xhigh-v1' if args.qwen4_xhigh else ':reasoning-max-v1'
            new_stage = original_stage + suffix
            spec = {**spec, 'criteria_source_stage': original_stage,
                    'evaluator': {**spec['evaluator'], 'enable_thinking': True,
                        'model': 'qwen4-max' if args.qwen4_xhigh else spec['evaluator']['model'],
                        'reasoning_effort': 'xhigh' if args.qwen4_xhigh else 'max'}}
            store.save_stage(new_stage, spec, original_stage)
            batch = {**batch, 'behavior_stage': new_stage, 'behavior_hash': digest(spec)}
            store.save_stage('teacher-batch:' + args.batch_id + suffix, batch)
        episode_ids = [row['episode_id'] for row in batch['schedule']]
        if len(episode_ids) != len(set(episode_ids)):
            raise ValueError('duplicate episodes in frozen batch')
        pricing_config = {**config, 'api': {**config['api'], 'judge': spec['evaluator']['model']}}
        prices = load_prices(args.prices, pricing_config, ('judge',))
        key = os.environ.get(config['api']['api_key_env'])
        if not key:
            result = subprocess.run(['/usr/bin/security','find-generic-password',
                '-s','agentrsi.idea_1.bailian','-a','zhanghangrui','-w'],capture_output=True,text=True)
            if result.returncode:
                raise ValueError('Bailian credential unavailable')
            key = result.stdout.strip()
        jobs = [(args.ledger, config, key, prices['judge'], batch['behavior_stage'], row, args.repair_invalid)
                for row in batch['schedule']]
        if args.workers == 1:
            results = list(map(evaluate_row, jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
                results = list(pool.map(evaluate_row, jobs))
        completed = sum(row['status'] == 'evaluated' for row in results)
        waiting = sum(row['status'] == 'waiting' for row in results)
        failures = [{k: v for k, v in row.items() if k != 'status'}
                    for row in results if row['status'] == 'failed']
        print(json.dumps({'evaluated':completed,'waiting':waiting,'failed':failures,'human_review_complete':False}))
    finally:
        store.db.close()
        lock.close()

if __name__ == '__main__':
    main()
