"""Collect only simulator opening requests for the same-task Retail teaching pool."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess

from trace_base.cli import load_config
from trace_base.native_bridge import NativeUser
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.retail import Retail
from trace_base.storage import Store, digest


def collect(job):
    config, ledger, task, key, price = job
    store = Store(ledger, config, False)
    try:
        stage = 'same-task-opening:' + task
        cached = store.stage(stage)
        if cached is not None:
            return cached
        adapter = Retail('work/upstream/tau2-bench', config['benchmark']['manifest'])
        adapter.reset(task, 101, split='train_demo')
        provider = Bailian(config['api']['base_url'], key, config['api']['user_simulator'],
            price, store, 'candidates', timeout=config['api']['timeout_seconds'],
            max_retries=config['api']['max_retries'], default_input_token_limit=None)
        user = NativeUser(adapter.simulator_instructions(), provider, stage)
        response, stopped = user.respond({'role': 'assistant', 'content': 'Hi! How can I help you today?'})
        if stopped or response.get('role') != 'user' or not response.get('content', '').strip():
            raise ValueError('usable opening request required')
        card = {'task_id': task, 'description': response['content'],
                'tools': [t['function']['name'] for t in adapter.visible_context()['tools']]}
        result = {'card': card, 'source_request_id': stage + ':user:0',
                  'manifest_hash': adapter.manifest['manifest_hash'],
                  'simulator_model': provider.model}
        store.save_stage(stage, result)
        return result
    finally:
        store.db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/same-task-qwen4-v1.toml')
    p.add_argument('--ledger', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--prices', default='manifests/api_unpriced_authorization_kimi.json')
    p.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    config = load_config(args.config)
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    if manifest.get('data_protocol') != 'same_task_full_retail_v1':
        raise ValueError('explicit same-task protocol required')
    Path(args.ledger).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.ledger + '.cards.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = Store(args.ledger, config, False); store.db.close()
        key = os.environ.get(config['api']['api_key_env'])
        if not key:
            result = subprocess.run(['/usr/bin/security', 'find-generic-password',
                '-s', 'agentrsi.idea_1.bailian', '-a', 'zhanghangrui', '-w'], capture_output=True, text=True)
            if result.returncode:
                raise ValueError('Bailian credential unavailable')
            key = result.stdout.strip()
        price = load_prices(args.prices, config, ('user_simulator',))['user_simulator']
        jobs = [(config, args.ledger, task, key, price) for task in manifest['splits']['train_demo']]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
            results = list(pool.map(collect, jobs))
        bundle = {'scope': 'simulator_opening_requests_only_not_hidden_answers_or_student_diagnosis',
                  'manifest_hash': manifest['manifest_hash'], 'sources': results,
                  'cards': [r['card'] for r in results]}
        bundle['hash'] = digest(bundle)
        Path(args.output).write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({'task_cards': len(results), 'output': args.output}))


if __name__ == '__main__':
    main()
