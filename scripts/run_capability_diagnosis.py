"""Discover and optionally label capabilities after the frozen student schedule finishes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from trace_base.analyst import checked_trajectories, discover_batched, label_candidate, request_json, DISCOVER, Discovery
from trace_base.cli import load_config
from trace_base.storage import Store, digest
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian


class RecoveryAwareBailian(Bailian):
    def complete(self, request_id, *args, **kwargs):
        recovery = self.ledger.stage('request-recovery:' + request_id)
        if recovery:
            request_id = recovery['replacement_request_id']
        if self.ledger.stage('unsent-recovery:' + request_id):
            request_id += ':posix-recovery1'
        spacing = float(os.environ.get('TRACE_LABEL_REQUEST_SPACING', '0'))
        if not 0 <= spacing <= 300:
            raise ValueError('label request spacing must be between 0 and 300 seconds')
        if spacing and not self.ledger.stage('api:' + request_id):
            time.sleep(spacing)
        return super().complete(request_id, *args, **kwargs)


def analyst_options(config):
    if config['api']['analyst'] == 'kimi-k3.1-pro':
        return {'default_input_token_limit': None, 'enable_thinking': True,
                'model_output_limit': config['api']['teacher_model_output_limit']}
    return {'default_input_token_limit': 64000}


def label_one_job(job):
    config, ledger, key, price, manifest, candidate, records, discovery_id, request_timeout = job
    store = Store(ledger, config, False)
    try:
        provider = RecoveryAwareBailian(config['api']['base_url'], key, config['api']['analyst'],
            price, store, 'diagnosis', timeout=request_timeout or (1800 if config['api']['analyst'] == 'kimi-k3.1-pro' else config['api']['timeout_seconds']),
            max_retries=config['api']['max_retries'], **analyst_options(config))
        return label_candidate(provider, store, config, manifest, candidate, records, discovery_id)
    finally:
        store.db.close()


def discovery_one_job(job):
    config, ledger, key, price, batch, index, discovery_id, request_timeout = job
    store = Store(ledger, config, False)
    try:
        provider = RecoveryAwareBailian(config['api']['base_url'], key, config['api']['analyst'],
            price, store, 'diagnosis',
            timeout=request_timeout or (1800 if config['api']['analyst'] == 'kimi-k3.1-pro' else config['api']['timeout_seconds']),
            max_retries=config['api']['max_retries'], **analyst_options(config))
        request_json(provider, store, f'discovery:{discovery_id}:batch{index}', DISCOVER,
            {'trajectories': batch, 'maximum_candidates': config['diagnosis']['max_capabilities']},
            Discovery, config, temperature=config['api']['teacher_temperature'])
        return index
    finally:
        store.db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/pilot_16k.toml')
    p.add_argument('--schedule', default='manifests/diagnosis_bare16k_schedule_v2.json')
    p.add_argument('--reports', default='runs/pilot16k')
    p.add_argument('--ledger', default='runs/pilot16k/state.sqlite')
    p.add_argument('--prices', default='manifests/api_unpriced_authorization.json')
    p.add_argument('--discovery-id', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--label', action='store_true')
    p.add_argument('--request-timeout', type=int, default=None, help='HTTP wall timeout in seconds; operational setting only')
    p.add_argument('--discovery-workers', type=int, choices=range(1, 9), default=1)
    p.add_argument('--label-workers', type=int, choices=range(1, 9), default=8)
    p.add_argument('--capability-id', action='append', help='Resume only specified failed candidates')
    args = p.parse_args()
    if args.request_timeout is not None and not 1 <= args.request_timeout <= 3600:
        raise ValueError('request timeout must be between 1 and 3600 seconds')
    config = load_config(args.config)
    schedule = json.loads(Path(args.schedule).read_text())
    if schedule['config_hash'] != digest(config):
        raise ValueError('diagnosis schedule config mismatch')
    if Path(args.output).exists():
        raise ValueError('new output path required; immutable stages handle API recovery')
    records, missing = [], []
    for row in schedule['episodes']:
        path = Path(args.reports) / (row['episode_id'] + '.json')
        if not path.exists():
            missing.append(row['episode_id'])
            continue
        record = json.loads(path.read_text())['trajectory']
        if (record['trajectory_id'] != row['episode_id'] or record['task_id'] != row['task_id']
                or record['seed'] != row['seed']):
            raise ValueError('trajectory differs from frozen task/seed schedule')
        records.append(record)
    if missing:
        print(json.dumps({'status':'waiting_for_diagnosis_episodes','missing':len(missing),
                          'collected':len(records),'api_calls':0}))
        return 2
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    checked_trajectories(records, manifest, False)
    prices = load_prices(args.prices, config, ('analyst',))
    key = os.environ.get(config['api']['api_key_env'])
    if not key:
        credential = subprocess.run(['/usr/bin/security','find-generic-password',
            '-s','agentrsi.idea_1.bailian','-a','zhanghangrui','-w'],capture_output=True,text=True)
        if credential.returncode:
            raise ValueError('Bailian credential unavailable')
        key = credential.stdout.strip()
    store = Store(args.ledger, config, False)
    try:
        provider = RecoveryAwareBailian(config['api']['base_url'],key,config['api']['analyst'],prices['analyst'],
            store,'diagnosis',timeout=args.request_timeout or (1800 if config['api']['analyst'] == 'kimi-k3.1-pro' else config['api']['timeout_seconds']),
            max_retries=config['api']['max_retries'],**analyst_options(config))
        def run_batches(batches):
            jobs = [(config, args.ledger, key, prices['analyst'], batch, index,
                     args.discovery_id, args.request_timeout) for index, batch in enumerate(batches)]
            with ProcessPoolExecutor(max_workers=args.discovery_workers,
                                     mp_context=get_context('spawn')) as pool:
                list(pool.map(discovery_one_job, jobs))
        result = discover_batched(provider,store,config,manifest,records,args.discovery_id,
            batch_runner=run_batches if args.discovery_workers > 1 else None)
        if args.label:
            candidates = result['candidates']
            if args.capability_id:
                requested = set(args.capability_id)
                if not requested <= {c['capability_id'] for c in candidates}:
                    raise ValueError('unknown capability requested')
                candidates = [c for c in candidates if c['capability_id'] in requested]
                result = {**result, 'label_scope': sorted(requested)}
            jobs = [(config, args.ledger, key, prices['analyst'], manifest, candidate,
                     records, args.discovery_id, args.request_timeout) for candidate in candidates]
            # HTTP wall deadlines use POSIX signals: each API worker must own
            # a process main thread, as well as its SQLite connection.
            with ProcessPoolExecutor(max_workers=args.label_workers,
                                     mp_context=get_context('spawn')) as pool:
                result['label_results'] = list(pool.map(label_one_job, jobs))
        result['budget'] = store.usage()
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        with Path(args.output).open('x') as output:
            json.dump(result,output,ensure_ascii=False,indent=2)
        print(json.dumps({'status':result['status'],'candidates':len(result['candidates']),
                          'labeled':args.label}))
    finally:
        store.db.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
