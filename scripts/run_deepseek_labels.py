"""Independent DeepSeek max labels over the frozen Kimi capability dictionary."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from trace_base.analyst import label_candidate, checked_trajectories
from trace_base.cli import load_config
from trace_base.storage import Store, digest
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian

CONFIG = 'configs/pilot_16k_deepseek_max.toml'
LEDGER = 'runs/deepseek-max-v1/state.sqlite'
RUN = 'diagnosis16k-deepseek-max-v1'

def provider(config, store, key):
    price = load_prices('manifests/api_unpriced_authorization_deepseek.json', config, ('analyst',))['analyst']
    return Bailian(config['api']['base_url'], key, config['api']['analyst'], price,
                   store, 'diagnosis', timeout=1800, max_retries=2,
                   default_input_token_limit=None, enable_thinking=True,
                   reasoning_effort='max', model_output_limit=393216)

def worker(job):
    config, key, manifest, candidate, records, run = job
    store = Store(LEDGER, config, False)
    try:
        return label_candidate(provider(config, store, key), store, config, manifest,
                               candidate, records, RUN, run_index=run)
    finally:
        store.db.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=80, choices=range(1,81))
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    config = load_config(CONFIG)
    key = os.environ.get(config['api']['api_key_env'])
    if not key:
        result = subprocess.run(['/usr/bin/security','find-generic-password','-s',
            'agentrsi.idea_1.bailian','-a','zhanghangrui','-w'], capture_output=True,text=True,check=True)
        key = result.stdout.strip()
    store = Store(LEDGER, config, False)
    store.save_stage('budget:teacher_input_unlimited', {'input_tokens_limit':None,'phases':['diagnosis','candidates']})
    store.save_stage('budget:teacher_output_unlimited', {'output_tokens_limit':None,'phases':['diagnosis','candidates']})
    api = provider(config, store, key)
    if args.probe:
        response = api.complete('connectivity-deepseek-max-v1', [{'role':'user','content':'Return only JSON: {"ok":true}'}],temperature=1.0,max_tokens=None)
        print(json.dumps({'model':response.get('model'),'usage':response.get('usage'),'answer':response['choices'][0]['message'].get('content')}),flush=True)
        store.db.close()
        return
    source = sqlite3.connect('file:runs/kimi-v1/state.sqlite?mode=ro',uri=True)
    row = source.execute('select payload,sha from stages where name=?',('discovery:diagnosis16k-kimi-v1:result',)).fetchone()
    source.close()
    discovery = json.loads(row[0]); assert digest(discovery)==row[1]
    candidates = discovery['candidates']
    schedule = json.loads(Path('manifests/diagnosis_16k_analysis_kimi_v1.json').read_text())
    records=[]
    for item in schedule['episodes']:
        record=json.loads((Path('runs/pilot16k')/(item['episode_id']+'.json')).read_text())['trajectory']
        assert (record['trajectory_id'],record['task_id'],record['seed'])==(item['episode_id'],item['task_id'],item['seed'])
        records.append(record)
    manifest=json.loads(Path(config['benchmark']['manifest']).read_text())
    checked_trajectories(records,manifest,False)
    store.save_stage('labeling:source', {'source_discovery_sha':row[1], 'candidates':candidates,
        'trajectory_hash':digest(records),'config_hash':digest(config),'scope':'fresh labels; shared frozen Kimi candidates; no imported labels'})
    store.save_stage('execution:workers',{'maximum_workers':args.workers})
    jobs=[(config,key,manifest,c,records,r) for r in range(config['diagnosis']['labeling_runs']) for c in candidates]
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn')) as pool:
        futures={pool.submit(worker,j):(j[3]['capability_id'],j[-1]) for j in jobs}
        for f in as_completed(futures):
            cap,r=futures[f]
            try:
                print(json.dumps(f.result()),flush=True)
            except Exception as exc:
                failure={'capability_id':cap,'run':r,'error_type':type(exc).__name__,'error':str(exc)}
                failures.append(failure);print(json.dumps(failure),flush=True)
    if failures:
        Path('runs/deepseek-max-v1/failures.json').write_text(json.dumps(failures,indent=2))
        store.db.close()
        return 1
    results=[label_candidate(api,store,config,manifest,c,records,RUN) for c in candidates]
    Path('runs/deepseek-max-v1/labels-complete.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    store.db.close()
    return 0

if __name__=='__main__':
    raise SystemExit(main())
