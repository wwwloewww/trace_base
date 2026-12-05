"""Paired student capability checks using unchanged teacher criteria; no test feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess

from trace_base.behavior_judge import evaluate_transcript, validate_spec
from trace_base.cli import load_config
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.regression_analysis import validate_pair
from trace_base.storage import Store, digest


def score_one(job):
    ledger, config, api_key, price, report, arm = job
    store = Store(ledger, config, False)
    try:
        provider = Bailian(config['api']['base_url'], api_key, 'qwen4-max', price,
            store, 'candidates', timeout=1800, enable_thinking=True, reasoning_effort='xhigh',
            default_input_token_limit=None)
        judgment = evaluate_transcript(provider, store, 'student-behavior:spec',
            report['episode'], config, repair_invalid=True)
        t = report['trajectory']
        return {'status':'evaluated', 'arm':arm, 'task_id':t['task_id'], 'seed':t['seed'],
                'trajectory_id':t['trajectory_id'], 'report_hash':digest(report),
                'benchmark_score':t['benchmark_score'], 'terminal_status':t['terminal_status'],
                'judgment':judgment}
    except Exception as exc:
        return {'status':'failed', 'arm':arm, 'trajectory_id':report['trajectory']['trajectory_id'],
                'error_type':type(exc).__name__}
    finally:
        store.db.close()


def summarize(rows, spec):
    """Only matched evaluated pairs; NA never counts as a pass."""
    indexed = {(r['task_id'], r['seed'], r['arm']):r for r in rows if r['status']=='evaluated'}
    pairs = sorted({(t,s) for t,s,a in indexed if (t,s,'bare') in indexed and (t,s,'prompt') in indexed})
    result = {'matched_pairs':len(pairs), 'checks':{}, 'benchmark':{}}
    for arm in ('bare','prompt'):
        scores = [indexed[t,s,arm]['benchmark_score'] for t,s in pairs]
        result['benchmark'][arm] = {'successes':sum(scores), 'total':len(scores),
                                    'rate':sum(scores)/len(scores) if scores else None}
    for name in spec['checks']:
        counts = {a:{'PASS':0,'FAIL':0,'NA':0} for a in ('bare','prompt')}
        wins = losses = both = 0
        for t,s in pairs:
            verdicts = {}
            for arm in counts:
                v = next(v['verdict'] for v in indexed[t,s,arm]['judgment']['checks'] if v['name']==name)
                counts[arm][v] += 1
                verdicts[arm] = v
            if 'NA' not in verdicts.values():
                both += 1
                wins += verdicts == {'bare':'FAIL','prompt':'PASS'}
                losses += verdicts == {'bare':'PASS','prompt':'FAIL'}
        for c in counts.values():
            n = c['PASS'] + c['FAIL']
            c['applicable'] = n
            c['pass_rate'] = c['PASS']/n if n else None
        result['checks'][name] = {'arms':counts,'both_applicable':both,'wins':wins,'losses':losses}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config','source-ledger','behavior-stage','bare-schedule','candidate-schedule',
                 'bare-reports','candidate-reports','output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--prices', default='manifests/api_unpriced_authorization_kimi.json')
    p.add_argument('--workers', type=int, choices=range(1,9), default=2)
    args = p.parse_args()
    config = load_config(args.config)
    if config['api']['judge'] != 'qwen4-max':
        raise ValueError('Qwen4 judge configuration required')
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    lock = (root/'scoring.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    source = sqlite3.connect(Path(args.source_ledger).resolve().as_uri()+'?mode=ro', uri=True)
    row = source.execute('SELECT payload,sha FROM stages WHERE name=?',(args.behavior_stage,)).fetchone()
    source.close()
    if not row or digest(json.loads(row[0])) != row[1]:
        raise ValueError('missing or corrupt source behavior specification')
    spec = json.loads(row[0]); validate_spec(spec, config)
    if spec.get('training_screening_checks'):
        raise ValueError('student evaluation requires baseline capability criteria, not added training screening')
    if spec['evaluator'].get('model') != 'qwen4-max' or spec['evaluator'].get('reasoning_effort') != 'xhigh' or not spec['evaluator'].get('enable_thinking'):
        raise ValueError('Qwen4 xhigh behavior specification required')
    schedules = [json.loads(Path(f).read_text()) for f in (args.bare_schedule,args.candidate_schedule)]
    split = schedules[0]['split']
    if split not in ('train_diagnose','validation') or schedules[1]['split'] != split:
        raise ValueError('matched training or development schedules only')
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    allowed = set(manifest['splits'][split])
    indexed = [{(r['task_id'],r['seed']):r for r in s['episodes']} for s in schedules]
    if set(indexed[0]) != set(indexed[1]) or any(len(i)!=len(s['episodes']) for i,s in zip(indexed,schedules)):
        raise ValueError('unique matched schedule pairs required')
    ledger = str(root/'state.sqlite'); store = Store(ledger, config, False)
    store.save_stage('student-behavior:spec', spec)
    store.save_stage('student-behavior:protocol', {'spec_hash':digest(spec),
        'source_ledger':str(Path(args.source_ledger).resolve()),'source_stage':args.behavior_stage,
        'schedule_hashes':[digest(s) for s in schedules], 'split':split,
        'scope':'posthoc_transcript_capability_analysis_not_prospective_admission',
        'test_feedback':False})
    store.db.close()
    api_key = os.environ.get(config['api']['api_key_env']) or subprocess.run(
        ['/usr/bin/security','find-generic-password','-s','agentrsi.idea_1.bailian','-a','zhanghangrui','-w'],
        capture_output=True,text=True,check=True).stdout.strip()
    price = load_prices(args.prices, config, ('judge',))['judge']
    jobs, waiting, excluded = [], [], []
    for task,seed in sorted(indexed[0]):
        paths = [Path(folder)/(ix[task,seed]['episode_id']+'.json') for folder,ix in
                 zip((args.bare_reports,args.candidate_reports),indexed)]
        if not all(path.exists() for path in paths):
            waiting.append([task,seed]); continue
        reports = [json.loads(path.read_text()) for path in paths]
        if any(r['trajectory']['trajectory_id']!=ix[task,seed]['episode_id'] for r,ix in zip(reports,indexed)):
            raise ValueError('report differs from schedule')
        if any(r['trajectory']['benchmark_score'] is None or r['trajectory']['terminal_status']=='environment_error' for r in reports):
            excluded.append([task,seed]); continue
        validate_pair(*reports,task,seed,allowed,schedules[1]['artifact_identity'],split=split)
        for report,arm in zip(reports,('bare','prompt')):
            if report['episode']['messages'] != report['trajectory']['messages']:
                raise ValueError('episode and trajectory evidence differ')
            jobs.append((ledger,config,api_key,price,report,arm))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn')) as pool:
        for result in pool.map(score_one,jobs):
            rows.append(result)
            (root/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
            summary = {**summarize(rows,spec),'scheduled_pairs':len(indexed[0]),
                       'waiting_pairs':waiting,'infrastructure_excluded_pairs':excluded,
                       'failed_scores':[r for r in rows if r['status']=='failed'],
                       'scope':'posthoc_'+split+'_capability_checks', 'spec_hash':digest(spec)}
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'evaluated':sum(r['status']=='evaluated' for r in rows),
                     'failed':sum(r['status']=='failed' for r in rows),'waiting_pairs':len(waiting)}))


if __name__ == '__main__':
    main()
