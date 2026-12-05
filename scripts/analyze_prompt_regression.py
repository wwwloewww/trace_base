"""Incrementally analyze complete three-seed development-validation pairs with thinking Kimi."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess

from trace_base.analyst import request_json
from trace_base.cli import load_config
from trace_base.price_lock import load_prices
from run_capability_diagnosis import RecoveryAwareBailian
from trace_base.regression_analysis import Analysis, PROMPT, validate_pair, validate_analysis, validate_feedback_schedules
from trace_base.storage import Store, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--candidate-schedule', required=True)
    p.add_argument('--bare-schedule', required=True)
    p.add_argument('--candidate-reports', required=True)
    p.add_argument('--bare-reports', required=True)
    p.add_argument('--source-ledger', required=True)
    p.add_argument('--package-stage', required=True)
    p.add_argument('--teacher-batch', required=True)
    p.add_argument('--training-report', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--request-timeout', type=int, default=3600)
    p.add_argument('--prices', default='manifests/api_unpriced_authorization_kimi.json')
    args = p.parse_args()
    if not 1 <= args.request_timeout <= 7200:
        raise ValueError('request timeout must be between 1 and 7200 seconds')
    config = load_config(args.config)
    if config['api']['analyst'] != 'kimi-k3.1-pro':
        raise ValueError('Kimi regression analyst required')
    schedules = [json.loads(Path(s).read_text()) for s in (args.bare_schedule, args.candidate_schedule)]
    validate_feedback_schedules(schedules, digest(config))
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    allowed = set(manifest['splits']['validation'])
    indexed = [{(r['task_id'], r['seed']): r for r in s['episodes']} for s in schedules]
    if set(indexed[0]) != set(indexed[1]) or any(len(i) != len(s['episodes']) for i,s in zip(indexed,schedules)):
        raise ValueError('unique matched schedule pairs required')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'analysis.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = sqlite3.connect(Path(args.source_ledger).resolve().as_uri() + '?mode=ro', uri=True)
    def stage(key):
        row = source.execute('SELECT payload FROM stages WHERE name=?', (key,)).fetchone()
        if not row:
            raise ValueError('missing source stage: ' + key)
        return json.loads(row[0])
    package = stage(args.package_stage)
    batch = stage('teacher-batch:' + args.teacher_batch)
    if batch['package_hash'] != digest(package):
        raise ValueError('teacher package source mismatch')
    training = json.loads(Path(args.training_report).read_text())
    if training.get('package_hash') != digest(package):
        raise ValueError('training package differs from supplied source')
    if training['artifact_identity'] != schedules[1]['artifact_identity']:
        raise ValueError('training record differs from candidate')
    history = [{k:v for k,v in r.items() if k != 'sample_indices'} for r in training['training']['history']]
    store = Store(str(root / 'state.sqlite'), config, False)
    provider = None
    feedback, waiting = [], []
    try:
        for task in sorted({t for t,_ in indexed[0]}, key=int):
            pairs = sorted(k for k in indexed[0] if k[0] == task)
            records = []
            if {seed for _,seed in pairs} != {101,102,103}:
                raise ValueError('all three frozen seeds required per task')
            for _,seed in pairs:
                paths = [Path(folder) / (ix[(task,seed)]['episode_id'] + '.json')
                         for folder,ix in zip((args.bare_reports,args.candidate_reports),indexed)]
                if not all(path.exists() for path in paths):
                    break
                reports = [json.loads(path.read_text()) for path in paths]
                if any(r['trajectory']['trajectory_id'] != ix[(task,seed)]['episode_id'] for r,ix in zip(reports,indexed)):
                    raise ValueError('report differs from frozen episode identity')
                if any(r['trajectory']['benchmark_score'] is None for r in reports):
                    break
                records.extend(validate_pair(*reports, task, seed, allowed, training['artifact_identity'], split='validation'))
            if len(records) != 6:
                waiting.append(task)
                continue
            demos = []
            for row in batch['schedule']:
                if row['task_id'] == task:
                    ep = stage('episode:' + row['episode_id'] + ':result')
                    if ep['split'] != 'train_demo':
                        raise ValueError('teacher source outside training')
                    demos.append({'episode_id':row['episode_id'], 'messages':ep['messages'],
                                  'termination':ep['termination']})
            payload = {'feedback_split':'validation', 'task_id':task, 'student_trajectories':records, 'original_package':package,
                       'teacher_demonstrations':demos, 'training_history':history,
                       'limitation':'Development feedback, not independent test evidence. No same-task training demonstrations are expected under task isolation. Final checkpoint only; no proof of when regression began.'}
            request = 'regression:' + digest(payload)
            if provider is None:
                key = os.environ.get(config['api']['api_key_env'])
                if not key:
                    key = subprocess.run(['/usr/bin/security','find-generic-password','-s',
                        'agentrsi.idea_1.bailian','-a','zhanghangrui','-w'], capture_output=True,
                        text=True, check=True).stdout.strip()
                price = load_prices(args.prices, config, ('analyst',))['analyst']
                provider = RecoveryAwareBailian(config['api']['base_url'], key, config['api']['analyst'], price,
                    store, 'diagnosis', timeout=args.request_timeout, enable_thinking=True,
                    default_input_token_limit=None, model_output_limit=1048576)
            result = request_json(provider,store,request,PROMPT,payload,Analysis,config,temperature=1.0)
            analysis = validate_analysis(result.model_dump(), records)
            (root / ('task-' + task + '.json')).write_text(json.dumps(
                {'input_hash':digest(payload),'analysis':analysis},ensure_ascii=False,indent=2)+'\n')
            feedback.append({'split':'validation','task_id':task,
                             'summary':json.dumps(analysis,ensure_ascii=False)})
            (root / 'package-feedback.json').write_text(json.dumps(feedback,ensure_ascii=False,indent=2)+'\n')
        (root / 'package-feedback.json').write_text(json.dumps(feedback,ensure_ascii=False,indent=2)+'\n')
        (root / 'progress.json').write_text(json.dumps({'analyzed_tasks':len(feedback),
            'waiting_tasks':waiting,'complete':not waiting},indent=2)+'\n')
        print(json.dumps({'analyzed_tasks':len(feedback),'waiting_tasks':len(waiting)}))
    finally:
        store.db.close()
        source.close()


if __name__ == '__main__':
    main()
