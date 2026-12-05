"""Refill existing GPU slots with distinct frozen diagnosis episodes until complete."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time
import urllib.parse
import urllib.request

from trace_base.cli import load_config
from trace_base.gpu_budget import settle_training_estimate
from trace_base.storage import Store, digest
from trace_base.providers import NoRedirect


def atomic_json(path, value):
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def next_episode(schedule, assigned, reports, pending_recovery=()):
    recovering = {row['episode_id'] for row in pending_recovery}
    for row in schedule:
        if row['episode_id'] not in assigned and row['episode_id'] not in recovering and not (reports / (row['episode_id'] + '.json')).exists():
            return row
    return None



def polling_delay(state, schedule, reports, stable_seconds):
    """Poll promptly during recovery, then return to the configured stable interval."""
    fast = min(60, stable_seconds)
    if state.get('pending_recovery') or any(
        event.get('status') == 'submission_requires_reconciliation'
        for event in state.get('events', [])
    ):
        return fast
    for row in schedule:
        path = reports / (row['episode_id'] + '.json')
        if not path.exists():
            continue
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            return fast
        if report.get('trajectory', {}).get('benchmark_score') is None:
            return fast
    for slot in state.get('slots', []):
        if ('-retry' in slot.get('run_id', '') and not slot.get('disabled')
                and not (reports / (slot['episode_id'] + '.json')).exists()):
            return fast
    return stable_seconds


def confirmed_oom(store, run_id):
    for sequence in range(40):
        response = store.stage(f'student_rpc:{run_id}:{sequence}:response')
        if response and response.get('response', {}).get('error_code') == 'student_gpu_out_of_memory':
            return True
    return False


def job_status(receipt):
    url = receipt['response']['data']
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != 'https' or parsed.netloc != 'quakestudio.example.invalid'
            or parsed.path != '/openapi/autoModel/getTrainingJobInfo' or parsed.fragment):
        raise ValueError('unexpected task status URL')
    with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(url, timeout=30) as response:
        result = json.load(response)
    if result.get('success') is not True:
        raise ValueError('task status unavailable')
    return result['data']


def validate_diagnosis_schedule(schedule, manifest, has_candidate):
    allowed = set(manifest['splits']['train_diagnose'])
    if any(row['task_id'] not in allowed for row in schedule):
        raise ValueError('diagnosis schedule contains non-training tasks')
    if has_candidate and any(row.get('arm') != 'prompt' for row in schedule):
        raise ValueError('current-student diagnosis requires prompt-only trajectories')


def validate_d1_schedule(frozen, config):
    from trace_base.reasoning_policy import role_options
    if (frozen.get('stage') != 'D1' or frozen.get('split') != 'validation'
            or config.get('diagnostic', {}).get('stage') != 'D1'
            or frozen.get('configuration') != config['diagnostic'].get('simulator_mode')
            or frozen.get('replicate') not in {'A', 'B'}):
        raise ValueError('invalid D1 schedule identity')
    role_options(config, 'user_simulator')
    manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
    expected = {(t, s) for t in manifest['splits']['validation'] for s in (101, 102, 103)}
    rows = frozen['episodes']
    if (len(rows) != 60 or {(r['task_id'], r['seed']) for r in rows} != expected
            or any(r.get('arm') != 'bare' for r in rows)
            or len({r['episode_id'] for r in rows}) != 60):
        raise ValueError('D1 requires 60 unique bare validation episodes')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adopt', required=True, help='Existing launch JSON; no task is resubmitted')
    p.add_argument('--output', required=True, help='New local queue directory')
    p.add_argument('--prefix', required=True)
    p.add_argument('--resume', action='store_true', help='Resume saved slots after reconciling submission failures')
    p.add_argument('--config', default='configs/pilot_16k.toml')
    p.add_argument('--schedule', default='manifests/diagnosis_bare16k_schedule_v2.json')
    p.add_argument('--ledger', default='runs/pilot16k/state.sqlite')
    p.add_argument('--reports', default='runs/pilot16k')
    p.add_argument('--split', choices=('train_diagnose', 'validation', 'full_retail'), default='train_diagnose')
    p.add_argument('--candidate-prompt')
    p.add_argument('--prices', default='manifests/api_unpriced_authorization.json')
    p.add_argument('--poll-seconds', type=int, default=600)
    args = p.parse_args()
    is_evaluation = args.split in ('validation', 'full_retail')
    root, reports = Path(args.output), Path(args.reports)
    root.mkdir(parents=True, exist_ok=args.resume)
    lock = open(reports / 'diagnosis-queue.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = load_config(args.config)
    frozen = json.loads(Path(args.schedule).read_text())
    if frozen['config_hash'] != digest(config):
        raise ValueError('schedule configuration mismatch')
    if args.poll_seconds < 60:
        raise ValueError('poll interval must be at least 60 seconds')
    is_d1 = frozen.get('stage') == 'D1'
    if is_d1:
        validate_d1_schedule(frozen, config)
        if args.split != 'validation' or args.candidate_prompt:
            raise ValueError('D1 is bare validation only')
    has_candidate = (is_evaluation and not is_d1) or bool(args.candidate_prompt)
    if has_candidate:
        if frozen.get('split') != args.split or not args.candidate_prompt:
            raise ValueError('frozen validation schedule and candidate required')
        training = json.loads((Path(args.candidate_prompt) / 'training-report.json').read_text())
        if training['artifact_identity'] != frozen.get('artifact_identity'):
            raise ValueError('validation candidate differs from frozen schedule')
        if any(row.get('arm') not in {'bare', 'prompt'} for row in frozen['episodes']):
            raise ValueError('validation arms required')
    schedule = frozen['episodes']
    if args.split == 'train_diagnose':
        manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
        validate_diagnosis_schedule(schedule, manifest, has_candidate)
    if args.split == 'full_retail':
        from trace_base.full_retail import validate_schedule
        validate_schedule(frozen, json.loads(Path(config['benchmark']['manifest']).read_text()), config)
    state = json.loads((root / 'state.json').read_text()) if args.resume else None
    slots = state['slots'] if state else json.loads(Path(args.adopt).read_text())
    if is_d1:
        for slot in slots:
            audit = (json.loads(Path(slot['new_audit']).read_text()) if 'new_audit' in slot
                     else json.loads(Path(slot['receipt']).read_text())['audit'])
            if audit['gpu_type'] != frozen.get('gpu_type'):
                raise ValueError('D1 cannot mix GPU types')
    assigned = {r['episode_id'] for r in slots if 'episode_id' in r}
    state = state or {'slots': slots, 'events': []}
    # Unknown submission outcomes remain assigned across scheduler restarts.
    assigned.update(e['episode'] for e in state['events']
                    if e.get('status') == 'submission_requires_reconciliation')
    state['status'] = 'running'
    store = Store(args.ledger, config, False)
    python = str(Path.cwd() / '.venv/bin/python')
    children = []
    def event(value):
        state['events'].append(value)
        atomic_json(root / 'state.json', state)
        print(json.dumps(value), flush=True)
    try:
        while True:
            live = False
            for index, slot in enumerate(slots):
                if slot.get('disabled'):
                    continue
                live = True
                if 'new_audit' in slot:
                    receipt = {'audit': json.loads(Path(slot['new_audit']).read_text())}
                    status_path = Path(slot['new_audit'])
                else:
                    receipt = json.loads(Path(slot['receipt']).read_text())
                    try:
                        status = job_status(receipt)
                    except Exception as exc:
                        # A failed observation never permits replay or slot reuse.
                        event({'slot':index,'status':'query_unavailable','error_type':type(exc).__name__})
                        continue
                    if status['jobStatus'] not in {'COMPLETED','FAILED','CANCELED','CANCELLED','STOPPED'}:
                        continue
                    status_path = root / (slot['run_id'] + '-status.json')
                    atomic_json(status_path, {'success':True,'data':status})
                    report_path = reports / (slot['episode_id'] + '.json')
                    if not report_path.exists():
                        # Allow coordinator report/stop completion after task termination.
                        first_seen = slot.setdefault('terminal_seen_at', time.time())
                        if time.time() - first_seen < 180:
                            continue
                        if (status['jobStatus'] == 'FAILED' and not status.get('trainingStartTime')
                                and not slot['run_id'].endswith('-retry1')):
                            settle_training_estimate(store,slot['run_id'],status,evidence=str(status_path))
                            pending = state.setdefault('pending_recovery', [])
                            if not any(r['episode_id'] == slot['episode_id'] for r in pending):
                                row = next(r for r in schedule if r['episode_id'] == slot['episode_id'])
                                pending.append({**row, 'avoid_group': receipt['audit']['group']})
                        slot['disabled'] = True
                        event({'slot':index,'episode':slot['episode_id'],'status':'missing_report_requires_recovery'})
                        continue
                    result = json.loads(report_path.read_text())
                    trajectory = result['trajectory']
                    if (trajectory['trajectory_id'] != slot['episode_id']
                            or trajectory['task_id'] != slot['task_id'] or trajectory['seed'] != slot['seed']):
                        raise ValueError('completed report schedule mismatch')
                    settle_training_estimate(store,slot['run_id'],status,evidence=str(status_path))
                    if trajectory['benchmark_score'] is None:
                        pending = state.setdefault('pending_recovery', [])
                        if (not slot['run_id'].endswith('-retry1')
                                and confirmed_oom(store, slot['run_id'])
                                and not any(r['episode_id'] == slot['episode_id'] for r in pending)):
                            pending.append(next(r for r in schedule if r['episode_id'] == slot['episode_id']))
                        event({'slot':index,'episode':slot['episode_id'],'status':'unscored_requires_recovery'})
                    else:
                        event({'slot':index,'episode':slot['episode_id'],'status':'scored',
                               'reward':trajectory['benchmark_score']})
                recovery = state.get('pending_recovery', [])
                group = receipt['audit']['group']
                recovery_index = next((i for i,r in enumerate(recovery)
                    if group in {'l20_e', 'llm_default'} and r.get('avoid_group') != group), None)
                retry = recovery_index is not None
                row = recovery.pop(recovery_index) if retry else next_episode(schedule, assigned, reports, recovery)
                if row is None:
                    slot['disabled'] = True
                    continue
                assigned.add(row['episode_id'])
                arm = ('-' + row['arm']) if has_candidate else ''
                run_id = f'{args.prefix}{arm}-t{row["task_id"]}-s{row["seed"]}' + ('-retry1' if retry else '')
                folder = root / run_id
                receipt_path = root / (run_id + '-receipt.json')
                audit_path = root / (run_id + '-audit.json')
                audit = {**receipt['audit'], 'checked_at':datetime.now(timezone.utc).isoformat(),
                    'availability_policy':'queue_known_pool', 'pool_available':None,
                    'occupancy_source':str(status_path),
                    'selection_reason':'Refill a terminal task slot with the next distinct frozen episode; queue if unavailable.'}
                if has_candidate or is_d1:
                    resources = root / (run_id + '-resources.json')
                    subprocess.run([python, str(Path.home() / '.codex/skills/agentrsi-workflow/scripts/fetch_resources.py'),
                        '--pools', *(['A100-Small', 'A100-Big'] if audit['gpu_type'].startswith('A100')
                                    else [audit['gpu_type']]), '--json', '-o', str(resources)],
                        capture_output=True, timeout=180)
                    audit.update(pool_source=str(resources),
                                 pool_query_minute=datetime.now().strftime('%Y-%m-%d %H:%M'),
                                 checked_at=datetime.now(timezone.utc).isoformat())
                atomic_json(audit_path, audit)
                command = [python,'scripts/submit_capacity_probe.py','--audit',str(audit_path),
                    '--mode','student','--phase','recovery' if retry else ('candidates' if is_evaluation else 'diagnosis'),'--config',args.config,'--ledger',args.ledger,
                    '--controller-dir',str(folder),'--receipt',str(receipt_path),'--name',run_id,'--submit']
                if audit.get('student_runtime') == 'ppu':
                    command += ['--student-runtime', 'ppu', '--training-image', audit['training_image']]
                if has_candidate and row['arm'] == 'prompt':
                    command += ['--candidate-prompt', args.candidate_prompt]
                submitted = subprocess.run(command, capture_output=True, timeout=180)
                if submitted.returncode:
                    known_preflight = b'ValueError: commit and push reviewed code and asset manifests before submission'
                    if not receipt_path.exists() and known_preflight in submitted.stderr:
                        assigned.discard(row['episode_id'])
                        if retry:
                            recovery.insert(0, row)
                        event({'slot': index, 'episode': row['episode_id'],
                               'status': 'deferred_until_code_committed_no_submission'})
                        break
                    # Keep diagnostics locally, never echo potentially signed URLs.
                    failure_log = root / (run_id + '-submission.log')
                    with open(failure_log, 'ab') as handle:
                        import os
                        os.chmod(failure_log, 0o600)
                        handle.write(submitted.stdout + submitted.stderr)
                    slot['disabled'] = True
                    event({'slot':index,'episode':row['episode_id'],'status':'submission_requires_reconciliation',
                           'receipt':str(receipt_path),'exit_code':submitted.returncode})
                    continue
                slots[index] = slot = {**row,'run_id':run_id,'receipt':str(receipt_path)}
                event({'slot':index,'episode':row['episode_id'],'status':'submitted'})
                if retry and (reports / (row['episode_id'] + '.json')).exists():
                    old_report = reports / (row['episode_id'] + '.json')
                    previous = json.loads(old_report.read_text())
                    if previous['trajectory']['benchmark_score'] is not None:
                        raise ValueError('cannot retry a scored trajectory')
                    attempts = reports / 'attempts'
                    attempts.mkdir(exist_ok=True)
                    archived = attempts / (row['episode_id'] + '-attempt1.json')
                    if archived.exists():
                        raise ValueError('retry archive already exists')
                    old_report.rename(archived)
                command = [python,'scripts/wait_for_gpu_coordinator.py','--receipt',str(receipt_path),'--',
                    python,'scripts/bounded_worker.py','--timeout-seconds','3300',
                    '--output',str(root/(run_id+'-watchdog')),'--',python,'scripts/run_student_smoke.py',
                    '--config',args.config,'--ledger',args.ledger,'--task-id',row['task_id'],
                    '--seed',str(row['seed']),'--episode-id',row['episode_id'] + ('-retry1' if retry else ''),
                    '--prices',args.prices,'--split',row['source_split'] if args.split == 'full_retail' else args.split,
                    '--output',str(reports/(row['episode_id']+'.json')),'--remote-run-id',run_id,
                    '--mailbox',str(folder/'mailbox.json'),'--student-identity',str(folder/'student-identity.json'),
                    '--ready-url-file',str(folder/'ready-url.txt')]
                if has_candidate and row['arm'] == 'prompt':
                    command += ['--candidate-artifact-id', frozen['artifact_identity']]
                if args.split == 'full_retail':
                    command += ['--full-retail-evaluation']
                if retry:
                    command += ['--trajectory-id', row['episode_id']]
                # Keep coordinator errors available for infrastructure recovery,
                # and detach its session from scheduler restarts.
                log_path = root / (run_id + '-coordinator.log')
                with log_path.open('ab') as log:
                    log_path.chmod(0o600)
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=log, start_new_session=True)
                children.append(child)
                slot['coordinator_pid'] = child.pid
                atomic_json(root/'state.json',state)
            if not live:
                break
            # Reap ended coordinators while the official state controls slot reuse.
            for child in children:
                child.poll()
            time.sleep(polling_delay(state, schedule, reports, args.poll_seconds))
        state['status'] = 'ended_check_reports_and_disabled_slots'
        atomic_json(root/'state.json',state)
    finally:
        store.db.close()
        lock.close()


if __name__ == '__main__':
    main()
