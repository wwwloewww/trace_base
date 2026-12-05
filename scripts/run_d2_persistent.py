"""One loaded GPU model serves all remaining D1 cells, with isolated episodes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from trace_base.cli import load_config
from trace_base.episodes import run_student_episode, student_trajectory
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.reasoning_policy import role_options
from trace_base.retail import Retail
from trace_base.storage import Store
from trace_base.student_mailbox import CLIStudentMailbox, SignedStudentMailbox
from trace_base.student_rpc import RemoteStudentActor
from run_student_smoke import validate_remote_identity


def failed_modes(root):
    failed = {}
    for mode in ('s0', 's1', 's2', 's3', 's4'):
        scores = []
        for rep in ('a', 'b'):
            entries = [json.loads(p.read_text())['trajectory']
                       for p in (root/mode/rep).glob('diag-d1-*.json')]
            scores.append({(t['task_id'], t['seed']): t['benchmark_score']
                           for t in entries if t['benchmark_score'] is not None})
        a, b = scores
        paired = a.keys() & b.keys()
        flips = sum(a[k] != b[k] for k in paired)
        planned, allowed = (12, 1) if mode in {'s3', 's4'} else (60, 3)
        if flips > allowed:
            failed[mode] = {'complete_pairs': len(paired), 'flips': flips,
                'planned_pairs': planned, 'minimum_final_flip_rate': flips/planned,
                'reason': 'cannot_meet_local_12_pair_gate' if mode in {'s3', 's4'} else 'cannot_meet_5_percent_flip_gate'}
    return failed


def resume_sequence(student):
    """Reconcile already issued requests without replaying generation."""
    prefix = 'student_rpc:' + student.run_id + ':'
    names = [n for (n,) in student.store.db.execute('SELECT name FROM stages')
             if n.startswith(prefix) and n[len(prefix):].isdigit()]
    indices = sorted(int(n[len(prefix):]) for n in names)
    if indices != list(range(len(indices))):
        raise ValueError('noncontiguous resident request history')
    for sequence in indices:
        key = prefix + str(sequence)
        if student.store.stage(key + ':response') is not None:
            continue
        if sequence != indices[-1]:
            raise ValueError('unresolved nonfinal resident request')
        request = student.store.stage(key)
        deadline = time.monotonic() + 120
        result = None
        while time.monotonic() < deadline:
            result = student.receive(sequence, min(30, deadline-time.monotonic()))
            if result is not None:
                break
            time.sleep(1)
        if (not isinstance(result, dict) or result.get('protocol') != 2
                or result.get('run_id') != student.run_id or result.get('sequence') != sequence
                or result.get('request_fingerprint') != request['fingerprint']
                or result.get('student_identity') != student.identity):
            raise ValueError('cannot reconcile outstanding resident response')
        student.store.save_stage(key + ':response', result, key)
    if indices and student.store.stage(prefix + str(indices[-1]) + ':response')['response'].get('control') == 'stopped':
        raise ValueError('resident worker already stopped')
    student.sequence = len(indices)


def run_rows(rows, student, adapter, stores, configs, providers, output_root):
    """The only shared model state is frozen weights; every episode gets reset."""
    completed = 0
    for row in rows:
        cell = (row['configuration'].lower(), row['replicate'].lower())
        failures = failed_modes(output_root)
        if failures:
            (output_root/'early-stop.json').write_text(json.dumps(failures, indent=2)+'\n')
        if cell[0] in failures:
            continue
        config, store = configs[cell[0]], stores[cell]
        path = output_root / cell[0] / cell[1] / (row['episode_id'] + '.json')
        # All coordinators share this local filesystem. Keep the exclusive
        # claim after an interruption so an uncertain episode is reconciled.
        claim = path.with_suffix('.claim')
        if not path.exists():
            try:
                handle = claim.open('x')
            except FileExistsError:
                continue
            with handle:
                handle.write(student.run_id + '\n')
        if path.exists():
            old = json.loads(path.read_text())
            if old['trajectory']['benchmark_score'] is None:
                raise ValueError('unscored existing episode requires explicit recovery')
            continue
        if store.stage('episode:' + row['episode_id'] + ':started') is not None:
            raise ValueError('unfinished episode must not be silently replayed')
        adapter.reset(row['task_id'], row['seed'], split='validation')
        if adapter.initial_messages:
            raise ValueError('initial-history tasks unsupported')
        before = student.sequence
        episode = run_student_episode(adapter, student, *providers[cell], store,
            row['episode_id'], row['task_id'], row['seed'], split='validation',
            max_agent_calls=40, max_total_calls=80, max_seconds=7200 if cell[0] == 's4' else 1200)
        amounts = [json.loads(amount) for request, amount in store.db.execute('SELECT id,amount FROM reservations')
                   if request.startswith('api:' + row['episode_id'] + ':')]
        usage = {k: sum(a.get(k, 0) for a in amounts)
                 for k in ('api_calls', 'input_tokens', 'output_tokens')}
        cost = None if store.stage('accounting:unpriced_authorization') else sum(a.get('cost_micros_cny', 0) for a in amounts)/1e6
        trajectory = student_trajectory(episode, row['episode_id'], config['benchmark']['revision'],
                                        api_usage=usage, estimated_cost=cost)
        store.save_stage('student_trajectory:' + row['episode_id'], trajectory,
                         'episode:' + row['episode_id'] + ':result')
        report = {'scope': 'single_native_student_validation', 'episode': episode,
                  'trajectory': trajectory, 'budget': store.usage(), 'attempt_id': row['episode_id'],
                  'persistent_session': {'run_id': student.run_id, 'first_sequence': before,
                                         'next_sequence': student.sequence}}
        pending = path.with_suffix('.pending')
        with pending.open('x') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        pending.replace(path)
        completed += 1
        print(json.dumps({'episode_id': row['episode_id'], 'score': trajectory['benchmark_score'],
                          'completed_in_session': completed}), flush=True)
        if episode['evaluation'] is None or trajectory['benchmark_score'] is None:
            raise RuntimeError('infrastructure interruption; preserve session evidence for recovery')
    return completed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--schedule', required=True)
    p.add_argument('--design', default='reports/diag_d1_design.json')
    p.add_argument('--run-id', required=True)
    p.add_argument('--controller-dir', required=True)
    p.add_argument('--output-root', default='runs/diag-d1')
    p.add_argument('--prices', default='manifests/api_unpriced_authorization_qwen4_teaching.json')
    p.add_argument('--resume-session', action='store_true', help='Only after old coordinator has exited')
    p.add_argument('--d5-candidate-id', help='Verified D5 adapter descriptor digest; separate output root required')
    p.add_argument('--d5-config')
    args = p.parse_args()
    plan = json.loads(Path(args.schedule).read_text())
    rows = plan['episodes']
    master = json.loads(Path(args.design).read_text())['episodes']
    approved = {r['episode_id']: r for r in master}
    if (not 1 <= len(rows) <= 240 or len({r['episode_id'] for r in rows}) != len(rows)
            or any(r != approved.get(r['episode_id']) for r in rows)):
        raise ValueError('persistent schedule must be a unique subset of frozen D1 design')
    modes = sorted({row['configuration'].lower() for row in rows})
    if not set(modes) <= {'d2-1', 'd2-2', 'd2-4', 'd2-5'}:
        raise ValueError('unknown D1 simulator mode')
    configs = {m: load_config(f'configs/diag-{m}.toml') for m in modes}
    if args.d5_candidate_id or args.d5_config:
        if modes != ['d2-4']:
            raise ValueError('D5 reuses only the frozen thinking baseline cohort')
        configs = {'d2-4': load_config(args.d5_config or 'configs/diag-d5-rollout.toml')}
        if configs['d2-4'].get('diagnostic', {}).get('stage') != 'D5':
            raise ValueError('D5 candidate requires D5 configuration')
    config = configs[modes[0]]
    root, controller = Path(args.output_root), Path(args.controller_dir)
    identity = json.loads((controller/'student-identity.json').read_text())
    for c in configs.values():
        validate_remote_identity(identity, c, args.d5_candidate_id)
    SignedStudentMailbox(args.run_id, json.loads((controller/'mailbox.json').read_text()), reusable=True)
    key = os.environ.get(config['api']['api_key_env'])
    if not key:
        result = subprocess.run(['/usr/bin/security', 'find-generic-password', '-s',
                                 'agentrsi.idea_1.bailian', '-a', 'zhanghangrui', '-w'],
                                capture_output=True, text=True)
        if result.returncode == 0:
            key = result.stdout.strip()
    if not key:
        raise ValueError('missing local API credential')
    ready = CLIStudentMailbox(args.run_id, ready=True)
    deadline = time.monotonic()+21600
    while time.monotonic() < deadline:
        value = ready.receive(0, 30)
        if value is not None:
            if value != {'protocol': 2, 'run_id': args.run_id, 'status': 'ready', 'student_identity': identity}:
                raise ValueError('persistent readiness identity mismatch')
            break
        time.sleep(5)
    else:
        raise TimeoutError('persistent model readiness timeout')
    stores, providers = {}, {}
    session = Store(controller/'rpc.sqlite', config, mock=False)
    mailbox = CLIStudentMailbox(args.run_id, reusable=True)
    student = RemoteStudentActor(run_id=args.run_id, identity=identity, store=session,
                                publish=mailbox.publish, receive=mailbox.receive, max_requests=9600,
                                timeout=360)
    if args.resume_session:
        resume_sequence(student)
    try:
        for mode in modes:
            c = configs[mode]
            prices = load_prices(args.prices, c, ('user_simulator', 'judge'))
            for rep in ('a', 'b'):
                store = stores[mode, rep] = Store(root/mode/rep/'state.sqlite', c, mock=False)
                roles = ('judge',) if mode in {'s3', 's4'} else ('user_simulator', 'judge')
                providers[mode, rep] = [Bailian(c['api']['base_url'], key, c['api'][role], prices[role],
                    store, 'candidates', timeout=1800, max_retries=c['api']['max_retries'],
                    **role_options(c, role), default_input_token_limit=64000)
                    for role in roles]
                if mode in {'s3', 's4'}:
                    from trace_base.local_user import LocalUser
                    providers[mode, rep].insert(0, LocalUser(student))
        from trace_base.frozen_opening import FrozenOpening
        for pair in providers.values():
            pair[0] = FrozenOpening(pair[0], 'runs/diag-d2/frozen-openings')
        adapter = Retail('work/upstream/tau2-bench', config['benchmark']['manifest'])
        run_rows(rows, student, adapter, stores, configs, providers, root)
    finally:
        try:
            student.close()
        finally:
            for store in stores.values():
                store.db.close()
            session.db.close()


if __name__ == '__main__':
    main()
