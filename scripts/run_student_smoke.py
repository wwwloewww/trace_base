from trace_base.reasoning_policy import role_options
"""One frozen bare-student training-diagnosis episode; run in a budgeted CUDA job."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from trace_base.cli import load_config
from trace_base.episodes import run_student_episode, student_trajectory
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.retail import Retail
from trace_base.storage import Store, digest
from trace_base.student_actor import StudentActor
from trace_base.student_protocol import inference_options, inference_identity
from trace_base.student_assets import load_student
from trace_base.student_mailbox import SignedStudentMailbox, CLIStudentMailbox
from trace_base.student_rpc import RemoteStudentActor


def validate_remote_identity(identity, config, candidate_artifact_id=None):
    expected_inference = inference_identity(config)
    for key in ('max_new_tokens', 'enable_thinking', 'text_package_sha256', 'local_user_decoding', 'sampling', 'sampling_seed_policy'):
        default = False if key == 'enable_thinking' else None
        if identity.get(key, default) != expected_inference.get(key, default):
            raise ValueError('remote student inference settings mismatch')
    expected_modules = [candidate_artifact_id] if candidate_artifact_id else []
    if (identity.get('model_id') != config['student']['model_id']
            or identity.get('revision') != config['student']['revision']
            or identity.get('use_prompt') is not bool(candidate_artifact_id)
            or identity.get('module_ids') != expected_modules
            or identity.get('max_context') != config['student'].get('max_context', 8192)):
        raise ValueError('remote identity must match requested frozen student and prompt')
    if candidate_artifact_id:
        if (not re.fullmatch(r'[0-9a-f]{64}', candidate_artifact_id)
                or not re.fullmatch(r'[0-9a-f]{64}', identity.get('prompt_sha256') or '')):
            raise ValueError('candidate artifact and prompt tensor hashes required')
    elif identity.get('prompt_sha256') is not None:
        raise ValueError('bare student cannot claim prompt bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--episode-id', required=True)
    parser.add_argument('--trajectory-id', help='Canonical schedule ID for a separately named infrastructure retry')
    parser.add_argument('--seed', type=int, choices=(101, 102, 103), default=101)
    parser.add_argument('--prices', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--checkout', default='work/upstream/tau2-bench')
    parser.add_argument('--ledger', default='runs/pilot/state.sqlite')
    parser.add_argument('--remote-run-id', help='Keep simulator/judge on Mac; student runs on GPU')
    parser.add_argument('--mailbox', help='Private controller scoped-URL file')
    parser.add_argument('--student-identity', help='Expected frozen student identity JSON')
    parser.add_argument('--ready-url-file', help='Private readiness capability; wait for verified model load')
    parser.add_argument('--split', choices=('train_diagnose', 'train_demo', 'validation', 'test'), default='train_diagnose')
    parser.add_argument('--candidate-artifact-id', help='Completed candidate identity for remote validation')
    parser.add_argument('--full-retail-evaluation', action='store_true')
    args = parser.parse_args()
    is_evaluation = args.split == 'validation' or args.full_retail_evaluation
    if args.candidate_artifact_id and (not args.remote_run_id or not (is_evaluation or args.split == 'train_diagnose')):
        raise ValueError('candidate execution requires remote worker and diagnosis or evaluation split')
    remote_args = (args.remote_run_id, args.mailbox, args.student_identity)
    if any(remote_args) and not all(remote_args):
        raise ValueError('remote run ID, mailbox and student identity must be supplied together')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.episode_id):
        raise ValueError('simple unique episode ID required')
    if args.trajectory_id and not args.episode_id.startswith(args.trajectory_id + '-retry'):
        raise ValueError('retry episode must extend its canonical trajectory ID')
    config = load_config(args.config)
    adapter = Retail(args.checkout, config['benchmark']['manifest'],
                     full_retail_evaluation=args.full_retail_evaluation)
    adapter.reset(args.task_id, args.seed, split=args.split)
    if adapter.initial_messages:
        raise ValueError('initial-history tasks unsupported')
    output = Path(args.output)
    if output.exists():
        raise ValueError('new output path required')
    roles = ('user_simulator', 'judge')
    prices = load_prices(args.prices, config, roles)
    key = os.environ.get(config['api']['api_key_env'])
    if not key and args.remote_run_id:
        credential = subprocess.run(['/usr/bin/security', 'find-generic-password',
            '-s', 'agentrsi.idea_1.bailian', '-a', 'zhanghangrui', '-w'],
            capture_output=True, text=True)
        if credential.returncode == 0:
            key = credential.stdout.strip()
    if not key:
        raise ValueError('worker API credential environment variable required')
    store = Store(args.ledger, config, mock=False)
    remote_student = None
    try:
        if args.remote_run_id:
            identity = json.loads(Path(args.student_identity).read_text())
            validate_remote_identity(identity, config, args.candidate_artifact_id)
            mailbox = SignedStudentMailbox(args.remote_run_id, json.loads(Path(args.mailbox).read_text()))
            if len(mailbox.urls['request_put']) != 41:
                raise ValueError('40 generation slots plus one stop slot required')
            mailbox = CLIStudentMailbox(args.remote_run_id)
            student = remote_student = RemoteStudentActor(run_id=args.remote_run_id,
                identity=identity, store=store, publish=mailbox.publish, receive=mailbox.receive)
            if args.ready_url_file:
                ready = CLIStudentMailbox(args.remote_run_id, ready=True)
                deadline = time.monotonic() + 21600
                while time.monotonic() < deadline:
                    result = ready.receive(0, min(30, deadline - time.monotonic()))
                    if result is not None:
                        if result != {'protocol': 2, 'run_id': args.remote_run_id, 'status': 'ready',
                                      'student_identity': identity}:
                            raise ValueError('remote student readiness identity mismatch')
                        break
                    time.sleep(min(5, max(0, deadline - time.monotonic())))
                else:
                    raise TimeoutError('remote student did not become ready')
        else:
            model, tokenizer, weights = load_student(config, args.weights, seed=17)
            student = StudentActor(model, tokenizer, model_id=config['student']['model_id'],
                revision=config['student']['revision'], weight_manifest_hash=digest(weights),
                module_ids=(), use_prompt=False, mock=False,
                max_context=config['student'].get('max_context', 8192), **inference_options(config))
        providers = [Bailian(config['api']['base_url'], key, config['api'][role], prices[role],
            store, 'candidates' if is_evaluation else 'diagnosis', timeout=1800 if config['api'].get('reasoning_policy') == 'highest_v1' else config['api']['timeout_seconds'],
            **role_options(config, role),
            max_retries=config['api']['max_retries'], default_input_token_limit=64000) for role in roles]
        episode = run_student_episode(adapter, student, *providers, store, args.episode_id,
            args.task_id, args.seed, split=args.split,
            max_agent_calls=40, max_total_calls=80, max_seconds=1200)
        # Only this episode's API reservations, including unconfirmed attempts;
        # do not attribute concurrent jobs' usage to this trajectory.
        amounts = [json.loads(amount) for request, amount in store.db.execute(
            'SELECT id,amount FROM reservations') if request.startswith('api:' + args.episode_id + ':')]
        usage = {k: sum(a.get(k, 0) for a in amounts)
                 for k in ('api_calls', 'input_tokens', 'output_tokens')}
        cost = (None if store.stage('accounting:unpriced_authorization') else
                sum(a.get('cost_micros_cny', 0) for a in amounts) / 1_000_000)
        trajectory = student_trajectory(episode, args.trajectory_id or args.episode_id, config['benchmark']['revision'],
                                        api_usage=usage, estimated_cost=cost)
        store.save_stage('student_trajectory:' + args.episode_id, trajectory,
                         'episode:' + args.episode_id + ':result')
        report = {'scope': ('single_native_student_full_retail_evaluation' if args.full_retail_evaluation else
                            'single_native_student_validation' if args.split == 'validation'
                            else 'single_native_student_diagnosis_integration_not_learning'),
                  'episode': episode, 'trajectory': trajectory, 'budget': store.usage(),
                  'attempt_id': args.episode_id}
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps({'episode_id': args.episode_id, 'termination': episode['termination'],
                          'evaluated': episode['evaluation'] is not None}))
        return 0 if episode['evaluation'] is not None else 1
    finally:
        primary_error = sys.exc_info()[0]
        try:
            if remote_student is not None:
                try:
                    remote_student.close()
                except Exception as close_error:
                    if primary_error is None:
                        raise
                    print(json.dumps({'cleanup_error': type(close_error).__name__,
                                      'primary_error': primary_error.__name__}), file=sys.stderr)
        finally:
            store.db.close()


if __name__ == '__main__':
    raise SystemExit(main())
