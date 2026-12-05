from trace_base.reasoning_policy import role_options
"""Run one budgeted B/simulator/judge Retail training episode; no learning claim."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess

from trace_base.cli import load_config
from trace_base.episodes import run_teacher_episode
from trace_base.price_lock import load_prices
from trace_base.providers import Bailian
from trace_base.retail import Retail
from trace_base.storage import Store
from trace_base.structured_executor import StructuredExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--episode-id', required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--package-stage', help='Existing immutable teacher-A package stage in this ledger')
    parser.add_argument('--phase', choices=('smoke', 'diagnosis', 'candidates'), default='smoke')
    parser.add_argument('--prices', required=True)
    parser.add_argument('--input-token-limit', type=int, default=None,
                        help='Legacy argument; API token limits are disabled by current policy')
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--checkout', default='work/upstream/tau2-bench')
    parser.add_argument('--ledger', default='runs/pilot/state.sqlite')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.episode_id):
        raise ValueError('unique simple episode ID required')
    config = load_config(args.config)
    roles = ('executor_b', 'user_simulator', 'judge')
    prices = load_prices(args.prices, config, roles)
    adapter = Retail(args.checkout, config['benchmark']['manifest'])
    # Check task access before reading credentials or constructing providers.
    adapter.reset(args.task_id, args.seed, split='train_demo')
    if adapter.initial_messages:
        raise ValueError('initial-history episodes are not supported by this entry')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    episode_lock = output.with_suffix('.lock').open('a')
    fcntl.flock(episode_lock, fcntl.LOCK_EX)
    if output.exists():
        raise ValueError('use a new report path; episode ID and ledger control recovery')
    key = os.environ.get(config['api']['api_key_env'])
    if not key:
        result = subprocess.run(['/usr/bin/security', 'find-generic-password',
            '-s', 'agentrsi.idea_1.bailian', '-a', 'zhanghangrui', '-w'],
            capture_output=True, text=True)
        if result.returncode or not result.stdout.strip():
            raise ValueError('Bailian credential unavailable')
        key = result.stdout.strip()
    store = Store(args.ledger, config, mock=False)
    try:
        package = store.stage(args.package_stage) if args.package_stage else None
        if args.package_stage:
            if package is None:
                raise ValueError('existing teacher package stage required')
            expected = f'teaching:{package["package_id"]}:v{package["version"]}:package'
            if args.package_stage != expected or package.get('mock') is not False:
                raise ValueError('real teacher package provenance required')
        providers = [Bailian(config['api']['base_url'], key, config['api'][role], prices[role], store,
                            args.phase, timeout=(config['api'].get('executor_timeout_seconds', config['api']['timeout_seconds'])
                                                 if role == 'executor_b' else (1800 if config['api'].get('reasoning_policy') == 'highest_v1' else config['api']['timeout_seconds'])),
                            max_retries=config['api']['max_retries'],
                            **role_options(config, role),
                            default_input_token_limit=args.input_token_limit) for role in roles]
        providers[0] = StructuredExecutor(providers[0], store)
        episode = run_teacher_episode(adapter, *providers, store, args.episode_id, args.task_id, args.seed,
                                      package=package, max_agent_calls=40, max_total_calls=80,
                                      max_seconds=config['api'].get('teacher_episode_seconds', 1200),
                                      executor_temperature=config['api']['executor_temperature'])
        report = {'episode_id': args.episode_id, 'scope': 'teacher_training_episode_not_admitted_demonstration_or_learning',
                  'episode': episode, 'budget': store.usage(), 'training_executed': False,
                  'package_stage': args.package_stage, 'seed': args.seed,
                  'input_admission_limit': args.input_token_limit}
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps({'episode_id': args.episode_id, 'termination': episode['termination'],
                          'evaluated': episode['evaluation'] is not None, 'report': str(output)}))
        return 0 if episode['evaluation'] is not None else 1
    finally:
        store.db.close()


if __name__ == '__main__':
    raise SystemExit(main())
