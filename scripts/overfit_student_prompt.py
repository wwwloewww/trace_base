"""Diagnose the frozen training chain on exactly four admitted training episodes."""
import argparse
import json
from pathlib import Path

from trace_base.cli import load_config
from trace_base.demo_data import build_demo_dataset
from trace_base.overfit import diagnostic_samples, run_overfit
from trace_base.retail import Retail
from trace_base.storage import Store, digest
from trace_base.student_assets import load_student
from trace_base.tokenization import load_student_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot_16k_kimi.toml')
    parser.add_argument('--ledger', required=True)
    parser.add_argument('--package-stage', required=True)
    parser.add_argument('--behavior-stage', required=True)
    parser.add_argument('--generic-control', action='store_true')
    parser.add_argument('--episodes', required=True, help='JSON array of exactly four episode IDs')
    parser.add_argument('--output', required=True)
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--benchmark', default='work/upstream/tau2-bench')
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    config = load_config(args.config)
    episodes = json.loads(Path(args.episodes).read_text())
    if (not isinstance(episodes, list) or len(episodes) != 4 or
            any(not isinstance(e, str) or not e for e in episodes) or len(set(episodes)) != 4):
        raise ValueError('exactly four unique episode IDs required')
    if not 1 <= args.steps <= 100:
        raise ValueError('diagnostic allows 1–100 updates')
    if not Path(args.ledger).is_file():
        raise ValueError('existing real ledger required')
    store = Store(args.ledger, config, mock=False)
    try:
        package = store.stage(args.package_stage)
        if package is None:
            raise ValueError('persisted teaching package required')
        adapter = Retail(args.benchmark, config['benchmark']['manifest'])
        tokenizer = load_student_tokenizer(args.weights, 'manifests/student_tokenizer.json')
        dataset = build_demo_dataset(adapter, tokenizer, package, store,
            args.behavior_stage, episodes, config, mock=False, generic_control=args.generic_control)
        # Four-trajectory diagnostics intentionally do not satisfy the 24/12
        # production-data gate. All individual trajectory checks still apply.
        diagnostic_samples(dataset, config['soft_prompt']['global_batch_size'])
        dataset_key = 'overfit_dataset:' + digest(dataset)
        store.save_stage(dataset_key, dataset)
        model, _, weights = load_student(config, args.weights, seed=17)
        identity = {'config_hash': digest(config), 'weights_hash': digest(weights),
                    'seed': 17, 'steps': args.steps, 'package_hash': digest(package)}
        report = run_overfit(model, dataset, config['soft_prompt'], args.output,
                             identity=identity, steps=args.steps)
        stage = 'overfit_diagnostic:' + report['training']['identity']
        store.save_stage(stage, report, predecessor=dataset_key)
        pending = Path(args.output) / 'training-report.json.pending'
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(Path(args.output) / 'training-report.json')
        print(json.dumps({'stage': stage, 'before': report['before'], 'after': report['after'],
                          'module_registered': False}))
    finally:
        store.db.close()


if __name__ == '__main__':
    main()
