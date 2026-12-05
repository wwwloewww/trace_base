"""Admit a completed teacher batch locally and export its minimal training ledger."""
import argparse
import json
from pathlib import Path

from trace_base.cli import load_config
from trace_base.demo_data import build_demo_dataset
from trace_base.retail import Retail
from trace_base.storage import Store, digest
from trace_base.tokenization import load_student_tokenizer


def validate_teacher_reuse(source, target):
    """Allow training changes and the authorized native-context upgrade only."""
    original = {k: v for k, v in source.items() if k != 'soft_prompt'}
    proposed = {k: v for k, v in target.items() if k != 'soft_prompt'}
    if target['student']['max_context'] == 'model':
        proposed['student'] = {
            **target['student'], 'max_context': source['student']['max_context']}
    if original != proposed:
        raise ValueError('teacher reuse only permits soft-prompt changes and native student context')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot_16k_kimi.toml')
    parser.add_argument('--training-config', help='New soft-prompt protocol using the same frozen teacher evidence')
    parser.add_argument('--ledger', default='runs/kimi-v1/state.sqlite')
    parser.add_argument('--batch-id', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--benchmark', default='work/upstream/tau2-bench')
    parser.add_argument('--diagnostic-only', action='store_true',
                        help='Export exactly four individually admitted episodes for overfit only')
    args = parser.parse_args()
    config = load_config(args.config)
    source_config_hash = digest(config)
    output = Path(args.output)
    if output.exists():
        raise ValueError('use a new training export directory')
    store = Store(args.ledger, config, False)
    try:
        batch_key = 'teacher-batch:' + args.batch_id
        batch = store.stage(batch_key)
        if batch is None:
            raise ValueError('existing teacher batch required')
        package_key, behavior_key = batch['package_stage'], batch['behavior_stage']
        package, behavior = store.stage(package_key), store.stage(behavior_key)
        if (batch['config_hash'] != digest(config) or batch['package_hash'] != digest(package)
                or batch['behavior_hash'] != digest(behavior)):
            raise ValueError('batch identity differs from training inputs')
        if args.training_config:
            training_config = load_config(args.training_config)
            validate_teacher_reuse(config, training_config)
            config = training_config
        episodes = [r['episode_id'] for r in batch['schedule']]
        if len(episodes) != len(set(episodes)):
            raise ValueError('duplicate source episodes')
        for row in batch['schedule']:
            episode = store.stage('episode:' + row['episode_id'] + ':result')
            if episode is None:
                raise ValueError('teacher batch is incomplete: ' + row['episode_id'])
            if (episode['task_id'] != row['task_id'] or episode['identity']['seed'] != row['seed']):
                raise ValueError('episode differs from frozen teacher schedule')
        adapter = Retail(args.benchmark, config['benchmark']['manifest'])
        tokenizer = load_student_tokenizer(args.weights, 'manifests/student_tokenizer.json')
        dataset = build_demo_dataset(adapter, tokenizer, package, store,
            behavior_key, episodes, config, mock=False, generic_control=batch.get('generic_control', False))
        if args.diagnostic_only:
            accepted_hashes = {r['trajectory_hash'] for r in dataset['accepted']}
            episodes = [eid for eid in episodes
                        if digest(store.stage('episode:' + eid + ':result')) in accepted_hashes][:4]
            dataset = build_demo_dataset(adapter, tokenizer, package, store,
                behavior_key, episodes, config, mock=False, generic_control=batch.get('generic_control', False))
            from trace_base.overfit import diagnostic_samples
            diagnostic_samples(dataset, config['soft_prompt']['global_batch_size'])
        output.mkdir(parents=True)
        summary = {k: v for k, v in dataset.items() if k != 'samples'}
        summary['assistant_samples'] = len(dataset['samples'])
        (output / 'admission.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        if dataset['status'] != 'ready' and not args.diagnostic_only:
            print(json.dumps({'status': dataset['status'], 'report': str(output / 'admission.json')}))
            return 2
        # Export only package, frozen rules and original episode evidence.
        # Platform receipts, capabilities, credentials and API records stay local.
        names = {package_key, behavior_key, batch_key}
        from trace_base.behavior_judge import criteria_source
        names.add(criteria_source(store, behavior_key, behavior))
        exception_key = 'training-admission-exception:' + digest(package)
        if dataset.get('admission_exception') is not None:
            names.add(exception_key)
        for episode_id in episodes:
            names.update({'episode:' + episode_id + ':started', 'episode:' + episode_id + ':result'})
        if behavior.get('evaluator'):
            from trace_base.behavior_judge import result_key
            for episode_id in episodes:
                key = result_key(behavior, store.stage('episode:' + episode_id + ':result'))
                if store.stage(key) is not None:
                    names.add(key)
        destination = Store(output / 'training.sqlite', config, False)
        try:
            for name in sorted(names, key=store.stage_order):
                destination.save_stage(name, store.stage(name))
            destination.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        finally:
            destination.db.close()
        (output / 'episodes.json').write_text(json.dumps(episodes, indent=2) + '\n')
        accepted_hashes = {r['trajectory_hash'] for r in dataset['accepted']}
        overfit = [eid for eid in episodes
                   if digest(store.stage('episode:' + eid + ':result')) in accepted_hashes][:4]
        (output / 'overfit-episodes.json').write_text(json.dumps(overfit, indent=2) + '\n')
        (output / 'inputs.json').write_text(json.dumps({
            'batch_id': args.batch_id, 'package_stage': package_key, 'behavior_stage': behavior_key,
            'config_hash': digest(config), 'dataset_hash': dataset['dataset_hash'],
            'source_config_hash': source_config_hash,
            'generic_control': batch.get('generic_control', False),
            'diagnostic_only': args.diagnostic_only,
            'scope': ('four_trajectory_diagnostic_only_not_production_training' if args.diagnostic_only
                      else 'admitted_training_inputs_not_trained_prompt')}, indent=2) + '\n')
        print(json.dumps({'status': 'diagnostic_ready' if args.diagnostic_only else 'ready', 'accepted': len(dataset['accepted']),
                          'unique_tasks': dataset['unique_tasks'], 'output': str(output)}))
        return 0
    finally:
        store.db.close()


if __name__ == '__main__':
    raise SystemExit(main())
