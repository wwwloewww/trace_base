"""Train from independently re-admitted ledger episodes in a budgeted CUDA job."""
import argparse
import json
import os
from pathlib import Path

from trace_base.cli import load_config
from trace_base.demo_data import build_demo_dataset
from trace_base.retail import Retail
from trace_base.storage import Store, digest
from trace_base.student_assets import load_student
from trace_base.tokenization import load_student_tokenizer
from trace_base.training import PromptTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot_16k_kimi.toml')
    parser.add_argument('--ledger', required=True)
    parser.add_argument('--package-stage', required=True)
    parser.add_argument('--behavior-stage', required=True)
    parser.add_argument('--generic-control', action='store_true')
    parser.add_argument('--episodes', required=True, help='JSON array of completed episode IDs')
    parser.add_argument('--seed', type=int, choices=[17, 29, 43], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--benchmark', default='work/upstream/tau2-bench')
    args = parser.parse_args()
    config = load_config(args.config)
    if not Path(args.ledger).is_file():
        raise ValueError('existing episode ledger required')
    episodes = json.loads(Path(args.episodes).read_text())
    if (not isinstance(episodes, list) or not episodes or
        any(not isinstance(i, str) or not i for i in episodes) or len(set(episodes)) != len(episodes)):
        raise ValueError('nonempty unique episode IDs required')
    store = Store(args.ledger, config, mock=False)
    try:
        package = store.stage(args.package_stage)
        if package is None:
            raise ValueError('persisted teaching package required')
        adapter = Retail(args.benchmark, config['benchmark']['manifest'])
        tokenizer = load_student_tokenizer(args.weights, 'manifests/student_tokenizer.json')
        # Rebuild from original records and native tokenizer, not a trusted
        # ready flag or self-rehashed externally supplied token file.
        dataset = build_demo_dataset(adapter, tokenizer, package, store,
            args.behavior_stage, episodes, config, mock=False, generic_control=args.generic_control)
        if dataset['status'] != 'ready':
            raise ValueError('demonstrations do not meet frozen admission thresholds')
        if len(dataset['samples']) < config['soft_prompt']['global_batch_size']:
            raise ValueError('not enough admitted assistant turns for a full global batch')
        dataset_key = 'training_dataset:' + dataset['dataset_hash']
        store.save_stage(dataset_key, dataset)
        # Verify complete assets and require BF16 CUDA only after admission.
        model, _, weights = load_student(config, args.weights, seed=args.seed)
        identity = {'dataset_hash': dataset['dataset_hash'], 'package_hash': digest(package),
                    'config_hash': digest(config), 'weights_hash': digest(weights),
                    'seed': args.seed, 'kind': 'candidate_prompt_not_registered_module'}
        if os.environ.get('TRACE_STUDENT_RUNTIME') == 'ppu':
            import torch, transformers
            identity['runtime'] = {'kind': 'ppu', 'torch': torch.__version__,
                                   'transformers': transformers.__version__,
                                   'device': torch.cuda.get_device_name(0)}
        output = Path(args.output)
        trainer = PromptTrainer(model, dataset['samples'], config['soft_prompt'], output,
                                identity=identity, seed=args.seed)
        result = trainer.run()
        if not result['complete']:
            raise ValueError('training did not reach its frozen stopping point')
        artifact_identity = digest({**identity, 'training_identity': result['identity']})
        from trace_base.student_assets import sha256_file
        import torch
        stage = 'trained_prompt:' + artifact_identity
        existing = store.stage(stage)
        prompt_path = output / 'prompt.safetensors'
        if existing is not None and (not prompt_path.is_file() or
                sha256_file(prompt_path) != existing['prompt_sha256']):
            raise ValueError('registered training artifact missing or changed; recover original bytes')
        if prompt_path.exists():
            expected_prompt = model.prompt.detach().clone()
            model.load_prompt(prompt_path, artifact_identity)
            if not torch.equal(expected_prompt, model.prompt):
                raise ValueError('saved artifact differs from completed training checkpoint')
        else:
            temporary_prompt = output / 'prompt.safetensors.pending'
            model.save_prompt(temporary_prompt, artifact_identity)
            temporary_prompt.replace(prompt_path)
        report = {**identity, 'artifact_identity': artifact_identity,
                  'prompt_sha256': sha256_file(prompt_path),
                  'training': result, 'module_registered': False,
                  'remaining_gates': ['online_validation', 'paired_acceptance', 'module_registration']}
        store.save_stage(stage, report, predecessor=dataset_key)
        pending = output / 'training-report.json.pending'
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(output / 'training-report.json')
        print(json.dumps({'stage': stage, 'steps': result['step'], 'module_registered': False}))
    finally:
        store.db.close()


if __name__ == '__main__':
    main()
