"""Offline milestone entry point. No model invocation or training is implied."""
import argparse
import json
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import assistant_examples, validate_package, validate_splits, visible_task
from .storage import Store, canonical, digest
from .records import Capability, KnowledgePackage, Trajectory


def load_config(path, real=False):
    with open(path, 'rb') as stream:
        config = tomllib.load(stream)
    required = {'mode', 'seed', 'api', 'student', 'benchmark', 'diagnosis', 'teaching', 'soft_prompt', 'evaluation', 'budget'}
    if required - config.keys():
        raise ValueError('missing config sections: ' + str(sorted(required - config.keys())))
    api = config['api']
    url = urlsplit(api['base_url'])
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query:
        raise ValueError('invalid API endpoint')
    if api['teacher_a'] == api['executor_b'] and not api.get('allow_same_model_teacher_roles', False):
        raise ValueError('A and B must be different models')
    if api['transport'] != 'direct_no_environment_proxy':
        raise ValueError('explicit direct transport required')
    for key in ('api_calls', 'input_tokens', 'output_tokens', 'cost_micros_cny', 'gpu_seconds'):
        if type(config['budget'].get(key)) is not int or config['budget'][key] <= 0:
            raise ValueError('invalid budget: ' + key)
    if config['soft_prompt']['global_batch_size'] != 16 or config['soft_prompt']['length'] != 128:
        raise ValueError('pilot protocol changed: freeze a new configuration explicitly')
    if real:
        for section, key in [('student', 'revision'), ('student', 'tokenizer_revision'), ('benchmark', 'revision'), ('diagnosis', 'source_revision')]:
            if not re.fullmatch(r'[0-9a-f]{40}', config[section][key]):
                raise ValueError(f'unlocked revision: {section}.{key}')
        manifest = Path(config['benchmark']['manifest'])
        if not manifest.is_file():
            raise ValueError('missing real split manifest')
        data = json.loads(manifest.read_text())
        validate_splits(data['splits'], protocol=data.get('data_protocol', 'held_out'))
        # Stage-specific real entry points exist; the full experiment controller is not implemented.
        raise ValueError('real execution not implemented in this CLI: use stage-specific entries; native episode validation and full experiment orchestration remain pending; API unpriced mode is user-authorized')
    return config


class MockRetail:
    def reset(self, task_id, seed):
        self.task_id = task_id
        self.checked = False

    def visible_context(self):
        return visible_task({'task_id': self.task_id, 'instructions': 'Check order state before proposing a change.',
                             'tools': [{'name': 'get_order', 'parameters': {'order_id': 'string'}}],
                             'hidden_answer': 'must never reach the model'})

    def step(self, name, arguments):
        if name != 'get_order' or arguments != {'order_id': 'demo-order'}:
            raise ValueError('invalid mock action')
        self.checked = True
        return {'order_id': 'demo-order', 'status': 'delivered'}

    def evaluate(self):
        return {'mock': True, 'fixture_check_passed': self.checked}


class MockProvider:
    def complete(self, messages, tools):
        if messages[-1]['role'] == 'tool':
            return {'role': 'assistant', 'content': 'The order is delivered; check return eligibility next.'}
        return {'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'mock-call-1', 'type': 'function', 'function': {'name': 'get_order', 'arguments': '{"order_id":"demo-order"}'}}]}


def run_mock(config, directory):
    directory = Path(directory)
    store = Store(directory / 'state.sqlite', config, mock=True)
    manifest = {'train_diagnose': ['mock-train-1'], 'train_demo': ['mock-train-1'],
                'validation': ['mock-validation-1'], 'test': ['mock-test-1']}
    validate_splits(manifest)
    stages = [
        ('diagnosed', lambda: Capability(mock=True, capability_id='check_before_change',
                              name='Check state before changes', definition='Inspect current state before state-dependent actions.',
                              discovery_version='fixture-v1', diagnostic_student_id='mock-student', diagnostic_module_ids=[],
                              evidence_task_ids=['mock-train-1'], evidence_trajectory_ids=['mock-diagnostic-1'],
                              label_run_ids=[], coverage=None, contrastive_gap=None, consistency_count=0,
                              selection_status='candidate', selection_reason='fixture hypothesis; not validated TRACE evidence').model_dump()),
        ('package_ready', lambda: KnowledgePackage.model_validate({'mock': True, 'package_id': 'mock-package-v1', 'capability_id': 'check_before_change',
                                  'version': 1, 'parent_version': None, 'capability_definition': 'Check current state before state-dependent actions.',
                                  'applicability': ['state-dependent operations'], 'non_applicability': ['purely informational questions'],
                                  'expert_principles': ['Read state before changing it.'], 'decision_rules': ['Inspect status first.'],
                                  'execution_procedure': ['Call get_order, then check eligibility.'],
                                  'pitfalls_and_recovery': ['Do not assume an order is pending.'],
                                  'observable_behavior_checks': ['get_order precedes a proposed change'],
                                  'matched_task_ids': manifest['train_demo'],
                                  'task_match_rationales': {'mock-train-1': 'Order state determines next action.'},
                                  'revision_hypothesis': '', 'change_summary': 'initial fixture'}).model_dump()),
    ]
    predecessor = None
    for name, build in stages:
        if store.stage(name) is None:
            value = build()
            if name == 'package_ready':
                validate_package(value, manifest['train_demo'])
            store.save_stage(name, value, predecessor)
        predecessor = name
    if store.stage('demos_ready') is None:
        env, provider = MockRetail(), MockProvider()
        env.reset('mock-train-1', config['seed'])
        visible = env.visible_context()
        messages = [{'role': 'system', 'content': visible['instructions']},
                    {'role': 'user', 'content': 'Inspect demo-order.'}]
        action = provider.complete(messages, visible['tools'])
        messages.append(action)
        call = action['tool_calls'][0]
        result = env.step(call['function']['name'], json.loads(call['function']['arguments']))
        messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': canonical(result)})
        messages.append(provider.complete(messages, visible['tools']))
        outcome = env.evaluate()
        trajectory = Trajectory(mock=True, trajectory_id='mock-demo-1', task_id=visible['task_id'], split='train_demo',
                                environment_version='fixture-v1', seed=config['seed'], producer_role='executor_b', producer_model='mock',
                                package_id='mock-package-v1', package_version=1, messages=messages, tool_calls=[call],
                                tool_results=[messages[3]], terminal_status='completed',
                                benchmark_score=float(outcome['fixture_check_passed']), success=outcome['fixture_check_passed'],
                                behavior_check_results={'fixture_only': True}, validation_errors=[], api_usage={}, estimated_cost=0.0, latency=0.0)
        store.save_stage('demos_ready', trajectory.model_dump(), 'package_ready')
    if store.stage('examples_ready') is None:
        examples = assistant_examples(store.stage('demos_ready')['messages'])
        store.save_stage('examples_ready', {'mock': True, 'examples': examples}, 'demos_ready')
    report = {'mode': 'mock', 'research_results': None, 'training_executed': False,
              'real_api_calls': 0, 'config_hash': digest(config), 'split_hash': digest(manifest),
              'completed_stages': ['diagnosed', 'package_ready', 'demos_ready', 'examples_ready'],
              'examples': len(store.stage('examples_ready')['examples']), 'budget': store.usage(),
              'limitations': ['No real benchmark, TRACE labels, student tokens, gradients or learning evaluation.']}
    store.save_stage('reported', report, 'examples_ready')
    for name in report['completed_stages']:
        (directory / (name + '.json')).write_text(json.dumps(store.stage(name), ensure_ascii=False, indent=2) + '\n')
    (directory / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    (directory / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    store.db.close()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['validate', 'mock'])
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--run-dir', default='runs/offline-smoke')
    parser.add_argument('--real', action='store_true')
    args = parser.parse_args()
    try:
        config = load_config(args.config, real=args.real)
        result = run_mock(config, args.run_dir) if args.command == 'mock' else {'configuration_valid': True, 'real_ready': False}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, KeyError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
