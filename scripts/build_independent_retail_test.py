"""Freeze new Retail test scenes after deterministic environment/scorer checks only."""
import hashlib
import json
from pathlib import Path

from trace_base.independent_retail import build_tasks, FAMILIES
from trace_base.retail import Retail
from trace_base.storage import digest


def main():
    # Initialize the pinned native environment without model calls.
    original = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
    from tau2.data_model.tasks import Task
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.domains.retail.environment import get_environment
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    tasks = build_tasks()
    if set(t['id'] for t in tasks) & set(original._tasks):
        raise ValueError('test IDs overlap original tasks')
    base = json.loads((original.directory / 'db.json').read_text())
    checks = []
    for raw in tasks:
        task = Task.model_validate(raw)
        data = raw['initial_state']['initialization_data']['agent_data']
        for kind in ('users', 'orders', 'products'):
            if set(data[kind]) & set(base[kind]): raise ValueError('entity collision: ' + kind)
        env = get_environment()
        env.set_state(task.initial_state.initialization_data, [], [])
        messages = []
        for index, action in enumerate(task.evaluation_criteria.actions):
            call = ToolCall(id=f'oracle-{index}', name=action.name,
                            arguments=action.arguments, requestor='assistant')
            result = env.get_response(call)
            if result.error: raise ValueError('invalid expected action: ' + task.id)
            messages.extend([AssistantMessage(role='assistant', tool_calls=[call]), result])
        positive = EnvironmentEvaluator.calculate_reward(get_environment, task, messages)
        empty = EnvironmentEvaluator.calculate_reward(get_environment, task, [])
        omitted = EnvironmentEvaluator.calculate_reward(get_environment, task, messages[:-2])
        if positive.reward != 1 or empty.reward != 0 or omitted.reward != 0:
            raise ValueError('environment scoring fails positive/negative controls: ' + task.id)
        checks.append({'task_id': task.id, 'family': raw['description']['purpose'],
                       'oracle_db_score': positive.reward, 'no_action_db_score': empty.reward,
                       'omitted_last_action_db_score': omitted.reward})
    output = Path('work/independent-retail-test-v1')
    output.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(tasks, ensure_ascii=False, indent=2) + '\n').encode()
    target = output / 'tasks.json'
    if target.exists() and target.read_bytes() != payload:
        raise ValueError('frozen tasks changed; use a new version')
    target.write_bytes(payload)
    report = {'status': 'native_environment_controls_passed_not_model_evaluated',
              'tasks': len(tasks), 'families': list(FAMILIES), 'checks': checks,
              'scope': 'database state checks only; NL assertion scoring and user behavior not yet empirically validated',
              'candidate_outputs_used': False, 'api_calls': 0}
    (output / 'construction-checks.json').write_text(json.dumps(report, indent=2) + '\n')
    manifest = {**original.manifest, 'source_manifest_hash': original.manifest['manifest_hash'],
        'splits': {**original.manifest['splits'], 'test': [t['id'] for t in tasks]},
        'task_overlay': {'path': str(target), 'sha256': hashlib.sha256(payload).hexdigest(),
                         'task_ids': [t['id'] for t in tasks]},
        'limitations': ['New authored instances and entities within the same Retail policy/tool domain.',
                       'Shared operation families do not establish unseen-template or cross-domain generalization.',
                       'Frozen before candidate scoring; no candidate scores used for scenario construction.']}
    manifest.pop('manifest_hash'); manifest['manifest_hash'] = digest(manifest)
    Path('manifests/retail_independent_test_v1.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'tasks': len(tasks), 'database_controls_passed': len(checks),
                      'task_sha256': hashlib.sha256(payload).hexdigest(), 'model_evaluations': 0}))


if __name__ == '__main__':
    main()
