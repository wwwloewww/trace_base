"""Conservative demonstration admission and student-only sample construction."""
import json

from .contracts import validate_messages, validate_package
from .records import KnowledgePackage
from .storage import digest
from .tokenization import assistant_turn_samples
from .student_context import student_system_prompt


def check_behaviors(messages, rules):
    """Frozen rules inspect executed successful tools, never model claims."""
    validate_messages(messages)
    results = {m['tool_call_id']: m for m in messages if m['role'] == 'tool'}
    calls = []
    for position, message in enumerate(messages):
        for call in message.get('tool_calls', []):
            result = results[call['id']]
            if not result.get('benchmark_tool_error', False):
                calls.append((position, call['id'], call['function']['name'],
                              json.loads(call['function']['arguments'])))
    checks = []
    for rule in rules:
        kind = rule['kind']
        if kind == 'tool_success':
            if set(rule) != {'kind', 'tool'}:
                raise ValueError('invalid tool success rule')
            evidence = [c[1] for c in calls if c[2] == rule['tool']]
        elif kind == 'argument_equals':
            if set(rule) != {'kind', 'tool', 'argument', 'value'}:
                raise ValueError('invalid argument rule')
            evidence = [c[1] for c in calls if c[2] == rule['tool'] and
                        rule['argument'] in c[3] and c[3][rule['argument']] == rule['value']]
        elif kind == 'call_before':
            if set(rule) != {'kind', 'before', 'after'}:
                raise ValueError('invalid ordering rule')
            pairs = [(a[1], b[1]) for a in calls for b in calls
                     if a[2] == rule['before'] and b[2] == rule['after'] and a[0] < b[0]]
            evidence = list(pairs[0]) if pairs else []
        else:
            raise ValueError('unsupported behavior rule; requires explicit evaluator implementation')
        checks.append({'rule': rule, 'passed': bool(evidence), 'tool_call_ids': evidence})
    if not checks:
        raise ValueError('behavior rules cannot be empty')
    return checks


def build_demo_dataset(adapter, tokenizer, package, store, behavior_key, episode_ids, config, *, mock=False, generic_control=False):
    """Require immutable behavior criteria recorded before every source episode."""
    behavior_spec = store.stage(behavior_key)
    from .behavior_judge import criteria_source
    criteria_order = store.stage_order(criteria_source(store, behavior_key, behavior_spec))
    parsed = KnowledgePackage.model_validate(package)
    if parsed.mock != mock:
        raise ValueError('package mock status mismatch')
    validate_package(package, adapter.manifest['splits']['train_demo'])
    if behavior_spec['capability_id'] != parsed.capability_id:
        raise ValueError('behavior criteria must be frozen for this capability before collection')
    if set(behavior_spec['checks']) != set(parsed.observable_behavior_checks):
        raise ValueError('every package behavior needs an explicit frozen check')
    rules_hash = digest(behavior_spec)
    accepted, rejected, samples, seen, tasks = [], [], [], set(), set()
    rejected_turns, attempted_turns = [], 0
    for episode_id in episode_ids:
        episode_key = 'episode:' + episode_id
        if criteria_order >= store.stage_order(episode_key + ':started'):
            raise ValueError('behavior criteria were not frozen before source collection')
        episode = store.stage(episode_key + ':result')
        if episode is None:
            raise ValueError('source episode is unfinished')
        source_hash = digest(episode)
        task = episode['task_id']
        identity = episode['identity']
        reasons = []
        if store.stage(episode_key + ':started') != identity:
            reasons.append('started_identity_mismatch')
        if not mock and (identity.get('executor') != config['api']['executor_b'] or
                         identity.get('judge') != config['api']['judge']):
            reasons.append('producer_or_judge_mismatch')
        content_hash = digest({'task': task, 'messages': episode['messages'], 'package_hash': identity.get('package_hash')})
        if content_hash in seen:
            reasons.append('duplicate_trajectory')
        seen.add(content_hash)
        if episode.get('mock') is not mock or identity.get('mock') is not mock:
            reasons.append('mock_status_mismatch')
        if task not in parsed.matched_task_ids or episode['split'] != 'train_demo':
            reasons.append('outside_matched_training_pool')
        if identity.get('manifest_hash') != adapter.manifest['manifest_hash'] or identity.get('package_hash') != digest(None if generic_control else package):
            reasons.append('source_identity_mismatch')
        if episode.get('termination') not in ('user_stop', 'agent_stop') or episode.get('errors'):
            reasons.append('incomplete_or_error_episode')
        evaluation = episode.get('evaluation') or {}
        score = evaluation.get('reward_info', {}).get('reward')
        if type(score) not in (int, float) or score != 1:
            reasons.append('benchmark_not_successful')
        checks = {}
        try:
            if behavior_spec.get('evaluator'):
                from .behavior_judge import result_key, validate_spec, validated_checks
                validate_spec(behavior_spec, config)
                judgment = store.stage(result_key(behavior_spec, episode))
                if judgment is None:
                    raise ValueError('frozen behavior judgment required')
                checks = validated_checks(behavior_spec, episode, judgment)
                if not any(c['applicable'] for name,rows in checks.items()
                           if name in behavior_spec['checks'] for c in rows):
                    reasons.append('no_applicable_target_behavior')
            else:
                for name, rules in behavior_spec['checks'].items():
                    checks[name] = check_behaviors(episode['messages'], rules)
            if not all(c['passed'] for rows in checks.values() for c in rows):
                reasons.append('target_behavior_missing')
        except (ValueError, KeyError, TypeError):
            reasons.append('invalid_behavior_or_trajectory')
        if reasons:
            rejected.append({'trajectory_hash': source_hash, 'task_id': task, 'reasons': reasons, 'checks': checks})
            continue
        adapter.reset(task, identity['seed'], split='train_demo')
        context = adapter.visible_context()
        system = student_system_prompt(context['instructions'])
        if episode.get('student_system') != system:
            rejected.append({'trajectory_hash': source_hash, 'task_id': task, 'reasons': ['student_context_mismatch']})
            continue
        try:
            length_rejections = []
            turns = assistant_turn_samples(tokenizer, system, episode['messages'], context['tools'],
                prompt_length=config['soft_prompt']['length'] + (256 if config['soft_prompt'].get('prefix_robust') else 0),
                max_length=config['soft_prompt']['max_sequence_length'],
                length_rejections=length_rejections)
            attempted_turns += len(turns) + len(length_rejections)
            rejected_turns.extend({**row, 'task_id': task, 'trajectory_hash': source_hash}
                                  for row in length_rejections)
            if not turns:
                raise ValueError('no model-generated assistant turns')
        except ValueError:
            rejected.append({'trajectory_hash': source_hash, 'task_id': task, 'reasons': ['tokenization_rejected']})
            continue
        for turn in turns:
            samples.append({**turn, 'task_id': task, 'trajectory_hash': source_hash})
        tasks.add(task)
        accepted.append({'trajectory_hash': source_hash, 'task_id': task, 'checks': checks})
    length_blocked = len(rejected_turns) * 10 > attempted_turns
    minimum = config['teaching']['min_accepted_demos']
    exception = store.stage('training-admission-exception:' + digest(package))
    # A historical exception belongs to its exact scoring protocol only.
    if exception is not None and exception.get('behavior_spec_hash') != rules_hash:
        exception = None
    if exception is not None:
        if (exception['package_hash'] != digest(package)
                or exception['behavior_spec_hash'] != rules_hash
                or exception['accepted_trajectory_hashes'] != sorted(r['trajectory_hash'] for r in accepted)
                or exception['min_accepted_demos'] != 21
                or exception['authorization'] != '2026-11-29 用户：最佳方案可以启动训练了'):
            raise ValueError('training admission exception does not match authorized dataset')
        minimum = exception['min_accepted_demos']
    ready = (not length_blocked and len(accepted) >= minimum
             and len(tasks) >= config['teaching']['min_unique_tasks'])
    dataset = {'mock': mock, 'package_hash': digest(package), 'behavior_spec_hash': rules_hash,
               'benchmark_manifest_hash': adapter.manifest['manifest_hash'], 'accepted': accepted,
               'rejected': rejected, 'samples': samples, 'unique_tasks': len(tasks),
               'length_admission': {'attempted_assistant_turns': attempted_turns,
                    'overlength_turns': len(rejected_turns), 'rejected_turns': rejected_turns,
                    'overlength_ratio': len(rejected_turns) / attempted_turns if attempted_turns else None,
                    'max_overlength_ratio': 0.1, 'protocol_revision_required': length_blocked},
               'supervised_tokens': sum(s['supervised_tokens'] for s in samples),
               'status': ('sequence_length_protocol_revision_required' if length_blocked else
                          'ready' if ready else 'insufficient_demonstrations')}
    if exception is not None:
        dataset['admission_exception'] = exception
    if generic_control:
        dataset['generic_control'] = True
        dataset['conditioning_package_hash'] = digest(None)
    dataset['dataset_hash'] = digest(dataset)
    return dataset
