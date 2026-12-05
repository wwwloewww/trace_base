"""Bounded real environment episodes; no generated tool observations or hidden tasks."""
import json
import time
from datetime import datetime, timezone

from .contracts import validate_messages
from .native_bridge import NativeUser
from .providers import ProviderError
from .storage import digest
from .call_limits import CallLimits, CallLimitError
from .student_context import student_system_prompt


def finish_evaluation(adapter, judge, store, episode_id, trajectory):
    """Evaluate a durable trajectory without running its agent or tools again."""
    key = 'episode:' + episode_id
    result = dict(trajectory)
    if result['termination'] != 'infrastructure_error':
        # Bounded retries across process invocations; provider request IDs and
        # reservations remain identical, so unknown paid calls cannot replay.
        attempt = 0
        while store.stage(key + ':evaluation_error:' + str(attempt)) is not None:
            attempt += 1
        if attempt >= 3:
            raise ValueError('evaluation recovery exhausted; reconcile recorded failures')
        try:
            result['evaluation'] = adapter.evaluate(
                result['messages'], result['termination'], judge, episode_id + ':judge',
                start_time=result['start_time'], end_time=result['end_time'], duration=result['duration'])
        except Exception as exc:
            store.save_stage(key + ':evaluation_error:' + str(attempt), {
                'error_type': type(exc).__name__, 'trajectory_hash': digest(trajectory),
                'time': datetime.now(timezone.utc).isoformat(),
                'status': 'evaluation_incomplete'}, key + ':trajectory')
            raise
    store.save_stage(key + ':result', result, key + ':trajectory')
    return result


def run_teacher_episode(adapter, executor, simulator, judge, store, episode_id,
                        task_id, seed, *, package=None, max_agent_calls=40, max_total_calls=80,
                        max_seconds=1200, split='train_demo', producer_role='executor_b', executor_temperature=0.2, onpolicy_training=False):
    """Recover completed dialogue/evaluation; mid-dialogue needs reconciliation.

    Whole-episode restart is rejected, so no in-memory tool state is silently replayed.
    A subsequent implementation can recover journaled environment state explicitly.
    """
    if onpolicy_training and (producer_role != 'student' or split != 'train_demo' or package is not None):
        raise ValueError('on-policy collection requires student train_demo without a package')
    if producer_role == 'student':
        allowed_splits = ('train_diagnose', 'validation')
        if onpolicy_training:
            allowed_splits += ('train_demo',)
        if getattr(adapter, 'full_retail_evaluation', False):
            allowed_splits += ('train_demo', 'test')
        if package is not None or split not in allowed_splits:
            raise ValueError('student episodes cannot consume teacher packages or test tasks')
    elif producer_role != 'executor_b' or split != 'train_demo':
        raise ValueError('teacher episodes must use train_demo')
    identity = {'episode_protocol': 7, 'task_id': task_id, 'seed': seed, 'package_hash': digest(package),
                'api_input_admission_limits': [getattr(p, 'default_input_token_limit', None)
                                              for p in (executor, simulator, judge)],
                'split': split, 'producer_role': producer_role,
                'executor_identity': getattr(executor, 'identity', None),
                'executor': executor.model, 'simulator': simulator.model, 'judge': judge.model,
                'manifest_hash': adapter.manifest['manifest_hash'],
                'limits': [max_agent_calls, max_total_calls, max_seconds],
                'mock': any(getattr(p, 'mock', True) for p in (executor, simulator, judge))}
    if onpolicy_training:
        identity['onpolicy_training'] = True
    if getattr(simulator, 'identity', None) is not None:
        identity['simulator_identity'] = simulator.identity
    if getattr(adapter, 'full_retail_evaluation', False):
        if producer_role != 'student':
            raise ValueError('full Retail evaluation is student-only')
        identity['evaluation_scope'] = 'full_retail_114'
    key = 'episode:' + episode_id
    if executor_temperature != 0.2:
        identity['executor_temperature'] = executor_temperature
    completed = store.stage(key + ':result')
    if completed:
        if completed['identity'] != identity:
            raise ValueError('episode identity mismatch')
        return completed
    trajectory = store.stage(key + ':trajectory')
    if trajectory is not None:
        if trajectory['identity'] != identity or store.stage(key + ':started') != identity:
            raise ValueError('episode identity mismatch')
        # The pinned native evaluator replays the saved transcript against its
        # own fresh environment; reset here selects the same verified task.
        adapter.reset(task_id, seed, split=split)
        return finish_evaluation(adapter, judge, store, episode_id, trajectory)
    if store.stage(key + ':started'):
        raise ValueError('interrupted episode: reconcile saved journal before restart')
    adapter.reset(task_id, seed, split=split)
    if adapter.initial_messages:
        raise ValueError('initial-history episode handling must be implemented before running this task')
    if package is not None:
        from .records import KnowledgePackage
        from .contracts import validate_package
        parsed = KnowledgePackage.model_validate(package)
        if parsed.mock:
            raise ValueError('mock package cannot condition a real episode')
        validate_package(package, adapter.manifest['splits']['train_demo'])
    context = adapter.visible_context()
    system = student_system_prompt(context['instructions'])
    student_system = system
    if package:
        system += '\n<expert_knowledge>\n' + json.dumps(package, ensure_ascii=False) + '\n</expert_knowledge>'
    # Keep the package-bearing teacher system separate from the exportable student context.
    agent_messages = [{'role': 'system', 'content': system}]
    messages = [{'role': 'assistant', 'content': 'Hi! How can I help you today?'}]
    limits = CallLimits(max_agent_calls, max_total_calls, max_seconds)
    executor = limits.bind(executor, 'agent')
    simulator = limits.bind(simulator, 'user')
    user = NativeUser(adapter.simulator_instructions(), simulator, episode_id)
    store.save_stage(key + ':started', identity)
    started, start_time = time.monotonic(), datetime.now(timezone.utc).isoformat()
    agent_calls, user_calls, termination, errors = 0, 0, 'max_steps', []
    journal_index = 0

    def journal():
        nonlocal journal_index
        store.save_stage(key + ':journal:' + str(journal_index), {'messages': messages.copy(),
                         'agent_calls': agent_calls, 'user_calls': user_calls,
                         'model_attempts': dict(limits.attempts)}, key + ':started')
        journal_index += 1

    actor = 'orchestrator'
    try:
        while agent_calls < max_agent_calls and agent_calls + user_calls < max_total_calls:
            if time.monotonic() - started >= max_seconds:
                termination = 'timeout'
                break
            if messages[-1]['role'] == 'assistant' and not messages[-1].get('tool_calls'):
                actor = 'user'
                reply, stopped = user.respond(messages[-1])
                user_calls += 1
                messages.append(reply)
                journal()
                if stopped:
                    termination = 'user_stop'
                    break
            if agent_calls + user_calls >= max_total_calls:
                break
            if time.monotonic() - started >= max_seconds:
                termination = 'timeout'
                break
            actor = 'agent'
            response = executor.complete(episode_id + ':agent:' + str(agent_calls),
                agent_messages + [{k: v for k, v in m.items() if k != 'benchmark_tool_error'} for m in messages],
                context['tools'], temperature=executor_temperature, max_tokens=2048)
            agent_calls += 1
            action = response['choices'][0]['message']
            calls = action.get('tool_calls', [])
            if not calls and not (action.get('content') or '').strip():
                raise ValueError('empty agent action')
            # Native protocol disallows simultaneously speaking and invoking tools.
            if calls and (action.get('content') or '').strip():
                raise ValueError('agent combined user speech and tool calls')
            # Validate the entire group before executing any action. Otherwise a
            # malformed second call can leave a partially mutated environment.
            parsed_calls = []
            # Provider IDs need only identify calls within this response. Give
            # every turn a stable namespace for the persisted episode transcript.
            seen_ids = set()
            normalized_calls, id_mapping = [], []
            if not isinstance(calls, list):
                raise ValueError('tool calls must be a list')
            for call_index, call in enumerate(calls):
                call_id = call['id']
                if not isinstance(call_id, str) or not call_id or call_id in seen_ids:
                    raise ValueError('duplicate or invalid tool call ID')
                seen_ids.add(call_id)
                if call.get('type') != 'function' or not isinstance(call['function']['name'], str):
                    raise ValueError('invalid tool function')
                arguments = json.loads(call['function']['arguments'])
                if not isinstance(arguments, dict):
                    raise ValueError('tool arguments must be an object')
                local_id = 'call_' + digest([episode_id, agent_calls, call_index])[:24]
                id_mapping.append({'provider_id': call_id, 'episode_id': local_id})
                normalized_calls.append({**call, 'id': local_id, 'function': dict(call['function'])})
                parsed_calls.append((local_id, call['function']['name'], arguments))
            if id_mapping:
                store.save_stage(key + ':tool_ids:' + str(agent_calls), id_mapping, key + ':started')
            calls = normalized_calls
            messages.append({'role': 'assistant', 'content': action.get('content') or '',
                             **({'tool_calls': calls} if calls else {})})
            journal()
            for call_id, name, arguments in parsed_calls:
                actor = 'environment'
                result = adapter.step(call_id, name, arguments)
                messages.append(result)
                journal()
        actor = 'orchestrator'
        validate_messages(messages)
    except CallLimitError as exc:
        # Exhaustion during retries is not evidence of a model task failure.
        termination = 'infrastructure_error'
        errors.append(str(exc))
    except ProviderError as exc:
        termination = 'infrastructure_error'
        errors.append(type(exc).__name__)
    except (ValueError, KeyError, TypeError) as exc:
        termination = 'agent_error' if actor == 'agent' else 'infrastructure_error'
        errors.append(type(exc).__name__)
    end_time = datetime.now(timezone.utc).isoformat()
    result = {'identity': identity, 'mock': identity['mock'], 'task_id': task_id, 'split': split,
              'producer_role': producer_role,
              'messages': messages, 'student_system': student_system,
              'agent_calls': agent_calls, 'user_calls': user_calls, 'termination': termination,
              'model_attempts': dict(limits.attempts),
              'start_time': start_time, 'end_time': end_time, 'duration': time.monotonic() - started,
              'errors': errors, 'evaluation': None}
    store.save_stage(key + ':trajectory', result, key + ':started')
    return finish_evaluation(adapter, judge, store, episode_id, result)


def run_student_episode(adapter, student, simulator, judge, store, episode_id, task_id, seed,
                        *, split='train_diagnose', **limits):
    return run_teacher_episode(adapter, student, simulator, judge, store, episode_id, task_id,
        seed, split=split, producer_role='student', **limits)


def student_trajectory(episode, trajectory_id, benchmark_version, *, api_usage, estimated_cost):
    """Convert a scored local episode without inventing API usage or costs."""
    from .records import Trajectory
    if episode.get('producer_role') != 'student':
        raise ValueError('not a student episode')
    reason = episode['termination']
    status = ('environment_error' if reason == 'infrastructure_error' else
              'completed' if reason in ('user_stop', 'agent_stop') else
              'model_error' if reason == 'agent_error' else 'truncated')
    evaluation = episode.get('evaluation')
    score = evaluation['reward_info']['reward'] if evaluation is not None else None
    return Trajectory(mock=episode['mock'], trajectory_id=trajectory_id,
        task_id=episode['task_id'], split=episode['split'], environment_version=benchmark_version,
        seed=episode['identity']['seed'], producer_role='student',
        producer_model=episode['identity']['executor'],
        producer_identity=episode['identity']['executor_identity'] or {},
        package_id=None, package_version=None, messages=episode['messages'],
        tool_calls=[c for m in episode['messages'] for c in m.get('tool_calls', [])],
        tool_results=[m for m in episode['messages'] if m['role'] == 'tool'],
        terminal_status=status, benchmark_score=float(score) if score is not None else None,
        success=score == 1 if score is not None else None, behavior_check_results={},
        validation_errors=episode['errors'], api_usage=api_usage,
        estimated_cost=estimated_cost, latency=episode['duration']).model_dump()
