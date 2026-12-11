"""Keep pinned tau2 scoring logic while routing all judge calls through our ledger.

The upstream NL parser accepts missing result lists as all([])=True. This boundary
requires exactly one boolean result per requested assertion before it reaches that
parser. This is an explicit validation hardening, not a changed reward formula.
"""
import json
import threading
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from .storage import digest

# Upstream binds `generate` at module import. Serialize temporary substitutions;
# independent episode parallelism is process-based, never global threaded patches.
_NATIVE_LOCK = threading.RLock()


def openai_message(message):
    value = {'role': message.role, 'content': message.content}
    if getattr(message, 'tool_calls', None):
        value['tool_calls'] = [{'id': c.id, 'type': 'function', 'function':
                              {'name': c.name, 'arguments': json.dumps(c.arguments)}} for c in message.tool_calls]
    if message.role == 'tool':
        value['tool_call_id'] = message.id
    return value


def native_messages(messages):
    from tau2.data_model.message import AssistantMessage, UserMessage, ToolMessage, SystemMessage, ToolCall
    result = []
    for message in messages:
        role = message['role']
        if role == 'tool':
            result.append(ToolMessage(role='tool', id=message['tool_call_id'], content=message['content'],
                                      requestor='assistant', error=message.get('benchmark_tool_error', False)))
        elif role in ('assistant', 'user'):
            calls = [ToolCall(id=c['id'], name=c['function']['name'],
                              arguments=json.loads(c['function']['arguments']), requestor=role)
                     for c in message.get('tool_calls', [])]
            cls = AssistantMessage if role == 'assistant' else UserMessage
            result.append(cls(role=role, content=message.get('content'), tool_calls=calls or None))
        elif role == 'system':
            result.append(SystemMessage(role=role, content=message['content']))
        else:
            raise ValueError('unknown message role')
    return result


def validate_judge_reply(content, kind, expected_assertions):
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError('judge response must be a JSON object')
    if kind == 'nl_assertions_eval':
        if set(data) != {'results'} or not isinstance(data['results'], list):
            raise ValueError('judge must return all assertion results')
        for row in data['results']:
            if not isinstance(row, dict) or set(row) != {'expectedOutcome', 'reasoning', 'metExpectation'}:
                raise ValueError('invalid assertion result fields')
            if type(row['metExpectation']) is not bool or not isinstance(row['reasoning'], str) or not row['reasoning'].strip():
                raise ValueError('assertion verdict must be boolean with explanation')
            if not isinstance(row['expectedOutcome'], str):
                raise ValueError('invalid expected outcome')
        if Counter(row['expectedOutcome'] for row in data['results']) != Counter(expected_assertions):
            raise ValueError('missing, duplicated or invented assertion results')
    elif kind == 'communicate_info_eval':
        if set(data) != {'reasoning', 'met'} or type(data['met']) is not bool or not isinstance(data['reasoning'], str) or not data['reasoning'].strip():
            raise ValueError('invalid communication verdict')
    else:
        raise ValueError('unrecognized native judge call')
    return data


def evaluate_native(task, simulation, provider, evaluation_id, *, domain="retail"):
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
    if not evaluation_id:
        raise ValueError('evaluation ID required')
    criteria = task.evaluation_criteria
    expected = criteria.nl_assertions or [] if criteria else []
    calls = []

    def generate(*, messages, call_name, **ignored_upstream_model_settings):
        wire = [openai_message(m) for m in messages]
        request_id = evaluation_id + ':' + call_name + ':' + digest(wire)
        response = provider.complete(request_id, wire, temperature=0.0, max_tokens=4096)
        content = response['choices'][0]['message'].get('content')
        validated = validate_judge_reply(content, call_name, expected)
        calls.append({'request_id': request_id, 'kind': call_name, 'actual_model': provider.model})
        return AssistantMessage(role='assistant', content=json.dumps(validated))

    scoring = CommunicateScoring(scorer='semantic', judge=SemanticCommunicateSettings(
        model=provider.model, model_args={'temperature': 0.0, 'max_tokens': 4096}))
    with _NATIVE_LOCK, ExitStack() as stack:
        stack.enter_context(patch('tau2.evaluator.evaluator_nl_assertions.generate', generate))
        stack.enter_context(patch('tau2.evaluator.evaluator_communicate.generate', generate))
        reward = evaluate_simulation(simulation, task, EvaluationType.ALL, solo_mode=False,
                                     domain=domain, strict_replay=True, communicate_scoring=scoring)
    return {'reward_info': reward.model_dump(mode='json'), 'judge_calls': calls,
            'judge_model': provider.model, 'evaluator': 'native_all_with_strict_judge_schema',
            'scoring': scoring.model_dump(mode='json')}


class NativeUser:
    """Native prompt, history flipping and termination; only transport is replaced."""
    def __init__(self, instructions, provider, episode_id, initial_messages=None):
        from tau2.user.user_simulator import UserSimulator
        self.provider, self.episode_id, self.turn = provider, episode_id, 0
        self.simulator = UserSimulator(llm=provider.model, instructions=instructions,
                                       llm_args={'temperature': 0.0, 'max_tokens': 1024})
        self.state = self.simulator.get_init_state(message_history=initial_messages or [])

    def respond(self, assistant_message):
        from tau2.data_model.message import AssistantMessage
        request_id = self.episode_id + ':user:' + str(self.turn)

        def generate(*, messages, tools=None, **ignored_upstream_settings):
            if tools:
                raise ValueError('Retail user-side tools not configured')
            response = self.provider.complete(request_id, [openai_message(m) for m in messages],
                                               temperature=0.0, max_tokens=1024)
            message = response['choices'][0]['message']
            if message.get('tool_calls') or not isinstance(message.get('content'), str) or not message['content'].strip():
                raise ValueError('invalid Retail simulator response')
            return AssistantMessage(role='assistant', content=message['content'])

        with _NATIVE_LOCK, patch('tau2.user.user_simulator.generate', generate):
            response, self.state = self.simulator.generate_next_message(
                native_messages([assistant_message])[0], self.state)
        self.turn += 1
        return openai_message(response), self.simulator.is_stop(response)
