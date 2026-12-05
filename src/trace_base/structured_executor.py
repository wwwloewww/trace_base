"""Strict mutually exclusive JSON actions translated to native environment messages."""
import json
from .storage import digest


class StructuredExecutor:
    supports_attempt_limits = True

    def __init__(self, provider, store):
        self.provider, self.store = provider, store
        self.model, self.mock = provider.model, provider.mock
        self.default_input_token_limit = provider.default_input_token_limit
        self.identity = {'model': self.model, 'action_transport': 'exclusive_json_v3_tool_array',
                         'input_admission_limit': self.default_input_token_limit}

    def complete(self, request_id, messages, tools=None, **kwargs):
        if not messages or messages[0].get('role') != 'system':
            raise ValueError('system message required')
        schema = tools or []
        names = {t['function']['name'] for t in schema}
        copied = [dict(m) for m in messages]
        copied[0]['content'] += (
            '\nAction transport for this request: output exactly one JSON object, no markdown. '
            'For user speech use {"kind":"message","content":"your message"}. '
            'For environment tools use {"kind":"tools","calls":[{"name":"tool_name",'
            '"arguments":{}}]}. These alternatives are mutually exclusive; do not add '
            'content to a tools action or calls to a message action. Tool actions must '
            'contain at least one call. Do not fabricate tool observations. '
            'Earlier assistant/tool messages represent actions already executed by the '
            'environment; your JSON object will be translated into that same native format. '
            'Available tool schemas:\n' + json.dumps(schema, ensure_ascii=False))
        response = self.provider.complete(request_id, copied, None,
            response_format={'type': 'json_object'}, **kwargs)
        raw = response['choices'][0]['message']
        if raw.get('tool_calls'):
            raise ValueError('unexpected API tools in JSON action transport')
        obj = json.loads(raw['content'])
        envelope = 'object'
        if (isinstance(obj, list) and obj and all(isinstance(c, dict)
                and set(c) == {'name', 'arguments'} for c in obj)):
            obj = {'kind': 'tools', 'calls': obj}
            envelope = 'tool_array'
        elif isinstance(obj, list) and len(obj) == 1:
            obj = obj[0]
            envelope = 'singleton_array'
        if not isinstance(obj, dict):
            raise ValueError('action object required')
        if obj.get('kind') == 'message' and set(obj) == {'kind', 'content'}:
            if not isinstance(obj['content'], str) or not obj['content'].strip():
                raise ValueError('nonempty action text required')
            action = {'role': 'assistant', 'content': obj['content']}
        elif obj.get('kind') == 'tools' and set(obj) == {'kind', 'calls'}:
            if not isinstance(obj['calls'], list) or not obj['calls']:
                raise ValueError('nonempty tool action required')
            calls = []
            for i, call in enumerate(obj['calls']):
                if (not isinstance(call, dict) or set(call) != {'name', 'arguments'}
                        or not isinstance(call['name'], str) or call['name'] not in names
                        or not isinstance(call['arguments'], dict)):
                    raise ValueError('invalid structured tool action')
                calls.append({'id': 'call_' + digest([request_id, i])[:24], 'type': 'function',
                    'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'], ensure_ascii=False)}})
            action = {'role': 'assistant', 'content': '', 'tool_calls': calls}
        else:
            raise ValueError('mixed or invalid JSON action')
        self.store.save_stage('action_transport:' + request_id, {
            'policy': self.identity['action_transport'], 'raw_response_sha256': digest(response),
            'received_envelope': envelope,
            'native_action': action})
        choice = {**response['choices'][0], 'message': action}
        return {**response, 'choices': [choice]}
