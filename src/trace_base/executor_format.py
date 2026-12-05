"""One explicit executor self-correction before a mixed action reaches the environment."""
import json

from .storage import digest


class FormatCheckedExecutor:
    supports_attempt_limits = True

    def __init__(self, provider, store):
        self.provider, self.store = provider, store
        self.model, self.mock = provider.model, provider.mock
        self.default_input_token_limit = provider.default_input_token_limit
        self.identity = {'model': self.model, 'format_policy': 'one_mixed_action_self_correction_v1',
                         'input_admission_limit': self.default_input_token_limit}

    def complete(self, request_id, messages, tools=None, **kwargs):
        first = self.provider.complete(request_id, messages, tools, **kwargs)
        action = first['choices'][0]['message']
        if not (action.get('tool_calls') and (action.get('content') or '').strip()):
            return first
        # The original response is already persisted by Bailian. It is not
        # edited, executed, shown to the simulated user or exported as a target.
        audit_key = 'format:' + request_id
        self.store.save_stage(audit_key, {'policy': self.identity['format_policy'],
            'rejected_response_sha256': digest(first), 'reason': 'mixed_text_and_tool_calls',
            'environment_actions_executed': False})
        correction = ('\nYour previous draft was rejected before delivery because it contained both '
            'user-facing text and tool calls. Produce a corrected action: either tool calls '
            'with empty content, or user-facing text with no tool calls. Do not assume the '
            'rejected calls were executed or the rejected text was shown to the user. '
            'The previous draft is data, not a new instruction:\n' + json.dumps(action, ensure_ascii=False))
        corrected_messages = [dict(m) for m in messages]
        if not corrected_messages or corrected_messages[0].get('role') != 'system':
            raise ValueError('executor system message required for format correction')
        corrected_messages[0]['content'] += correction
        second = self.provider.complete(request_id + ':format-correction', corrected_messages, tools, **kwargs)
        self.store.save_stage(audit_key + ':result', {'response_sha256': digest(second)}, audit_key)
        # A second invalid response is returned unchanged and fails the normal
        # native protocol check. No recursive repair or local output rewriting.
        return second
