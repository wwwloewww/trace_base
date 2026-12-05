import unittest

from trace_base.tokenization import assistant_turn_samples, load_student_tokenizer


class NativeTokenizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_student_tokenizer('work/student/Qwen3-8B', 'manifests/student_tokenizer.json')

    def setUp(self):
        self.tools = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up an item',
                      'parameters': {'type': 'object', 'properties': {'id': {'type': 'string'}}}}}]
        self.messages = [
            {'role': 'assistant', 'content': 'Hi! How can I help you today?'},
            {'role': 'user', 'content': 'Find item X.'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function',
                'function': {'name': 'lookup', 'arguments': '{"id": "X"}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'PRIVATE_OBSERVATION_987'},
            {'role': 'assistant', 'content': 'It is available.'},
            {'role': 'user', 'content': 'FUTURE_USER_654'}]

    def test_real_template_masks_history_and_excludes_future(self):
        samples = assistant_turn_samples(self.tokenizer, 'SYSTEM_POLICY_123', self.messages, self.tools)
        self.assertEqual([s['assistant_index'] for s in samples], [2, 4])
        targets = [self.tokenizer.decode([t for t in s['labels'] if t != -100]) for s in samples]
        self.assertIn('<tool_call>', targets[0])
        self.assertIn('"arguments": {"id": "X"}', targets[0])
        self.assertIn('It is available.', targets[1])
        for target in targets:
            self.assertNotIn('SYSTEM_POLICY_123', target)
            self.assertNotIn('PRIVATE_OBSERVATION_987', target)
            self.assertNotIn('<think>', target)
        self.assertNotIn('Hi! How can I help you today?', targets[0])
        self.assertNotIn('lookup', targets[1])
        for sample in samples:
            self.assertNotIn('FUTURE_USER_654', self.tokenizer.decode(sample['input_ids']))
        self.assertNotIn('PRIVATE_OBSERVATION_987', self.tokenizer.decode(samples[0]['input_ids']))
        self.assertIn('PRIVATE_OBSERVATION_987', self.tokenizer.decode(samples[1]['input_ids']))

    def test_oversize_rejected_without_truncating_action(self):
        with self.assertRaisesRegex(ValueError, 'no silent truncation'):
            assistant_turn_samples(self.tokenizer, 'Policy', self.messages, self.tools, max_length=129)
