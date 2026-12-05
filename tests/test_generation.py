import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from trace_base.generation import parse_student_action, student_turn, split_thinking_completion
from trace_base.tokenization import load_student_tokenizer
from trace_base.student_actor import StudentActor
from trace_base.call_limits import CallLimits


class ActionParsingTests(unittest.TestCase):
    def test_diagnostic_actor_keeps_package_private_and_thinking_out_of_action(self):
        tokenizer = load_student_tokenizer('work/student/Qwen3-8B', 'manifests/student_tokenizer.json')
        model = SimpleNamespace(backbone=SimpleNamespace(
            generation_config=SimpleNamespace(eos_token_id=[151645]),
            get_input_embeddings=lambda: SimpleNamespace(weight=torch.empty(1))))
        actor = StudentActor(model, tokenizer, model_id='tiny', revision='r',
            weight_manifest_hash='w', use_prompt=False, mock=True,
            enable_thinking=True, max_new_tokens=2048, text_package='Never guess an identifier.')
        messages = [{'role': 'system', 'content': 'Original policy.'}, {'role': 'user', 'content': 'Help.'}]
        original = json.loads(json.dumps(messages))
        generated = {'token_ids': tokenizer.encode('<think>Private reasoning.</think>Hello.',
            add_special_tokens=False) + [151645], 'finish_reason': 'stop', 'input_positions': 10}
        with patch('trace_base.generation.greedy_decode', return_value=generated) as decode:
            result = actor.complete('diagnostic', messages)
        rendered = tokenizer.decode(decode.call_args.args[1][0])
        self.assertIn('Original policy.', rendered)
        self.assertEqual(rendered.count('Never guess an identifier.'), 1)
        self.assertEqual(messages, original)
        self.assertEqual(result['choices'][0]['message']['content'], 'Hello.')
        self.assertEqual(decode.call_args.kwargs['max_new_tokens'], 2048)
        self.assertTrue(actor.identity['enable_thinking'])
        self.assertIsNotNone(actor.identity['text_package_sha256'])

    def test_diagnostic_thinking_is_not_an_outward_action(self):
        text = 'private tool-like text <tool_call>not an action</tool_call></think>\nHello.'
        _, action = split_thinking_completion(text, prompt_has_open_think=True)
        self.assertEqual(parse_student_action(action, call_id_prefix='x')['content'].strip(), 'Hello.')
        for text in ('unfinished reasoning', 'x</think>', 'x</think>y</think>z',
                     '<think>nested</think>hello'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                split_thinking_completion(text, prompt_has_open_think=True)

    def test_native_thinking_template_and_exact_token_count(self):
        tokenizer = load_student_tokenizer('work/student/Qwen3-8B', 'manifests/student_tokenizer.json')
        model = SimpleNamespace(backbone=SimpleNamespace(
            generation_config=SimpleNamespace(eos_token_id=[151645]),
            get_input_embeddings=lambda: SimpleNamespace(weight=torch.empty(1))))
        reasoning = tokenizer.encode('<think>Let me check.</think>', add_special_tokens=False)
        action = '<tool_call>{"name":"lookup","arguments":{"id":"X"}}</tool_call>'
        generated = {'token_ids': reasoning + tokenizer.encode(action, add_special_tokens=False) + [151645],
                     'finish_reason': 'stop', 'input_positions': 10}
        with patch('trace_base.generation.greedy_decode', return_value=generated) as decode:
            result = student_turn(model, tokenizer, [{'role': 'user', 'content': 'Hi'}], [],
                                  call_id_prefix='x', enable_thinking=True, max_new_tokens=2048)
        self.assertEqual(result['message']['tool_calls'][0]['function']['name'], 'lookup')
        self.assertEqual(result['generation']['thinking_tokens_including_delimiter'], len(reasoning))
        self.assertTrue(tokenizer.decode(decode.call_args.args[1][0]).endswith('<|im_start|>assistant\n'))
        self.assertEqual(decode.call_args.kwargs['max_new_tokens'], 2048)

    def test_16k_protocol_is_forwarded_and_part_of_student_identity(self):
        actor = StudentActor(SimpleNamespace(), SimpleNamespace(chat_template='fixture'),
            model_id='tiny', revision='fixed', weight_manifest_hash='fixed',
            use_prompt=False, mock=True, max_context=16384)
        with patch('trace_base.student_actor.student_turn', return_value={
                'message': {'role':'assistant','content':'ok'}, 'generation': {}}) as turn:
            actor.complete('test', [], [])
        self.assertEqual(turn.call_args.kwargs['max_length'], 16384)
        self.assertEqual(actor.identity['max_context'], 16384)

    def test_context_exhaustion_is_infrastructure_error_not_model_failure(self):
        from trace_base.providers import ProviderError
        actor = StudentActor(SimpleNamespace(), SimpleNamespace(), model_id='tiny',
            revision='fixture', weight_manifest_hash='fixture', use_prompt=False, mock=True)
        with patch('trace_base.student_actor.student_turn',
                   side_effect=ValueError('context plus output reservation exceeds limit')):
            with self.assertRaisesRegex(ProviderError, 'input_admission'):
                actor.complete('fixture', [], [])

    def test_local_actor_keeps_prompt_identity_and_counts_once(self):
        model = SimpleNamespace(prompt=torch.zeros(2, 3))
        tokenizer = SimpleNamespace(chat_template='fixture')
        actor = StudentActor(model, tokenizer, model_id='tiny', revision='r',
            weight_manifest_hash='w', module_ids=['p1'], mock=True)
        initial = actor.identity
        model.prompt.add_(1)
        self.assertNotEqual(initial['prompt_sha256'], actor.identity['prompt_sha256'])
        value = {'message': {'role': 'assistant', 'content': 'Hello.'}, 'generation': {'token_ids': [1]}}
        limits = CallLimits(40, 80, 1200)
        with patch('trace_base.student_actor.student_turn', return_value=value) as turn:
            result = limits.bind(actor, 'agent').complete('r', [], [], temperature=.2, max_tokens=2048)
            self.assertEqual(result['choices'][0]['message'], value['message'])
            self.assertTrue(turn.call_args.kwargs['use_prompt'])
            self.assertNotIn('max_tokens', turn.call_args.kwargs)
        self.assertEqual(limits.attempts['agent'], 1)

    def test_turn_preserves_both_native_stops_and_parses_only_completion(self):
        tokenizer = load_student_tokenizer('work/student/Qwen3-8B', 'manifests/student_tokenizer.json')
        model = SimpleNamespace(backbone=SimpleNamespace(
            generation_config=SimpleNamespace(eos_token_id=[151645, 151643]),
            get_input_embeddings=lambda: SimpleNamespace(weight=torch.empty(1))))
        generated = {'token_ids': tokenizer.encode('Hello.', add_special_tokens=False) + [151643],
                     'finish_reason': 'stop', 'input_positions': 128}
        with patch('trace_base.generation.greedy_decode', return_value=generated) as decode:
            result = student_turn(model, tokenizer, [{'role': 'user', 'content': 'Hi'}], [], call_id_prefix='t')
            self.assertEqual(result['message']['content'], 'Hello.')
            self.assertEqual(decode.call_args.kwargs['eos_token_ids'], [151645, 151643])
            self.assertIn('<think>\n\n</think>', tokenizer.decode(decode.call_args.args[1][0]))

    def test_native_tool_blocks_and_text(self):
        text = '<tool_call>\n{"name":"lookup","arguments":{"id":"X"}}\n</tool_call>'
        action = parse_student_action(text + '\n' + text, call_id_prefix='episode:turn1')
        self.assertEqual(len(action['tool_calls']), 2)
        self.assertNotEqual(action['tool_calls'][0]['id'], action['tool_calls'][1]['id'])
        self.assertEqual(json.loads(action['tool_calls'][0]['function']['arguments']), {'id': 'X'})
        self.assertEqual(parse_student_action('Hello.', call_id_prefix='t')['content'], 'Hello.')

    def test_partial_mixed_and_invalid_actions_rejected(self):
        for text in ['', '<think>secret</think>OK', '<tool_call>{}',
                     'Hello <tool_call>{"name":"x","arguments":{}}</tool_call>',
                     '<tool_call>{"name":"x","arguments":[]}</tool_call>']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_student_action(text, call_id_prefix='t')

class NativeContextTests(unittest.TestCase):
    def test_model_policy_accepts_over_16k_but_preserves_native_boundary(self):
        from trace_base.generation import greedy_decode
        backbone = unittest.mock.Mock()
        backbone.config.max_position_embeddings = 40960
        backbone.side_effect = RuntimeError('reached backbone')
        model = SimpleNamespace(backbone=backbone)
        with self.assertRaisesRegex(ValueError, 'reservation exceeds'):
            greedy_decode(model, torch.ones((1, 17000), dtype=torch.long),
                          eos_token_ids=[], max_length=16384, use_prompt=False)
        with self.assertRaisesRegex(RuntimeError, 'reached backbone'):
            greedy_decode(model, torch.ones((1, 17000), dtype=torch.long),
                          eos_token_ids=[], max_length='model', use_prompt=False)
        with self.assertRaisesRegex(ValueError, 'reservation exceeds'):
            greedy_decode(model, torch.ones((1, 40960), dtype=torch.long),
                          eos_token_ids=[], max_length='model', use_prompt=False)

    def test_actor_records_model_context_policy(self):
        actor = StudentActor(SimpleNamespace(), SimpleNamespace(chat_template='fixture'),
            model_id='tiny', revision='fixed', weight_manifest_hash='fixed',
            use_prompt=False, mock=True, max_context='model')
        self.assertEqual(actor.identity['max_context'], 'model')

class SeededSamplingTests(unittest.TestCase):
    def test_local_generator_replays_without_changing_global_rng_and_honors_cap(self):
        from trace_base.generation import greedy_decode
        class Backbone:
            config = SimpleNamespace(max_position_embeddings=100)
            def eval(self): pass
            def __call__(self, **kwargs):
                return SimpleNamespace(logits=torch.zeros(1, 1, 30), past_key_values=None)
        model=SimpleNamespace(backbone=Backbone())
        settings=dict(eos_token_ids=[],max_new_tokens=20,max_length='model',use_prompt=False,
                      sampling={'temperature':0.6,'top_p':0.95,'top_k':20},sampling_seed=101)
        state=torch.random.get_rng_state().clone()
        a=greedy_decode(model,torch.ones((1,1),dtype=torch.long),**settings)
        b=greedy_decode(model,torch.ones((1,1),dtype=torch.long),**settings)
        self.assertEqual(a,b)
        self.assertEqual(len(a['token_ids']),20)
        self.assertEqual(a['finish_reason'],'length')
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
