import json
import unittest
from trace_base.native_bridge import validate_judge_reply
from trace_base.retail import Retail


class StubJudge:
    model = 'mock-judge'

    def __init__(self, assertions, missing=False):
        self.assertions, self.missing, self.calls = assertions, missing, []

    def complete(self, request_id, messages, **kwargs):
        self.calls.append((request_id, messages))
        results = [] if self.missing else [{'expectedOutcome': x, 'reasoning': 'fixture verdict', 'metExpectation': False} for x in self.assertions]
        return {'choices': [{'message': {'content': json.dumps({'results': results})}}]}


class JudgeSchemaTests(unittest.TestCase):
    def test_empty_or_duplicate_results_cannot_pass(self):
        for value in ({}, {'results': []}, {'results': [
                {'expectedOutcome': 'a', 'reasoning': 'yes', 'metExpectation': True}] * 2}):
            with self.assertRaises(ValueError):
                validate_judge_reply(json.dumps(value), 'nl_assertions_eval', ['a'])

    def test_string_booleans_are_not_accepted(self):
        with self.assertRaises(ValueError):
            validate_judge_reply('{"met":"false","reasoning":"no"}', 'communicate_info_eval', [])


class NativeJudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
        cls.task_id = next(tid for tid in cls.adapter.manifest['splits']['train_demo']
                           if cls.adapter._tasks[tid].evaluation_criteria.nl_assertions)

    def setUp(self):
        self.adapter.reset(self.task_id, 101)

    def evaluate(self, judge):
        return self.adapter.evaluate([{'role': 'assistant', 'content': 'Hello.'},
                                      {'role': 'user', 'content': '###STOP###'}],
            'user_stop', judge, 'unit-fixture', start_time='2026-11-26T00:00:00',
            end_time='2026-11-26T00:00:01', duration=1.0)

    def test_native_assertions_use_injected_judge(self):
        judge = StubJudge(self.adapter._task.evaluation_criteria.nl_assertions)
        result = self.evaluate(judge)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(result['reward_info']['reward'], 0.0)
        self.assertTrue(result['reward_info']['nl_assertions'])
        self.assertEqual(result['judge_calls'][0]['actual_model'], 'mock-judge')

    def test_missing_judgments_raise_and_restore_original_function(self):
        import tau2.evaluator.evaluator_nl_assertions as upstream
        original = upstream.generate
        judge = StubJudge(self.adapter._task.evaluation_criteria.nl_assertions, missing=True)
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.evaluate(judge)
        self.assertIs(upstream.generate, original)
