import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trace_base.cli import load_config
from trace_base.episodes import run_teacher_episode, run_student_episode, student_trajectory
from trace_base.providers import ProviderError
from trace_base.retail import Retail
from trace_base.storage import Store


class Scripted:
    mock = True

    def __init__(self, model, messages):
        self.model, self.messages, self.calls = model, iter(messages), 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        value = next(self.messages)
        if isinstance(value, Exception):
            raise value
        return {'choices': [{'message': {'role': 'assistant', **value}}]}


class Episodes(unittest.TestCase):
    def test_onpolicy_student_train_demo_is_explicit_and_test_stays_blocked(self):
        student = Scripted('mock-student', [{'content': 'Done.'}])
        simulator = Scripted('mock-user', [{'content': 'Hello'}, {'content': '###STOP###'}])
        judge = Scripted('mock-judge', [])
        args = (self.adapter, student, simulator, judge, self.store, 'onpolicy', self.task, 101)
        with self.assertRaises(ValueError):
            run_student_episode(*args, split='train_demo')
        with self.assertRaises(ValueError):
            run_student_episode(*args, split='test', onpolicy_training=True)
        with self.assertRaises(ValueError):
            run_student_episode(*args, split='train_demo', onpolicy_training=True, package={'secret': True})
        with patch.object(self.adapter, 'evaluate', return_value={'reward_info': {'reward': 0.}}):
            result = run_student_episode(*args, split='train_demo', onpolicy_training=True)
        self.assertEqual(result['termination'], 'user_stop')
        self.assertTrue(result['identity']['onpolicy_training'])
        self.assertEqual(result['split'], 'train_demo')

    def test_full_retail_student_test_episode_and_teacher_exclusion(self):
        self.adapter.full_retail_evaluation = True
        task = self.adapter.manifest['splits']['test'][0]
        student = Scripted('mock-student', [{'content': 'Done.'}])
        simulator = Scripted('mock-user', [{'content': 'Hello'}, {'content': '###STOP###'}])
        judge = Scripted('mock-judge', [])
        with patch.object(self.adapter, 'evaluate', return_value={'reward_info': {'reward': 0.}}):
            result = run_student_episode(self.adapter, student, simulator, judge,
                                         self.store, 'full-test', task, 101, split='test')
        self.assertEqual(result['split'], 'test')
        self.assertEqual(result['identity']['evaluation_scope'], 'full_retail_114')
        with self.assertRaises(ValueError):
            run_teacher_episode(self.adapter, student, simulator, judge,
                                self.store, 'bad-teacher', task, 101, split='test')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / 'run.sqlite', load_config('configs/pilot.toml'), True)
        self.addCleanup(self.store.db.close)
        self.adapter = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
        self.task = self.adapter.manifest['splits']['train_demo'][0]

    def test_scripted_native_episode_and_completed_resume(self):
        executor = Scripted('mock-b', [{'tool_calls': [{'id': 'c', 'type': 'function', 'function':
                             {'name': 'list_all_product_types', 'arguments': '{}'}}]}, {'content': 'Here is the catalog.'}])
        simulator = Scripted('mock-u', [{'content': 'What products are available?'}, {'content': '###STOP###'}])
        assertions = self.adapter._tasks[self.task].evaluation_criteria.nl_assertions or []
        judge = Scripted('mock-j', [{'content': json.dumps({'results': [{'expectedOutcome': a, 'reasoning': 'fixture',
                                                                       'metExpectation': False} for a in assertions]})}])
        result = run_teacher_episode(self.adapter, executor, simulator, judge, self.store, 'fixture', self.task, 101)
        self.assertEqual(result['termination'], 'user_stop')
        self.assertTrue(result['mock'])
        self.assertTrue(any(m['role'] == 'tool' for m in result['messages']))
        self.assertNotIn('expert_knowledge', result['student_system'])
        self.assertEqual(result, run_teacher_episode(self.adapter, executor, simulator, judge, self.store, 'fixture', self.task, 101))
        self.assertEqual(executor.calls, 2)

    def test_api_failure_not_counted_as_task_failure(self):
        executor = Scripted('mock-b', [])
        simulator = Scripted('mock-u', [ProviderError('network_error')])
        judge = Scripted('mock-j', [])
        result = run_teacher_episode(self.adapter, executor, simulator, judge, self.store, 'failure', self.task, 101)
        self.assertEqual(result['termination'], 'infrastructure_error')
        self.assertIsNone(result['evaluation'])
        self.assertEqual(judge.calls, 0)

    def test_provider_ids_reused_across_turns_are_namespaced_without_mutating_responses(self):
        call = {'id': 'call_0', 'type': 'function', 'function':
                {'name': 'list_all_product_types', 'arguments': '{}'}}
        executor = Scripted('mock-b', [{'tool_calls': [call]}, {'tool_calls': [call]},
                                     {'content': 'Done.'}])
        simulator = Scripted('mock-u', [{'content': 'List products.'}, {'content': '###STOP###'}])
        judge = Scripted('mock-j', [])
        with patch.object(self.adapter, 'evaluate', return_value={'reward_info': {'reward': 0.}}):
            result = run_teacher_episode(self.adapter, executor, simulator, judge,
                                         self.store, 'reuse-ids', self.task, 101)
        self.assertEqual(result['termination'], 'user_stop')
        calls = [c['id'] for m in result['messages'] for c in m.get('tool_calls', [])]
        replies = [m['tool_call_id'] for m in result['messages'] if m['role'] == 'tool']
        self.assertEqual(len(set(calls)), 2)
        self.assertEqual(calls, replies)
        self.assertEqual(call['id'], 'call_0')
        self.assertEqual(self.store.stage('episode:reuse-ids:tool_ids:1')[0]['provider_id'], 'call_0')

    def test_student_diagnosis_identity_and_trajectory_conversion(self):
        student = Scripted('tiny-student', [])
        student.identity = {'revision': 'tiny', 'module_ids': [], 'use_prompt': False}
        simulator = Scripted('mock-u', [ProviderError('unavailable')])
        judge = Scripted('mock-j', [])
        args = (self.adapter, student, simulator, judge, self.store, 'student', self.task, 101)
        result = run_student_episode(*args)
        self.assertEqual(result['split'], 'train_diagnose')
        record = student_trajectory(result, 'student', 'fixture', api_usage={}, estimated_cost=None)
        self.assertIsNone(record['estimated_cost'])
        self.assertEqual(record['producer_role'], 'student')
        self.assertIsNone(record['success'])
        self.assertEqual(record['producer_identity'], student.identity)
        student.identity = {**student.identity, 'module_ids': ['new-module']}
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            run_student_episode(*args)
        with self.assertRaisesRegex(ValueError, 'cannot consume'):
            run_student_episode(*args, split='test')

    def test_judge_interruption_resumes_only_evaluation(self):
        executor = Scripted('mock-b', [{'tool_calls': [{'id': 'resume-call', 'type': 'function',
            'function': {'name': 'list_all_product_types', 'arguments': '{}'}}]}, {'content': 'Goodbye.'}])
        simulator = Scripted('mock-u', [{'content': 'Hello.'}, {'content': '###STOP###'}])
        assertions = self.adapter._tasks[self.task].evaluation_criteria.nl_assertions or []
        judge = Scripted('mock-j', [{'content': json.dumps({'results': [
            {'expectedOutcome': a, 'reasoning': 'fixture', 'metExpectation': False}
            for a in assertions]})}])
        args = (self.adapter, executor, simulator, judge, self.store, 'resume-judge', self.task, 101)
        with patch.object(self.adapter, 'evaluate', side_effect=ProviderError('unavailable')):
            with self.assertRaises(ProviderError):
                run_teacher_episode(*args)
        trajectory = self.store.stage('episode:resume-judge:trajectory')
        self.assertIsNotNone(trajectory)
        self.assertIsNone(self.store.stage('episode:resume-judge:result'))
        counts = executor.calls, simulator.calls
        with patch.object(self.adapter, 'step') as step, patch.object(
                self.adapter, 'evaluate', wraps=self.adapter.evaluate) as evaluate:
            result = run_teacher_episode(*args)
            self.assertEqual(result['messages'], trajectory['messages'])
            self.assertEqual(result['duration'], trajectory['duration'])
            evaluate.assert_called_once()
            step.assert_not_called()
            self.assertEqual(result['evaluation']['evaluator'], 'native_all_with_strict_judge_schema')
        self.assertEqual((executor.calls, simulator.calls), counts)
        self.assertEqual(result, run_teacher_episode(*args))

    def test_judge_recovery_is_bounded_and_identity_checked(self):
        executor = Scripted('mock-b', [])
        simulator = Scripted('mock-u', [{'content': '###STOP###'}])
        judge = Scripted('mock-j', [])
        args = (self.adapter, executor, simulator, judge, self.store, 'bounded-judge', self.task, 101)
        with patch.object(self.adapter, 'evaluate', side_effect=ProviderError('unavailable')) as evaluate:
            for _ in range(3):
                with self.assertRaises(ProviderError):
                    run_teacher_episode(*args)
            with self.assertRaisesRegex(ValueError, 'exhausted'):
                run_teacher_episode(*args)
            self.assertEqual(evaluate.call_count, 3)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            run_teacher_episode(*args, max_agent_calls=39)
        self.assertEqual(simulator.calls, 1)

    def test_malformed_tool_group_cannot_partially_mutate_environment(self):
        for suffix, second in [('json', {'id': 'b', 'type': 'function', 'function':
                {'name': 'list_all_product_types', 'arguments': '{'}}),
                ('duplicate', {'id': 'a', 'type': 'function', 'function':
                {'name': 'list_all_product_types', 'arguments': '{}'}})]:
            with self.subTest(case=suffix), patch.object(self.adapter, 'step') as step:
                executor = Scripted('mock-b', [{'tool_calls': [
                    {'id': 'a', 'type': 'function', 'function':
                     {'name': 'list_all_product_types', 'arguments': '{}'}}, second]}])
                simulator = Scripted('mock-u', [{'content': 'List products.'}])
                judge = Scripted('mock-j', [])
                result = run_teacher_episode(self.adapter, executor, simulator, judge,
                    self.store, 'malformed-' + suffix, self.task, 101)
                self.assertEqual(result['termination'], 'agent_error')
                self.assertEqual(result['evaluation']['reward_info']['reward'], 0)
                step.assert_not_called()
                self.assertEqual(judge.calls, 0)
