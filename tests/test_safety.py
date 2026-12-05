import copy
import json
import tempfile
import unittest
from pathlib import Path

from trace_base.cli import load_config, run_mock
from trace_base.contracts import assistant_examples, labels_from_target_mask, validate_messages, validate_package, validate_splits, visible_task
from trace_base.storage import Store


class Invariants(unittest.TestCase):
    def setUp(self):
        self.config = load_config('configs/pilot.toml')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_real_refuses_incomplete_execution_gates(self):
        with self.assertRaisesRegex(ValueError, 'real execution not implemented'):
            load_config('configs/pilot.toml', real=True)

    def test_split_leakage_and_hidden_fields(self):
        with self.assertRaisesRegex(ValueError, 'leakage'):
            validate_splits({'train_demo': ['x'], 'train_diagnose': ['x'], 'validation': ['x'], 'test': []})
        self.assertNotIn('answer', visible_task({'task_id': 'x', 'instructions': 'go', 'tools': [], 'answer': 'secret'}))

    def test_incomplete_tool_exchange_rejected(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            validate_messages([{'role': 'assistant', 'tool_calls': [{'id': 'c'}]}])
        with self.assertRaisesRegex(ValueError, 'orphan'):
            validate_messages([{'role': 'tool', 'tool_call_id': 'c'}])

    def test_no_future_context_or_repeat_supervision(self):
        messages = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': 'first'},
                    {'role': 'user', 'content': 'future'}, {'role': 'assistant', 'content': 'second'}]
        examples = assistant_examples(messages)
        self.assertEqual(examples[0]['context'], messages[:1])
        self.assertEqual(examples[1]['context'], messages[:3])
        self.assertEqual(labels_from_target_mask([1, 2, 3], [False, False, True], 2), [-100, -100, -100, -100, 3])

    def test_resume_is_identical_and_has_no_research_metrics(self):
        first = run_mock(self.config, self.root)
        second = run_mock(self.config, self.root)
        self.assertEqual(first, second)
        self.assertIsNone(second['research_results'])
        self.assertFalse(second['training_executed'])
        changed = copy.deepcopy(self.config)
        changed['seed'] = 43
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            run_mock(changed, self.root)

    def test_crash_reservation_persists_without_canceled_budget_limit(self):
        path = self.root / 'budget.sqlite'
        store = Store(path, self.config, True)
        store.reserve('attempt-1', 'smoke', {'cost_micros_cny': 200000000, 'api_calls': 1})
        store.db.close()
        store = Store(path, self.config, True)
        self.addCleanup(store.db.close)
        self.assertEqual(store.usage()['pending_reservations'], 1)
        store.reserve('attempt-2', 'smoke', {'cost_micros_cny': 1})
        with self.assertRaisesRegex(ValueError, 'already exists'):
            store.reserve('attempt-1', 'smoke', {'api_calls': 1})
        store.settle('attempt-1', {'cost_micros_cny': 100, 'api_calls': 1})
        store.settle('attempt-1', {'cost_micros_cny': 100, 'api_calls': 1})
        self.assertEqual(store.usage()['charged_or_reserved']['api_calls'], 1)

    def test_stages_reject_skipping_and_corruption(self):
        store = Store(self.root / 'stages.sqlite', self.config, True)
        self.addCleanup(store.db.close)
        with self.assertRaisesRegex(ValueError, 'state transition'):
            store.save_stage('trained', {}, 'demos_ready')
        store.save_stage('diagnosed', {'mock': True})
        store.db.execute("UPDATE stages SET payload='{}'")
        with self.assertRaisesRegex(ValueError, 'integrity'):
            store.stage('diagnosed')

    def test_actual_usage_is_recorded_without_blocking_future_requests(self):
        store = Store(self.root / 'overrun.sqlite', self.config, True)
        self.addCleanup(store.db.close)
        store.reserve('a', 'smoke', {'input_tokens': 10})
        store.settle('a', {'input_tokens': 11})
        self.assertEqual(store.usage()['charged_or_reserved']['input_tokens'], 11)
        store.reserve('b', 'smoke', {'input_tokens': 1})
        self.assertEqual(store.usage()['charged_or_reserved']['input_tokens'], 12)


if __name__ == '__main__':
    unittest.main()
