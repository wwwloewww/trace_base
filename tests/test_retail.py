import json
import unittest
from pathlib import Path

from trace_base.retail import Retail


class NativeRetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json')
        cls.task_id = cls.env.manifest['splits']['train_demo'][0]

    def setUp(self):
        self.env.reset(self.task_id, 101)

    def test_visible_context_does_not_contain_private_task_fields(self):
        context = self.env.visible_context()
        self.assertEqual(set(context), {'task_id', 'instructions', 'tools'})
        self.assertTrue(context['tools'])
        self.assertNotIn('user_scenario', context)
        self.assertNotIn('evaluation_criteria', context)

    def test_real_tool_roundtrip_and_conflicting_duplicate(self):
        result = self.env.step('one', 'list_all_product_types', {})
        self.assertFalse(result['benchmark_tool_error'])
        self.assertIsInstance(json.loads(result['content']), dict)
        self.assertEqual(result, self.env.step('one', 'list_all_product_types', {}))
        with self.assertRaisesRegex(ValueError, 'reused'):
            self.env.step('one', 'get_order_details', {'order_id': '#invalid'})

    def test_test_split_is_not_available_during_development(self):
        with self.assertRaisesRegex(ValueError, 'test execution gated'):
            self.env.reset(self.env.manifest['splits']['test'][0], 101, split='test')
