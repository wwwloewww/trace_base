import json
from pathlib import Path
import unittest

from trace_base.independent_retail import build_tasks, FAMILIES
from trace_base.retail import Retail


class IndependentRetailTests(unittest.TestCase):
    def test_new_scenarios_are_test_only_and_keep_original_development_pools(self):
        original = json.loads(Path('manifests/retail_v1.json').read_text())
        manifest = json.loads(Path('manifests/retail_independent_test_v1.json').read_text())
        for split in ('train_diagnose', 'train_demo', 'validation'):
            self.assertEqual(manifest['splits'][split], original['splits'][split])
        self.assertFalse(set(manifest['splits']['test']) & set().union(*map(set, original['splits'].values())))
        tasks = build_tasks()
        self.assertEqual(len(tasks), 40)
        self.assertEqual({r['description']['purpose'] for r in tasks}, set(FAMILIES))
        self.assertEqual(tasks, json.loads(Path(manifest['task_overlay']['path']).read_text()))
        env = Retail('work/upstream/tau2-bench', 'manifests/retail_independent_test_v1.json')
        task = tasks[0]['id']
        with self.assertRaises(ValueError): env.reset(task, 101, split='train_demo')
        with self.assertRaises(ValueError): env.reset(task, 101, split='train_diagnose')
        with self.assertRaises(ValueError): env.reset(task, 101, split='test')
        env.full_retail_evaluation = True
        env.reset(task, 101, split='test')
        self.assertEqual(set(env.visible_context()), {'task_id', 'instructions', 'tools'})
        self.assertNotIn('evaluation_criteria', env.visible_context())
