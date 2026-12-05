import copy
import json
from pathlib import Path
import unittest

from trace_base.cli import load_config
from trace_base.full_retail import make_schedule, validate_schedule
from trace_base.retail import Retail
from trace_base.contracts import validate_splits
from trace_base.diagnosis_schedule import build_schedule


class FullRetailTest(unittest.TestCase):
    def test_same_task_protocol_requires_explicit_marker_and_preserves_original_provenance(self):
        config = load_config('configs/same-task-qwen4-v1.toml')
        manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
        with self.assertRaises(ValueError): validate_splits(manifest['splits'])
        validate_splits(manifest['splits'], protocol=manifest['data_protocol'])
        self.assertEqual(len(build_schedule(config, manifest, 'fixture')['episodes']), 342)
        schedule = make_schedule(manifest, config, 'a' * 64, 'fixture')
        self.assertEqual(sum(r['source_split'] == 'test' for r in schedule['episodes']), 240)
        env = Retail('work/upstream/tau2-bench', config['benchmark']['manifest'])
        formerly_test = manifest['source_splits']['test'][0]
        env.reset(formerly_test, 101, split='train_demo')
        self.assertEqual(set(env.visible_context()), {'task_id', 'instructions', 'tools'})
        incomplete = copy.deepcopy(manifest['splits']); incomplete['train_demo'].pop()
        with self.assertRaises(ValueError):
            validate_splits(incomplete, protocol=manifest['data_protocol'])

    def test_grid_has_all_tasks_and_preserves_source_pools(self):
        config = load_config('configs/eval_model_context_kimi_cspd_16k_prompt.toml')
        manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
        schedule = make_schedule(manifest, config, 'a' * 64, 'full-test')
        self.assertEqual(len(schedule['episodes']), 684)
        self.assertEqual({s: sum(r['source_split'] == s for r in schedule['episodes'])
                          for s in ('train_demo', 'validation', 'test')},
                         {'train_demo': 324, 'validation': 120, 'test': 240})
        for mutation in ('missing', 'duplicate', 'relabel'):
            changed = copy.deepcopy(schedule)
            if mutation == 'missing': changed['episodes'].pop()
            elif mutation == 'duplicate': changed['episodes'].append(changed['episodes'][0])
            else: changed['episodes'][0]['source_split'] = 'train_demo'
            with self.assertRaises(ValueError): validate_schedule(changed, manifest, config)

    def test_full_evaluation_unlocks_test_without_relabeling_or_exposing_answers(self):
        env = Retail('work/upstream/tau2-bench', 'manifests/retail_v1.json',
                     full_retail_evaluation=True)
        task = env.manifest['splits']['test'][0]
        env.reset(task, 101, split='test')
        self.assertEqual(env.split, 'test')
        self.assertEqual(set(env.visible_context()), {'task_id', 'instructions', 'tools'})
        with self.assertRaises(ValueError): env.reset(task, 101, split='validation')
