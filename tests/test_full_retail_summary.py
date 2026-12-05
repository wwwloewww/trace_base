import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from trace_base.cli import load_config
from trace_base.full_retail import make_schedule

spec = importlib.util.spec_from_file_location('full_summary',
    Path(__file__).parents[1] / 'scripts/summarize_full_retail.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FullSummaryTest(unittest.TestCase):
    def test_missing_is_not_zero_and_partial_seed_grid_is_not_a_complete_task(self):
        config = load_config('configs/eval_model_context_kimi_cspd_16k_prompt.toml')
        manifest = json.loads(Path(config['benchmark']['manifest']).read_text())
        schedule = make_schedule(manifest, config, 'a' * 64, 'fixture')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'schedule.json').write_text(json.dumps(schedule))
            for index, row in enumerate(schedule['episodes'][:6]):
                prompt = row['arm'] == 'prompt'
                report = {'episode': {'task_id': row['task_id'], 'mock': False,
                    'producer_role': 'student', 'evaluation': {'reward_info': {'reward': 1}},
                    'identity': {'seed': row['seed'], 'manifest_hash': manifest['manifest_hash'],
                        'executor_identity': {'use_prompt': prompt,
                            'module_ids': ['a' * 64] if prompt else [],
                            'model_id': config['student']['model_id'],
                            'revision': config['student']['revision'], 'max_context': 'model'}}},
                    'trajectory': {'trajectory_id': row['episode_id'], 'task_id': row['task_id'],
                        'seed': row['seed'], 'benchmark_score': 1}}
                path = root / (row['episode_id'] + '.json')
                path.write_text(json.dumps(report))
                if index == 4:
                    partial = module.summarize(root, config)
                    self.assertEqual(partial['complete_pairs'], 2)
                    self.assertEqual(partial['groups']['all_tasks']['complete_tasks'], 0)
                    self.assertIsNone(partial['groups']['all_tasks']['paired_completed_task_subset'])
            result = module.summarize(root, config)
            self.assertFalse(result['complete'])
            self.assertEqual(len(result['missing']), 678)
            self.assertEqual(result['groups']['all_tasks']['complete_tasks'], 1)
            self.assertEqual(result['groups']['all_tasks']['paired_completed_task_subset']['delta'], 0)
            report['episode']['identity']['executor_identity']['module_ids'] = ['wrong']
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError): module.summarize(root, config)
