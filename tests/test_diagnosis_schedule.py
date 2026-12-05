import copy
import json
from pathlib import Path
import unittest

from trace_base.cli import load_config
from trace_base.diagnosis_schedule import build_schedule


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config('configs/pilot.toml')
        self.manifest = json.loads(Path(self.config['benchmark']['manifest']).read_text())

    def test_complete_training_pool_three_seeds_no_holdout(self):
        result = build_schedule(self.config, self.manifest, 'diagnosis-bare-v1')
        rows = result['episodes']
        self.assertEqual(len({r['episode_id'] for r in rows}), 162)
        self.assertEqual({(r['task_id'], r['seed']) for r in rows},
            {(task, seed) for task in self.manifest['splits']['train_diagnose'] for seed in (101,102,103)})
        self.assertFalse({r['task_id'] for r in rows} & set(self.manifest['splits']['validation']))
        self.assertFalse({r['task_id'] for r in rows} & set(self.manifest['splits']['test']))
        self.assertEqual(result, build_schedule(self.config, self.manifest, 'diagnosis-bare-v1'))

    def test_changed_manifest_or_protocol_fails(self):
        changed = copy.deepcopy(self.manifest)
        changed['splits']['train_diagnose'].pop()
        with self.assertRaises(ValueError):build_schedule(self.config, changed, 'bad')
        config = copy.deepcopy(self.config)
        config['evaluation']['episode_seeds'] = [101]
        with self.assertRaises(ValueError):build_schedule(config, self.manifest, 'bad')
