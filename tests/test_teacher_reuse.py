import copy
import importlib.util
from pathlib import Path
import unittest

from trace_base.cli import load_config

spec = importlib.util.spec_from_file_location(
    'prepare_training', Path(__file__).parents[1] / 'scripts/prepare_prompt_training.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TeacherReuseTest(unittest.TestCase):
    def test_native_upgrade_preserves_source_and_rejects_teacher_or_model_changes(self):
        source = load_config('configs/pilot_16k_qwen_kimi_kimi.toml')
        original = copy.deepcopy(source)
        target = load_config('configs/pilot_model_context_qwen_kimi_kimi.toml')
        module.validate_teacher_reuse(source, target)
        self.assertEqual(source, original)
        self.assertEqual(target['student']['max_context'], 'model')
        for section, key, value in [('student', 'model_id', 'other-model'),
                                    ('student', 'max_context', 32768),
                                    ('benchmark', 'manifest', 'other-split.json')]:
            changed = copy.deepcopy(target)
            changed[section][key] = value
            with self.assertRaises(ValueError):
                module.validate_teacher_reuse(source, changed)
        changed = copy.deepcopy(target)
        changed['api']['teacher_model'] = 'other-teacher'
        with self.assertRaises(ValueError):
            module.validate_teacher_reuse(source, changed)
