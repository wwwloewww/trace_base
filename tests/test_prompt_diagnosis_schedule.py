import importlib.util
import unittest

spec = importlib.util.spec_from_file_location('diagnosis_queue', 'scripts/run_diagnosis_queue.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)

class PromptDiagnosisScheduleTests(unittest.TestCase):
    def test_candidate_diagnosis_excludes_held_out_tasks_and_bare_rows(self):
        manifest = {'splits': {'train_diagnose': ['1'], 'validation': ['2'], 'test': ['3']}}
        entry.validate_diagnosis_schedule([{'task_id': '1', 'arm': 'prompt'}], manifest, True)
        for row in [{'task_id': '2', 'arm': 'prompt'}, {'task_id': '3', 'arm': 'prompt'},
                    {'task_id': '1', 'arm': 'bare'}]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                entry.validate_diagnosis_schedule([row], manifest, True)
