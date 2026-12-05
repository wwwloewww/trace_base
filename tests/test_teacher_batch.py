import importlib.util
import unittest


class TeacherBatchTests(unittest.TestCase):
    def test_missing_or_unsupported_criteria_cannot_start_collection(self):
        spec = importlib.util.spec_from_file_location('teacher_batch', 'scripts/run_teacher_batch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        package = {'capability_id': 'c', 'observable_behavior_checks': ['lookup']}
        for behavior in (None, {'capability_id': 'other', 'checks': {'lookup': []}},
                         {'capability_id': 'c', 'checks': {'lookup': []}},
                         {'capability_id': 'c', 'checks': {'lookup': [{'kind': 'invented'}]}}):
            with self.assertRaises(ValueError):
                module.validate_behavior(package, behavior)
        module.validate_behavior(package, {'capability_id': 'c', 'checks': {
            'lookup': [{'kind': 'tool_success', 'tool': 'get_order_details'}]}})

    def test_full_schedule_does_not_filter_to_matched_tasks(self):
        spec = importlib.util.spec_from_file_location('teacher_batch', 'scripts/run_teacher_batch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rows = module.schedule_for([str(i) for i in range(54)], 'package-v1')
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({r['episode_id'] for r in rows}), 108)
        for task in range(54):
            self.assertEqual([r['seed'] for r in rows if r['task_id'] == str(task)], [101, 102])
