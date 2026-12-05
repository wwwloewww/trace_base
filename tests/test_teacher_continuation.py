import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('continuation', Path(__file__).parents[1] / 'scripts/continue_teacher_until_admitted.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class SupplementScheduleTest(unittest.TestCase):
    def test_prioritizes_coverage_and_never_reuses_task_seed(self):
        previous = [{'task_id': '6', 'seed': 103}, {'task_id': '6', 'seed': 104}, {'task_id': '7', 'seed': 103}]
        rows = module.next_rows(['6', '7', '8'], previous, 'supplement', 2, [{'task_id': '6'}])
        self.assertEqual([r['task_id'] for r in rows], ['7', '8', '6'])
        self.assertEqual([r['seed'] for r in rows], [104, 103, 105])
        self.assertFalse({(r['task_id'], r['seed']) for r in rows} & {(r['task_id'], r['seed']) for r in previous})
        self.assertEqual(len({r['episode_id'] for r in rows}), 3)

if __name__ == '__main__':
    unittest.main()
