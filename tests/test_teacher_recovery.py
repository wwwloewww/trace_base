import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class TeacherRecoveryTests(unittest.TestCase):
    def test_retry_is_unique_and_preserves_original(self):
        spec = importlib.util.spec_from_file_location('recovery', 'scripts/recover_teacher_batch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        stages = {'episode:original:started': {'task_id': '1', 'seed': 101}}

        class Store:
            def __init__(self, *args): self.db = self
            def close(self): pass
            def stage(self, key): return stages.get(key)
            def save_stage(self, key, value):
                if key in stages: assert stages[key] == value
                stages[key] = value

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            (source / 'summary.json').write_text(json.dumps({'package_stage': 'package', 'results': [
                {'episode_id': 'original', 'task_id': '1', 'seed': 101,
                 'status': 'missing_report_requires_reconciliation'}]}))
            argv = ['recover', '--config', 'config', '--ledger', 'ledger', '--prices', 'prices',
                    '--source', str(source), '--output', str(root / 'recovery'), '--workers', '1']

            def complete(command, **kwargs):
                out = Path(command[command.index('--output') + 1])
                out.write_text(json.dumps({'episode_id': 'original-infra-retry1', 'seed': 101,
                                          'episode': {'task_id': '1', 'termination': 'user_stop'}}))

            with patch.object(module, 'Store', Store), patch.object(module, 'load_config', return_value={'api': {}}), \
                    patch('sys.argv', argv), patch.object(module.subprocess, 'run', side_effect=complete) as run:
                module.main()
                module.main()
                self.assertEqual(run.call_count, 1)
                self.assertIn('episode:original:started', stages)
                # An interrupted retry cannot start a second fresh API attempt.
                (root / 'recovery/original-infra-retry1.json').unlink()
                stages['episode:original-infra-retry1:started'] = {'started': True}
                module.main()
                self.assertEqual(run.call_count, 1)
                result = json.loads((root / 'recovery/summary.json').read_text())['results'][0]
                self.assertEqual(result['status'], 'retry_interrupted_requires_reconciliation')
