import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


class StudentEntryTests(unittest.TestCase):
    def test_stopped_and_failed_sessions_archive_without_capabilities(self):
        sys.path.insert(0, str(Path('scripts').resolve()))
        self.addCleanup(sys.path.pop, 0)
        spec = importlib.util.spec_from_file_location('student_entry_fixture', 'scripts/aispace_student_rpc.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for passed in (True, False):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / 'trace-capacity-student-fixture'
                uploaded = []
                class Reply(io.BytesIO):
                    status = 200
                class Opener:
                    def open(self, request, timeout):
                        uploaded.append(request.data)
                        return Reply()
                def bounded(command, *, timeout_seconds, log_path):
                    self.assertEqual(timeout_seconds, 3600)
                    private = Path(command[-1])
                    self.assertEqual(private.stat().st_mode & 0o777, 0o600)
                    self.assertNotIn('result_url', json.loads(private.read_text()))
                    self.assertEqual(json.loads(private.read_text())['student_runtime'], 'ppu')
                    self.assertEqual(json.loads(private.read_text())['prompt_artifact'],
                                     {'private_url': 'PRIVATE_CAPABILITY'})
                    log_path.write_text('fixture worker\n')
                    if passed:
                        (output / 'student').mkdir()
                        (output / 'student/report.json').write_text(json.dumps({'status': 'stopped'}))
                    return {'returncode': 0 if passed else 1, 'timed_out': False}
                secrets = {'uv_url': 'PRIVATE_CAPABILITY', 'asset_urls': {},
                           'student_runtime': 'ppu',
                           'prompt_artifact': {'private_url': 'PRIVATE_CAPABILITY'},
                           'mailbox': {}, 'ready_url': 'PRIVATE_CAPABILITY',
                           'result_url': 'https://example.invalid/PRIVATE_CAPABILITY'}
                with patch.object(module, 'ROOT', root), patch.object(module, 'run_bounded', bounded), \
                     patch.object(module.urllib.request, 'build_opener', return_value=Opener()):
                    code = module.run_session(output, secrets, 'fixture')
                self.assertEqual(code, 0 if passed else 1)
                self.assertEqual(len(uploaded), 1)
                with tarfile.open(fileobj=io.BytesIO(uploaded[0])) as archive:
                    for member in archive.getmembers():
                        self.assertNotIn(b'PRIVATE_CAPABILITY', archive.extractfile(member).read())
                self.assertEqual(list((root / 'work').iterdir()), [])

    def test_completed_report_retries_partial_visibility_but_not_corruption_forever(self):
        sys.path.insert(0, str(Path('scripts').resolve()))
        self.addCleanup(sys.path.pop, 0)
        spec = importlib.util.spec_from_file_location('student_entry_visibility', 'scripts/aispace_student_rpc.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(Path, 'read_text', side_effect=['', '{', '{"status":"stopped"}']), \
                patch.object(module.time, 'sleep') as sleep:
            self.assertEqual(module.read_completed_student_report(Path('report')), {'status': 'stopped'})
            self.assertEqual(sleep.call_count, 2)
        with patch.object(Path, 'read_text', return_value='{'), patch.object(module.time, 'sleep') as sleep:
            with self.assertRaises(json.JSONDecodeError):
                module.read_completed_student_report(Path('report'))
            self.assertEqual(sleep.call_count, 9)
        with patch.object(Path, 'read_text', return_value='{"status":"failed"}'), \
                patch.object(module.time, 'sleep') as sleep:
            self.assertEqual(module.read_completed_student_report(Path('report')), {'status': 'failed'})
            sleep.assert_not_called()
