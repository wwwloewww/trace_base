import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


class CapacityEntryTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path('scripts').resolve()))
        self.addCleanup(sys.path.pop, 0)
        spec = importlib.util.spec_from_file_location('capacity_entry_fixture', 'scripts/aispace_capacity_probe.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_worker_result_and_failure_logs_return_without_capabilities(self):
        for passed, mode in ((True, 'training'), (False, 'training'), (True, 'inference'), (False, 'inference')):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / 'trace-capacity-fixture'
                uploaded = []
                class Reply(io.BytesIO):
                    status = 200
                class Opener:
                    def open(self, request, timeout):
                        uploaded.append(request.data)
                        return Reply()
                def bounded(command, *, timeout_seconds, log_path):
                    self.assertEqual(timeout_seconds, 3600)
                    self.assertEqual(command[command.index('--mode') + 1], mode)
                    private = Path(command[-1])
                    self.assertEqual(private.stat().st_mode & 0o777, 0o600)
                    self.assertNotIn('result_url', json.loads(private.read_text()))
                    log_path.write_text('fixture worker\n')
                    if passed:
                        (output / 'capacity').mkdir()
                        (output / 'capacity/report.json').write_text(json.dumps({mode + '_capacity_passed': True}))
                    return {'returncode': 0 if passed else 1, 'timed_out': False}
                secrets = {'uv_url': 'PRIVATE_CAPABILITY', 'asset_urls': {'a': 'PRIVATE_CAPABILITY'},
                           'result_url': 'https://example.invalid/PRIVATE_CAPABILITY'}
                with patch.object(self.module, 'ROOT', root), patch.object(self.module, 'run_bounded', bounded), \
                     patch.object(self.module.urllib.request, 'build_opener', return_value=Opener()):
                    code = self.module.run_probe(output, secrets, mode)
                self.assertEqual(code, 0 if passed else 1)
                self.assertEqual(len(uploaded), 1)
                with tarfile.open(fileobj=io.BytesIO(uploaded[0])) as archive:
                    for member in archive.getmembers():
                        self.assertNotIn(b'PRIVATE_CAPABILITY', archive.extractfile(member).read())
                self.assertEqual(list((root / 'work').glob('*.json')), [])

    def test_destination_is_exact(self):
        url = ('https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/'
               'visual-intelligence/example-namespace/trace-base/capacity-probes/trace-capacity-fixture.tgz')
        self.module.validate_destination(url, 'trace-capacity-fixture')
        with self.assertRaises(ValueError):
            self.module.validate_destination(url.replace('trace-base/', 'other/'), 'trace-capacity-fixture')
