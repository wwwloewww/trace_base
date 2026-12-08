import json, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'scripts'))
from cross_model_resident_executor import endpoint_identity, legacy_state, load_control


class ControlRenewalTests(unittest.TestCase):
    def test_new_executor_waits_for_durable_legacy_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); identity = 'cross-b-collect-r1a-s3-v1-qfix-v1'
            self.assertEqual(legacy_state(root, identity)['command_id'], identity)
            job = root / 'jobs' / identity; job.mkdir(parents=True)
            (job / 'output').mkdir()
            (job / 'output/executor-result.json').write_text('{"exit_code":0}')
            self.assertTrue(legacy_state(root, identity)['waiting_for_legacy_receipt'])
            (job / 'receipt.json').write_text(json.dumps({'id': identity, 'exit_code': 0}))
            self.assertIsNone(legacy_state(root, identity))

    def test_control_reload_can_renew_signatures_but_not_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'control.json'
            value = {'slot': 3, 'request_get': 'https://bucket.example/request?lease=old',
                     'status_put': 'https://bucket.example/status?lease=old'}
            path.write_text(json.dumps(value)); scope = endpoint_identity(load_control(path))
            value['request_get'] = 'https://bucket.example/request?lease=new'
            path.write_text(json.dumps(value)); self.assertEqual(load_control(path, scope), value)
            for change in ({'slot': 4}, {'status_put': 'https://bucket.example/other'}, {'request_get': 'http://bucket.example/request'}):
                path.write_text(json.dumps({**value, **change}))
                with self.assertRaises(AssertionError): load_control(path, scope)

    def test_wait_identity_cannot_escape_project_job_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for identity in ('../receipt', 'setup-v1', 'cross-../other'):
                with self.assertRaises(AssertionError): legacy_state(Path(directory), identity)


if __name__ == '__main__': unittest.main()
