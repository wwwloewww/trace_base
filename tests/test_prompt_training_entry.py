import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from trace_base.training_transport import FILES, download_training_inputs, describe_training_export
from trace_base.cli import load_config
from trace_base.storage import Store, digest


class TrainingTransportTests(unittest.TestCase):
    def test_export_rejects_failed_admission_and_unrelated_api_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = load_config('configs/pilot_16k_qwen4_xhigh.toml')
            metadata = {'config_hash': digest(config), 'dataset_hash': 'fixture',
                        'package_stage': 'package:fixture', 'behavior_stage': 'behavior:fixture',
                        'batch_id': 'fixture'}
            (root / 'inputs.json').write_text(json.dumps(metadata))
            admission = {'status': 'ready', 'dataset_hash': 'fixture'}
            (root / 'admission.json').write_text(json.dumps(admission))
            episodes = ['a', 'b', 'c', 'd']
            for filename in ('episodes.json', 'overfit-episodes.json'):
                (root / filename).write_text(json.dumps(episodes))
            store = Store(root / 'training.sqlite', config, False)
            for key in ('package:fixture', 'behavior:fixture', 'teacher-batch:fixture'):
                store.save_stage(key, {'fixture': True})
            for episode in episodes:
                for suffix in (':started', ':result'):
                    store.save_stage('episode:' + episode + suffix, {'fixture': True})
            store.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            store.db.close()
            first = describe_training_export(root, config)
            self.assertEqual(set(first['files']), FILES)
            self.assertEqual(first, describe_training_export(root, config))
            admission['status'] = 'insufficient_demonstrations'
            (root / 'admission.json').write_text(json.dumps(admission))
            with self.assertRaisesRegex(ValueError, 'admitted export'):
                describe_training_export(root, config)
            metadata['diagnostic_only'] = True
            (root / 'inputs.json').write_text(json.dumps(metadata))
            admission.update(accepted=[{'trajectory_hash': str(i)} for i in range(4)],
                             rejected=[], assistant_samples=8,
                             length_admission={'protocol_revision_required': False})
            (root / 'admission.json').write_text(json.dumps(admission))
            with self.assertRaisesRegex(ValueError, 'overfit only'):
                describe_training_export(root, config)
            self.assertEqual(set(describe_training_export(root, config, allow_diagnostic=True)['files']), FILES)
            metadata['diagnostic_only'] = False
            (root / 'inputs.json').write_text(json.dumps(metadata))
            admission['status'] = 'ready'
            (root / 'admission.json').write_text(json.dumps(admission))
            store = Store(root / 'training.sqlite', config, False)
            store.save_stage('api:private-request', {'fixture': True})
            store.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            store.db.close()
            with self.assertRaisesRegex(ValueError, 'unrelated stages'):
                describe_training_export(root, config)

    def test_scoped_download_checks_bytes_before_training(self):
        data = {name: b'[]' for name in FILES}
        data['inputs.json'] = b'{"package_stage":"fixture"}'
        identity = 'a' * 64
        prefix = ('https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/'
                  'visual-intelligence/example-namespace/trace-base/training-inputs/' + identity + '/')
        descriptor = {'input_id': identity, 'files': {name: {
            'url': prefix + name, 'size': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
            for name, value in data.items()}}
        calls = []
        class Opener:
            def open(self, url, timeout):
                calls.append(url)
                return io.BytesIO(data[url.rsplit('/', 1)[-1]])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = download_training_inputs(descriptor, root / 'valid', Opener())
            self.assertEqual(result['package_stage'], 'fixture')
            self.assertEqual(len(calls), 4)
            changed = json.loads(json.dumps(descriptor))
            changed['files']['inputs.json']['url'] = prefix.replace('trace-base/', 'other/') + 'inputs.json'
            with self.assertRaisesRegex(ValueError, 'invalid training input'):
                download_training_inputs(changed, root / 'wrong-prefix', Opener())
            self.assertEqual(len(calls), 4)
            changed = json.loads(json.dumps(descriptor))
            changed['files']['inputs.json']['sha256'] = 'b' * 64
            with self.assertRaisesRegex(ValueError, 'integrity mismatch'):
                download_training_inputs(changed, root / 'corrupt', Opener())
            self.assertFalse((root / 'corrupt/inputs.json').exists())


class PromptTrainingEntryTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path('scripts').resolve()))
        self.addCleanup(sys.path.pop, 0)
        spec = importlib.util.spec_from_file_location('prompt_entry_fixture', 'scripts/aispace_prompt_training.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_worker_uses_admitted_export_and_project_python(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'work').mkdir()
            private = root / 'private.json'
            private.write_text(json.dumps({'retail_urls': {}, 'training_inputs': {}}))
            metadata = {'package_stage': 'teaching:fixture:v1:package',
                        'behavior_stage': 'behavior:fixture', 'generic_control': True}
            with patch.object(self.module, 'ROOT', root), \
                    patch.object(self.module, 'prepare_student_environment', return_value='/project/.venv/bin/python') as prepare, \
                    patch.object(self.module, 'download_training_inputs', return_value=metadata), \
                    patch.object(self.module.subprocess, 'run') as execute:
                self.module.worker(private, root / 'output', 'configs/fixture.toml', 'train', 29)
            self.assertTrue(prepare.call_args.kwargs['benchmark'])
            commands = [call.args[0] for call in execute.call_args_list]
            self.assertEqual(len(commands), 2)
            self.assertTrue(all(c[0] == '/project/.venv/bin/python' for c in commands))
            training = commands[-1]
            self.assertEqual(training[1], 'scripts/train_student_prompt.py')
            self.assertEqual(training[training.index('--seed') + 1], '29')
            self.assertEqual(training[training.index('--package-stage') + 1], metadata['package_stage'])
            self.assertIn('--generic-control', training)
            self.assertTrue(training[training.index('--ledger') + 1].endswith('/inputs/training.sqlite'))

    def test_failed_training_preserves_local_checkpoint_for_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'work').mkdir()
            private = root / 'private.json'
            private.write_text(json.dumps({'retail_urls': {}, 'training_inputs': {}}))
            def execute(command, **kwargs):
                if command[1].endswith('train_student_prompt.py'):
                    destination = Path(command[command.index('--output') + 1])
                    self.assertTrue(destination.is_relative_to(root / 'work'))
                    destination.mkdir()
                    (destination / 'state.pt').write_bytes(b'checkpoint fixture')
                    raise self.module.subprocess.CalledProcessError(1, command)
            with patch.object(self.module, 'ROOT', root), \
                    patch.object(self.module, 'prepare_student_environment', return_value='/project/.venv/bin/python'), \
                    patch.object(self.module, 'download_training_inputs', return_value={
                        'package_stage': 'package', 'behavior_stage': 'behavior'}), \
                    patch.object(self.module.subprocess, 'run', side_effect=execute):
                with self.assertRaises(self.module.subprocess.CalledProcessError):
                    self.module.worker(private, root / 'output', 'fixture.toml', 'train', 17)
            self.assertEqual((root / 'output/training/state.pt').read_bytes(), b'checkpoint fixture')

    def test_training_and_failed_worker_return_archives_without_capabilities(self):
        for mode, passed in [('train', True), ('overfit', True), ('train', False)]:
            with self.subTest(mode=mode, passed=passed), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                output = root / 'trace-prompt-fixture'
                uploaded = []
                class Reply(io.BytesIO):
                    status = 200
                class Opener:
                    def open(self, request, timeout):
                        uploaded.append(request.data)
                        return Reply()
                def bounded(command, *, timeout_seconds, log_path):
                    self.assertEqual(timeout_seconds, 7200)
                    self.assertEqual(command[command.index('--mode') + 1], mode)
                    private = Path(command[-1])
                    self.assertEqual(private.stat().st_mode & 0o777, 0o600)
                    self.assertNotIn('result_url', json.loads(private.read_text()))
                    self.assertEqual(json.loads(private.read_text())['student_runtime'], 'ppu')
                    log_path.write_text('fixture worker\n')
                    if passed:
                        (output / 'training').mkdir()
                        (output / 'training/training-report.json').write_text(
                            json.dumps({'training': {'complete': True}}))
                    return {'returncode': 0 if passed else 1, 'timed_out': False}
                secrets = {key: 'PRIVATE_CAPABILITY' for key in
                           ('uv_url', 'asset_urls', 'retail_urls', 'training_inputs', 'result_url')}
                secrets['student_runtime'] = 'ppu'
                secrets['result_url'] = 'https://example.invalid/PRIVATE_CAPABILITY'
                with patch.object(self.module, 'ROOT', root), \
                        patch.object(self.module, 'run_bounded', bounded), \
                        patch.object(self.module.urllib.request, 'build_opener', return_value=Opener()):
                    code = self.module.run_training(output, secrets, 'fixture.toml', mode, 17, 7200)
                self.assertEqual(code, 0 if passed else 1)
                with tarfile.open(fileobj=io.BytesIO(uploaded[0])) as archive:
                    for member in archive.getmembers():
                        self.assertNotIn(b'PRIVATE_CAPABILITY', archive.extractfile(member).read())
                self.assertEqual(list((root / 'work').iterdir()), [])
