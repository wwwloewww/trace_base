import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from trace_base.prompt_transport import download_prompt_artifact


class PromptTransportTests(unittest.TestCase):
    def setUp(self):
        self.artifact = 'a' * 64
        prompt = b'fixture prompt bytes'
        self.payloads = {'prompt.safetensors': prompt,
            'training-report.json': json.dumps({'artifact_identity': self.artifact,
                'prompt_sha256': hashlib.sha256(prompt).hexdigest()}).encode()}
        self.descriptor = {'artifact_id': self.artifact, 'files': {name: {
            'url': 'https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/'
                   f'visual-intelligence/example-namespace/trace-base/trained-prompts/{self.artifact}/{name}?signed',
            'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data)}
            for name, data in self.payloads.items()}}
        self.calls = []
        owner = self
        class Opener:
            def open(self, url, timeout):
                owner.calls.append(url)
                return io.BytesIO(owner.payloads[url.split('?')[0].rsplit('/', 1)[1]])
        self.opener = Opener()

    def test_downloads_exact_files_without_writing_signed_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = download_prompt_artifact(self.descriptor, directory, self.opener)
            self.assertEqual(len(self.calls), 2)
            for path in paths:
                self.assertEqual(path.read_bytes(), self.payloads[path.name])
                self.assertNotIn(b'?signed', path.read_bytes())

    def test_wrong_destination_is_rejected_before_any_network(self):
        changed = copy.deepcopy(self.descriptor)
        changed['files']['training-report.json']['url'] = 'https://example.invalid/report'
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'OSS object'):
                download_prompt_artifact(changed, directory, self.opener)
        self.assertEqual(self.calls, [])

    def test_corrupt_bytes_are_not_promoted(self):
        self.payloads['prompt.safetensors'] = b'x' * self.descriptor['files']['prompt.safetensors']['size']
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'integrity'):
                download_prompt_artifact(self.descriptor, directory, self.opener)
            self.assertEqual(list(Path(directory).iterdir()), [])
