import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from trace_base.asset_download import download_assets


class Response(io.BytesIO):
    status = 200


class Opener:
    def __init__(self, data):
        self.data, self.calls = data, 0

    def open(self, url, timeout):
        self.calls += 1
        return Response(self.data)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.revision = 'a' * 40
        self.entries = {'config.json': {'sha256': hashlib.sha256(b'abc').hexdigest(), 'size': 3}}
        self.urls = {'config.json': 'https://trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com/'
                     'visual-intelligence/example-namespace/trace-base/models/Qwen3-8B/' + self.revision + '/config.json'}

    def test_verified_resume_and_corrupt_existing_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            opener = Opener(b'abc')
            for _ in range(2):
                download_assets(directory, self.entries, self.urls, self.revision, opener=opener)
            self.assertEqual(opener.calls, 1)
            (Path(directory) / 'config.json').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'existing asset'):
                download_assets(directory, self.entries, self.urls, self.revision, opener=opener)
            self.assertEqual(opener.calls, 1)

    def test_partial_is_not_published_and_destination_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            opener = Opener(b'ab')
            with self.assertRaisesRegex(ValueError, 'downloaded asset'):
                download_assets(directory, self.entries, self.urls, self.revision, opener=opener)
            self.assertFalse((Path(directory) / 'config.json').exists())
            opener.data = b'abc'
            download_assets(directory, self.entries, self.urls, self.revision, opener=opener)
            bad = {'config.json': self.urls['config.json'].replace('/trace-base/', '/other-project/')}
            with self.assertRaisesRegex(ValueError, 'unexpected model asset'):
                download_assets(directory, self.entries, bad, self.revision, opener=opener)
            self.assertEqual(opener.calls, 2)

    def test_retail_and_student_object_namespaces_cannot_be_interchanged(self):
        urls = {n: u.replace('/models/Qwen3-8B/' + self.revision + '/',
                            '/datasets/tau2/' + self.revision + '/retail/') for n, u in self.urls.items()}
        with tempfile.TemporaryDirectory() as directory:
            opener = Opener(b'abc')
            with self.assertRaisesRegex(ValueError, 'unexpected model asset'):
                download_assets(directory, self.entries, urls, self.revision, opener=opener)
            self.assertEqual(opener.calls, 0)
            download_assets(directory, self.entries, urls, self.revision, opener=opener, asset_kind='retail')
            self.assertEqual(opener.calls, 1)
