import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from trace_base.asset_staging import stage_files


class MemoryBucket:
    def __init__(self):
        self.objects, self.uploads, self.reads = {}, [], []

    def object_exists(self, key):
        return key in self.objects

    def put_object_from_file(self, key, path):
        self.uploads.append(key)
        self.objects[key] = Path(path).read_bytes()

    def get_object(self, key):
        self.reads.append(key)
        return io.BytesIO(self.objects[key])


class StagingTests(unittest.TestCase):
    prefix = 'visual-intelligence/example-namespace/trace-base/models/fixture/revision/'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.entries = {}
        for name, data in [('first.bin', b'one'), ('second.bin', b'two')]:
            (self.root / name).write_bytes(data)
            self.entries[name] = {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        self.bucket = MemoryBucket()

    def test_resume_reads_every_remote_byte_without_duplicate_upload(self):
        first = stage_files(self.bucket, self.root, self.entries, self.prefix)
        self.assertEqual(first, stage_files(self.bucket, self.root, self.entries, self.prefix))
        self.assertEqual(len(self.bucket.uploads), 2)
        self.assertEqual(len(self.bucket.reads), 4)
        self.bucket.objects[self.prefix + 'first.bin'] = b'bad'
        with self.assertRaisesRegex(ValueError, 'remote asset readback mismatch'):
            stage_files(self.bucket, self.root, self.entries, self.prefix)
        self.assertEqual(len(self.bucket.uploads), 2)
        self.assertEqual(self.bucket.objects[self.prefix + 'first.bin'], b'bad')

    def test_local_corruption_fails_before_any_upload(self):
        (self.root / 'second.bin').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'local asset hash mismatch'):
            stage_files(self.bucket, self.root, self.entries, self.prefix)
        self.assertEqual(self.bucket.uploads, [])

    def test_upload_transport_still_requires_remote_readback(self):
        calls = []
        def upload(key, path):
            calls.append(key)
            self.bucket.objects[key] = path.read_bytes()
        stage_files(self.bucket, self.root, self.entries, self.prefix, upload=upload)
        stage_files(self.bucket, self.root, self.entries, self.prefix, upload=upload)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.bucket.reads), 4)
        self.bucket.objects.clear()
        def bad_upload(key, path):
            self.bucket.objects[key] = b'bad'
        with self.assertRaisesRegex(ValueError, 'remote asset readback mismatch'):
            stage_files(self.bucket, self.root, self.entries, self.prefix, upload=bad_upload)

    def test_network_retry_restarts_digest_and_closes_partial_stream(self):
        original = self.bucket.get_object
        streams = []
        class Broken(io.BytesIO):
            def read(self, size=-1):
                if self.tell():
                    raise TimeoutError('transient')
                return super().read(1)
        def get(key):
            if not streams:
                stream = Broken(self.bucket.objects[key])
                streams.append(stream)
                return stream
            return original(key)
        self.bucket.get_object = get
        result = stage_files(self.bucket, self.root, self.entries, self.prefix,
                             read_attempts=3, retry_errors=(TimeoutError,))
        self.assertTrue(streams[0].closed)
        self.assertEqual(len(result), 2)
        calls = []
        def always_timeout(key):
            calls.append(key)
            raise TimeoutError('transient')
        self.bucket.get_object = always_timeout
        with self.assertRaises(TimeoutError):
            stage_files(self.bucket, self.root, self.entries, self.prefix,
                        read_attempts=3, retry_errors=(TimeoutError,))
        self.assertEqual(len(calls), 3)
