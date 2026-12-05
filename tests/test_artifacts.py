import io
import tempfile
import tarfile
import unittest
from pathlib import Path

from trace_base.artifacts import pack_outputs, verify_archive


class ArtifactTests(unittest.TestCase):
    def test_deterministic_archive_and_readback_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'run'
            source.mkdir()
            (source / 'report.json').write_text('{"fixture":true}')
            (source / 'microbatch-profile.json').write_text('{"selected":2,"records":[]}')
            (source / 'state.pt.pending').write_bytes(b'incomplete')
            first = pack_outputs(source, root / 'a.tgz')
            second = pack_outputs(source, root / 'b.tgz')
            self.assertEqual(first, second)
            self.assertEqual(verify_archive(root / 'a.tgz')['files'], first['files'])
            self.assertIn('microbatch-profile.json', first['files'])
            self.assertFalse(first['contains_training_state'])
            self.assertEqual(first['skipped_transient_files'], ['state.pt.pending'])
            with self.assertRaises(FileExistsError):
                pack_outputs(source, root / 'a.tgz')

    def test_reject_unexpected_files_links_and_archive_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'run'
            source.mkdir()
            (source / '.env').write_text('fixture-not-secret')
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                pack_outputs(source, root / 'a.tgz')
            (source / '.env').unlink()
            (source / 'report.json').symlink_to(root / 'outside')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                pack_outputs(source, root / 'a.tgz')
            with tarfile.open(root / 'escape.tgz', 'w:gz') as archive:
                for name in ('../report.json', 'manifest.json'):
                    info = tarfile.TarInfo(name)
                    info.size = 2
                    archive.addfile(info, io.BytesIO(b'{}'))
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                verify_archive(root / 'escape.tgz')
