import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class BootstrapTests(unittest.TestCase):
    def test_capacity_mode_does_not_install_benchmark(self):
        source = Path('scripts/prepare_aispace_environment.sh')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            entry = root / 'scripts/prepare_aispace_environment.sh'
            entry.write_text(source.read_text())
            uv = root / 'uv'
            uv.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo "uv 0.13.7"; exit 0; fi\nprintf "%s\\n" "$@"\nexit 23\n')
            uv.chmod(0o700)
            platform = root / 'platform-python'
            platform.write_text('#!/bin/sh\necho "{}"\n')
            platform.chmod(0o700)
            for args, benchmark in (([], True), (['--training-only'], False)):
                result = subprocess.run(['bash', str(entry), *args], text=True, capture_output=True,
                    env={**os.environ, 'TRACE_UV_BIN': str(uv), 'TRACE_PLATFORM_PYTHON': str(platform)})
                self.assertEqual(result.returncode, 23)
                self.assertEqual('benchmark' in result.stdout.splitlines(), benchmark)
                self.assertIn('training', result.stdout.splitlines())
                self.assertIn('--frozen', result.stdout.splitlines())

    def test_official_build_suffix_reaches_platform_probe_but_other_versions_do_not(self):
        source = Path(__file__).resolve().parents[1] / 'scripts/prepare_aispace_environment.sh'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            entry = root / 'scripts/prepare_aispace_environment.sh'
            entry.write_text(source.read_text())
            uv = root / 'uv'
            uv.write_text('#!/bin/sh\nprintf "%s\\n" "$FIXTURE_UV_VERSION"\n')
            uv.chmod(0o700)
            platform = root / 'platform-python'
            platform.write_text('#!/bin/sh\necho reached-platform-probe >&2\nexit 23\n')
            platform.chmod(0o700)
            for version, accepted in (
                ('uv 0.13.7', True),
                ('uv 0.13.7 (316c827e0 2026-11-03 x86_64-unknown-linux-gnu)', True),
                ('uv 0.13.70', False), ('uv 0.13.6 (build)', False),
                ('uv 0.13.7-dev', False)):
                with self.subTest(version=version):
                    result = subprocess.run(['bash', str(entry)], text=True, capture_output=True,
                        env={**os.environ, 'TRACE_UV_BIN': str(uv),
                             'TRACE_PLATFORM_PYTHON': str(platform), 'FIXTURE_UV_VERSION': version})
                    self.assertEqual(result.returncode, 23 if accepted else 1)
                    self.assertEqual('reached-platform-probe' in result.stderr, accepted)
