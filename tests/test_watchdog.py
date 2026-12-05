import sys
import tempfile
import time
import unittest
from pathlib import Path

from trace_base.watchdog import run_bounded


class WatchdogTests(unittest.TestCase):
    def test_exit_code_and_log_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'worker.log'
            result = run_bounded([sys.executable, '-c', 'print("fixture"); raise SystemExit(3)'],
                                 timeout_seconds=5, log_path=log)
            self.assertEqual(result['returncode'], 3)
            self.assertFalse(result['timed_out'])
            self.assertEqual(log.read_text().strip(), 'fixture')
            with self.assertRaises(FileExistsError):
                run_bounded([sys.executable, '-c', 'pass'], timeout_seconds=5, log_path=log)

    def test_timeout_kills_descendant_before_delayed_side_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'should-not-exist'
            ready = Path(directory) / 'ready'
            child = f'import time; from pathlib import Path; Path({str(ready)!r}).touch(); time.sleep(1); Path({str(marker)!r}).touch()'
            parent = f'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c",{child!r}]); time.sleep(30)'
            result = run_bounded([sys.executable, '-c', parent], timeout_seconds=.5,
                                 log_path=Path(directory) / 'worker.log')
            self.assertTrue(ready.exists(), 'fixture descendant must have started')
            self.assertTrue(result['timed_out'])
            self.assertLess(result['returncode'], 0)
            time.sleep(1)
            self.assertFalse(marker.exists())
