import signal
import time
import unittest

from trace_base.call_limits import request_deadline


class HardDeadlineTests(unittest.TestCase):
    def test_interrupts_blocking_operation_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGALRM)
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            with request_deadline(0.03):
                time.sleep(2)
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))

    def test_does_not_replace_existing_timer(self):
        with request_deadline(10):
            with self.assertRaisesRegex(RuntimeError, 'unused alarm'):
                with request_deadline(1):
                    self.fail('nested timer must not enter')
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 1)
