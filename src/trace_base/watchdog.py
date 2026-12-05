"""POSIX process-group deadline for a local worker, independent of CUDA calls.

This bounds worker execution, not platform allocation lifetime or billing.
The scheduler must reserve allocation time separately and reconcile job state.
"""
import os
import signal
import subprocess
import time


def run_bounded(command, *, timeout_seconds, log_path):
    if not command or timeout_seconds <= 0:
        raise ValueError('command and positive timeout required')
    if os.name != 'posix':
        raise ValueError('process-group watchdog requires POSIX')
    started = time.monotonic()
    process = None
    timed_out = False
    with open(log_path, 'xb') as log:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            if process is not None:
                # Kill descendants even when the worker parent exited normally.
                # Workers must not escape this group by daemonizing/setsid.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError('worker did not terminate; reconcile platform job immediately') from exc
    return {'returncode': process.returncode, 'timed_out': timed_out,
            'worker_wall_seconds': time.monotonic() - started,
            'timeout_seconds': timeout_seconds,
            'scope': 'worker_process_group_not_platform_allocation_or_billing'}
