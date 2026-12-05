"""Per-episode attempt admission shared by executor and simulator transports."""
import time
import signal
import threading
from contextlib import contextmanager
from contextvars import ContextVar


active_limit = ContextVar('trace_episode_call_limit', default=None)


@contextmanager
def request_deadline(seconds):
    """Hard wall deadline for synchronous HTTP on Linux/macOS worker main threads.

    Do not replace an application's existing timer. Episode concurrency uses
    separate processes, consistent with the native evaluator's patch isolation.
    """
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, 'setitimer'):
        raise RuntimeError('HTTP deadline requires a POSIX worker main thread')
    if seconds <= 0 or signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError('HTTP deadline requires positive time and an unused alarm')
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise TimeoutError('HTTP wall deadline exceeded')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class CallLimitError(RuntimeError):
    pass


class CallLimits:
    def __init__(self, max_agent, max_total, seconds, clock=time.monotonic):
        if max_agent <= 0 or max_total <= 0 or seconds <= 0:
            raise ValueError('episode limits must be positive')
        self.max_agent, self.max_total = max_agent, max_total
        self.clock, self.deadline = clock, clock() + seconds
        self.attempts = {'agent': 0, 'user': 0}

    def remaining(self):
        seconds = self.deadline - self.clock()
        if seconds <= 0:
            raise CallLimitError('episode_deadline')
        return seconds

    def check(self, role):
        self.remaining()
        if role not in self.attempts:
            raise ValueError('invalid episode role')
        if sum(self.attempts.values()) >= self.max_total:
            raise CallLimitError('episode_total_attempt_limit')
        if role == 'agent' and self.attempts[role] >= self.max_agent:
            raise CallLimitError('episode_agent_attempt_limit')

    def admit(self, role):
        self.check(role)
        self.attempts[role] += 1

    def bind(self, provider, role):
        return LimitedProvider(provider, self, role)


class LimitedProvider:
    def __init__(self, provider, limits, role):
        self.provider, self.limits, self.role = provider, limits, role
        self.model, self.mock = provider.model, getattr(provider, 'mock', True)
        if not self.mock and not getattr(provider, 'supports_attempt_limits', False):
            raise ValueError('real provider lacks per-attempt admission')

    def complete(self, *args, **kwargs):
        token = active_limit.set((self.limits, self.role))
        try:
            if self.mock:
                self.limits.admit(self.role)
            return self.provider.complete(*args, **kwargs)
        finally:
            active_limit.reset(token)
