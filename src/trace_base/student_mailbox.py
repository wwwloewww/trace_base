"""Exact-object signed OSS transport for student RPC; no API keys or OSS master keys."""
import json
import re
import time
import subprocess
import tempfile
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from .call_limits import request_deadline
from .oss_transport import archive_put_request
from .providers import NoRedirect, ProviderError

MAX_BYTES = 2 * 1024 * 1024


class CLIStudentMailbox:
    """Mac coordinator transport using its existing OSS CLI configuration."""
    def __init__(self, run_id, *, ready=False, reusable=False, executable='/usr/local/bin/ossutil'):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', run_id):
            raise ValueError('invalid mailbox run ID')
        self.root = 'oss://trace-example-bucket/visual-intelligence/example-namespace/trace-base/student-rpc/' + run_id + '/'
        self.ready, self.executable = ready, executable
        self.reusable = reusable

    def _object(self, sequence, direction):
        if type(sequence) is not int or not 0 <= sequence <= (9600 if self.reusable else 40):
            raise ValueError('invalid mailbox sequence')
        return self.root + ('ready.json' if self.ready else
                            f'{direction}/current.json' if self.reusable else f'{direction}/{sequence:03d}.json')

    def _copy(self, source, destination, timeout):
        try:
            return subprocess.run([self.executable, 'cp', source, destination] + (['-f'] if self.reusable else []),
                stdin=subprocess.DEVNULL, capture_output=True, timeout=max(.001, min(timeout, 30)))
        except (OSError, subprocess.TimeoutExpired):
            raise ProviderError('student_cli_transport_unavailable') from None

    def publish(self, sequence, value, timeout):
        if self.ready:
            raise ValueError('controller cannot publish readiness')
        payload = json.dumps(value, ensure_ascii=False).encode()
        if len(payload) > MAX_BYTES:
            raise ProviderError('student_mailbox_payload_too_large')
        with tempfile.TemporaryDirectory(prefix='trace-student-') as directory:
            path = Path(directory) / 'request.json'
            path.write_bytes(payload)
            path.chmod(0o600)
            result = self._copy(str(path), self._object(sequence, 'request'), timeout)
        if result.returncode:
            raise ProviderError('student_cli_put_unconfirmed')

    def receive(self, sequence, timeout):
        deadline=time.monotonic()+timeout
        for attempt in range(3):
            try:
                return self._receive_once(sequence,max(.001,deadline-time.monotonic()))
            except ProviderError:
                remaining=deadline-time.monotonic()
                if attempt==2 or remaining<=2:raise
                time.sleep(min(2,remaining))

    def _receive_once(self, sequence, timeout):
        with tempfile.TemporaryDirectory(prefix='trace-student-') as directory:
            path = Path(directory) / 'response.json'
            result = self._copy(self._object(sequence, 'response'), str(path), timeout)
            if result.returncode:
                if b'NoSuchKey' in result.stdout + result.stderr:
                    return None
                raise ProviderError('student_cli_read_failed')
            if path.stat().st_size > MAX_BYTES:
                raise ProviderError('student_mailbox_payload_too_large')
            try:
                value = json.loads(path.read_bytes())
                return None if self.reusable and value.get('sequence', -1) < sequence else value
            except (ValueError, OSError):
                raise ProviderError('student_cli_invalid_response') from None


def readiness_mailbox(run_id, url, *, worker=False):
    """Use the same bounded transport for a separate, immutable ready object."""
    parsed = urllib.parse.urlsplit(url)
    path = f'/visual-intelligence/example-namespace/trace-base/student-rpc/{run_id}/ready.json'
    if (not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', run_id)
            or parsed.scheme != 'https'
            or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
            or urllib.parse.unquote(parsed.path) != path or parsed.fragment):
        raise ValueError('unexpected student readiness object')
    # A single, validated capability; no broad prefix access.
    mailbox = object.__new__(SignedStudentMailbox)
    mailbox.worker = worker
    mailbox.reusable = False
    mailbox.urls = {'response_put' if worker else 'response_get': [url]}
    mailbox.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    return mailbox


class SignedStudentMailbox:
    def __init__(self, run_id, capabilities, *, worker=False, opener=None, reusable=False):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', run_id):
            raise ValueError('invalid mailbox run ID')
        expected = ('request_get', 'response_put') if worker else ('request_put', 'response_get')
        if set(capabilities) != set(expected):
            raise ValueError('unexpected mailbox capabilities')
        lengths = {len(v) for v in capabilities.values() if isinstance(v, list)}
        if len(lengths) != 1 or not 1 <= next(iter(lengths)) <= 41:
            raise ValueError('bounded paired mailbox URLs required')
        if reusable and lengths != {1}:
            raise ValueError('reusable mailbox requires one exact object per direction')
        for name in expected:
            if not isinstance(capabilities[name], list):
                raise ValueError('mailbox URLs must be a list')
            direction = name.split('_')[0]
            for index, url in enumerate(capabilities[name]):
                parsed = urllib.parse.urlsplit(url)
                leaf = 'current.json' if reusable else f'{index:03d}.json'
                path = f'/visual-intelligence/example-namespace/trace-base/student-rpc/{run_id}/{direction}/{leaf}'
                if (parsed.scheme != 'https' or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
                        or urllib.parse.unquote(parsed.path) != path or parsed.fragment):
                    raise ValueError('unexpected mailbox object destination')
        self.urls, self.worker = capabilities, worker
        self.reusable = reusable
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def publish(self, sequence, value, timeout):
        name = 'response_put' if self.worker else 'request_put'
        payload = json.dumps(value, ensure_ascii=False).encode()
        if len(payload) > MAX_BYTES:
            raise ProviderError('student_mailbox_payload_too_large')
        try:
            with request_deadline(timeout):
                with self.opener.open(archive_put_request(self.urls[name][0 if self.reusable else sequence], payload),
                                      timeout=min(timeout, 30)) as response:
                    if response.status != 200:
                        raise ProviderError('student_mailbox_put_failed')
        except (OSError, urllib.error.URLError):
            raise ProviderError('student_mailbox_put_unconfirmed') from None

    def receive(self, sequence, timeout):
        deadline = time.monotonic() + timeout
        for attempt in range(3):
            try:
                return self._receive_once(sequence, max(0.001, deadline - time.monotonic()))
            except ProviderError:
                remaining = deadline - time.monotonic()
                if attempt == 2 or remaining <= 2:
                    raise
                time.sleep(min(2, remaining))

    def _receive_once(self, sequence, timeout):
        name = 'request_get' if self.worker else 'response_get'
        try:
            with request_deadline(timeout):
                with self.opener.open(self.urls[name][0 if self.reusable else sequence], timeout=min(timeout, 30)) as response:
                    payload = response.read(MAX_BYTES + 1)
            if len(payload) > MAX_BYTES:
                raise ProviderError('student_mailbox_payload_too_large')
            value = json.loads(payload)
            return None if self.reusable and value.get('sequence', -1) < sequence else value
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise ProviderError('student_mailbox_read_failed') from None
        except (OSError, urllib.error.URLError, ValueError):
            raise ProviderError('student_mailbox_read_invalid_or_unavailable') from None
