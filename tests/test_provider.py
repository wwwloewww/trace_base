import io
import json
import tempfile
import unittest
from http.client import RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError

from trace_base.cli import load_config
from trace_base.providers import Bailian as UnlimitedBailian, Price, ProviderError
from functools import partial

# Retain coverage of the explicit legacy bounded mode.
Bailian = partial(UnlimitedBailian, unlimited_tokens=False)
from trace_base.storage import Store
from trace_base.call_limits import CallLimits, CallLimitError, active_limit


def reply(**changes):
    data = {'model': 'b', 'usage': {'prompt_tokens': 10, 'completion_tokens': 2},
            'choices': [{'message': {'role': 'assistant', 'content': 'OK'}, 'finish_reason': 'stop'}]}
    data.update(changes)
    return io.BytesIO(json.dumps(data).encode())


class Transport:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def open(self, request, timeout):
        self.calls += 1
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


class ProviderTests(unittest.TestCase):
    def test_pacing_waits_before_uncached_request_only(self):
        self.store.save_stage('api:pacing:b', {'delay_seconds': 30})
        waits = []
        transport = Transport([reply()])
        client = Bailian('https://example.invalid/v1', 'fake', 'b', self.price,
                         self.store, 'smoke', opener=transport, sleep=waits.append)
        messages = [{'role': 'user', 'content': 'hello'}]
        client.complete('paced', messages)
        client.complete('paced', messages)
        self.assertEqual(waits, [30])
        self.assertEqual(transport.calls, 1)

    def test_current_policy_ignores_all_local_token_caps_and_records_usage(self):
        from trace_base.providers import Unpriced
        payloads = []
        class Capture:
            def open(inner, request, timeout):
                payloads.append(json.loads(request.data))
                return reply(usage={'prompt_tokens': 9000000, 'completion_tokens': 9000000})
        client = UnlimitedBailian('https://example.invalid/v1', 'fake', 'b',
            Unpriced('user authorization fixture'), self.store, 'smoke', opener=Capture())
        client.complete('all-unlimited', [{'role': 'user', 'content': 'x' * 70000}],
                        max_tokens=1, input_token_limit=1)
        self.assertNotIn('max_tokens', payloads[0])
        self.assertNotIn('thinking_budget', payloads[0])
        self.assertIsNone(client.default_input_token_limit)
        usage = self.store.usage()
        self.assertEqual(usage['charged_or_reserved']['output_tokens'], 9000000)
        self.assertEqual(usage['overruns'], 0)

    def test_xhigh_payload_and_unlimited_input(self):
        captured = []
        class Capture:
            def open(inner, request, timeout):
                captured.append(json.loads(request.data))
                return reply(model='qwen4-max')
        client = Bailian('https://example.invalid/v1', 'fake', 'qwen4-max', self.price,
            self.store, 'smoke', opener=Capture(), enable_thinking=True,
            reasoning_effort='xhigh', default_input_token_limit=None, model_output_limit=262144)
        client.complete('xhigh', [{'role':'user','content':'x'*65001}], max_tokens=None)
        self.assertEqual(captured[0]['reasoning_effort'], 'xhigh')
        self.assertTrue(captured[0]['enable_thinking'])
        self.assertNotIn('max_tokens', captured[0])
        self.assertNotIn('thinking_budget', captured[0])

    def test_rate_limit_cooldown_honors_server_delay_and_bounded_retries(self):
        errors = [HTTPError('https://example.invalid', 429, 'limited',
                            {'Retry-After': '45'}, io.BytesIO(b'{}')) for _ in range(3)]
        client, transport = self.client(errors)
        sleeps = []
        client.sleep = sleeps.append
        with self.assertRaisesRegex(ProviderError, 'HTTP_429'):
            client.complete('limited', [])
        self.assertEqual(sleeps, [45, 60])
        self.assertEqual(transport.calls, 3)
        self.assertEqual(self.store.stage('api:limited:0:receipt')['retry_after_seconds'], 45)
        self.assertEqual(self.store.usage()['pending_reservations'], 3)

    def test_http_error_logs_category_without_sensitive_body(self):
        body = json.dumps({'error': {'code': 'DataInspectionFailed', 'message': 'SECRET_FIXTURE'}}).encode()
        client, transport = self.client([HTTPError('https://example.invalid', 400, 'bad', {}, io.BytesIO(body))])
        with self.assertRaises(ProviderError):
            client.complete('http-error', [])
        receipt = self.store.stage('api:http-error:0:receipt')
        self.assertEqual(receipt['service_error_code'], 'DataInspectionFailed')
        self.assertNotIn('SECRET_FIXTURE', json.dumps(receipt))
        self.assertEqual(transport.calls, 1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(Path(self.temp.name) / 'ledger.sqlite', load_config('configs/pilot.toml'), False)
        self.addCleanup(self.store.db.close)
        self.price = Price(20, 80, 'unit-test-fixture-not-a-real-price', True)

    def client(self, responses):
        transport = Transport(responses)
        client = Bailian('https://example.invalid/v1', 'fake-test-key', 'b', self.price,
                         self.store, 'smoke', opener=transport, sleep=lambda _: None)
        return client, transport

    def test_thinking_unbounded_request_omits_token_caps_and_accounts_usage(self):
        transport = Transport([reply()])
        original_open = transport.open
        payloads = []
        def capture(request, timeout):
            payloads.append(json.loads(request.data))
            return original_open(request, timeout)
        transport.open = capture
        client = Bailian('https://example.invalid/v1', 'fake', 'b', self.price,
            self.store, 'candidates', opener=transport, enable_thinking=True,
            default_input_token_limit=None, model_output_limit=1048576)
        client.complete('thinking', [{'role':'user','content':'x' * 70000}], max_tokens=None)
        self.assertTrue(payloads[0]['enable_thinking'])
        self.assertNotIn('max_tokens',payloads[0])
        self.assertNotIn('thinking_budget',payloads[0])
        self.assertEqual(self.store.usage()['charged_or_reserved']['input_tokens'],10)

    def test_unknown_attempt_remains_reserved_and_success_cached(self):
        client, transport = self.client([RemoteDisconnected(), reply()])
        messages = [{'role': 'user', 'content': 'OK'}]
        result = client.complete('r', messages, input_token_limit=2048, max_tokens=20)
        self.assertEqual(result, client.complete('r', messages, input_token_limit=2048, max_tokens=20))
        self.assertEqual(transport.calls, 2)
        usage = self.store.usage()
        self.assertEqual(usage['pending_reservations'], 1)
        self.assertEqual(usage['charged_or_reserved']['input_tokens'], 2058)
        with self.assertRaisesRegex(ValueError, 'reused'):
            client.complete('r', [{'role': 'user', 'content': 'different'}], input_token_limit=2048, max_tokens=20)

    def test_retries_are_bounded_and_restart_does_not_replay(self):
        client, transport = self.client([RemoteDisconnected()] * 3)
        with self.assertRaises(ProviderError):
            client.complete('r', [], input_token_limit=2048, max_tokens=20)
        self.assertEqual(transport.calls, 3)
        with self.assertRaisesRegex(ProviderError, 'already exists'):
            client.complete('r', [], input_token_limit=2048, max_tokens=20)
        self.assertEqual(transport.calls, 3)

    def test_missing_usage_retains_reservation(self):
        client, _ = self.client([reply(usage={})])
        with self.assertRaises(ProviderError):
            client.complete('r', [])
        self.assertEqual(self.store.usage()['pending_reservations'], 1)

    def test_episode_limits_count_retries_and_are_shared_between_roles(self):
        client, transport = self.client([RemoteDisconnected(), reply(), reply()])
        limits = CallLimits(2, 3, 1200)
        limits.bind(client, 'agent').complete('a', [])
        limits.bind(client, 'user').complete('u', [])
        with self.assertRaises(CallLimitError):
            limits.bind(client, 'user').complete('blocked', [])
        self.assertEqual(transport.calls, 3)
        self.assertEqual(limits.attempts, {'agent': 2, 'user': 1})
        self.assertEqual(self.store.usage()['charged_or_reserved']['api_calls'], 3)
        self.assertIsNone(active_limit.get())

    def test_deadline_prevents_retry_sleep_and_caps_transport_timeout(self):
        now = [0.0]
        limits = CallLimits(40, 80, 1, clock=lambda: now[0])
        client, transport = self.client([RemoteDisconnected()])
        observed_timeouts, sleeps = [], []
        original = transport.open
        def open_request(request, timeout):
            observed_timeouts.append(timeout)
            return original(request, timeout)
        transport.open = open_request
        client.sleep = sleeps.append
        with self.assertRaisesRegex(CallLimitError, 'deadline_before_retry'):
            limits.bind(client, 'agent').complete('r', [])
        self.assertEqual(observed_timeouts, [1.0])
        self.assertEqual(sleeps, [])
        self.assertEqual(transport.calls, 1)
        self.assertEqual(self.store.usage()['pending_reservations'], 1)

    def test_expired_episode_never_reserves_or_sends(self):
        now = [0.0]
        limits = CallLimits(40, 80, 1, clock=lambda: now[0])
        now[0] = 2.0
        client, transport = self.client([])
        with self.assertRaisesRegex(CallLimitError, 'deadline'):
            limits.bind(client, 'agent').complete('r', [])
        self.assertEqual(transport.calls, 0)
        self.assertEqual(self.store.usage()['pending_reservations'], 0)

    def test_unverified_price_and_oversize_input_rejected_before_network(self):
        with self.assertRaises(ValueError):
            Price(20, 80, 'estimate', False)
        client, transport = self.client([])
        with self.assertRaisesRegex(ProviderError, 'admission'):
            client.complete('r', [{'role': 'user', 'content': 'x' * 25000}])
        self.assertEqual(transport.calls, 0)

    def test_execution_limit_can_expand_without_changing_teacher_default(self):
        messages = [{'role': 'user', 'content': 'x' * 28000}]
        default, unused = self.client([])
        with self.assertRaisesRegex(ProviderError, 'admission'):
            default.complete('default', messages)
        transport = Transport([reply()])
        execution = Bailian('https://example.invalid/v1', 'fake', 'b', self.price,
            self.store, 'smoke', opener=transport, default_input_token_limit=64000)
        execution.complete('expanded', messages)
        self.assertEqual(unused.calls, 0)
        self.assertEqual(transport.calls, 1)
        with self.assertRaisesRegex(ValueError, 'different payload'):
            execution.complete('expanded', messages, input_token_limit=60000)
