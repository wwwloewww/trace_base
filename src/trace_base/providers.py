"""Direct Bailian transport with bounded retries, accounting and request identity.

One shared project ledger must be supplied to all real roles and experiment runs.
No global proxy settings are modified. No environment action is executed here.
"""
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import RemoteDisconnected, IncompleteRead
from urllib.parse import urlsplit

from .storage import digest
from .call_limits import active_limit, request_deadline


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class Price:
    # CNY per million tokens equals micro-CNY per token. Upper-bound tariff,
    # no cache discounts; source must identify the checked workspace price.
    input_micros_per_token: int
    output_micros_per_token: int
    source: str
    verified: bool

    def __post_init__(self):
        if type(self.input_micros_per_token) is not int or type(self.output_micros_per_token) is not int:
            raise ValueError('integer conservative tariff required')
        if self.input_micros_per_token < 0 or self.output_micros_per_token < 0 or not self.source or not self.verified:
            raise ValueError('verified price required before paid calls')

    def cost(self, input_tokens, output_tokens):
        return input_tokens * self.input_micros_per_token + output_tokens * self.output_micros_per_token


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class Unpriced:
    """Explicit user waiver of monetary accounting, never a zero-price tariff."""
    source: str
    accounting_status: str = 'unpriced_user_authorized'

    def __post_init__(self):
        if not self.source or self.accounting_status != 'unpriced_user_authorized':
            raise ValueError('explicit unpriced authorization required')

    def cost(self, input_tokens, output_tokens):
        # Numeric ledger placeholder only; usage() hides monetary totals when
        # this policy is present. Call/token accounting remains authoritative.
        return 0


class Bailian:
    mock = False
    supports_attempt_limits = True
    def __init__(self, base_url, key, model, price, ledger, phase, *, timeout=120,
                 max_retries=2, opener=None, sleep=time.sleep, default_input_token_limit=24000,
                 enable_thinking=False, model_output_limit=None, reasoning_effort=None,
                 unlimited_tokens=True):
        url = urlsplit(base_url)
        if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('invalid endpoint')
        if not key or not model or not 0 <= max_retries <= 2:
            raise ValueError('invalid provider configuration')
        if default_input_token_limit is not None and (type(default_input_token_limit) is not int or not 1 <= default_input_token_limit <= 64000):
            raise ValueError('invalid default input admission limit')
        if type(enable_thinking) is not bool:
            raise ValueError('invalid thinking mode')
        if model_output_limit is not None and (type(model_output_limit) is not int or model_output_limit <= 0):
            raise ValueError('invalid model output capacity')
        if reasoning_effort is not None and (reasoning_effort not in {"low", "high", "xhigh", "max"} or not enable_thinking):
            raise ValueError("invalid reasoning effort")
        self.reasoning_effort = reasoning_effort
        self.enable_thinking, self.model_output_limit = enable_thinking, model_output_limit
        self.unlimited_tokens = unlimited_tokens
        self.default_input_token_limit = None if unlimited_tokens else default_input_token_limit
        self.base_url, self.key, self.model = base_url.rstrip('/'), key, model
        self.price, self.ledger, self.phase = price, ledger, phase
        if unlimited_tokens:
            ledger.save_stage('budget:api_tokens_unlimited:v1', {'all_phases': True})
        if isinstance(price, Unpriced):
            ledger.save_stage('accounting:unpriced_authorization', vars(price))
        self.timeout, self.max_retries, self.sleep = timeout, max_retries, sleep
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)

    def complete(self, request_id, messages, tools=None, *, temperature=0.2,
                 max_tokens=2048, input_token_limit=None, response_format=None):
        if self.unlimited_tokens:
            max_tokens, input_token_limit = None, None
        input_token_limit = self.default_input_token_limit if input_token_limit is None else input_token_limit
        if (not request_id or (max_tokens is not None and max_tokens <= 0)
                or (max_tokens is None and self.model_output_limit is None and not self.unlimited_tokens)
                or (input_token_limit is not None and not 1 <= input_token_limit <= 64000)):
            raise ValueError('invalid request limits')
        payload = {'model': self.model, 'messages': messages, 'temperature': temperature,
                   'enable_thinking': self.enable_thinking}
        if self.reasoning_effort is not None:
            payload['reasoning_effort'] = self.reasoning_effort
        if max_tokens is not None:
            payload['max_tokens'] = max_tokens
        if response_format is not None:
            if response_format != {'type': 'json_object'}:
                raise ValueError('unsupported response format')
            payload['response_format'] = dict(response_format)
        if tools:
            payload['tools'] = tools
        fingerprint = digest({'payload': payload, 'base_url': self.base_url, 'price': vars(self.price),
                              'phase': self.phase, 'input_token_limit': input_token_limit})
        key = 'api:' + request_id
        cached = self.ledger.stage(key)
        if cached:
            if cached['fingerprint'] != fingerprint:
                raise ValueError('request ID reused for different payload')
            return cached['response']
        pacing = self.ledger.stage('api:pacing:' + self.model)
        if pacing is not None:
            delay = pacing.get('delay_seconds')
            if type(delay) not in (int, float) or not 0 <= delay <= 60:
                raise ValueError('invalid API pacing delay')
            scope = active_limit.get()
            if scope and delay >= scope[0].remaining():
                from .call_limits import CallLimitError
                raise CallLimitError('episode_deadline_before_pacing')
            self.sleep(delay)
        # Conservative byte bound for admission; exact provider usage is authoritative.
        # Extra margin covers chat/tool framing absent from serialized payload.
        byte_bound = len(json.dumps(payload, ensure_ascii=False).encode()) + 1024
        if input_token_limit is not None and byte_bound > input_token_limit:
            raise ProviderError('input_admission_exceeded: conservative byte bound; request not sent')
        reserved_input = byte_bound if input_token_limit is None else input_token_limit
        reserved_output = (self.model_output_limit or 0) if max_tokens is None else max_tokens
        identity_key = key + ':identity'
        self.ledger.save_stage(identity_key, {'fingerprint': fingerprint})
        for attempt in range(self.max_retries + 1):
            scope = active_limit.get()
            if scope:
                scope[0].check(scope[1])
            attempt_id = key + ':' + str(attempt)
            # On process restart a pre-existing pending attempt blocks replay.
            try:
                self.ledger.reserve(attempt_id, self.phase, {
                    'api_calls': 1, 'input_tokens': reserved_input, 'output_tokens': reserved_output,
                    'cost_micros_cny': self.price.cost(reserved_input, reserved_output)})
            except ValueError as exc:
                # Budget failures are orchestration errors, not a student's wrong answer.
                raise ProviderError('reservation_rejected: ' + str(exc)) from None
            started = time.monotonic()
            status, retryable, retry_after = 'unknown', False, 0
            service_error_code = None
            try:
                req = urllib.request.Request(self.base_url + '/chat/completions',
                    data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer ' + self.key,
                    'Content-Type': 'application/json'})
                if scope:
                    scope[0].admit(scope[1])
                timeout = min(self.timeout, scope[0].remaining()) if scope else self.timeout
                with request_deadline(timeout):
                    with self.opener.open(req, timeout=timeout) as response:
                        data = json.load(response)
                usage = data.get('usage', {})
                inp, out = usage.get('prompt_tokens'), usage.get('completion_tokens')
                if type(inp) is not int or type(out) is not int or inp < 0 or out < 0:
                    raise ProviderError('missing_or_invalid_usage; reservation retained')
                self.ledger.settle(attempt_id, {'api_calls': 1, 'input_tokens': inp, 'output_tokens': out,
                                              'cost_micros_cny': self.price.cost(inp, out)})
                if len(data.get('choices', [])) != 1 or not isinstance(data['choices'][0].get('message'), dict):
                    raise ProviderError('invalid_response_schema')
                if data.get('model') != self.model or data['choices'][0]['message'].get('role') != 'assistant':
                    raise ProviderError('unexpected_response_model_or_role')
                if data['choices'][0].get('finish_reason') == 'length':
                    raise ProviderError('truncated_output; not an accepted demonstration')
                status = 'ok'
                self.ledger.save_stage(key, {'fingerprint': fingerprint, 'response': data}, identity_key)
                if scope:
                    scope[0].remaining()
                return data
            except urllib.error.HTTPError as exc:
                status = 'HTTP_' + str(exc.code)
                # Persist only recognized categorical codes, never a provider
                # message/body that might echo prompts or credentials.
                try:
                    error_data = json.loads(exc.read(65536))
                    error = error_data.get('error', error_data)
                    code = error.get('code') if isinstance(error, dict) else None
                    if code in {'InvalidParameter', 'InvalidRequest', 'DataInspectionFailed',
                                'AccessDenied', 'Throttling', 'InternalError',
                                'invalid_parameter_error', 'invalid_request_error',
                                'context_length_exceeded', 'insufficient_quota',
                                'rate_limit_exceeded'}:
                        service_error_code = code
                    else:
                        service_error_code = 'unrecognized_or_missing'
                except (ValueError, TypeError, AttributeError, OSError):
                    service_error_code = 'unreadable'
                retryable = exc.code == 429 or 500 <= exc.code < 600
                header = exc.headers.get('Retry-After', '') if exc.headers else ''
                if header.isdigit():
                    retry_after = int(header)
                elif header:
                    try:
                        retry_after = max(0, int((parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()) + 1)
                    except (ValueError, TypeError, OverflowError):
                        retry_after = 0
            except (RemoteDisconnected, IncompleteRead, TimeoutError, urllib.error.URLError):
                status, retryable = 'network_error', True
            except (ProviderError, ValueError, KeyError, TypeError) as exc:
                status = type(exc).__name__
                raise ProviderError('response_validation_or_accounting_failed') from None
            finally:
                self.ledger.save_stage(attempt_id + ':receipt', {
                    'model': self.model, 'status': status, 'elapsed_seconds': time.monotonic() - started,
                    'monetary_accounting': getattr(self.price, 'accounting_status', 'verified_tariff'),
                    'service_error_code': service_error_code,
                    'retry_after_seconds': retry_after if status == 'HTTP_429' else None,
                    'time': datetime.now(timezone.utc).isoformat(), 'attempt': attempt})
            if not retryable or attempt == self.max_retries:
                raise ProviderError(status + '; unconfirmed usage remains reserved')
            # Refuse long server delays rather than violating Retry-After or blocking indefinitely.
            if retry_after > 60:
                raise ProviderError('retry_after_exceeds_local_wait; resume as a new reconciled request')
            # Rate limits need a longer cooldown than transient transport errors.
            backoff = (30, 60) if status == 'HTTP_429' else (2, 8)
            delay = max(backoff[attempt], retry_after)
            if scope:
                scope[0].check(scope[1])
                if delay >= scope[0].remaining():
                    from .call_limits import CallLimitError
                    raise CallLimitError('episode_deadline_before_retry')
            self.sleep(delay)
        raise AssertionError('unreachable')
