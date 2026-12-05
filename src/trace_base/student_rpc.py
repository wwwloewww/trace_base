"""Bounded student-only mailbox RPC; API credentials never enter request bodies."""
import time

from .call_limits import active_limit, CallLimits, CallLimitError
from .providers import ProviderError
from .storage import digest


def make_request(run_id, sequence, request_id, identity, messages, tools, *, operation='generate'):
    if operation not in {'generate', 'stop'} or (operation == 'stop' and (messages or tools)):
        raise ValueError('invalid student request operation')
    value = {'protocol': 2, 'operation': operation, 'run_id': run_id, 'sequence': sequence,
             'request_id': request_id, 'student_identity': identity,
             'messages': messages, 'tools': tools}
    return {**value, 'fingerprint': digest(value)}


def execute_request(request, student, *, run_id, sequence):
    required = {'protocol', 'operation', 'run_id', 'sequence', 'request_id', 'student_identity',
                'messages', 'tools', 'fingerprint'}
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError('invalid student request envelope')
    value = {k: v for k, v in request.items() if k != 'fingerprint'}
    if (request['protocol'] != 2 or request['run_id'] != run_id
            or type(request['sequence']) is not int or request['sequence'] != sequence
            or digest(value) != request['fingerprint']
            or request['student_identity'] != student.identity):
        raise ValueError('student request identity mismatch')
    if not isinstance(request['messages'], list) or not isinstance(request['tools'], list):
        raise ValueError('student messages and tools must be lists')
    # Native actor is the only component receiving the student-visible inputs.
    if request['operation'] == 'stop' and not request['messages'] and not request['tools']:
        response = {'model': student.model, 'control': 'stopped'}
    elif request['operation'] == 'generate':
        try:
            response = student.complete(request['request_id'], request['messages'], request['tools'])
        except (ProviderError, CallLimitError) as exc:
            safe = str(exc) if str(exc) in {'student_input_admission_exceeded',
                'student_gpu_out_of_memory', 'episode_deadline'} else 'student_infrastructure_error'
            response = {'model': student.model, 'error_kind': 'infrastructure_error', 'error_code': safe}
            if hasattr(exc, 'generation_diagnostics'):
                response['generation_diagnostics'] = exc.generation_diagnostics
        except (ValueError, KeyError, TypeError) as exc:
            known = {'truncated student action', 'missing or malformed reasoning boundary',
                     'multiple or nested reasoning blocks', 'empty action after reasoning',
                     'unsupported native reasoning delimiter tokenization',
                     'empty or unexpected reasoning output', 'partial tool call or mixed speech/tool output',
                     'nonfinite generation logits'}
            response = {'model': student.model, 'error_kind': 'agent_error',
                        'error_code': str(exc) if str(exc) in known else 'unclassified_action_error'}
            if hasattr(exc, 'generation_diagnostics'):
                response['generation_diagnostics'] = exc.generation_diagnostics
    else:
        raise ValueError('invalid student operation')
    return {'protocol': 2, 'run_id': run_id, 'sequence': sequence,
            'request_fingerprint': request['fingerprint'], 'student_identity': student.identity,
            'response': response}


class RemoteStudentActor:
    mock = False
    supports_attempt_limits = True

    def __init__(self, *, run_id, identity, store, publish, receive,
                 max_requests=40, timeout=120, clock=time.monotonic, sleep=time.sleep):
        if not 1 <= max_requests <= 9600 or not 0 < timeout <= 3600:
            raise ValueError('invalid student mailbox limits')
        self.run_id, self.identity, self.store = run_id, identity, store
        self.model = identity['model_id']
        self.publish, self.receive = publish, receive
        self.max_requests, self.timeout = max_requests, timeout
        self.clock, self.sleep, self.sequence = clock, sleep, 0
        self.closed = False

    def complete(self, request_id, messages, tools=None, **ignored_teacher_settings):
        return self._exchange(request_id, messages, tools or [], operation='generate')

    def close(self):
        if self.closed:
            return
        result = self._exchange('__stop__', [], [], operation='stop')
        if result.get('control') != 'stopped':
            raise ProviderError('student_mailbox_stop_not_acknowledged')
        self.closed = True

    def _exchange(self, request_id, messages, tools, *, operation):
        if self.closed or self.sequence >= self.max_requests + (operation == 'stop'):
            raise ProviderError('student_mailbox_request_limit')
        scope = active_limit.get() if operation == 'generate' else None
        if scope:
            scope[0].admit(scope[1])
        sequence = self.sequence
        request = make_request(self.run_id, sequence, request_id, self.identity, messages, tools, operation=operation)
        key = 'student_rpc:' + self.run_id + ':' + str(sequence)
        previous = self.store.stage(key)
        if previous is not None:
            raise ProviderError('student_mailbox_existing_request_requires_reconciliation')
        # Persist before publishing. A lost reply does not authorize replay or
        # a second environment action after restarting the coordinator.
        self.store.save_stage(key, {'fingerprint': request['fingerprint'], 'request_id': request_id})
        self.sequence += 1
        deadline = self.clock() + min(self.timeout, scope[0].remaining() if scope else self.timeout)
        self.publish(sequence, request, max(0, deadline - self.clock()))
        while self.clock() < deadline:
            if scope:
                scope[0].remaining()
            result = self.receive(sequence, max(0, deadline - self.clock()))
            if self.clock() >= deadline:
                raise ProviderError('student_mailbox_timeout_requires_reconciliation')
            if result is not None:
                if (not isinstance(result, dict) or result.get('protocol') != 2
                        or result.get('run_id') != self.run_id or result.get('sequence') != sequence
                        or result.get('request_fingerprint') != request['fingerprint']
                        or result.get('student_identity') != self.identity):
                    raise ProviderError('student_mailbox_response_identity_mismatch')
                response = result.get('response')
                if not isinstance(response, dict) or response.get('model') != self.model:
                    raise ProviderError('student_mailbox_invalid_response')
                self.store.save_stage(key + ':response', result, key)
                if response.get('error_kind') == 'agent_error':
                    raise ValueError('remote_student_action_invalid')
                if response.get('error_kind') == 'infrastructure_error':
                    raise ProviderError('remote_student_infrastructure_error')
                return response
            self.sleep(min(1, max(0, deadline - self.clock())))
        raise ProviderError('student_mailbox_timeout_requires_reconciliation')


def serve_requests(student, mailbox, *, run_id, max_requests=40, seconds=2400,
                   idle_seconds=1200, clock=time.monotonic, sleep=time.sleep, progress=None,
                   generation_seconds=None):
    # Native user simulation can take several minutes before the first GPU
    # request. Keep the worker alive across that latency, with a finite bound.
    if not 1 <= max_requests <= 9600 or not 0 < seconds <= 86400 or not 0 < idle_seconds <= 1200:
        raise ValueError('invalid worker request-loop bounds')
    if generation_seconds is not None and not 0 < generation_seconds <= 3600:
        raise ValueError('invalid generation time bound')
    deadline = clock() + seconds
    for sequence in range(max_requests + 1):
        idle_deadline = min(deadline, clock() + idle_seconds)
        request = None
        while clock() < idle_deadline:
            request = mailbox.receive(sequence, min(30, idle_deadline - clock()))
            if request is not None:
                break
            sleep(min(1, max(0, idle_deadline - clock())))
        if request is None or clock() >= deadline:
            raise ProviderError('student_worker_idle_or_total_timeout')
        if sequence == max_requests and request.get('operation') != 'stop':
            raise ProviderError('student_worker_generation_limit')
        request_seconds = 1800 if ':user:' in request.get('request_id', '') and student.identity.get('local_user_decoding', {}).get('enable_thinking') else 120
        if student.identity.get('enable_thinking') and student.identity.get('decoding') == 'seeded_sampling':
            request_seconds = 300
        if generation_seconds is not None:
            request_seconds = generation_seconds
        limits = CallLimits(1, 1, min(request_seconds, deadline - clock()), clock=clock)
        token = active_limit.set((limits, 'agent'))
        try:
            response = execute_request(request, student, run_id=run_id, sequence=sequence)
        finally:
            active_limit.reset(token)
        remaining = deadline - clock()
        if remaining <= 0:
            raise ProviderError('student_worker_total_timeout')
        mailbox.publish(sequence, response, min(30, remaining))
        if progress:
            progress({'sequence': sequence, 'operation': request['operation'],
                      'request_fingerprint': request['fingerprint'],
                      'error_kind': response['response'].get('error_kind'),
                      'error_code': response['response'].get('error_code'),
                      'generation_diagnostics': response['response'].get('generation_diagnostics')})
        if request['operation'] == 'stop':
            return {'status': 'stopped', 'generation_requests': sequence}
    raise ProviderError('student_worker_missing_stop')
