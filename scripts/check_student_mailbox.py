"""Real OSS transport fixture, explicitly not a GPU/model or benchmark result."""
import argparse
import configparser
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import uuid

import oss2

from trace_base.cli import load_config
from trace_base.oss_transport import ARCHIVE_CONTENT_TYPE
from trace_base.storage import Store, digest
from trace_base.student_mailbox import SignedStudentMailbox, readiness_mailbox, CLIStudentMailbox
from trace_base.student_rpc import RemoteStudentActor, execute_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--controller-cli', action='store_true')
    args = parser.parse_args()
    if Path(args.output).exists():
        raise ValueError('new evidence path required')
    credentials = configparser.ConfigParser()
    credentials.read(Path.home() / '.ossutilconfig')
    c = credentials['Credentials']
    bucket = oss2.Bucket(oss2.Auth(c['accesskeyid'], c['accesskeysecret']),
                        'https://oss-cn-zhangjiakou.aliyuncs.com', 'trace-example-bucket')
    run_id = 'transport-v2-fixture-' + uuid.uuid4().hex
    prefix = 'visual-intelligence/example-namespace/trace-base/student-rpc/' + run_id + '/'
    def signed(direction, method):
        headers = {'Content-Type': ARCHIVE_CONTENT_TYPE} if method == 'PUT' else None
        return [bucket.sign_url(method, prefix + direction + f'/{i:03d}.json', 600,
                                headers=headers) for i in range(2)]
    controller = SignedStudentMailbox(run_id, {'request_put': signed('request', 'PUT'),
                                             'response_get': signed('response', 'GET')})
    if args.controller_cli:
        controller = CLIStudentMailbox(run_id)
    worker = SignedStudentMailbox(run_id, {'request_get': signed('request', 'GET'),
                                         'response_put': signed('response', 'PUT')}, worker=True)
    identity = {'model_id': 'explicit-fake-transport-fixture'}
    student = SimpleNamespace(model=identity['model_id'], identity=identity,
        complete=lambda *a: {'model': identity['model_id'], 'choices': [
            {'message': {'role': 'assistant', 'content': 'fixture reply'}}]})
    ready = {'protocol': 2, 'run_id': run_id, 'student_identity': identity, 'status': 'ready'}
    readiness_mailbox(run_id, bucket.sign_url('PUT', prefix + 'ready.json', 600,
        headers={'Content-Type': ARCHIVE_CONTENT_TYPE}), worker=True).publish(0, ready, 30)
    reader = (CLIStudentMailbox(run_id, ready=True) if args.controller_cli else
              readiness_mailbox(run_id, bucket.sign_url('GET', prefix + 'ready.json', 600)))
    if reader.receive(0, 30) != ready:
        raise ValueError('readiness readback differs')
    verified = []
    def publish(sequence, request, timeout):
        controller.publish(sequence, request, timeout)
        received = worker.receive(sequence, 30)
        if received != request:
            raise ValueError('request readback differs')
        response = execute_request(received, student, run_id=run_id, sequence=sequence)
        worker.publish(sequence, response, 30)
        if controller.receive(sequence, 30) != response:
            raise ValueError('response readback differs')
        verified.append({'sequence': sequence, 'operation': request['operation'],
                         'request_hash': digest(request), 'response_hash': digest(response)})
    with tempfile.TemporaryDirectory() as directory:
        store = Store(Path(directory) / 'fixture.sqlite', load_config('configs/pilot.toml'), True)
        try:
            actor = RemoteStudentActor(run_id=run_id, identity=identity, store=store,
                publish=publish, receive=controller.receive, max_requests=1)
            actor.complete('fixture', [{'role': 'user', 'content': 'transport fixture'}])
            actor.close()
        finally:
            store.db.close()
    evidence = {'checked_at': datetime.now(timezone.utc).isoformat(), 'protocol': 2,
        'controller_transport': 'oss_cli' if args.controller_cli else 'signed_http',
        'scope': 'real_oss_transport_with_fake_actor_no_gpu_no_api_no_benchmark',
        'run_id': run_id, 'object_prefix': 'oss://trace-example-bucket/' + prefix,
        'readiness_verified': True, 'stop_acknowledged': True, 'full_readbacks': verified}
    with Path(args.output).open('x') as stream:
        json.dump(evidence, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'protocol': 2, 'status': 'transport_verified', 'operations': len(verified)}))


if __name__ == '__main__':
    main()
