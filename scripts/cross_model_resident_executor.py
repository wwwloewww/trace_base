"""Renewable, project-only mailbox alongside an untouched legacy executor.

Wait for the legacy command's durable receipt before admitting a new command.
Never signal the legacy executor, worker, model actor, or GPU holder.
"""
import argparse, fcntl, hashlib, json, os, re, signal, subprocess, tarfile
import threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path


def endpoint_identity(config):
    return (config['slot'], *[(p.scheme, p.netloc, p.path) for p in
            (urllib.parse.urlsplit(config[k]) for k in ('request_get', 'status_put'))])


def load_control(path, expected=None):
    config = json.loads(path.read_text())
    assert config['slot'] in range(1, 10)
    assert all(urllib.parse.urlsplit(config[k]).scheme == 'https'
               for k in ('request_get', 'status_put'))
    if expected is not None:
        assert endpoint_identity(config) == expected, 'Renew signatures only, never change mailbox scope'
    return config


def legacy_state(root, identity):
    if identity is None:return None
    assert re.fullmatch(r'cross-[a-z0-9-]{1,94}', identity)
    job = root / 'jobs' / identity
    receipt = job / 'receipt.json'
    if receipt.exists():
        result = json.loads(receipt.read_text())
        assert result['id'] == identity
        return None
    return {'stage': 'running', 'command_id': identity,
            'log_path': str(job / 'worker.log'), 'waiting_for_legacy_receipt': True}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--wait-for-job')
    args = parser.parse_args()
    root = args.root.resolve(); root.mkdir(parents=True, exist_ok=True); os.chdir(root)
    handle = (root / 'cross-executor-v2.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    initial = load_control(args.control); scope = endpoint_identity(initial)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    state = {'slot': initial['slot'], 'stage': 'idle', 'pid': os.getpid(), 'executor_generation': 2}
    stopped = threading.Event()
    def put(url, data, kind):
        request = urllib.request.Request(url, data=data, method='PUT', headers={'Content-Type': kind})
        with opener.open(request, timeout=90) as response:
            assert response.status == 200
    def heartbeat():
        while not stopped.is_set():
            row = {**state, 'time': time.time()}
            if row.get('log_path') and Path(row['log_path']).is_file():
                path = Path(row['log_path'])
                with path.open('rb') as stream:
                    stream.seek(max(0, path.stat().st_size - 12000))
                    row['worker_log_tail'] = re.sub(r'https?://\S+', '[URL_REDACTED]', stream.read().decode(errors='replace'))[-10000:]
            try:
                put(load_control(args.control, scope)['status_put'], json.dumps(row).encode(), 'application/json')
            except Exception:
                pass
            stopped.wait(30)
    # The first published heartbeat must also protect the in-flight legacy job.
    prior = legacy_state(root, args.wait_for_job)
    if prior:
        state.update(prior)
    thread = threading.Thread(target=heartbeat, daemon=True); thread.start()
    def stop(*unused):
        stopped.set()
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        while legacy_state(root, args.wait_for_job) is not None and not stopped.wait(2):
            pass
        state.clear(); state.update(slot=initial['slot'], stage='idle', pid=os.getpid(), executor_generation=2)
        while not stopped.is_set():
            try:
                with opener.open(load_control(args.control, scope)['request_get'], timeout=30) as stream:
                    command = json.load(stream)
            except urllib.error.HTTPError as error:
                if error.code != 404: state.update(mailbox_error=error.code)
                stopped.wait(3); continue
            except Exception:
                stopped.wait(3); continue
            identity = command.get('id') if isinstance(command, dict) else None
            if not isinstance(identity, str) or not re.fullmatch(r'cross-[a-z0-9-]{1,94}', identity):
                state.update(mailbox_error='invalid_command_id')
                stopped.wait(3)
                continue
            job = root / 'jobs' / identity; receipt = job / 'receipt.json'
            if receipt.exists():
                stopped.wait(3); continue
            job.mkdir(parents=True, exist_ok=False); output = job / 'output'; output.mkdir()
            log_path = job / 'worker.log'; log_path.touch()
            state.update(stage='preparing', command_id=identity, log_path=str(log_path))
            code = 1; error_type = None
            try:
                for item in command.get('assets', []):
                    relative = Path(item['path'])
                    assert relative.parts[0] == 'cross' and '..' not in relative.parts and not relative.is_absolute()
                    target = root / relative; target.parent.mkdir(parents=True, exist_ok=True)
                    if target.is_file() and target.stat().st_size == item['size'] and digest(target) == item['sha256']:
                        continue
                    pending = target.with_suffix(target.suffix + '.pending')
                    with opener.open(item['url'], timeout=180) as source, pending.open('wb') as stream:
                        for block in iter(lambda: source.read(8 * 1024 * 1024), b''): stream.write(block)
                    assert pending.stat().st_size == item['size'] and digest(pending) == item['sha256']
                    pending.replace(target)
                argv = command['argv']; assert isinstance(argv, list) and all(isinstance(x, str) for x in argv)
                env = {**os.environ, **command.get('env', {}), 'TRACE_JOB_OUTPUT': str(output)}
                state.update(stage='running')
                with log_path.open('w') as log:
                    child = subprocess.Popen(argv, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + command.get('timeout_seconds', 86400)
                    while child.poll() is None and not stopped.wait(2):
                        if time.monotonic() > deadline:
                            child.terminate(); child.wait(timeout=30); raise TimeoutError('command deadline')
                    if child.poll() is None: child.terminate(); child.wait(timeout=30)
                    code = child.returncode
            except Exception as error:
                error_type = type(error).__name__
            outcome = {'id': identity, 'slot': initial['slot'], 'exit_code': code, 'error_type': error_type, 'time': time.time()}
            (output / 'executor-result.json').write_text(json.dumps(outcome) + '\n')
            archive = job / 'output.tar.gz'
            with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
                tar.add(output, arcname='output'); tar.add(log_path, arcname='worker.log')
            outcome.update(archive_sha256=digest(archive), archive_size=archive.stat().st_size)
            for attempt in range(3):
                try:
                    put(command['archive_put'], archive.read_bytes(), 'application/octet-stream')
                    put(command['result_put'], json.dumps(outcome).encode(), 'application/json'); break
                except Exception:
                    if attempt == 2: state.update(stage='result_upload_failed'); raise
                    stopped.wait(3)
            receipt.write_text(json.dumps(outcome, indent=2) + '\n')
            state.clear(); state.update(slot=initial['slot'], stage='idle', pid=os.getpid(), executor_generation=2, last_result=outcome)
    finally:
        stopped.set(); thread.join(timeout=5)


if __name__ == '__main__':
    main()
