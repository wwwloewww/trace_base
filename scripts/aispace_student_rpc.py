"""Bounded CUDA student session with an OSS result archive and no teacher API key."""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.request

from aispace_capacity_probe import ROOT, prepare_student_environment, validate_destination
from aispace_environment_probe import NoRedirect
from trace_base.artifacts import pack_outputs
from trace_base.oss_transport import archive_put_request
from trace_base.watchdog import run_bounded
from trace_base.prompt_transport import download_prompt_artifact


def worker(secret_file, output, run_id, config='configs/pilot.toml'):
    secrets = json.loads(Path(secret_file).read_text())
    python = prepare_student_environment(secrets)
    with tempfile.NamedTemporaryFile(mode='w', dir=ROOT / 'work') as mailbox, \
            tempfile.NamedTemporaryFile(mode='w', dir=ROOT / 'work') as ready, \
            tempfile.TemporaryDirectory(dir=ROOT / 'work') as artifact_directory:
        json.dump(secrets['mailbox'], mailbox)
        mailbox.flush()
        ready.write(secrets['ready_url'])
        ready.flush()
        import subprocess
        command = [python, 'scripts/run_student_rpc_worker.py', '--run-id', run_id,
            '--mailbox', mailbox.name, '--ready-url-file', ready.name,
            '--output', str(output / 'student'), '--config', config]
        if secrets.get('persistent'):
            command.append('--persistent')
        if 'prompt_artifact' in secrets:
            prompt, report = download_prompt_artifact(secrets['prompt_artifact'],
                artifact_directory, urllib.request.build_opener(NoRedirect()))
            command.extend(['--prompt', str(prompt), '--training-report', str(report)])
        subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--capabilities-b64')
    parser.add_argument('--worker-secret-file', help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = Path(args.output).resolve()
    output.relative_to(Path('/jindofs_temp/users/100001'))
    if args.worker_secret_file:
        try:
            worker(args.worker_secret_file, output, args.run_id, args.config)
            return 0
        except Exception as exc:
            print(json.dumps({'worker_failed': type(exc).__name__}), flush=True)
            return 1
    secrets = json.loads(base64.urlsafe_b64decode(args.capabilities_b64))
    validate_destination(secrets['result_url'], output.name)
    return run_session(output, secrets, args.run_id, args.config)


def read_completed_student_report(path):
    # The child has exited, but Jindo can briefly expose an empty/partial read.
    # Retry only visibility/JSON failures; never turn a failed report into success.
    for attempt in range(10):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            if attempt == 9:
                raise
            time.sleep(0.5)


def run_session(output, secrets, run_id, config='configs/pilot.toml'):
    output.mkdir(parents=True, exist_ok=False)
    (ROOT / 'work').mkdir(exist_ok=True)
    report = {'kind': 'native_student_session', 'run_id': run_id, 'status': 'failed'}
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=ROOT / 'work') as private:
            worker_secrets = {k: secrets[k] for k in ('uv_url', 'asset_urls', 'mailbox', 'ready_url')}
            if 'student_runtime' in secrets:
                worker_secrets['student_runtime'] = secrets['student_runtime']
            if 'prompt_artifact' in secrets:
                worker_secrets['prompt_artifact'] = secrets['prompt_artifact']
            if secrets.get('persistent'):
                worker_secrets['persistent'] = True
            json.dump(worker_secrets, private)
            private.flush()
            result = run_bounded([sys.executable, __file__, '--output', str(output),
                '--run-id', run_id, '--config', config, '--worker-secret-file', private.name],
                timeout_seconds=90000 if secrets.get('persistent') else 3600, log_path=output / 'worker.log')
        report['worker'] = result
        if result['returncode'] == 0 and not result['timed_out']:
            student = read_completed_student_report(output / 'student/report.json')
            if student.get('status') == 'stopped':
                report['status'] = 'student_session_stopped'
        for name in ('system-before.json', 'system-after.json', 'project-runtime.json'):
            source = ROOT / 'work/platform' / name
            if source.exists():
                shutil.copyfile(source, output / name)
    except Exception as exc:
        report['error_type'] = type(exc).__name__
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    archive = output.with_suffix('.tgz')
    receipt = pack_outputs(output, archive)
    try:
        with urllib.request.build_opener(NoRedirect()).open(
                archive_put_request(secrets['result_url'], archive.read_bytes()), timeout=60) as response:
            if response.status != 200:
                raise ValueError('archive upload failed')
    except Exception as exc:
        print(json.dumps({'archive_upload': 'failed', 'error_type': type(exc).__name__}), flush=True)
        return 1
    print(json.dumps({'status': report['status'], 'archive_uploaded': True,
                     'archive_sha256': receipt['archive_sha256']}), flush=True)
    return 0 if report['status'] == 'student_session_stopped' else 1


if __name__ == '__main__':
    raise SystemExit(main())
