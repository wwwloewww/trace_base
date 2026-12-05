"""Run real admitted soft-prompt training and return outputs through project OSS."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

from aispace_capacity_probe import ROOT, prepare_student_environment
from aispace_environment_probe import NoRedirect
from trace_base.artifacts import pack_outputs
from trace_base.oss_transport import archive_put_request
from trace_base.training_transport import download_training_inputs
from trace_base.watchdog import run_bounded


def validate_destination(url, run_id):
    parsed = urllib.parse.urlsplit(url)
    expected = '/visual-intelligence/example-namespace/trace-base/prompt-training/' + run_id + '.tgz'
    if (not re.fullmatch(r'trace-prompt-[a-z0-9-]+', run_id)
            or parsed.scheme != 'https'
            or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
            or urllib.parse.unquote(parsed.path) != expected or parsed.fragment):
        raise ValueError('unexpected training result destination')


def worker(secret_file, output, config, mode, seed):
    secrets = json.loads(Path(secret_file).read_text())
    if secrets.get('student_runtime') == 'ppu':
        os.environ['TRACE_STUDENT_RUNTIME'] = 'ppu'
    python = prepare_student_environment(secrets, benchmark=True)
    # Inputs and capabilities stay outside the returned training-output archive.
    with tempfile.TemporaryDirectory(dir=ROOT / 'work') as temporary:
        inputs = Path(temporary) / 'inputs'
        metadata = download_training_inputs(secrets['training_inputs'], inputs,
                                           urllib.request.build_opener(NoRedirect()))
        if metadata.get('diagnostic_only', False) and mode != 'overfit':
            raise ValueError('diagnostic-only inputs cannot start production training')
        with tempfile.NamedTemporaryFile(mode='w', dir=temporary) as retail:
            json.dump(secrets['retail_urls'], retail)
            retail.flush()
            subprocess.run([python, 'scripts/download_retail_assets.py', '--urls', retail.name,
                            '--config', config], check=True)
        # Jindo does not support flock/atomic checkpoint fsync semantics.
        # Train on the container filesystem and publish stopped artifacts.
        local_training = ROOT / 'work/training-checkpoints' / output.name / 'training'
        local_training.parent.mkdir(parents=True, exist_ok=True)
        script = 'overfit_student_prompt.py' if mode == 'overfit' else 'train_student_prompt.py'
        command = [python, 'scripts/' + script, '--config', config,
            '--ledger', str(inputs / 'training.sqlite'),
            '--package-stage', metadata['package_stage'],
            '--behavior-stage', metadata['behavior_stage'],
            '--episodes', str(inputs / ('overfit-episodes.json' if mode == 'overfit' else 'episodes.json')),
            '--output', str(local_training)]
        if metadata.get('generic_control', False):
            command.append('--generic-control')
        if mode == 'train':
            command.extend(['--seed', str(seed)])
        try:
            subprocess.run(command, check=True)
        finally:
            if local_training.exists():
                shutil.copytree(local_training, output / 'training', dirs_exist_ok=True)


def run_training(output, secrets, config, mode, seed, timeout_seconds):
    output.mkdir(parents=True, exist_ok=False)
    (ROOT / 'work').mkdir(exist_ok=True)
    report = {'kind': 'soft_prompt_training', 'mode': mode, 'seed': seed,
              'status': 'failed', 'module_registered': False}
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=ROOT / 'work') as private:
            worker_secrets = {k: secrets[k] for k in
                              ('uv_url', 'asset_urls', 'retail_urls', 'training_inputs')}
            if 'student_runtime' in secrets:
                worker_secrets['student_runtime'] = secrets['student_runtime']
            json.dump(worker_secrets, private)
            private.flush()
            result = run_bounded([sys.executable, __file__, '--output', str(output),
                '--config', config, '--mode', mode, '--seed', str(seed),
                '--worker-secret-file', private.name],
                timeout_seconds=timeout_seconds, log_path=output / 'worker.log')
        # The watchdog kills the worker process group, so its finally block may
        # never run. Recover atomic step checkpoints from local disk in parent.
        local_training = ROOT / 'work/training-checkpoints' / output.name / 'training'
        if local_training.exists():
            shutil.copytree(local_training, output / 'training', dirs_exist_ok=True)
        report['worker'] = result
        if result['returncode'] == 0 and not result['timed_out']:
            training = json.loads((output / 'training/training-report.json').read_text())
            if training['training']['complete'] is True:
                report['status'] = 'overfit_completed' if mode == 'overfit' else 'training_completed'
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
    return 0 if report['status'] != 'failed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=('overfit', 'train'), required=True)
    parser.add_argument('--seed', type=int, choices=(17, 29, 43), default=17)
    parser.add_argument('--timeout-seconds', type=int, default=7200)
    parser.add_argument('--capabilities-b64')
    parser.add_argument('--worker-secret-file', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 86400 or (args.mode == 'overfit' and args.seed != 17):
        raise ValueError('bounded deadline and seed 17 for overfit required')
    os.chdir(ROOT)
    output = Path(args.output).resolve()
    output.relative_to(Path('/jindofs_temp/users/100001'))
    if args.worker_secret_file:
        try:
            worker(args.worker_secret_file, output, args.config, args.mode, args.seed)
            return 0
        except Exception as exc:
            print(json.dumps({'worker_failed': type(exc).__name__}), flush=True)
            return 1
    secrets = json.loads(base64.urlsafe_b64decode(args.capabilities_b64))
    validate_destination(secrets['result_url'], output.name)
    return run_training(output, secrets, args.config, args.mode, args.seed, args.timeout_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
