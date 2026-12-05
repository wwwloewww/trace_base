"""Bounded remote bootstrap, verified OSS model download and CUDA capacity check."""
import argparse
import base64
import hashlib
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
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trace_base.artifacts import pack_outputs
from trace_base.oss_transport import archive_put_request
from trace_base.watchdog import run_bounded
from aispace_environment_probe import NoRedirect, validate_uv_url


def validate_destination(url, run_name):
    parsed = urllib.parse.urlsplit(url)
    expected = '/visual-intelligence/example-namespace/trace-base/capacity-probes/' + run_name + '.tgz'
    if (not re.fullmatch(r'trace-capacity-[a-z0-9-]+', run_name)
            or parsed.scheme != 'https'
            or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
            or urllib.parse.unquote(parsed.path) != expected or parsed.fragment):
        raise ValueError('unexpected capacity result destination')


def prepare_student_environment(secrets, *, benchmark=False, download_assets=True):
    metadata = json.loads((ROOT / 'manifests/uv_linux.json').read_text())
    validate_uv_url(secrets['uv_url'], metadata['sha256'])
    tools = ROOT / 'work/platform-tools'
    tools.mkdir(parents=True, exist_ok=True)
    wheel = tools / 'uv-linux.whl'
    opener = urllib.request.build_opener(NoRedirect())
    sha, size = hashlib.sha256(), 0
    with opener.open(secrets['uv_url'], timeout=60) as response, wheel.open('xb') as handle:
        for block in iter(lambda: response.read(1024 * 1024), b''):
            size += len(block)
            if size > metadata['size']:
                raise ValueError('uv asset exceeds expected size')
            sha.update(block)
            handle.write(block)
    if sha.hexdigest() != metadata['sha256'] or size != metadata['size']:
        raise ValueError('uv integrity mismatch')
    binary = tools / 'uv'
    with zipfile.ZipFile(wheel) as archive, binary.open('xb') as handle:
        handle.write(archive.read(metadata['executable_member']))
    binary.chmod(0o700)
    os.environ['TRACE_UV_BIN'] = str(binary)
    os.environ['TRACE_PLATFORM_PYTHON'] = sys.executable
    print('Preparing independent project environment', flush=True)
    command = ['bash', 'scripts/prepare_aispace_environment.sh']
    if secrets.get('student_runtime') == 'ppu':
        command = ['bash', 'scripts/prepare_ppu_environment.sh']
        if benchmark:
            command.append('--benchmark')
    if not benchmark and secrets.get('student_runtime') != 'ppu':
        command.append('--training-only')
    subprocess.run(command, check=True)
    python = str(ROOT / '.venv/bin/python')
    if not download_assets:
        return python
    # Keep URL capabilities outside the archived output tree. NamedTemporaryFile
    # creates mode 0600; neither this path nor its content enters a report.
    with tempfile.NamedTemporaryFile(mode='w', dir=ROOT / 'work', suffix='.json') as urls:
        json.dump(secrets['asset_urls'], urls)
        urls.flush()
        subprocess.run([python, 'scripts/download_student_assets.py', '--urls', urls.name], check=True)
    return python


def worker(secret_file, output, mode="training"):
    secrets = json.loads(Path(secret_file).read_text())
    if mode == 'hardware' and secrets.get('hardware_runtime') == 'platform':
        python = sys.executable
        print('Read-only platform runtime operator probe; project environment unchanged', flush=True)
    else:
        python = prepare_student_environment(secrets, download_assets=mode != 'hardware')
    print('Starting real CUDA capacity check', flush=True)
    command = [python, 'scripts/probe_accelerator_runtime.py', '--output', str(output / 'capacity')] if mode == 'hardware' else [
        python, 'scripts/smoke_student_training.py', '--output', str(output / 'capacity'), '--mode', mode]
    if mode == 'hardware' and secrets.get('hardware_model'):
        from trace_base.asset_download import download_assets
        manifest = json.loads((ROOT / 'manifests/student_assets_oss.json').read_text())
        weights = ROOT / 'work/student/Qwen3-8B'
        download_assets(weights, manifest['files'], secrets['asset_urls'], manifest['revision'],
                        progress=lambda name: print('Verified worker asset: ' + name, flush=True))
        command += ['--model-weights', str(weights)]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('training', 'inference', 'hardware'), default='training')
    parser.add_argument('--capabilities-b64', help='Ephemeral JSON: uv_url, asset_urls, result_url; never save in receipts')
    parser.add_argument('--worker-secret-file', help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = Path(args.output).resolve()
    output.relative_to(Path('/jindofs_temp/users/100001'))
    if args.worker_secret_file:
        try:
            worker(args.worker_secret_file, output, args.mode)
            return 0
        except Exception as exc:
            print(json.dumps({'worker_failed': type(exc).__name__}), flush=True)
            return 1
    if not args.capabilities_b64:
        raise ValueError('scoped capabilities required')
    secrets = json.loads(base64.urlsafe_b64decode(args.capabilities_b64))
    validate_destination(secrets['result_url'], output.name)
    return run_probe(output, secrets, args.mode)


def run_probe(output, secrets, mode="training"):
    output.mkdir(parents=True, exist_ok=False)
    (ROOT / 'work').mkdir(exist_ok=True)
    report = {'kind': 'cuda_capacity_probe', 'research_result': False, 'mode': mode, 'status': 'failed'}
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=ROOT / 'work', suffix='.json') as private:
            json.dump({k: secrets[k] for k in ('uv_url', 'asset_urls', 'hardware_runtime', 'hardware_model') if k in secrets}, private)
            private.flush()
            result = run_bounded([sys.executable, __file__, '--output', str(output),
                                  '--mode', mode, '--worker-secret-file', private.name],
                                 timeout_seconds=3600, log_path=output / 'worker.log')
        report['worker'] = result
        if result['returncode'] == 0 and not result['timed_out']:
            capacity = json.loads((output / 'capacity/report.json').read_text())
            if capacity.get(mode + '_capacity_passed') is True:
                report['status'] = 'capacity_passed'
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
        request = archive_put_request(secrets['result_url'], archive.read_bytes())
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=60) as response:
            if response.status != 200:
                raise ValueError('archive upload failed')
    except Exception as exc:
        print(json.dumps({'archive_upload': 'failed', 'error_type': type(exc).__name__}), flush=True)
        return 1
    print(json.dumps({'status': report['status'], 'archive_uploaded': True,
                      'archive_sha256': receipt['archive_sha256']}), flush=True)
    return 0 if report['status'] == 'capacity_passed' else 1


if __name__ == '__main__':
    sys.exit(main())
