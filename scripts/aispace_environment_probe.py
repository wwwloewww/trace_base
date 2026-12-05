"""Bounded CPU preparation probe; platform Python uses only its standard library."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
import sys
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trace_base.artifacts import pack_outputs
from trace_base.watchdog import run_bounded
from trace_base.oss_transport import archive_put_request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def validate_return_url(url, run_name):
    parsed = urllib.parse.urlsplit(url)
    if not re.fullmatch(r'trace-env-[a-z0-9-]+', run_name):
        raise ValueError('invalid probe run name')
    expected = '/visual-intelligence/example-namespace/trace-base/environment-probes/' + run_name + '.tgz'
    if (parsed.scheme != 'https' or
            parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com' or
            urllib.parse.unquote(parsed.path) != expected or parsed.fragment):
        raise ValueError('unexpected upload destination')


def validate_uv_url(url, sha256):
    parsed = urllib.parse.urlsplit(url)
    expected = '/visual-intelligence/example-namespace/trace-base/assets/uv/' + sha256 + '/uv-linux.whl'
    if (parsed.scheme != 'https' or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
            or urllib.parse.unquote(parsed.path) != expected or parsed.fragment):
        raise ValueError('unexpected uv download source')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--result-put-b64', required=True)
    parser.add_argument('--uv-wheel-get-b64', help='Scoped project OSS URL; original wheel SHA remains mandatory')
    args = parser.parse_args()
    output = Path(args.output)
    output.resolve().relative_to(Path('/jindofs_temp/users/100001'))
    put_url = base64.urlsafe_b64decode(args.result_put_b64).decode()
    validate_return_url(put_url, output.name)
    output.mkdir(parents=True, exist_ok=False)
    report = {'kind': 'cpu_environment_probe', 'research_result': False, 'gpu_allocated': False,
              'status': 'failed'}
    opener = urllib.request.build_opener(NoRedirect())
    try:
        os.chdir(ROOT)
        metadata = json.loads((ROOT / 'manifests/uv_linux.json').read_text())
        wheel_url = metadata['url']
        if args.uv_wheel_get_b64:
            wheel_url = base64.urlsafe_b64decode(args.uv_wheel_get_b64).decode()
            validate_uv_url(wheel_url, metadata['sha256'])
        print('Preparing SHA-pinned uv wheel', flush=True)
        tools = ROOT / 'work/platform-tools'
        tools.mkdir(parents=True, exist_ok=True)
        wheel = tools / 'uv-linux.whl'
        sha = hashlib.sha256()
        with opener.open(wheel_url, timeout=30) as response, wheel.open('xb') as handle:
            for block in iter(lambda: response.read(1024 * 1024), b''):
                sha.update(block)
                handle.write(block)
        if sha.hexdigest() != metadata['sha256'] or wheel.stat().st_size != metadata['size']:
            raise ValueError('uv wheel integrity mismatch')
        binary = tools / 'uv'
        with zipfile.ZipFile(wheel) as package, binary.open('xb') as handle:
            handle.write(package.read(metadata['executable_member']))
        binary.chmod(0o700)
        os.environ['TRACE_UV_BIN'] = str(binary)
        os.environ['TRACE_PLATFORM_PYTHON'] = sys.executable
        print('uv wheel verified; preparing independent project environment', flush=True)
        result = run_bounded(['bash', 'scripts/prepare_aispace_environment.sh'],
                             timeout_seconds=900, log_path=output / 'worker.log')
        report['worker'] = result
        for name in ('system-before.json', 'system-after.json', 'project-runtime.json'):
            source = ROOT / 'work/platform' / name
            if source.exists():
                shutil.copyfile(source, output / name)
        if result['returncode'] == 0 and not result['timed_out']:
            report['status'] = 'environment_prepared'
    except Exception as exc:
        # Exceptions from signed requests must not print capability URLs.
        report['error_type'] = type(exc).__name__
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    archive = output.with_suffix('.tgz')
    receipt = pack_outputs(output, archive)
    request = archive_put_request(put_url, archive.read_bytes())
    try:
        with opener.open(request, timeout=60) as response:
            if response.status != 200:
                raise ValueError('upload failed')
    except Exception as exc:
        print(json.dumps({'archive_upload': 'failed', 'error_type': type(exc).__name__,
                          'archive_sha256': receipt['archive_sha256']}), flush=True)
        return 1
    print(json.dumps({'status': report['status'], 'archive_uploaded': True,
                      'archive_sha256': receipt['archive_sha256']}), flush=True)
    return 0 if report['status'] == 'environment_prepared' else 1


if __name__ == '__main__':
    sys.exit(main())
