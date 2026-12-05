"""Upload only fully verified pinned student assets and stream full OSS readback."""
import argparse
import configparser
import json
from pathlib import Path
import shutil
import subprocess

from trace_base.asset_staging import stage_files
from trace_base.cli import load_config
from trace_base.student_assets import verify_weights
from trace_base.tokenization import load_student_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', default='work/student/Qwen3-8B')
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--output', default='manifests/student_assets_oss.json')
    args = parser.parse_args()
    root = Path(args.weights)
    config = load_config(args.config)
    weights = verify_weights(root, 'manifests/student_weights_expected.json',
                             'manifests/student_weights.json')
    token = json.loads(Path('manifests/student_tokenizer.json').read_text())
    student = config['student']
    if (weights['model_id'] != student['model_id'] or weights['revision'] != student['revision']
            or token['revision'] != student['tokenizer_revision']
            or token['model_id'] != weights['model_id'] or token['revision'] != weights['revision']):
        raise ValueError('student asset identities differ from frozen configuration')
    load_student_tokenizer(root, 'manifests/student_tokenizer.json')
    entries = dict(weights['files'])
    for name, sha in token['files'].items():
        if name in entries or Path(name).name != name:
            raise ValueError('overlapping or invalid tokenizer asset')
        entries[name] = {'sha256': sha, 'size': (root / name).stat().st_size}
    name = 'model.safetensors.index.json'
    entries[name] = {'sha256': weights['index_sha256'], 'size': (root / name).stat().st_size}
    # Credentials stay in the local controller; never upload the config or sign
    # capabilities into the public manifest. Remote reads are a separate step.
    import oss2
    import requests
    credentials = configparser.ConfigParser()
    credentials.read(Path.home() / '.ossutilconfig')
    c = credentials['Credentials']
    session = oss2.Session()
    session.session.trust_env = False
    bucket = oss2.Bucket(oss2.Auth(c['accesskeyid'], c['accesskeysecret']),
                        'https://oss-cn-zhangjiakou.aliyuncs.com', 'trace-example-bucket', session=session)
    ossutil = shutil.which('ossutil')
    if not ossutil:
        raise ValueError('OSS CLI required for resumable large model uploads')
    def upload(key, path):
        print('Resumable OSS upload: ' + path.name, flush=True)
        log = Path('work/oss-upload-logs')
        log.mkdir(parents=True, exist_ok=True)
        with (log / (path.name + '.log')).open('ab') as output_log:
            result = subprocess.run([ossutil, 'cp', str(path), 'oss://trace-example-bucket/' + key,
                                     '--checkpoint-dir', 'work/oss-upload-checkpoints',
                                     '--retry-times', '3', '--parallel', '4'],
                                    stdin=subprocess.DEVNULL, stdout=output_log, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError('OSS CLI upload failed; inspect saved transfer log: ' + path.name)
    prefix = 'visual-intelligence/example-namespace/trace-base/models/Qwen3-8B/' + weights['revision'] + '/'
    last_progress = {}
    def transfer_progress(name, attempt, size):
        key = (name, attempt)
        if size - last_progress.get(key, -256 * 1024 * 1024) >= 256 * 1024 * 1024:
            print(f'OSS readback: {name} attempt={attempt} bytes={size}', flush=True)
            last_progress[key] = size
    files = stage_files(bucket, root, entries, prefix,
                        progress=lambda name: print('Verified OSS readback: ' + name, flush=True),
                        upload=upload, read_attempts=3,
                        retry_errors=(requests.exceptions.ConnectionError,
                                      requests.exceptions.Timeout, oss2.exceptions.RequestError),
                        transfer_progress=transfer_progress)
    report = {'model_id': weights['model_id'], 'revision': weights['revision'],
              'bucket': 'trace-example-bucket', 'files': files,
              'status': 'all_assets_uploaded_and_full_readback_verified',
              'scope': 'OSS_asset_integrity_not_remote_model_loading_or_training'}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + '.pending')
    pending.write_text(json.dumps(report, indent=2) + '\n')
    pending.replace(output)


if __name__ == '__main__':
    main()
