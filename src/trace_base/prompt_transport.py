"""Fetch the two small candidate evaluation files from scoped project OSS URLs."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, unquote


def download_prompt_artifact(descriptor, directory, opener):
    artifact_id = descriptor['artifact_id']
    if not re.fullmatch(r'[0-9a-f]{64}', artifact_id):
        raise ValueError('invalid candidate artifact identity')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    files = descriptor['files']
    expected = {'prompt.safetensors': 16 * 1024 * 1024, 'training-report.json': 1024 * 1024}
    if set(files) != set(expected):
        raise ValueError('candidate prompt and training report required')
    for name, maximum in expected.items():
        row = files[name]
        parsed = urlsplit(row['url'])
        path = f'/visual-intelligence/example-namespace/trace-base/trained-prompts/{artifact_id}/{name}'
        if (parsed.scheme != 'https'
                or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
                or unquote(parsed.path) != path or parsed.fragment
                or type(row['size']) is not int or not 0 < row['size'] <= maximum
                or not re.fullmatch(r'[0-9a-f]{64}', row['sha256'])):
            raise ValueError('invalid candidate OSS object descriptor')
    # Validate both descriptors before accessing the network. Never archive URLs.
    for name in expected:
        row = files[name]
        target = root / name
        pending = root / (name + '.pending')
        sha, size = hashlib.sha256(), 0
        try:
            with opener.open(row['url'], timeout=60) as response, pending.open('xb') as handle:
                for block in iter(lambda: response.read(65536), b''):
                    size += len(block)
                    if size > row['size']:
                        raise ValueError('candidate object exceeds expected size')
                    sha.update(block)
                    handle.write(block)
            if size != row['size'] or sha.hexdigest() != row['sha256']:
                raise ValueError('candidate object integrity mismatch')
            if target.exists():
                raise ValueError('candidate destination already exists')
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    report = json.loads((root / 'training-report.json').read_text())
    if (report.get('artifact_identity') != artifact_id
            or report.get('prompt_sha256') != files['prompt.safetensors']['sha256']):
        raise ValueError('candidate report differs from requested artifact')
    return root / 'prompt.safetensors', root / 'training-report.json'
