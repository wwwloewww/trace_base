"""Stage pinned public benchmark assets on Jindo, returning metadata/code only.

Task contents remain on the remote project mount. Signed OSS URLs are supplied
through the private command configuration and never written to returned logs.
"""
import argparse
import hashlib
import json
import os
import tarfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stage(item, root, output):
    name = item['name']
    if Path(name).name != name:
        raise ValueError('Asset name must be a basename')
    target = root / name
    if not target.exists():
        pending = target.with_name(name + '.partial')
        urls = [item['url']]
        if item['url'].startswith('https://huggingface.co/'):
            urls.append(item['url'].replace('https://huggingface.co/', 'https://hf-mirror.com/', 1))
        for index, url in enumerate(urls):
            try:
                with urllib.request.urlopen(url, timeout=45) as src, pending.open('wb') as dst:
                    while block := src.read(8 * 1024 * 1024):
                        dst.write(block)
                break
            except Exception:
                if index + 1 == len(urls):
                    raise RuntimeError(f'Public source download failed: {name}') from None
        pending.replace(target)
    sha = digest(target)
    if item.get('sha256') and sha != item['sha256']:
        raise ValueError(f'Public source SHA mismatch: {name}')
    # A local staging file is never considered archived until full OSS readback.
    with target.open('rb') as src:
        req = urllib.request.Request(item['put_url'], data=src, method='PUT',
                                     headers={'Content-Type': 'application/octet-stream',
                                              'Content-Length': str(target.stat().st_size)})
        with urllib.request.urlopen(req, timeout=300) as response:
            if response.status not in (200, 201):
                raise RuntimeError('OSS upload did not succeed')
    h = hashlib.sha256()
    with urllib.request.urlopen(item['get_url'], timeout=120) as src:
        while block := src.read(8 * 1024 * 1024):
            h.update(block)
    if h.hexdigest() != sha:
        raise ValueError('OSS full readback mismatch')
    members = []
    code_root = output / 'official_code' / name

    def record(member_name, size, reader):
        members.append({'path': member_name, 'size': size})
        p = PurePosixPath(member_name)
        # Only implementation source is returned, never datasets or databases.
        if p.suffix == '.py' and '..' not in p.parts and not p.is_absolute():
            dest = code_root.joinpath(*p.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(reader())
    if zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as archive:
            for m in archive.infolist():
                if not m.is_dir():
                    record(m.filename, m.file_size, lambda m=m: archive.read(m))
    elif tarfile.is_tarfile(target):
        with tarfile.open(target) as archive:
            for m in archive:
                if m.isfile():
                    record(m.name, m.size, lambda m=m: archive.extractfile(m).read())
    return {'name': name, 'sha256': sha, 'bytes': target.stat().st_size,
            'remote_path': str(target), 'object_key': item['object_key'],
            'full_oss_readback_verified': True, 'members': members}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text() if a.config else os.environ['MODERN_STAGE_CONFIG'])
    root = Path(config['root'])
    if not str(root).startswith('/jindofs_temp/'):
        raise ValueError('New benchmark assets must use the project mount')
    root.mkdir(parents=True, exist_ok=True)
    output = Path(os.environ['TRACE_JOB_OUTPUT'])
    result = []
    for item in config['assets']:
        result.append(stage(item, root, output))
        (output / 'sources.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result[-1][k] for k in ('name', 'bytes', 'sha256', 'full_oss_readback_verified')}), flush=True)


if __name__ == '__main__':
    main()
