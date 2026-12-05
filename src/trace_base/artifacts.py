"""Closed-worker output archives with explicit members and SHA-256 verification."""
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

def sha256_file(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()

ALLOWED = {'state.pt', 'prompt.safetensors', 'smoke-prompt.safetensors',
           'training-report.json', 'microbatch-profile.json', 'report.json', 'watchdog.json', 'worker.log',
           'system-before.json', 'system-after.json', 'project-runtime.json'}


def valid_member(name):
    path = PurePosixPath(name)
    return bool(name and not path.is_absolute() and '..' not in path.parts and
                str(path) == name and path.name in ALLOWED)


def pack_outputs(source, destination):
    root, destination = Path(source).resolve(), Path(destination)
    if not root.is_dir() or destination.resolve().is_relative_to(root):
        raise ValueError('source directory required and archive must be outside it')
    files, skipped = {}, []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('artifact symlinks are forbidden')
        if path.is_dir():
            continue
        name = path.relative_to(root).as_posix()
        if path.name.endswith(('.lock', '.pending')):
            skipped.append(name)
            continue
        if not path.is_file() or not valid_member(name):
            raise ValueError('unexpected artifact: ' + name)
        files[name] = {'size': path.stat().st_size, 'sha256': sha256_file(path)}
    if not files:
        raise ValueError('no completed artifacts to archive')
    manifest = {'protocol': 1, 'files': files, 'skipped_transient_files': skipped,
                'contains_training_state': any(PurePosixPath(n).name == 'state.pt' for n in files),
                'scope': 'output_integrity_not_training_success_or_resume_validation'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as output, gzip.GzipFile(fileobj=output, mode='wb', mtime=0, filename='') as gz:
        with tarfile.open(fileobj=gz, mode='w') as archive:
            for name, record in files.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode = record['size'], 0o600
                with (root / name).open('rb') as handle:
                    archive.addfile(info, handle)
                if sha256_file(root / name) != record['sha256']:
                    raise ValueError('artifact changed while archiving; close worker first')
            payload = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()
            info = tarfile.TarInfo('manifest.json')
            info.size, info.mode = len(payload), 0o600
            archive.addfile(info, io.BytesIO(payload))
    verify_archive(destination)
    return {'archive_sha256': sha256_file(destination), **manifest}


def verify_archive(path):
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(set(names)) != len(names) or 'manifest.json' not in names:
            raise ValueError('duplicate members or missing manifest')
        if any(not m.isfile() or (m.name != 'manifest.json' and not valid_member(m.name)) for m in members):
            raise ValueError('unsafe archive member')
        manifest_member = archive.getmember('manifest.json')
        if manifest_member.size > 10_000_000:
            raise ValueError('oversize manifest')
        manifest = json.load(archive.extractfile(manifest_member))
        if manifest['protocol'] != 1 or set(names) != set(manifest['files']) | {'manifest.json'}:
            raise ValueError('archive membership mismatch')
        for name, record in manifest['files'].items():
            if archive.getmember(name).size != record['size']:
                raise ValueError('artifact size mismatch')
            sha = hashlib.sha256()
            with archive.extractfile(name) as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    sha.update(block)
            if sha.hexdigest() != record['sha256']:
                raise ValueError('artifact checksum mismatch')
    return manifest
