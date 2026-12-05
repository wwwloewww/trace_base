"""Stage verified model files; existing remote objects must pass full readback."""
import hashlib
from pathlib import Path


def file_digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def stage_files(bucket, directory, entries, prefix, *, progress=None, upload=None,
                read_attempts=1, retry_errors=(), transfer_progress=None):
    if type(read_attempts) is not int or not 1 <= read_attempts <= 3:
        raise ValueError("read attempts must be between one and three")
    root = Path(directory)
    allowed = 'visual-intelligence/example-namespace/trace-base/models/'
    if not prefix.startswith(allowed) or not prefix.endswith('/') or '..' in prefix.split('/'):
        raise ValueError('model staging requires this project OSS prefix')
    if not entries:
        raise ValueError('empty asset manifest')
    # Validate the complete local set before any upload, including on resume.
    for name, entry in entries.items():
        if Path(name).name != name or name in ('.', '..') or not name:
            raise ValueError('asset names must be simple filenames')
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('regular local asset required')
        if path.stat().st_size != entry['size'] or file_digest(path) != entry['sha256']:
            raise ValueError('local asset hash mismatch: ' + name)
    verified = {}
    for name, entry in entries.items():
        key = prefix + name
        # A prior successful upload is reused only after reading every byte.
        # Never overwrite an existing corrupt/different object automatically.
        if not bucket.object_exists(key):
            if upload is None:
                bucket.put_object_from_file(key, str(root / name))
            else:
                upload(key, root / name)
        for attempt in range(1, read_attempts + 1):
            sha, size = hashlib.sha256(), 0
            response = None
            try:
                response = bucket.get_object(key)
                for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                    sha.update(block)
                    size += len(block)
                    if size > entry['size']:
                        raise ValueError('remote asset larger than expected: ' + name)
                    if transfer_progress:
                        transfer_progress(name, attempt, size)
            except retry_errors:
                if attempt == read_attempts:
                    raise
                continue
            finally:
                if response is not None:
                    response.close()
            # Corruption is not a transient transport failure; never retry it.
            if size != entry['size'] or sha.hexdigest() != entry['sha256']:
                raise ValueError('remote asset readback mismatch: ' + name)
            break
        verified[name] = {**entry, 'object_key': key, 'full_readback_verified': True}
        if progress:
            progress(name)
    return verified
