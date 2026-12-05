"""Download SHA-pinned project assets without placing OSS credentials on workers."""
import hashlib
from pathlib import Path
import re
import urllib.parse
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _matches(path, entry):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != entry['size']:
        return False
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest() == entry['sha256']


def download_assets(directory, entries, urls, revision, *, opener=None, progress=None, asset_kind='student'):
    """Entries come from the reviewed manifest; URLs are ephemeral capabilities.

    Existing verified files resume without HTTP. A truncated download remains a
    .pending file and is restarted next time; it never becomes a usable asset.
    Invoke under the job watchdog to bound total preparation time.
    """
    if not re.fullmatch(r'[0-9a-f]{40}', revision) or not entries or set(entries) != set(urls):
        raise ValueError('complete pinned asset set required')
    if asset_kind == 'student':
        prefix = '/visual-intelligence/example-namespace/trace-base/models/Qwen3-8B/' + revision + '/'
    elif asset_kind == 'retail':
        prefix = '/visual-intelligence/example-namespace/trace-base/datasets/tau2/' + revision + '/retail/'
    else:
        raise ValueError('unsupported asset kind')
    for name, entry in entries.items():
        if (Path(name).name != name or name in ('.', '..') or not name
                or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])
                or type(entry['size']) is not int or entry['size'] <= 0):
            raise ValueError('invalid asset manifest entry')
        parsed = urllib.parse.urlsplit(urls[name])
        if (parsed.scheme != 'https'
                or parsed.netloc != 'trace-example-bucket.oss-cn-zhangjiakou.aliyuncs.com'
                or urllib.parse.unquote(parsed.path) != prefix + name or parsed.fragment):
            raise ValueError('unexpected model asset source')
    root = Path(directory)
    if root.is_symlink():
        raise ValueError('asset directory cannot be a symlink')
    root.mkdir(parents=True, exist_ok=True)
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    for name, entry in entries.items():
        target = root / name
        if target.exists() or target.is_symlink():
            if not _matches(target, entry):
                raise ValueError('existing asset integrity mismatch: ' + name)
        else:
            pending = root / (name + '.pending')
            if pending.is_symlink():
                raise ValueError('pending asset cannot be a symlink')
            try:
                with opener.open(urls[name], timeout=60) as response, pending.open('wb') as stream:
                    if response.status != 200:
                        raise ValueError('asset request did not return a full object')
                    size = 0
                    for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                        size += len(block)
                        if size > entry['size']:
                            raise ValueError('asset exceeds expected size')
                        stream.write(block)
            except Exception as exc:
                # urllib exceptions may contain signed URLs. Keep capabilities
                # out of worker tracebacks, including exception chaining.
                raise RuntimeError('asset transfer failed: ' + name + ' (' + type(exc).__name__ + ')') from None
            if not _matches(pending, entry):
                raise ValueError('downloaded asset integrity mismatch: ' + name)
            pending.replace(target)
        if progress:
            progress(name)
