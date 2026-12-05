"""Acquire pinned public weights and verify every shard against official LFS hashes."""
import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from requests.exceptions import RequestException

REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'


def file_hash(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def main():
    info = HfApi(token=False).model_info('Qwen/Qwen3-8B', revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError('official revision mismatch')
    shards = [f for f in info.siblings if f.rfilename.endswith('.safetensors')]
    if not shards or any(not f.lfs for f in shards):
        raise ValueError('official shard checksum unavailable')
    expected = {f.rfilename: {'size': f.size, 'sha256': f.lfs.sha256} for f in shards}
    Path('manifests/student_weights_expected.json').write_text(json.dumps({
        'model_id': 'Qwen/Qwen3-8B', 'revision': REVISION, 'files': expected,
        'status': 'official_metadata_only_not_download_verification'}, indent=2) + '\n')
    print('Official metadata saved; downloading', len(shards), 'shards', flush=True)
    for attempt in range(3):
        try:
            root = Path(snapshot_download('Qwen/Qwen3-8B', revision=REVISION,
                allow_patterns=list(expected) + ['model.safetensors.index.json'],
                local_dir='work/student/Qwen3-8B', token=False, max_workers=2))
            break
        except RequestException as exc:
            if attempt == 2:
                raise
            print('Download interrupted:', type(exc).__name__,
                  '; resuming existing partial files, attempt', attempt + 2, 'of 3', flush=True)
            time.sleep(2 ** (attempt + 1))
    verified, tensor_files = {}, {}
    for filename, record in expected.items():
        path = root / filename
        if path.stat().st_size != record['size'] or file_hash(path) != record['sha256']:
            raise ValueError('weight integrity mismatch: ' + filename)
        with safe_open(path, framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if key in tensor_files:
                    raise ValueError('duplicate tensor across shards')
                tensor_files[key] = filename
        verified[filename] = record
        print('Verified', filename, flush=True)
    index_path = root / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())
    if index['weight_map'] != tensor_files:
        raise ValueError('weight index does not exactly match shard tensors')
    manifest = {'model_id': 'Qwen/Qwen3-8B', 'revision': REVISION,
                'status': 'all_local_shards_verified_against_official_sha256', 'files': verified,
                'index_sha256': file_hash(index_path), 'tensor_count': len(tensor_files),
                'scope': 'local_files_verified_not_gpu_loaded_or_oss_archived'}
    Path('manifests/student_weights.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('All local weights verified:', sum(r['size'] for r in verified.values()), 'bytes', flush=True)


if __name__ == '__main__':
    main()
