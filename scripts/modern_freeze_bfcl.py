"""Opaque BFCL task partitioning on Jindo; only IDs/hashes leave the worker."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path


def main():
    base = Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    wheel = base / 'sources/bfcl/bfcl_eval-2026.3.23-py3-none-any.whl'
    root = base / 'data/bfcl_v4_mt'
    root.mkdir(parents=True, exist_ok=True)
    output = Path(os.environ['TRACE_JOB_OUTPUT'])
    # The module is an explicit code asset, independent of historical dirty code.
    sys.path.insert(0, '/workspace/trace-base-closure-cuda/cross/modern')
    from benchmark_data import canonical, freeze_manifest, stratified_split
    categories = {
        'Base': 'multi_turn_base', 'Missing Parameters': 'multi_turn_miss_param',
        'Missing Functions': 'multi_turn_miss_func', 'Long-Context': 'multi_turn_long_context',
        'Composite': 'multi_turn_composite',
    }
    rows = {}; answers = {}; sources = []
    with zipfile.ZipFile(wheel) as archive:
        for category, stem in categories.items():
            prefix = 'bfcl_eval/data/'
            question = prefix + (f'unused_datasets/question/BFCL_v4_{stem}.json' if category == 'Composite' else f'BFCL_v4_{stem}.json')
            answer = prefix + (f'unused_datasets/possible_answer/BFCL_v4_{stem}.json' if category == 'Composite' else f'possible_answer/BFCL_v4_{stem}.json')
            for filename, table in ((question, rows), (answer, answers)):
                raw = archive.read(filename)
                sources.append({'path': filename, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
                parsed = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
                if len(parsed) != 200 or len({r['id'] for r in parsed}) != 200:
                    raise ValueError(f'Expected 200 unique identities in {filename}')
                table[category] = {r['id']: r for r in parsed}
            if rows[category].keys() != answers[category].keys():
                raise ValueError('Question/answer identity mismatch')
    manifest = stratified_split({k: list(v) for k, v in rows.items()},
                                {'train_r1': 80, 'train_r2': 40, 'dev': 30, 'test': 50})
    manifest.update(benchmark='BFCL-V4 offline multi-turn', package_version='2026.3.23',
                    sources=sources, composite_source='official unused_datasets packaged release')
    split_path = root / 'bfcl_v4_mt_split.json'
    split_sha = freeze_manifest(split_path, manifest)
    for role, items in manifest['roles'].items():
        dest = root / (role + '.jsonl')
        data = b''.join((json.dumps({'task': rows[item['category']][item['id']],
                                     'answer': answers[item['category']][item['id']]},
                                    ensure_ascii=False) + '\n').encode() for item in items)
        if dest.exists():
            if dest.read_bytes() != data:
                raise ValueError('Refusing to replace frozen task partition')
        else:
            with dest.open('xb') as stream: stream.write(data)
        dest.chmod(0o400)
    # Install the pinned distribution without pulling remote/API dependencies
    # or modifying the already verified CUDA/Transformers environment.
    vendor = base / 'vendor/bfcl-2026.3.23'
    # This uv environment intentionally has no pip module. A pure-Python wheel
    # needs only its package and dist-info expanded into the isolated target.
    vendor.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Invalid wheel member')
            if not member.is_dir():
                dest = vendor / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(member))
    bundle = base / 'sources/bfcl/bfcl-frozen-partitions.tar.gz'
    with tarfile.open(bundle, 'w:gz') as archive:
        archive.add(root, arcname='bfcl_v4_mt')
    upload = json.loads(os.environ['MODERN_PARTITIONS_ARCHIVE'])
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    with bundle.open('rb') as stream:
        req = urllib.request.Request(upload['put'], data=stream, method='PUT',
                                     headers={'Content-Type': 'application/octet-stream', 'Content-Length': str(bundle.stat().st_size)})
        with urllib.request.urlopen(req, timeout=120) as response: assert response.status == 200
    h = hashlib.sha256()
    with urllib.request.urlopen(upload['get'], timeout=120) as stream:
        while block := stream.read(8 * 1024 * 1024): h.update(block)
    assert h.hexdigest() == sha
    (output / 'bfcl_v4_mt_split.json').write_bytes(canonical(manifest))
    (output / 'freeze-summary.json').write_bytes(canonical({
        'passed': True, 'split_sha256': split_sha, 'source_files': sources,
        'counts': {r: len(v) for r,v in manifest['roles'].items()},
        'partition_archive_sha256': sha, 'partition_archive_bytes': bundle.stat().st_size,
        'partition_archive_object': upload['object'], 'full_oss_readback_verified': True,
        'test_payload_returned': False, 'test_used_for_research': False,
        'package_install': 'pure-Python wheel expanded to isolated Jindo target, no dependency replacement',
        'vendor': str(vendor), 'remote_data_root': str(root)}))
    print(json.dumps({'passed': True, 'counts': {r: len(v) for r,v in manifest['roles'].items()}, 'split_sha256': split_sha}), flush=True)


if __name__ == '__main__': main()
