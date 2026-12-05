"""Fetch reviewed OSS student assets using a private file of short-lived read URLs."""
import argparse
import json
from pathlib import Path

from trace_base.asset_download import download_assets
from trace_base.cli import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urls', required=True, help='Private JSON filename-to-signed-GET-URL mapping; never archive')
    parser.add_argument('--manifest', default='manifests/student_assets_oss.json')
    parser.add_argument('--config', default='configs/pilot.toml')
    parser.add_argument('--output', default='work/student/Qwen3-8B')
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    student = load_config(args.config)['student']
    if (manifest.get('status') != 'all_assets_uploaded_and_full_readback_verified'
            or manifest.get('bucket') != 'trace-example-bucket'
            or manifest.get('model_id') != student['model_id']
            or manifest.get('revision') != student['revision']):
        raise ValueError('reviewed OSS assets must match the frozen student')
    download_assets(args.output, manifest['files'], json.loads(Path(args.urls).read_text()),
                    manifest['revision'], progress=lambda name: print('Verified worker asset: ' + name, flush=True))
    print('Worker asset bytes verified; CUDA model loading remains separate.')


if __name__ == '__main__':
    main()
