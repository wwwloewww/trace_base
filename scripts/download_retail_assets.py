"""Restore exact frozen Retail source files from scoped project OSS read URLs."""
import argparse
import json
from pathlib import Path

from trace_base.asset_download import download_assets
from trace_base.cli import load_config
from trace_base.storage import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urls', required=True, help='Private JSON mapping of filenames to scoped GET URLs')
    parser.add_argument('--checkout', default='work/upstream/tau2-bench')
    parser.add_argument('--config', default='configs/pilot.toml')
    args = parser.parse_args()
    config = load_config(args.config)
    split = json.loads(Path(config['benchmark']['manifest']).read_text())
    assets = json.loads(Path('manifests/retail_assets_oss.json').read_text())
    revision = config['benchmark']['revision']
    if (digest({k: v for k, v in split.items() if k != 'manifest_hash'}) != split['manifest_hash']
            or assets.get('status') != 'all_retail_source_files_uploaded_and_readback_verified'
            or assets.get('bucket') != 'trace-example-bucket'
            or assets.get('benchmark_commit') != revision or split['benchmark_commit'] != revision
            or assets.get('split_manifest_hash') != split['manifest_hash']
            or set(assets['files']) != set(split['files'])):
        raise ValueError('frozen Retail asset identity mismatch')
    for name, entry in assets['files'].items():
        expected_key = 'visual-intelligence/example-namespace/trace-base/datasets/tau2/' + revision + '/retail/' + name
        if (entry['sha256'] != split['files'][name] or entry['object_key'] != expected_key
                or entry.get('full_readback_verified') is not True):
            raise ValueError('Retail source hash/object mismatch')
    root = Path(args.checkout) / 'data/tau2/domains/retail'
    download_assets(root, assets['files'], json.loads(Path(args.urls).read_text()), revision,
                    asset_kind='retail', progress=lambda name: print('Verified Retail worker file: ' + name, flush=True))
    print('Retail source restored; original split and hidden-context guards still apply.')


if __name__ == '__main__':
    main()
