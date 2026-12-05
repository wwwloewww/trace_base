"""Non-secret runtime fingerprint, runnable by the platform's Python 3.10."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys


def main():
    packages = {}
    for name in ('torch', 'torchelastic', 'transformers', 'safetensors', 'tau2',
                 'numpy', 'scipy', 'scikit-learn'):
        try:
            distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
            continue
        record = distribution.read_text('RECORD')
        packages[name] = {'version': distribution.version,
                          'location': str(Path(distribution.locate_file('')).resolve()),
                          'record_sha256': hashlib.sha256(record.encode()).hexdigest() if record else None}
    print(json.dumps({'python': sys.version, 'executable': str(Path(sys.executable).resolve()),
                      'prefix': sys.prefix, 'base_prefix': sys.base_prefix,
                      'packages': packages}, indent=2))


if __name__ == '__main__':
    main()
