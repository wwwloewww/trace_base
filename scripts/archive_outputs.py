"""Package a stopped worker's explicit output directory or verify a readback."""
import argparse
import json
from pathlib import Path
import sys

# Standard-library recovery must work even if project dependency setup failed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trace_base.artifacts import pack_outputs, verify_archive

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source')
parser.add_argument('--archive', required=True)
parser.add_argument('--verify', action='store_true')
args = parser.parse_args()
if args.verify:
    result = verify_archive(args.archive)
else:
    if not args.source:
        parser.error('--source is required when packaging')
    result = pack_outputs(args.source, args.archive)
print(json.dumps(result, indent=2))
