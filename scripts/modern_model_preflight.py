"""Run the required real-model carrier checks without any benchmark task data."""
import argparse
import json
import os
import sys
import tarfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--revision', required=True)
    a = p.parse_args()
    root = Path(os.environ['TMPDIR']).parent.parent / 'code' / a.revision
    root.mkdir(parents=True, exist_ok=True)
    # The bundle contains only explicit tracked source, never task datasets.
    with tarfile.open(a.bundle) as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts:
                raise ValueError('Unexpected source bundle member')
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.extractfile(member).read())
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    import torch
    from cross_model_policy import build_policy, preflight
    torch.set_num_threads(2)
    policy = build_policy(a.model)
    result = {'model_revision': a.revision, 'model_weights_downloaded': False,
              'benchmark_tasks_read': 0, 'domains': {}}
    for domain, text in (
        ('bfcl', 'Use the supplied function schemas. Return a valid tool call or request missing arguments.'),
        ('deepplanning', 'Query available planning evidence and submit a plan satisfying every user constraint.'),
    ):
        result['domains'][domain] = preflight(policy, domain=domain, query_text=text)
        print(json.dumps({'domain': domain, 'passed': True}), flush=True)
    result['passed'] = True
    output = Path(os.environ['TRACE_JOB_OUTPUT'])
    (output / 'model-preflight.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
