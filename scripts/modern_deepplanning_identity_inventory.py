"""Inspect only query IDs, field names and counts, not task content."""
import hashlib
import json
import os
import tarfile
from pathlib import Path


def main():
    root = Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    source = next((root / 'sources/deepplanning').glob('qwen-agent-*.tar.gz'))
    rows = []
    with tarfile.open(source) as archive:
        for member in archive:
            if '/benchmark/deepplanning/' in member.name and (
                    '/data/travelplanning_query_' in member.name or '/data/level_' in member.name):
                data = archive.extractfile(member).read()
                parsed = json.loads(data)
                if not isinstance(parsed, list): raise TypeError('Expected query list')
                ids = [str(x['id']) for x in parsed]
                rows.append({'path': member.name, 'sha256': hashlib.sha256(data).hexdigest(),
                             'count': len(parsed), 'unique_ids': len(set(ids)),
                             'field_names': sorted(parsed[0]) if parsed else []})
    result = {'query_files': rows, 'task_payload_returned': False,
              'task_payload_semantically_inspected': False}
    (Path(os.environ['TRACE_JOB_OUTPUT']) / 'deepplanning-identities.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
