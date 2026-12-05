"""Download terminal validation-worker archives using OSS CLI and verify contents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import subprocess

from trace_base.artifacts import verify_archive


def collect(root, workers, queue_directory='queue'):
    root = Path(root)
    with (root / 'archive-collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = []
        for receipt_path in sorted((root / queue_directory).glob('*-receipt.json')):
            run_id = receipt_path.name.removesuffix('-receipt.json')
            if not re.fullmatch(r'trace-capacity-[a-z0-9-]+', run_id):
                raise ValueError('unexpected run name')
            status_path = receipt_path.with_name(run_id + '-status.json')
            if not status_path.exists():
                continue
            status = json.loads(status_path.read_text())['data']
            if status['jobStatus'] not in {'COMPLETED', 'FAILED', 'CANCELED', 'CANCELLED'}:
                continue
            if status['jobStatus'] != 'COMPLETED' and not status.get('trainingStartTime'):
                continue
            receipt = json.loads(receipt_path.read_text())
            source = receipt['result_object']
            expected = 'oss://trace-example-bucket/visual-intelligence/example-namespace/trace-base/capacity-probes/' + run_id + '.tgz'
            if source != expected:
                raise ValueError('unexpected result object')
            jobs.append((run_id, source))

        def download(job):
            run_id, source = job
            target = root / (run_id + '.tgz')
            if target.exists():
                manifest = verify_archive(target)
                state = 'verified_existing'
            else:
                pending = target.with_suffix('.tgz.pending')
                result = subprocess.run(['/usr/local/bin/ossutil', 'cp', '-f', source, str(pending)],
                                        capture_output=True, timeout=120)
                if result.returncode:
                    return {'run_id': run_id, 'status': 'download_unavailable', 'exit_code': result.returncode}
                manifest = verify_archive(pending)
                pending.replace(target)
                state = 'downloaded_verified'
            target.with_suffix('.verified.json').write_text(json.dumps(manifest, indent=2) + '\n')
            return {'run_id': run_id, 'status': state}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(download, jobs))
        report = {'scope': 'worker_archive_integrity_not_research_success', 'results': results}
        (root / 'archive-collection.json').write_text(json.dumps(report, indent=2) + '\n')
        from collections import Counter
        print(json.dumps({'root': str(root), 'counts': dict(Counter(r['status'] for r in results))}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots', nargs='+', required=True)
    p.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    p.add_argument('--queue-directory', default='queue')
    args = p.parse_args()
    for root in args.roots:
        collect(root, args.workers, args.queue_directory)


if __name__ == '__main__':
    main()
