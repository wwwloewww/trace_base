"""Submit prepared Gate 1B-final bundles up to the current MI308X pool capacity."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).parent
queue = 'example_research_queue_308x'
enqueue = '--queue-remaining' in sys.argv[1:]
paths = [arg for arg in sys.argv[1:] if arg != '--queue-remaining']
if any(Path(arg).name == 'eval-m2' for arg in paths):
    training = json.loads((root / 'training-summary.json').read_text())
    from release import released
    if not released(training):
        raise SystemExit('The Round-2 checkpoint did not pass its training release criteria.')
requested = sorted({p for arg in paths for p in Path(arg).glob('w*/plan.json')
                    if not (p.parent / 'submission.log').exists()})
if any(p.parent.parent.name=='eval-m2' for p in requested):
    from release import SCOPE
    for p in requested:
        plan=json.loads(p.read_text())
        if (plan['split'],plan['shards'],plan['kv_sha256'])!=(SCOPE['split'],SCOPE['shards'],SCOPE['checkpoint_sha256']):
            raise SystemExit('Round-2 evaluation plan is outside the authorized scope.')
if not requested:
    raise SystemExit('No fresh prepared bundles.')
raw = subprocess.check_output(['curl', '--noproxy', '*', '-fsSG', '--connect-timeout', '8',
                               '--max-time', '110', 'https://nebula-one-proxy.example.invalid/queue/queue_nop',
                               '--data-urlencode', f'queue_list=["{queue}"]'])
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
(root / f'pool-{stamp}.json').write_bytes(raw)
data = json.loads(raw)['data'][queue]
free = {'instant': data['guarantee_queue_detail']['free']['gpu'],
        'queuing': data['shared_queue_detail']['resource_free']['gpu']}
print('Free GPUs', free, flush=True)
def submission_order(path):
    if path.parents[1].name in ('eval-kv', 'eval-lora'):
        return 0, int(path.parent.name[1:]), path
    if path.parents[1].name.startswith('collect'):
        spec = json.loads(path.read_text())
        return 1, spec['shard'] % spec['per_family'], path
    return 0, 0, path

assignments = []
for path in sorted(requested, key=submission_order):
    plan = json.loads(path.read_text())
    spec = json.loads((Path(plan['bundle']) / 'cluster.json').read_text())
    gpu = spec['worker']['gpu'] // 100
    mode = next((candidate for candidate, count in free.items() if count >= gpu), None)
    if mode is None and enqueue:
        mode = 'queuing'
    if mode:
        assignments.append((path.parent, mode))
        free[mode] -= gpu
print(f'Submitting {len(assignments)}/{len(requested)} prepared bundles.', flush=True)
if not assignments:
    raise SystemExit('No fitting workers now.')

def submit(assignment):
    folder, mode = assignment
    command = [sys.executable, 'scripts/nebula/launch_mi308x_prepared_job.py',
               '--folder', str(folder), '--job-type', mode]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return folder, None
    return folder, result.stdout.strip() if result.returncode == 0 else None

failed = []
with ThreadPoolExecutor(max_workers=int(os.environ.get('GATE_FINAL_SUBMIT_WORKERS', '12'))) as executors:
    for folder, receipt in executors.map(submit, assignments):
        print(receipt or f'{folder}: inspect exact receipt before retry', flush=True)
        if not receipt:
            failed.append(str(folder))
if failed:
    raise SystemExit(f'{len(failed)} submissions require receipt inspection.')
