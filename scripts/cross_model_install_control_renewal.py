"""Stage scoped renewable controls, then start a receipt-gated sidecar only."""
import argparse, hashlib, json, os, subprocess, sys, zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--shared', type=Path, required=True)
    p.add_argument('--bundle', type=Path)
    p.add_argument('--bundle-sha256')
    p.add_argument('--start-slot', type=int)
    p.add_argument('--wait-for-job')
    a = p.parse_args(); a.shared.mkdir(parents=True, exist_ok=True, mode=0o700)
    if a.bundle:
        assert hashlib.sha256(a.bundle.read_bytes()).hexdigest() == a.bundle_sha256
        with zipfile.ZipFile(a.bundle) as archive:
            expected = {'cross_model_resident_executor.py'} | {f'slot{i:02d}.json' for i in range(1, 6)}
            assert set(archive.namelist()) == expected
            for name in sorted(expected):
                target = a.shared / name; pending = target.with_suffix(target.suffix + '.pending')
                pending.write_bytes(archive.read(name)); pending.chmod(0o600); pending.replace(target)
    launched = None
    if a.start_slot:
        assert a.start_slot in range(1, 6) and a.wait_for_job
        own = json.loads((a.root / 'private-control.json').read_text())
        assert own['slot'] == a.start_slot, 'Never bind another container to this slot'
        config = a.shared / f'slot{a.start_slot:02d}.json'
        assert json.loads(config.read_text())['slot'] == a.start_slot
        with (a.root / 'cross-executor-v2.log').open('ab') as log:
            child = subprocess.Popen([sys.executable, str(a.shared / 'cross_model_resident_executor.py'),
                    '--root', str(a.root), '--control', str(config), '--wait-for-job', a.wait_for_job],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        launched = child.pid
    result = {'controls_staged': bool(a.bundle), 'started_slot': a.start_slot, 'sidecar_pid': launched,
              'legacy_processes_signalled': False, 'GPU_jobs_stopped': False}
    output = os.environ.get('TRACE_JOB_OUTPUT')
    if output: (Path(output) / 'control-renewal.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
