"""Launch a project worker with a hard process-group timeout; no GPU submission."""
import argparse
import json
from pathlib import Path
import signal
import sys

from trace_base.watchdog import run_bounded


def interrupted(signum, frame):
    # Unwind run_bounded's finally block on scheduler termination.
    raise KeyboardInterrupt(f'watchdog received signal {signum}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout-seconds', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.timeout_seconds <= 0:
        parser.error('positive timeout and a worker command are required')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    old = signal.signal(signal.SIGTERM, interrupted)
    report = {'status': 'interrupted_or_failed'}
    try:
        report.update(run_bounded(command, timeout_seconds=args.timeout_seconds,
                                  log_path=root / 'worker.log'))
        report['status'] = 'timeout' if report['timed_out'] else ('completed' if report['returncode'] == 0 else 'worker_failed')
    finally:
        signal.signal(signal.SIGTERM, old)
        temporary = root / 'watchdog.json.pending'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(root / 'watchdog.json')
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
