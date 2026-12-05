"""Wait through platform queueing; start the bounded coordinator after allocation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_diagnosis_queue import job_status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        p.error('coordinator command required')
    receipt = json.loads(Path(args.receipt).read_text())
    while True:
        try:
            status = job_status(receipt)['jobStatus']
        except Exception:
            time.sleep(30)
            continue
        if status == 'RUNNING':
            return subprocess.call(command)
        if status in {'COMPLETED', 'FAILED', 'CANCELED', 'CANCELLED', 'STOPPED'}:
            return 2
        time.sleep(15)


if __name__ == '__main__':
    # The remote GPU keeps running when macOS idles. Keep this coordinator
    # awake for its own lifetime so RPC requests do not stall until user wake.
    # This assertion ends with the process; it does not change system settings.
    if sys.platform == 'darwin' and os.environ.get('TRACE_COORDINATOR_AWAKE') != '1':
        os.environ['TRACE_COORDINATOR_AWAKE'] = '1'
        os.execv('/usr/bin/caffeinate', ['caffeinate', '-i', sys.executable,
                                       str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(main())
