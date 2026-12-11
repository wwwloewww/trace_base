"""Build and verify the lightweight OSS handoff for a finished A/B track."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
from pathlib import Path

from cross_model_control import bucket
from modern_report_bfcl_df import report as report_bfcl
from modern_report_tau2_local import report as report_tau2


ROOT = Path(__file__).resolve().parents[1]
OSS_BASE = 'visual-intelligence/PROJECT_OWNER/trace-base'
TRACKS = {
    'bfcl': {
        'report': report_bfcl,
        'namespace': 'bfcl-thinking-action-focused-v1',
        'evidence': 'bfcl_v4_mt',
        'files': (
            'reports/bfcl_v4_decision_focused_diagnostic.md',
            'evidence/bfcl_v4_mt/df-v1-training-final.json',
            'evidence/bfcl_v4_mt/df-v1-final-groups.json',
            'evidence/bfcl_v4_mt/df-v1-dev-metrics.json',
            'evidence/bfcl_v4_mt/df-v1-progress.json',
            'evidence/bfcl_v4_mt/df-v1-decision.json',
            'evidence/bfcl_v4_mt/df-world4-smoke.json',
            'evidence/bfcl_v4_mt/df-world4-final.json',
        ),
    },
    'tau2': {
        'report': report_tau2,
        'namespace': 'tau2-local-sim-step0-v1',
        'evidence': 'tau2_local_sim',
        'files': (
            'reports/tau2_local_sim_step0_probe.md',
            'evidence/tau2_local_sim/determinism-gate.json',
            'evidence/tau2_local_sim/determinism-raw-readback.json',
            'evidence/tau2_local_sim/determinism-evidence-archive.json',
            'evidence/tau2_local_sim/domain-inventory-and-splits.json',
            'evidence/tau2_local_sim/split-archive.json',
            'evidence/tau2_local_sim/train-only-package.json',
            'evidence/tau2_local_sim/probe-final.json',
            'evidence/tau2_local_sim/probe-counts.json',
            'evidence/tau2_local_sim/probe-lineage-readback.json',
            'evidence/tau2_local_sim/progress.json',
        ),
    },
}


def archive_track(track):
    config = TRACKS[track]
    if track == 'tau2':
        progress = json.loads((ROOT / 'evidence/tau2_local_sim/progress.json').read_text())
        if progress['status'] != 'train_probe_complete_report_and_pause':
            raise PermissionError('Complete all 70 probe rows before final archival')
    config['report']()

    buffer = io.BytesIO()
    members = {}
    with gzip.GzipFile(fileobj=buffer, mode='wb', mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as archive:
            names=config['files']
            recovery='evidence/tau2_local_sim/probe-context-recovery.json'
            if track=='tau2' and (ROOT/recovery).is_file():
                names=(*names,recovery)
            for name in names:
                data = (ROOT / name).read_bytes()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(data))
                members[name] = hashlib.sha256(data).hexdigest()
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    key = f"{OSS_BASE}/{config['namespace']}/evidence/final-summary-{digest}.tar.gz"
    storage = bucket()
    if not storage.object_exists(key):
        storage.put_object(key, data, headers={'x-oss-meta-sha256': digest})
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    returned = subprocess.run(
        ['/usr/local/bin/ossutil', 'cat', 'oss://PROJECT_BUCKET/' + key],
        env=env, check=True, capture_output=True, timeout=180,
    ).stdout
    readback, footer = returned[:len(data)], returned[len(data):]
    if (hashlib.sha256(readback).hexdigest() != digest
            or footer and not re.fullmatch(rb'\s*[0-9]+(?:\.[0-9]+)?\(s\) elapsed\s*', footer)):
        raise ValueError('Final report archive readback did not match')
    receipt = {'object_key': key, 'sha256': digest, 'bytes': len(data),
               'member_sha256': members, 'full_oss_readback_verified': True}
    path = ROOT / 'evidence' / config['evidence'] / 'final-report-archive.json'
    path.write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('track', choices=TRACKS)
    receipt = archive_track(parser.parse_args().track)
    print(json.dumps({key: receipt[key] for key in ('sha256', 'bytes', 'full_oss_readback_verified')}))
