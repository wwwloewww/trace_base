"""Recover context-failed train-only relay shards from their archived roots."""

import argparse
import fcntl
import hashlib
import io
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path

from modern_control import LOCAL, ROOT, capability, dispatch
from cross_model_control import collect, SlotBusyError
from run_modern_tau2_flash import BASE, PREFIX
from run_modern_bfcl_thinking_r1 import payload, write

EVIDENCE = ROOT / 'evidence/tau2_local_sim'
TAG = 'review-v3-eof'
CONTEXT_ERROR = 'Context exceeds native fixed model capacity'
RELAY_ERROR = 'Invalid grounded relay trigger'


def read(path):
    return json.loads(path.read_text())


def archive_bytes(uri, sha, size):
    returned = subprocess.run(
        ['/usr/local/bin/ossutil', 'cat', uri], capture_output=True, check=True, timeout=180,
    ).stdout
    data, footer = returned[:size], returned[size:]
    if (len(data) != size or hashlib.sha256(data).hexdigest() != sha
            or (footer and not re.fullmatch(rb'\s*[0-9]+(?:\.[0-9]+)?\(s\) elapsed\s*', footer))):
        raise ValueError('Failed-shard archive did not match its receipt')
    return data


def recoverable_roots(plan, receipt, shard, count):
    descriptor = read(plan)
    failed = payload(plan, 'tau2-local-failed.json')
    if failed['phase'] != 'probe' or failed['shard'] != shard:
        raise ValueError('Failure is outside the frozen train probe')
    control = archive_bytes(descriptor['archive_object'], receipt['archive_sha256'], receipt['archive_size'])
    with tarfile.open(fileobj=io.BytesIO(control), mode='r:gz') as archive:
        log = archive.extractfile('worker.log').read().decode()
        context_failed = CONTEXT_ERROR in log and 'in judge_json' in log
        trigger_failed = RELAY_ERROR in log and 'modern_tau2_run_local.py' in log
        if not (context_failed or trigger_failed):
            raise ValueError(f'Shard {shard} did not fail in either supported relay recovery mode')
    raw = failed['archive']
    if not raw['full_oss_readback_verified']:
        raise ValueError('Original scientific archive has no readback receipt')
    data = archive_bytes('oss://PROJECT_BUCKET/'+raw['object_key'], raw['sha256'], raw['bytes'])
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        roots = json.load(archive.extractfile('roots-14b.json'))
        if roots['source_package_sha256'] != failed['source_package_sha256']:
            raise ValueError('Root provenance differs')
        hashes = {}
        for row in roots['cases']:
            name = row['tag'] + '-root.json'
            if name in hashes:
                raise ValueError('Invalid completed bare-root record')
            body = archive.extractfile(name).read()
            episode = json.loads(body)
            if (episode['role'], episode['domain'], episode['task_id'], episode['thinking'], episode['success'],
                episode['student_model']) != (
                'train', row['domain'], row['task_id'], row['thinking'], row['success'], 'student'
            ):
                raise ValueError('Archived root differs from the completed bare-root record')
            hashes[name] = hashlib.sha256(body).hexdigest()
    if len(hashes) != count:
        raise ValueError('Missing cached bare roots')
    return hashes, raw


def tick():
    gate = read(EVIDENCE/'determinism-gate.json')['gate']
    if not gate['passed'] or gate['pairs'] != 10:
        raise ValueError('The frozen ten-pair determinism/quality gate is required')
    package = read(EVIDENCE/'train-only-package.json')
    shard_count = read(LOCAL/f'tau2-local-{TAG}-probe-layout.json')['shards']
    worker_sha = hashlib.sha256((ROOT/'scripts/modern_tau2_model_worker.py').read_bytes()).hexdigest()
    helper_sha = hashlib.sha256((ROOT/'scripts/modern_tau2_user_contract.py').read_bytes()).hexdigest()
    sources = []
    pending = []
    count = 70
    for shard in range(shard_count):
        original = Path(read(LOCAL/f'tau2-local-{TAG}-probe-s{shard}-job.json')['plan'])
        receipt = collect(original)
        if receipt is None:
            pending.append(shard)
            continue
        plan = original
        if receipt['exit_code'] != 0:
            # Keep successful v1 attempts and use v2 only for terminal failures.
            older = LOCAL/f'tau2-local-probe-context-recovery-s{shard}-job.json'
            if older.exists():
                plan = Path(read(older)['plan'])
                receipt = collect(plan)
                if receipt is None:
                    pending.append(shard)
                    continue
            if receipt['exit_code'] != 0:
                pointer = LOCAL/f'tau2-local-probe-relay-recovery-s{shard}-job.json'
                if not pointer.exists():
                    hashes, prior = recoverable_roots(plan, receipt, shard, len(range(shard,count,shard_count)))
                    identity = f'cross-modern-tau2-local-probe-relay-recovery-s{shard}-v2'
                    spec={'package':{**package,'get':capability(package['object_key'])['get']},
                          'output':BASE+f'/results/probe-{TAG}-{worker_sha[:10]}/shard{shard}',
                          'archive':capability(PREFIX+identity+'/raw-train-only.tar.gz'),
                          'gpu_runtime_adapter':'flash-v2','user_profile':gate['user_profile'],
                          'determinism_gate':gate,'existing_root_hashes':hashes,'validate_relay_proposals':True,
                          'support_assets':[{'path':'data/tau2/multilingual/en/pack.yaml',
                              'sha256':'6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435'}]}
                    try:
                        job=dispatch(read(original)['slot'],identity,'modern_tau2_bootstrap.py',
                            ['--phase','probe','--shard',str(shard),'--shards',str(shard_count)],
                            extra_env={'TAU2_LOCAL_SPEC':json.dumps(spec)},
                            spec={'phase':'B: recover train-only relay proposal without regenerating roots',
                                  'shard':shard,'verified_cached_roots':len(hashes),'failed_archive':prior},
                            timeout=86400)
                    except SlotBusyError:
                        pending.append(shard)
                        continue
                    write(pointer,{'plan':str(job),'original':str(original),'preserved_attempt':str(plan),
                                   'cached_roots':len(hashes)})
                    print(json.dumps({'relay_recovered_shard_submitted':shard,'cached_roots':len(hashes)}),flush=True)
                plan=Path(read(pointer)['plan'])
                receipt=collect(plan)
                if receipt is None:
                    pending.append(shard)
                    continue
                if receipt['exit_code'] != 0:
                    raise RuntimeError(f'Recovered shard {shard} failed, inspect its preserved receipt')
        descriptor=read(plan)
        expected_driver=hashlib.sha256(subprocess.check_output([
            'git','show',descriptor['spec']['code_commit']+':scripts/modern_tau2_cpu_driver.py'
        ],cwd=ROOT)).hexdigest()
        result=payload(plan,'tau2-local-complete.json')
        if (result['phase']!='probe' or result['shard']!=shard or result['shards']!=shard_count
                or result['source_package_sha256']!=package['sha256'] or not result['archive']['full_oss_readback_verified']
                or result['gpu_runtime_adapter']['worker_sha256']!=worker_sha
                or result['cpu_driver_sha256']!=expected_driver or result['user_helper_sha256']!=helper_sha
                or result['user_profile']!=gate['user_profile'] or result['independent_test_manifest_opened']
                or any(result[k] for k in ('test_tasks_read','dev_tasks_read','paid_API_requests'))):
            raise ValueError('Probe phase, scientific inputs or runtime differ')
        sources.append(result)
    status={'time':time.time(),'runtime_variant':'review-v3-eof-context-recovery',
            'status':'probe_running','completed_shards':len(sources),'pending_shards':pending,
            'paid_API_requests':0,'test_tasks_read':0,'dev_tasks_read':0,'independent_test_manifest_opened':False}
    if not pending:
        rows=[row for source in sources for row in source['cases']]
        if len(rows)!=count or len({(r['domain'],r['task_id'],r['thinking']) for r in rows})!=count:
            raise ValueError('Recovered probe must cover the entire frozen cohort exactly once')
        write(EVIDENCE/'probe-final.json',{'cases':rows,'sources':sources})
        status.update(status='train_probe_complete_report_and_pause',cases=len(rows),gate=gate)
    write(EVIDENCE/'progress.json',status)
    write(LOCAL/'tau2-local-probe-context-recovery-status.json',status)
    print(json.dumps(status),flush=True)
    return not pending


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    with (LOCAL/'tau2-local-probe-context-recovery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not tick() and args.wait:
            time.sleep(60)


if __name__=='__main__':
    main()
