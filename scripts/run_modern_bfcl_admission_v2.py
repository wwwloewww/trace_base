"""Apply the main-four amendment after the existing collection; never restart it."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from dormant_kv.bfcl_admission import AMENDMENT,AMENDMENT_SHA,ORIGINAL_PROTOCOL_SHA
from cross_model_control import RUN,collect,mailboxes,oss_json,slot_ready,SlotBusyError
from modern_control import LOCAL,dispatch,capability
from run_modern_bfcl_thinking_r1 import payload,write


def tick():
    state={'status':'waiting_for_complete_R1_collection','time':time.time(),
        'admission_amendment_sha256':AMENDMENT_SHA,'existing_processes_stopped':0,
        'new_rollouts':0,'test_tasks_read':0,'dev_tasks_read':0,'automatic_training_started':False}
    pointer=LOCAL/'bfcl-main4-admission-v2-audit-job.json'
    if pointer.exists():
        plan=Path(json.loads(pointer.read_text())['plan']);receipt=collect(plan)
        if receipt is None:return {**state,'status':'amended_pool_audit_running'}
        if receipt['exit_code']!=0 or receipt['full_oss_readback_verified'] is not True:
            raise RuntimeError('Amended audit failed; preserve this attempt and inspect its OSS log')
        report=payload(plan,'thinking-r1-audit.json')
        if (report.get('admission_amendment')!=AMENDMENT or report.get('admission_amendment_sha256')!=AMENDMENT_SHA
                or report.get('protocol_sha256')!=ORIGINAL_PROTOCOL_SHA):raise ValueError('Wrong amendment receipt')
        state.update(status=report['status'],pool_audit=report,pool_audit_receipt=receipt)
        write(ROOT/'evidence/bfcl_v4_mt/thinking-r1-amended-pool-status.json',state)
        return state
    config=json.loads((LOCAL/'bfcl-thinking-r1-config.json').read_text())
    existing=list(LOCAL.glob('thinking-r1-collect-p*-s*-job.json'))
    if not existing:return state
    number=max(int(p.name.split('-p')[1].split('-')[0]) for p in existing)
    # The low-count admission is available only after all three full scans.
    if number<2:return state
    expected={r['id'] for r in config['definition']['split']['roles']['train_r1']}
    for prior in range(number+1):
        rows=[]
        for shard in range(8):
            file=LOCAL/f'thinking-r1-collect-p{prior}-s{shard}-job.json'
            if not file.exists():return state
            plan=Path(json.loads(file.read_text())['plan']);receipt=collect(plan)
            if receipt is None:return state
            if receipt['exit_code']!=0 or receipt['full_oss_readback_verified'] is not True:
                raise RuntimeError('Collection must be recovered before amended admission')
            report=payload(plan,'thinking-r1-complete.json')
            if report['protocol_sha256']!=ORIGINAL_PROTOCOL_SHA or report['reflection_pass']!=prior:
                raise ValueError('Collection protocol changed')
            if not all(c.get('full_oss_readback_verified') is True for c in report['chunks']):
                raise ValueError('Raw collection chunks are not fully verified')
            rows+=report['rows']
        if len(rows)!=len(expected) or {r['task_id'] for r in rows}!=expected:
            raise ValueError('Incomplete or overlapping original task cohort')
        expected-={r['task_id'] for r in rows if r['root_success'] or r['strict_flip']}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        states=dict(executor.map(lambda p:(p[0],oss_json(p[1]['status_object'])),mailboxes().items()))
    entries=[(p,json.loads(p.read_text())) for p in (RUN/'jobs').glob('slot*-*/plan.json')]
    identity='cross-modern-bfcl-main4-admission-v2-p2'
    for slot in (1,2,3,4,5,6,8,9):
        if not slot_ready(slot,states.get(f'slot{slot:02d}'),entries):continue
        env={'MODERN_BFCL_THINKING_R1_CONFIG':json.dumps(config),
            'MODERN_BFCL_ADMISSION_AMENDMENT':json.dumps(AMENDMENT),
            'MODERN_POOL_ARCHIVE':json.dumps(capability('visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/thinking-r1/'+identity+'/frozen-pools.tar.gz'))}
        try:plan=dispatch(slot,identity,'modern_bfcl_thinking_r1.py',['--mode','audit','--reflection-pass','2'],
            extra_env=env,spec={'phase':'user-approved main-four admission amendment','models_loaded':0,
                'admission_amendment_sha256':AMENDMENT_SHA},timeout=1800)
        except SlotBusyError:continue
        write(pointer,{'plan':str(plan),'slot':slot});return {**state,'status':'amended_pool_audit_running'}
    return {**state,'status':'waiting_for_idle_retained_slot_for_audit'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--interval',type=int,default=600);a=p.parse_args()
    with (LOCAL/'bfcl-main4-admission-v2.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'bfcl-main4-admission-v2-process.json',{'pid':os.getpid(),'amendment_sha256':AMENDMENT_SHA})
        while True:
            state=tick();write(LOCAL/'bfcl-main4-admission-v2-status.json',state)
            print(json.dumps({k:v for k,v in state.items() if k not in ('pool_audit','pool_audit_receipt')}),flush=True)
            if a.once or state['status'] in ('frozen','three_passes_exhausted_target_unmet'):return
            time.sleep(a.interval)


if __name__=='__main__':main()
