"""Recover the missing-module diagnostic on a free prepared worker; no new model calls."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from cross_model_control import RUN,collect,mailboxes,oss_json,slot_ready,SlotBusyError
from modern_control import LOCAL,dispatch,capability
from run_modern_bfcl_thinking_r1 import write,payload


def tick():
    result={'status':'waiting_for_prepared_idle_slot','time':time.time(),'new_model_rollouts':0,
        'models_loaded':0,'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0}
    pointer=LOCAL/'dp-native-format-regrade14b4096-job.json'
    item=json.loads(pointer.read_text());plan=Path(item['plan']);receipt=collect(plan)
    if receipt is None:return {**result,'status':'native_format_diagnostic_running'}
    if receipt.get('full_oss_readback_verified') is not True:raise ValueError('Unverified diagnostic control receipt')
    if receipt['exit_code']==0:
        report=payload(plan,'native-format-regrade.json')
        if (report.get('passed') is not True or report.get('tasks')!=24 or report.get('diagnostic_only') is not True
                or report.get('original_outputs_or_scores_overwritten') is not False
                or report.get('original_reflection_cohort_and_feedback_not_regenerated') is not True
                or report.get('not_a_new_primary_admission_or_training_result') is not True
                or any(report.get(k)!=0 for k in ('new_model_rollouts','models_loaded','test_tasks_read','dev_tasks_read','paid_API_requests'))
                or not all(c.get('full_oss_readback_verified') is True for c in report['chunks'])):
            raise ValueError('Native diagnostic scope or raw archive acceptance failed')
        report['control_receipt']={k:receipt[k] for k in ('exit_code','archive_sha256','archive_size','full_oss_readback_verified')}
        write(ROOT/'evidence/deepplanning/14b-thinking4096-native-format-diagnostic.json',report)
        return {**result,'status':'complete','diagnostic_root_successes':report['diagnostic_root_successes'],
            'converted_roots':report['converted_roots'],'converted_reflections':report['converted_reflections'],
            'diagnostic_reflection_successes':report['diagnostic_reflection_successes']}
    log=(plan.parent/'retrieved/worker.log').read_text()
    if not plan.parent.name.endswith('-v1') or "No module named 'dormant_kv.planning_text_format'" not in log:
        raise RuntimeError('Unexpected diagnostic failure; do not automatically repeat it')
    # The first attempt made no model calls; preserve its receipt and create
    # exactly one versioned recovery, never overwrite a failed attempt.
    private=json.loads((RUN/'private'/(plan.parent.name+'.json')).read_text())
    env={'MODERN_PLANNING_NATIVE_REGRADE':private['env']['MODERN_PLANNING_NATIVE_REGRADE']}
    identity='cross-modern-dp-native-format-regrade14b4096-v2'
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        states=dict(executor.map(lambda p:(p[0],oss_json(p[1]['status_object'])),mailboxes().items()))
    entries=[(p,json.loads(p.read_text())) for p in (RUN/'jobs').glob('slot*-*/plan.json')]
    for slot in (3,1,4,6):
        ready=LOCAL/f'deepplanning-ready-s{slot}-job.json'
        if not ready.exists() or not slot_ready(slot,states.get(f'slot{slot:02d}'),entries):continue
        ready_plan=Path(json.loads(ready.read_text())['plan']);ready_receipt=collect(ready_plan)
        if (not ready_receipt or ready_receipt['exit_code']!=0 or ready_receipt.get('full_oss_readback_verified') is not True):continue
        env['MODERN_COLLECTION_CHUNKS']=json.dumps([capability('visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/diagnostics/'+identity+f'/chunk-{i:03d}.tar.gz') for i in range(8)])
        try:recovery=dispatch(slot,identity,'modern_planning_regrade_native.py',extra_env=env,
            spec={'phase':'recover text-only native planning diagnostic after missing runtime module',
                  'models_loaded':0,'new_model_rollouts':0},timeout=3600)
        except SlotBusyError:continue
        write(pointer,{'plan':str(recovery),'previous_plan':str(plan),'diagnostic_only':True,'new_model_rollouts':0,
            'recovery_reason':'Missing parser in legacy runtime archive; new source-inventory bundle includes it'})
        return {**result,'status':'native_format_diagnostic_running','slot':slot}
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');parser.add_argument('--interval',type=int,default=600);args=parser.parse_args()
    with (LOCAL/'planning-native-diagnostic.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'planning-native-diagnostic-process.json',{'pid':os.getpid(),'new_model_rollouts':0})
        while True:
            result=tick();write(LOCAL/'planning-native-diagnostic-status.json',result);print(json.dumps(result),flush=True)
            if args.once or result['status']=='complete':return
            time.sleep(args.interval)


if __name__=='__main__':main()
