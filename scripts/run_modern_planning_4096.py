"""Queue the explicitly approved single-budget planning rerun behind occupied slots."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,collect,mailboxes,oss_json,slot_ready,SlotBusyError
from modern_control import LOCAL,REMOTE,dispatch,capability


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.writing')
    pending.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');pending.replace(path)


def receive(pointer):
    if not pointer.exists():return None,None
    plan=Path(json.loads(pointer.read_text())['plan']);receipt=collect(plan)
    if receipt and receipt['exit_code']!=0:
        tail=(plan.parent/'retrieved/worker.log').read_text()[-5000:]
        raise RuntimeError(plan.parent.name+' failed: '+tail[-1200:])
    return plan,receipt


def payload(plan,name):
    files=list((plan.parent/'retrieved/output').rglob(name))
    if len(files)!=1:raise ValueError('Expected one planning receipt: '+name)
    return json.loads(files[0].read_text())


def tick():
    decision=json.loads((ROOT/'evidence/deepplanning/thinking4096-authorization.json').read_text())
    result={'time':time.time(),'status':'running','thinking_output_cap':4096,'tasks':24,'reflection_first_failed_tasks':10,
        'existing_R1_jobs_interrupted':False,'new_gpu_allocations':0,'paid_API_requests':0,'dev_tasks_read':0,'test_tasks_read':0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8)as executor:
        states=dict(executor.map(lambda p:(p[0],oss_json(p[1]['status_object'])),mailboxes().items()))
    entries=[(p,json.loads(p.read_text()))for p in (RUN/'jobs').glob('slot*-*/plan.json')]
    available=[s for s in range(1,10)if slot_ready(s,states.get(f'slot{s:02d}'),entries)]
    pointer=LOCAL/'dp-14b-think4096-reflect10-job.json';plan,receipt=receive(pointer)
    if receipt:
        report=payload(plan,'planning-step0-complete.json');baseline=json.loads((ROOT/'evidence/deepplanning/14b-thinking-probe.json').read_text())
        if (report.get('passed') is not True or report['tasks']!=24 or report['repeats']!=1
                or report['tool_output_cap']!=4096 or report['final_output_cap']!=4096 or report['thinking'] is not True
                or report['model_revision']!=decision['model_revision'] or report['split_sha256']!=decision['split_sha256']
                or [r['task_id']for r in report['rows']]!=[r['task_id']for r in baseline['rows']]
                or any(report.get(k)!=0 for k in ('paid_API_requests','dev_tasks_read','test_tasks_read'))
                or not all(c['full_oss_readback_verified'] for c in report['chunks'])):
            raise ValueError('The 4096 rerun differs from its approved cohort or scope')
        failed=[r['task_id']for r in report['rows']if not r['success']][:10]
        if [r['task_id']for r in report['reflection_probe']['rows']]!=failed:raise ValueError('Wrong first-ten-failure cohort')
        report['control_receipt']={k:receipt[k]for k in ('archive_sha256','archive_size','exit_code','full_oss_readback_verified')}
        report['execution_code_commit']=json.loads(plan.read_text())['spec']['code_commit']
        write(ROOT/'evidence/deepplanning/14b-thinking4096-probe.json',report)
        result.update(status='complete_report_required',stage='complete',bare_successes=report['successes'],bare_success_rate=report['success_rate'],
            reflection_strict_flips=report['reflection_probe']['strict_flips'],reflection_tasks=report['reflection_probe']['actual_failed_tasks'],
            bare_range_gate_passed=.1<=report['success_rate']<=.65,old_1536_bare_successes=baseline['successes'],
            old_1536_reflection_flips=baseline['reflection_probe']['strict_flips'],automatic_Step1_started=False)
        return result
    if plan is not None:
        result.update(stage='rerun_submitted',slot=json.loads(plan.read_text())['slot']);return result
    deps_pointer=LOCAL/'dp-14b-think4096-deps-job.json';deps_plan,deps_receipt=receive(deps_pointer)
    if deps_plan is None:
        if not available:
            result.update(stage='local_queue_waiting_for_first_available_retained_slot',live_occupied_slots=sum(bool(s) and s.get('stage')in('running','preparing')for s in states.values()));return result
        slot=available[0]
        try:deps_plan=dispatch(slot,'cross-modern-dp-think4096-deps-v1','modern_restore_planning_dependencies.py',spec={'phase':'verified small planning dependency restore for the approved budget rerun'},timeout=1800)
        except SlotBusyError:result['stage']='slot_changed_before_dispatch';return result
        write(deps_pointer,{'plan':str(deps_plan)});result.update(stage='restoring_worker_dependencies',slot=slot);return result
    slot=json.loads(deps_plan.read_text())['slot']
    if deps_receipt is None:result.update(stage='restoring_worker_dependencies',slot=slot);return result
    if payload(deps_plan,'deepplanning-ready.json').get('passed')is not True:raise ValueError('Worker dependency restore did not pass')
    if slot not in available:
        # collect() may just have cleared the outstanding dependency receipt;
        # do not spend a full stable polling interval on that stale snapshot.
        fresh=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
        current=[(p,json.loads(p.read_text()))for p in (RUN/'jobs').glob('slot*-*/plan.json')]
        if slot_ready(slot,fresh,current):available.append(slot)
    if slot not in available:result.update(stage='waiting_for_prepared_slot',slot=slot);return result
    identity='cross-modern-dp-14b-think4096-reflect10-v1'
    chunks=[capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/thinking4096/{identity}/chunk-{i:03d}.tar.gz')for i in range(8)]
    args=['--data-root',REMOTE+'/data/deepplanning-scene-v1','--split-decision',REMOTE+'/data/deepplanning-scene-v1/split-decision.json',
        '--phase','sweetspot','--model-size','14B','--thinking','--reflection-probe','--thinking-output-cap','4096']
    try:plan=dispatch(slot,identity,'modern_planning_step0.py',args,
        extra_env={'MODERN_PLANNING_CHUNKS':json.dumps(chunks),'MODERN_PLANNING_BUDGET_DECISION':json.dumps(decision)},
        spec={'phase':'explicitly approved 14B Thinking 4096 rerun of the same 24 R1 tasks and ten failures'},timeout=43200)
    except SlotBusyError:result['stage']='prepared_slot_changed_before_dispatch';return result
    write(pointer,{'plan':str(plan)});result.update(stage='rerun_submitted',slot=slot);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--interval',type=int,default=600);a=p.parse_args()
    with (LOCAL/'planning4096-coordinator.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write(LOCAL/'planning4096-coordinator-pid.json',{'pid':os.getpid()})
        while True:
            try:r=tick()
            except Exception as exc:
                print(json.dumps({'queue_error':type(exc).__name__,'message':str(exc)[:1400]}),flush=True)
                if a.once:raise
                r={'time':time.time(),'status':'error_requires_review','error_type':type(exc).__name__,
                    'existing_R1_jobs_interrupted':False,'new_gpu_allocations':0,'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0}
                write(LOCAL/'planning4096-progress.json',r);write(ROOT/'evidence/deepplanning/thinking4096-progress.json',r)
                return
            write(LOCAL/'planning4096-progress.json',r);write(ROOT/'evidence/deepplanning/thinking4096-progress.json',r);print(json.dumps(r),flush=True)
            if a.once or r['status']!='running':return
            time.sleep(min(30,a.interval)if r['stage']=='restoring_worker_dependencies'else a.interval)


if __name__=='__main__':main()
