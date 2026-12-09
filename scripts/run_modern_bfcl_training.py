"""Schedule six matched R1 groups and the one playbook only after pool admission.

Uses the five retained workers without preempting another task. R2 and blind
evaluation have separate gates and are never started by this coordinator.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import collect,mailboxes,oss_json,SlotBusyError
from modern_control import LOCAL,REMOTE,dispatch,capability
from run_modern_bfcl_step1 import payload,write

ORDER=('m1','unanchored-kv','unanchored-lora','dormant-lora','offline-sft-kv','offline-sft-lora','text-playbook')
PREFIX='visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/'


def received(pointer):
    plan=Path(json.loads(pointer.read_text())['plan']);record=collect(plan)
    if not record:return None
    if record['exit_code']!=0:raise RuntimeError('Training-stage task failed; scientific run not automatically repeated: '+plan.parent.name)
    if record.get('full_oss_readback_verified') is not True:raise ValueError('Unverified completion receipt')
    return plan


def idle_slots():
    slots=[]
    for slot in range(1,6):
        state=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
        if (state and state.get('stage')=='idle'
                and -60<=time.time()-state.get('time',0)<=120):slots.append(slot)
    return slots


def advance():
    statusfile=LOCAL/'bfcl-step1-coordinator-status.json'
    state={'status':'waiting_for_admitted_R1_pool','test_tasks_read':0,'paid_API_requests':0,'time':time.time()}
    if not statusfile.exists():return state
    prior=json.loads(statusfile.read_text())
    if prior.get('status')=='three_passes_exhausted_target_unmet':
        return {**state,'status':'R1_pool_admission_unmet_no_training','pool_audit':prior['pool_audit']}
    if prior.get('status')!='frozen':return state
    audit=prior['pool_audit']
    if (audit.get('status')!='frozen' or audit.get('all_requested_passes_complete') is not True
            or audit.get('archive',{}).get('full_oss_readback_verified') is not True
            or audit.get('source_role')!='train_r1'):
        raise PermissionError('Step 1 has no verified admitted train-only pool')
    pool_sha=audit['pool_manifest_sha256'];n=audit['pools']['wake_r1']['rows']
    if not 160<=n<=240 or audit['pools']['dorm_r1']['rows']!=n:raise PermissionError('Fixed R1 admission unmet')
    pool_path=str(Path(audit['pools']['wake_r1']['path']).parent/'pool-manifest.json')
    prepare=LOCAL/'bfcl-training-prepare-job.json'
    if not prepare.exists():
        for slot in idle_slots():
            try:
                plan=dispatch(slot,'cross-modern-bfcl-training-prepare-'+pool_sha[:12],
                    'modern_prepare_bfcl_training.py',['--pool-manifest',pool_path,'--pool-sha256',pool_sha],
                    spec={'phase':'admitted R1 training spec preparation','models_loaded':0},timeout=1800)
            except SlotBusyError:continue
            write(prepare,{'plan':str(plan)});break
        return {**state,'status':'preparing_admitted_R1_training','pool_manifest_sha256':pool_sha}
    prepared=received(prepare)
    if not prepared:return {**state,'status':'preparing_admitted_R1_training'}
    config=payload(prepared,'training-plan-prepared.json')
    if config.get('passed') is not True or config['pool_manifest']!={'path':pool_path,'sha256':pool_sha}:
        raise ValueError('Prepared plan does not match the admitted pool')
    running=[];complete={};pending=[];occupied=set()
    for group in ORDER:
        pointer=LOCAL/f'bfcl-training-{group}-job.json'
        if not pointer.exists():pending.append(group);continue
        plan=received(pointer)
        if not plan:
            running.append(group);occupied.add(json.loads(Path(json.loads(pointer.read_text())['plan']).read_text())['slot']);continue
        result=payload(plan,'playbook-complete.json' if group=='text-playbook' else 'training-complete.json')
        if result.get('passed') is not True or result.get('archive',{}).get('full_oss_readback_verified') is not True:
            raise ValueError('Scientific output archive has not passed full readback')
        if group=='text-playbook':
            if result['source_pool_manifest_sha256']!=pool_sha or result['generation_calls']!=1:
                raise ValueError('Playbook uses a different pool or repeated generation')
        elif (result['group']!=group or result['pool_manifest_sha256']!=pool_sha
                or result['base_selection_sha256']!=config['base_selection_sha256']
                or result['updates']!=config['jobs'][group]['expected_updates']):
            raise ValueError('Training result does not match the frozen group/schedule')
        complete[group]=result
    for slot in ([] if not pending else idle_slots()):
        if slot in occupied or not pending:continue
        group=pending[0];identity=f'cross-modern-bfcl-r1-{group}-{pool_sha[:12]}'
        if group=='text-playbook':
            script='modern_build_playbook.py';args=['--prerequisites',REMOTE+'/data/bfcl_v4_mt/base-selection.json',
                '--pool-manifest',pool_path,'--pool-sha256',pool_sha]
            env={'MODERN_PLAYBOOK_ARCHIVE':json.dumps(capability(PREFIX+f'training/{identity}.tar.gz'))}
        else:
            script='modern_train_benchmark.py';args=['--spec',config['jobs'][group]['spec']]
            env={'MODERN_TRAIN_ARCHIVE':json.dumps(capability(PREFIX+f'training/{identity}.tar.gz'))}
        try:plan=dispatch(slot,identity,script,args,extra_env=env,
            spec={'phase':'matched fixed R1 training' if group!='text-playbook' else 'single frozen train-only playbook',
                  'group':group,'pool_manifest_sha256':pool_sha,'physical_GPUs':1,'model_selection_from_dev':False},timeout=86400)
        except SlotBusyError:continue
        write(LOCAL/f'bfcl-training-{group}-job.json',{'plan':str(plan)})
        pending.pop(0);running.append(group);occupied.add(slot)
    state.update(status='R1_training_and_playbook_complete' if len(complete)==len(ORDER) else 'R1_training_running',
        pool_manifest_sha256=pool_sha,pool_manifest_path=pool_path,completed=complete,running=running,pending=pending,
        train_runs={k:v['output'] for k,v in config['jobs'].items()},playbook_manifest=config['playbook_manifest'])
    return state


def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    with (LOCAL/'bfcl-training-coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'bfcl-training-coordinator-process.json',{'pid':os.getpid(),'created':time.time(),'scope':'new BFCL admitted R1 only'})
        while True:
            try:state=advance()
            except Exception as exc:
                write(LOCAL/'bfcl-training-coordinator-status.json',{'status':'needs_attention','error_class':type(exc).__name__,'message':str(exc),'time':time.time()})
                raise
            write(LOCAL/'bfcl-training-coordinator-status.json',state)
            print(json.dumps({k:v for k,v in state.items() if k not in {'completed','pool_audit','train_runs'}}),flush=True)
            if a.once or state['status'] in {'R1_training_and_playbook_complete','R1_pool_admission_unmet_no_training'}:return
            time.sleep(30 if state['status']=='preparing_admitted_R1_training' else 600)


if __name__=='__main__':main()
