"""Schedule six matched R1 groups and the one playbook only after pool admission.

Uses the five retained workers without preempting another task. R2 and blind
evaluation have separate gates and are never started by this coordinator.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from cross_model_control import collect,mailboxes,oss_json,SlotBusyError
from modern_control import LOCAL,REMOTE,dispatch,capability
from run_modern_bfcl_step1 import payload,write

ORDER=('m1','unanchored-kv','unanchored-lora','dormant-lora','offline-sft-kv','offline-sft-lora','text-playbook')
PREFIX='visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/'


@dataclass
class FailedRun:
    plan: Path
    receipt: dict


def received(pointer,*,allow_failed=False):
    plan=Path(json.loads(pointer.read_text())['plan']);record=collect(plan)
    if not record:return None
    if record.get('full_oss_readback_verified') is not True:raise ValueError('Unverified completion receipt')
    if record['exit_code']!=0:
        if allow_failed:return FailedRun(plan,record)
        raise RuntimeError('Training-stage task failed; scientific run not automatically repeated: '+plan.parent.name)
    return plan


def idle_slots():
    slots=[]
    for slot in (1,2,3,4,5,6,8,9):
        if f'slot{slot:02d}' not in mailboxes():continue
        state=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
        if (state and state.get('stage')=='idle'
                and -60<=time.time()-state.get('time',0)<=120):slots.append(slot)
    return slots


def advance(*,thinking_main4=False):
    prefix='bfcl-main4' if thinking_main4 else 'bfcl'
    statusfile=LOCAL/('bfcl-main4-admission-v2-status.json' if thinking_main4 else 'bfcl-step1-coordinator-status.json')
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
    if thinking_main4:
        from dormant_kv.bfcl_admission import r1_epochs
        r1_epochs(n,audit['through_pass'],audit['admission_amendment'])
    elif not 160<=n<=240:raise PermissionError('Fixed R1 admission unmet')
    if audit['pools']['dorm_r1']['rows']!=n:raise PermissionError('Fixed R1 admission unmet')
    pool_path=str(Path(audit['pools']['wake_r1']['path']).parent/'pool-manifest.json')
    prepare=LOCAL/(prefix+'-training-prepare-job.json')
    if not prepare.exists():
        for slot in idle_slots():
            try:
                plan=dispatch(slot,'cross-modern-'+prefix+'-training-prepare-'+pool_sha[:12],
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
    running=[];complete={};failed={};pending=[];occupied=set()
    for group in ORDER:
        pointer=LOCAL/f'{prefix}-training-{group}-job.json'
        if not pointer.exists():pending.append(group);continue
        plan=received(pointer,allow_failed=True)
        if isinstance(plan,FailedRun):
            failed[group]={'plan_name':plan.plan.parent.name,'exit_code':plan.receipt['exit_code'],
                'archive_sha256':plan.receipt['archive_sha256'],'full_oss_readback_verified':True,
                'automatically_repeated':False}
            continue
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
        group=pending[0];identity=f'cross-modern-{prefix}-r1-{group}-{pool_sha[:12]}'
        if group=='text-playbook':
            script='modern_build_playbook.py';args=['--prerequisites',config.get('base_selection',{}).get('path',REMOTE+'/data/bfcl_v4_mt/base-selection.json'),
                '--pool-manifest',pool_path,'--pool-sha256',pool_sha]
            env={'MODERN_PLAYBOOK_ARCHIVE':json.dumps(capability(PREFIX+f'training/{identity}.tar.gz'))}
        else:
            script='modern_train_benchmark.py';args=['--spec',config['jobs'][group]['spec']]
            env={'MODERN_TRAIN_ARCHIVE':json.dumps(capability(PREFIX+f'training/{identity}.tar.gz'))}
        try:plan=dispatch(slot,identity,script,args,extra_env=env,
            spec={'phase':'matched fixed R1 training' if group!='text-playbook' else 'single frozen train-only playbook',
                  'group':group,'pool_manifest_sha256':pool_sha,'physical_GPUs':1,'model_selection_from_dev':False},timeout=86400)
        except SlotBusyError:continue
        write(LOCAL/f'{prefix}-training-{group}-job.json',{'plan':str(plan)})
        pending.pop(0);running.append(group);occupied.add(slot)
    status=('R1_training_and_playbook_complete' if len(complete)==len(ORDER) else
            'R1_training_finished_with_failed_groups' if len(complete)+len(failed)==len(ORDER) else
            'R1_training_running_with_failed_groups' if failed else 'R1_training_running')
    outputs={}
    for key,entry in config['jobs'].items():
        pointer=LOCAL/f'{prefix}-training-{key}-job.json'
        override=json.loads(pointer.read_text()).get('replacement_output') if pointer.exists() else None
        outputs[key]=str(Path(complete[key]['checkpoint']).parent) if key in complete else override or entry['output']
    state.update(status=status,
        pool_manifest_sha256=pool_sha,pool_manifest_path=pool_path,completed=complete,failed=failed,running=running,pending=pending,
        train_runs=outputs,playbook_manifest=config['playbook_manifest'])
    return state


def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--thinking-main4',action='store_true');a=p.parse_args()
    prefix='bfcl-main4' if a.thinking_main4 else 'bfcl'
    with (LOCAL/(prefix+'-training-coordinator.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/(prefix+'-training-coordinator-process.json'),{'pid':os.getpid(),'created':time.time(),'scope':'new BFCL admitted R1 only'})
        while True:
            try:state=advance(thinking_main4=a.thinking_main4)
            except Exception as exc:
                write(LOCAL/(prefix+'-training-coordinator-status.json'),{'status':'needs_attention','error_class':type(exc).__name__,'message':str(exc),'time':time.time()})
                raise
            write(LOCAL/(prefix+'-training-coordinator-status.json'),state)
            print(json.dumps({k:v for k,v in state.items() if k not in {'completed','pool_audit','train_runs'}}),flush=True)
            if a.once or state['status'] in {'R1_training_and_playbook_complete','R1_pool_admission_unmet_no_training','R1_training_finished_with_failed_groups'}:return
            time.sleep(30 if state['status']=='preparing_admitted_R1_training' else 600)


if __name__=='__main__':main()
