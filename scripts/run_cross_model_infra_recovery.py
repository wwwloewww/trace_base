"""Recover temporary-storage failures on the same five retained GPU jobs.

Only incomplete task IDs are retried. Historical actors/cache and all platform
jobs remain untouched; failed attempt receipts are immutable.
"""
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset,publish,collect,mailboxes,oss_json,SlotBusyError
from cross_model_recovery import task_files

def read(path):return json.loads(path.read_text())
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);p=path.with_suffix('.pending');p.write_text(json.dumps(value,indent=2)+'\n');p.replace(path)

def restart_initial_if_absent():
    status=RUN/'initial-status.json'
    if status.exists() and all(p.startswith(('R1_collection_complete','stopped_by_')) for p in read(status)['phases'].values()):return
    p=RUN/'initial-coordinator.pid'
    if not p.exists():return
    pid=int(p.read_text());result=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    if result.returncode==0:
        assert 'run_cross_model_initial.py' in result.stdout,'PID reused; inspect rather than signalling'
        return
    # Natural exit on a newly observed infrastructure failure, never a timeout.
    log=Path('/private/tmp/trace-cross-initial.log').open('ab')
    child=subprocess.Popen([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/run_cross_model_initial.py')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print(json.dumps({'initial_coordinator_recovered_after_verified_exit':pid,'new_pid':child.pid}),flush=True)

def main():
    if (RUN/'B-user-closure.json').exists():
        print('User-directed closure guard: no new sampling, training or evaluation.',flush=True);return
    handle=(RUN/'infra-recovery.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);write(RUN/'infra-recovery-pid.json',{'pid':os.getpid()})
    cached=None
    while True:
        status=RUN/'pipeline-status.json'
        if status.exists() and all(p in ('experiments_complete','stopped_by_predefined_train64_gate') for p in read(status)['phases'].values()):return
        # Shared per-job retrieval locks avoid racing the normal collector.
        for planfile in (RUN/'jobs').glob('*/plan.json'):
            if not (planfile.parent/'retrieval.json').exists():collect(planfile)
        referenced=set()
        for file in (RUN/'jobs').glob('*/partial-recovery.json'):
            m=read(file);referenced.update(m.get('recovery_folders',[]));referenced.update(m.get('superseded_zero_data_recovery_folders',[]))
            for identity in m.get('recovery_jobs',[]):
                for plan in (RUN/'jobs').glob('slot??-'+identity+'/plan.json'):referenced.add(plan.parent.name)
        for planfile in sorted((RUN/'jobs').glob('*/plan.json')):
            folder=planfile.parent;plan=read(planfile);spec=plan.get('spec') or {};result=folder/'retrieval.json'
            if spec.get('operation')!='collect' or not result.exists() or folder.name in referenced:continue
            receipt=read(result)
            if receipt['exit_code']==0 or (folder/'partial-recovery.json').exists():continue
            error=folder/'retrieved/output/error.json'
            if not error.exists():continue
            trace=read(error)['traceback']
            if 'Disk quota exceeded' not in trace and not ('Directory not empty' in trace and '/jindofs_temp/' in trace):continue
            completed=[read(file)['task_id'] for file in task_files(folder)]
            assert len(completed)==len(set(completed));missing=[i for i in spec['items'] if i not in set(completed)]
            assert missing and set(completed)<=set(spec['items'])
            token=hashlib.sha256(plan['id'].encode()).hexdigest()[:12];identity=plan['id']+'-qfix-v1';slot=plan['slot']
            recovery_folder=f'slot{slot:02d}-{identity}'
            state={'source_folder':folder.name,'slot':slot,'model':spec['model'],'missing':missing,'id':identity,
                'restart_id':'cross-'+spec['model'].lower()+'-temp-qfix-'+token+'-v1'}
            write(RUN/'infra-recovery'/f'{token}.json',state)
            write(folder/'partial-recovery.json',{'failure_class':'temporary_disk_quota','original_archive_sha256':receipt['archive_sha256'],
                'completed_tasks_preserved':len(completed),'missing_tasks':len(missing),'recovery_folders':[recovery_folder],
                'original_receipt_unmodified':True,'scientific_parameters_changed':False})
            print(json.dumps({'registered_recovery':plan['id'],'completed_preserved':len(completed),'missing':len(missing)}),flush=True)
        for file in sorted((RUN/'infra-recovery').glob('*.json')):
            state=read(file);folder=RUN/'jobs'/state['source_folder'];original=read(folder/'plan.json');slot=state['slot'];model=state['model']
            setup=RUN/f"jobs/slot{slot:02d}-{state['restart_id']}";target=RUN/f"jobs/slot{slot:02d}-{state['id']}"
            if (target/'plan.json').exists():continue
            if not (setup/'plan.json').exists():
                heartbeat=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
                if heartbeat is None or heartbeat.get('stage')!='idle':continue
                if cached is None:cached={f'cross/runtime/{n}':asset(ROOT/'scripts'/n,n) for n in ('cross_model_temp_recovery.py','cross_model_service.py','cross_model_temp.py')}
                try:
                    publish(slot,state['restart_id'],cached,['/workspace/trace-base-closure-cuda/.venv/bin/python','/workspace/trace-base-closure-cuda/cross/runtime/cross_model_temp_recovery.py',
                        '--root','/workspace/trace-base-closure-cuda/cross','--model',model,'--failed-id',original['id']],timeout=1800,
                        spec={'stage':'current-phase failed actor scratch recovery','old_actors_and_cache_touched':False})
                except SlotBusyError:continue
                continue
            receipt=setup/'retrieval.json'
            if not receipt.exists():continue
            r=read(receipt);assert r['exit_code']==0 and r['full_oss_readback_verified'],('Recovery startup failed; do not blind-retry',setup.name)
            spec={**original['spec'],'id':state['id'],'items':state['missing'],'recovery_of':original['id'],'stage':'collect-storage-recovery'}
            specfile=RUN/'specs'/(state['id']+'.json');write(specfile,spec)
            try:
                publish(slot,state['id'],{'cross/specs/'+specfile.name:asset(specfile,specfile.name)},['/workspace/trace-base-closure-cuda/.venv/bin/python','/workspace/trace-base-closure-cuda/cross/runtime/cross_model_client.py',
                    '--root','/workspace/trace-base-closure-cuda/cross','--model',model,'--spec','/workspace/trace-base-closure-cuda/cross/specs/'+specfile.name],timeout=172800,spec=spec)
            except SlotBusyError:continue
            print(json.dumps({'recovery_dispatched':state['id'],'slot':slot,'missing':len(state['missing'])}),flush=True)
        restart_initial_if_absent()
        write(RUN/'infra-recovery-status.json',{'time':time.time(),'scope':'temporary-storage failures only','new_GPU_submissions':0,'historical_actors_stopped':False})
        time.sleep(30)

if __name__=='__main__':main()
