"""Repartition B's unchanged train cohort into one-game resident-actor jobs.

Admit each legacy queue only after its own explicit game-boundary handover. No GPU job
is submitted/cancelled, and no completed game or trajectory is rerun.
"""
import fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset,publish,collect,mailboxes,oss_json,SlotBusyError,slot_ready
from cross_model_recovery import task_files,logical_done
from build_cross_model_pools import candidates
from dispatch_cross_preflight import dispatch

def read(p):return json.loads(p.read_text())
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)

def identity(task,block):return 'cross-b-collect-r1'+block+'-dyn-'+hashlib.sha256(task.encode()).hexdigest()[:20]+'-v1'

def plans():return [(p,read(p)) for p in (RUN/'jobs').glob('*/plan.json')]

def known_tasks(protocol):
    result={};allowed=set(protocol['train_r1_order'])
    for file,plan in plans():
        spec=plan.get('spec') or {};receipt=file.parent/'retrieval.json'
        if not plan['id'].startswith('cross-b-collect-r1') or spec.get('model')!='B' or not receipt.exists():continue
        r=read(receipt);assert r['full_oss_readback_verified']
        for output in task_files(file.parent):
            row=read(output);task=row['task_id'];assert task in allowed and task not in result
            assert row['model_revision']==protocol['models']['B']['revision'];result[task]=row
    return result

def register_handover(protocol):
    state=RUN/'B-dynamic-collection.json'
    previous=read(state) if state.exists() else None
    if previous and set(previous.get('registered_handover_slots',[]))=={3,4}:return True
    parents=[]
    for slot in (3,4):
        file=RUN/f'jobs/slot{slot:02d}-cross-b-collect-r1a-s{slot}-v1-qfix-v1/plan.json';folder=file.parent
        if not (folder/'retrieval.json').exists():continue
        receipt=read(folder/'retrieval.json')
        assert receipt['full_oss_readback_verified']
        if receipt['exit_code']!=0:
            marker=read(folder/'retrieved/output/yielded-for-repartition.json');assert marker['failure_class']=='planned_repartition'
        parents.append((slot,folder,read(file),receipt))
    if not parents:return False
    all_rows=known_tasks(protocol);assert set(all_rows)<=set(protocol['train_r1_order'])
    for slot,folder,plan,receipt in parents:
        if receipt['exit_code']==0:continue
        complete={read(p)['task_id'] for p in task_files(folder)};missing=[i for i in plan['spec']['items'] if i not in complete]
        write(folder/'partial-recovery.json',{'failure_class':'planned_repartition','original_archive_sha256':receipt['archive_sha256'],
            'completed_tasks_preserved':len(complete),'missing_tasks':len(missing),'recovery_jobs':[identity(i,'a') for i in missing],
            'original_receipt_unmodified':True,'scientific_parameters_changed':False})
    previous_slots=list(previous.get('registered_handover_slots',[])) if previous else []
    value=previous or {'enabled':True,'model':'B','phase':'R1_dynamic_first256_in_progress','target_games':256,
        'all_initial_completed_games_preserved':len(all_rows),'max_physical_GPUs':5,'new_GPU_submissions':0,'game_shard_size':1,
        'sampling_parameters_changed':False,'same_task_local_seed':101,'model_loaded_once_per_resident_actor':True}
    value['registered_handover_slots']=[slot for slot,_,_,_ in parents]
    value['completed_games_preserved_by_legacy_slot']={str(slot):len(task_files(folder)) for slot,folder,_,_ in parents}
    write(state,value)
    if previous_slots!=value['registered_handover_slots']:
        print(json.dumps({'handover_registered_slots':value['registered_handover_slots'],'completed_preserved':len(all_rows)}),flush=True)
    return True

def blocked_legacy_tasks(registered_slots):
    """Never steal any item from a queue whose actor is still finishing a game."""
    blocked=set()
    for slot in (3,4):
        if slot not in registered_slots:
            plan=read(RUN/f'jobs/slot{slot:02d}-cross-b-collect-r1a-s{slot}-v1-qfix-v1/plan.json')
            blocked.update(plan['spec']['items'])
    return blocked

def assigned_B_tasks(entries):
    return {task for _,plan in entries if plan['id'].startswith('cross-b-collect-r1') and '-dyn-' in plan['id']
            for task in (plan.get('spec') or {}).get('items',[])}

def main():
    if (RUN/'B-user-closure.json').exists():
        print('User-directed closure guard: no new sampling, training or evaluation.',flush=True);return
    handle=(RUN/'dynamic-collection.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);write(RUN/'dynamic-collection-pid.json',{'pid':os.getpid()})
    protocol=read(RUN/'protocol.json');assert read(RUN/'B-train-gate.json')['stop'] is False
    while True:
        for file,plan in plans():
            if not (file.parent/'retrieval.json').exists():collect(file)
        if not register_handover(protocol):time.sleep(10);continue
        state=read(RUN/'B-dynamic-collection.json');rows=known_tasks(protocol);target=state['target_games'];cohort=protocol['train_r1_order'][:target]
        if set(cohort)<=rows.keys():
            wakes,_,_,_=candidates('B',1)
            if target==256 and len(wakes)<160:
                state.update(target_games=512,phase='R1_dynamic_expansion512_in_progress',first256_verified_flips=len(wakes));write(RUN/'B-dynamic-collection.json',state);target=512;cohort=protocol['train_r1_order'][:512]
            else:
                state.update(phase=f'R1_collection_complete_{target}',verified_unique_flips=len(wakes),completed_games=len(rows));write(RUN/'B-dynamic-collection.json',state)
                print(json.dumps({'fixed_collection_complete':True,'games':len(rows),'flips':len(wakes)}),flush=True);return
        current=plans();assigned=assigned_B_tasks(current)
        blocked=blocked_legacy_tasks(state.get('registered_handover_slots',[]))
        pending=[i for i in cohort if i not in rows and i not in assigned and i not in blocked]
        slots=read(RUN/'compute-policy.json')['slots'];assert set(slots)<=set(range(1,6))
        # A's explicitly authorized expansion keeps its two resident home slots;
        # slot5 remains shared. No extra physical GPUs are requested.
        extension=RUN/'A-r1-extension.json';extension_state=RUN/'A-r1-extension-status.json'
        if extension.exists() and (not extension_state.exists() or read(extension_state)['phase']!='collection_complete'):
            slots=[s for s in slots if s not in (1,2)]
        for slot in slots:
            if not pending:break
            if any(p['slot']==slot and not (file.parent/'retrieval.json').exists() for file,p in plans()):continue
            heartbeat=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
            if not slot_ready(slot,heartbeat,plans()):continue
            pre=RUN/f'jobs/slot{slot:02d}-cross-b-preflight-v1'
            if not (pre/'plan.json').exists():
                try:dispatch('B',[slot])
                except (SlotBusyError,__import__('oss2').exceptions.RequestError):pass
                continue
            if not (pre/'retrieval.json').exists():continue
            assert read(pre/'retrieval.json')['exit_code']==0 and read(pre/'retrieved/output/preflight.json')['passed']
            task=pending[0];block='a' if task in set(protocol['train_r1_order'][:256]) else 'b';job=identity(task,block)
            spec={'id':job,'model':'B','model_revision':protocol['models']['B']['revision'],'operation':'collect','carrier':'bare','split':'train','items':[task],
                'stage':'dynamic-fixed-R1','logical_seed':101,'unchanged_collection_recipe':protocol['collection']}
            file=RUN/'specs'/(job+'.json');write(file,spec)
            try:publish(slot,job,{'cross/specs/'+file.name:asset(file,file.name)},['/workspace/trace-base-closure-cuda/.venv/bin/python',
                '/workspace/trace-base-closure-cuda/cross/runtime/cross_model_client.py','--root','/workspace/trace-base-closure-cuda/cross','--model','B',
                '--spec','/workspace/trace-base-closure-cuda/cross/specs/'+file.name],timeout=172800,spec=spec)
            except (SlotBusyError,__import__('oss2').exceptions.RequestError):continue
            pending.pop(0);print(json.dumps({'model':'B','slot':slot,'one_game_dispatched':job,'model_reused_after_first_load':True}),flush=True)
        state.update(completed_games=len(rows),time=time.time());write(RUN/'B-dynamic-collection.json',state);time.sleep(5)

if __name__=='__main__':main()
