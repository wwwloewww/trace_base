"""Continue the frozen protocol after initial collection; use retained slots only.

The initial coordinator remains untouched and owns retrieval while its lock is
held. This coordinator never reads unseen success scores to choose work.
"""
import fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset,collect,publish,mailboxes,oss_json,ensure_published,SlotBusyError
from build_cross_model_pools import build,candidates,PoolInsufficientError
from dispatch_cross_preflight import dispatch

REMOTE='/workspace/trace-base-closure-cuda';CROSS=REMOTE+'/cross'
GROUPS=('m1','unanchored-kv','dormant-lora','unanchored-lora')
ENV={'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}

def read(path):return json.loads(path.read_text())
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.pending');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def done(folder):
    file=folder/'retrieval.json'
    if not file.exists():return False
    row=read(file);assert row['exit_code']==0 and row['full_oss_readback_verified'],('infrastructure_failure_preserve_partial_outputs',folder.name)
    return True

def plans():return [(file,read(file)) for file in sorted((RUN/'jobs').glob('*/plan.json'))]

def find(identity):
    matches=[file.parent for file,p in plans() if p['id']==identity];assert len(matches)<=1,identity
    return matches[0] if matches else None

def is_done(identity):
    folder=find(identity);return folder is not None and done(folder)

def initial_collector_active():
    with (RUN/'initial-coordinator.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False

def idle_slots():
    policy=read(RUN/'compute-policy.json');assert policy['maximum_physical_GPUs']<=5 and policy['additional_H20_queries_or_submissions'] is False
    entries=plans();available=[]
    for slot in policy['slots']:
        state=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
        if not state or state.get('stage')!='idle' or time.time()-state['time']>120:continue
        if any(p['slot']==slot and not (f.parent/'retrieval.json').exists() for f,p in entries):continue
        available.append(slot)
    return available

def model_ready(model,slot):
    folder=RUN/f'jobs/slot{slot:02d}-cross-{model.lower()}-preflight-v1'
    if (folder/'plan.json').exists():return done(folder)
    dispatch(model,[slot]);return False

def submit(slot,identity,spec,runtime_names,extra=None,client=None):
    assert find(identity) is None
    file=RUN/'specs'/(identity+'.json');write(file,spec)
    assets={f'cross/runtime/{name}':asset(ROOT/'scripts'/name,name) for name in runtime_names}
    assets['cross/specs/'+file.name]=asset(file,file.name);assets.update(extra or {})
    argv=[REMOTE+'/.venv/bin/python',CROSS+'/runtime/'+client,'--root',CROSS,'--spec',CROSS+'/specs/'+file.name]
    if client.endswith('_client.py'):argv+=['--model',spec['model']]
    return publish(slot,identity,assets,argv,env=ENV,timeout=172800,spec=spec)

def checkpoint(model,group):
    identity=f'cross-{model.lower()}-train-{group}-v1';folder=find(identity)
    if folder is None or not done(folder):return None
    entry=RUN/'checkpoints'/f'{model}-{group}.json'
    if entry.exists():return read(entry)
    out=folder/'retrieved/output';summary=read(out/'completed.json');assert summary['passed'] and summary['group']==group
    file=out/'final.safetensors';assert hashlib.sha256(file.read_bytes()).hexdigest()==summary['checkpoint_sha256']
    training=read(out/'training.json');assert training['teacher']=='frozen_bare' and training['ema_alpha']==0 and training['skip_tokens']==0
    assert training['updates']==summary['updates'] and training['hardware'].find('H20')>=0
    if group=='m2':
        rollback=read(out/'rollback.json');assert rollback['bitwise_verified'] and rollback['exception_elements']=={'keys':0,'values':0}
    else:rollback=None
    value={'model':model,'group':group,'asset':asset(file,f'{model}-{group}-final.safetensors'),'training':training,
        'producer':{'result_object':read(folder/'plan.json')['result_object'],'archive_sha256':read(folder/'retrieval.json')['archive_sha256']},'rollback':rollback}
    if group=='m2':
        value['rollback_assets']={name:asset(out/name,name) for name in ('effective-delta-rollback.safetensors','learned-delta-fp32.safetensors')}
    write(entry,value);return value

def train(slot,model,group,round_id,protocol):
    identity=f'cross-{model.lower()}-train-{group}-v1';extra={};pools={}
    for r in range(1,round_id+1):
        manifest=read(RUN/'pools'/model/f'r{r}'/'manifest.json')
        for label in ('wake','dorm'):
            if group.startswith('unanchored') and label=='dorm':continue
            entry=manifest['assets'][label];path=f'pools/{model}/{label}_r{r}.jsonl'
            pools[f'{label}_r{r}']={'path':path,'sha256':entry['sha256']};extra['cross/'+path]=entry
    spec={'id':identity,'stage':'train','model':model,'model_revision':protocol['models'][model]['revision'],'group':group,'round':round_id,'pools':pools}
    r1=read(RUN/'pools'/model/'r1/manifest.json')
    spec['round1_pool_policy']={k:r1[k] for k in ('exhausted_fallback_used','all_available_R1_exhausted','source_train_tasks','authorized_R1_game_count','extension_protocol_sha256')}
    if round_id==2:
        r2=read(RUN/'pools'/model/'r2/manifest.json')
        spec['round2_pool_policy']={k:r2[k] for k in ('source_train_tasks','authorized_R2_game_count','round2_extension_protocol_sha256')}
        parent=checkpoint(model,'m1')['asset'];path=f'checkpoints/{model}-m1.safetensors';extra['cross/'+path]=parent;spec['parent']={'path':path,'sha256':parent['sha256']}
    return submit(slot,identity,spec,['cross_model_train.py','cross_model_policy.py'],extra,client='cross_model_train.py')

def r2_identity(model,block,index):return f'cross-{model.lower()}-collect-r2{block}-c{index:02d}-v1'

def r2_work(model,protocol):
    """Expand 160 to 256 only after the fixed first cohort finishes."""
    ids=protocol['train_r2_order'];blocks=[('a',ids[:160])]
    first=[r2_identity(model,'a',i) for i in range(10)]
    if all(is_done(identity) for identity in first):
        wakes,_,_,_=candidates(model,2)
        if len(wakes)>=60:return None,True
        blocks.append(('b',ids[160:256]))
    for block,cohort in blocks:
        for index,start in enumerate(range(0,len(cohort),16)):
            identity=r2_identity(model,block,index)
            if find(identity) is None:return (identity,cohort[start:start+16]),False
    last=[r2_identity(model,block,i) for block,cohort in blocks for i in range(len(cohort)//16)]
    return None,all(is_done(identity) for identity in last)

def collect_r2(slot,model,job,protocol):
    identity,items=job;parent=checkpoint(model,'m1')['asset'];path=f'checkpoints/{model}-m1.safetensors'
    spec={'id':identity,'stage':'collect-r2','model':model,'model_revision':protocol['models'][model]['revision'],
        'operation':'collect','carrier':'kv','checkpoint':CROSS+'/'+path,'checkpoint_sha256':parent['sha256'],'split':'train','items':items}
    return submit(slot,identity,spec,[],{'cross/'+path:parent},client='cross_model_client.py')

def final_work(model,protocol):
    for split in ('valid_seen','valid_unseen'):
        ids=protocol['eval'][split]['task_ids']
        for group in GROUPS+('m2',):
            for shard in range(4):
                identity=f'cross-{model.lower()}-final-{group}-{split.replace("valid_","")}-c{shard:02d}-v1'
                if find(identity) is None:return identity,group,split,ids[shard::4]
    return None

def eval_final(slot,model,job,protocol):
    identity,group,split,items=job;entry=checkpoint(model,group)['asset'];path=f'checkpoints/{model}-{group}.safetensors'
    spec={'id':identity,'stage':'final-eval','model':model,'model_revision':protocol['models'][model]['revision'],'group':group,
        'split':split,'items':items,'carrier':'lora' if group.endswith('lora') else 'kv',
        'checkpoint':{'path':path,'absolute_path':CROSS+'/'+path,'sha256':entry['sha256']}}
    return submit(slot,identity,spec,['cross_model_final_service.py','cross_model_final_client.py','cross_model_policy.py','cross_model_temp.py'],{'cross/'+path:entry},client='cross_model_final_client.py')

def phase(model,protocol):
    gate=RUN/(model+'-train-gate.json')
    if gate.exists() and read(gate)['stop']:return 'stopped_by_predefined_train64_gate',None
    initial=read(RUN/'initial-status.json')['phases'].get(model,'pending')
    if not initial.startswith('R1_collection_complete'):return 'initial_collection',None
    from cross_model_extension import extension
    if extension(model,protocol):
        state=RUN/(model+'-r1-extension-status.json')
        if not state.exists() or read(state)['phase']!='collection_complete':return 'extended_R1_collection',None
    manifest=RUN/'pools'/model/'r1/manifest.json'
    if not manifest.exists():build(model,1)
    missing=[group for group in GROUPS if find(f'cross-{model.lower()}-train-{group}-v1') is None]
    if missing:return 'train_r1',missing[0]
    # M1 immediately opens R2, while the other matched groups finish.
    if checkpoint(model,'m1') is None:return 'waiting_m1',None
    from cross_model_r2_extension import extension as r2_extension
    if r2_extension(model,protocol):
        state=RUN/(model+'-r2-extension-status.json')
        if not state.exists() or read(state)['phase']!='collection_complete':return 'extended_R2_collection',None
    job,complete=r2_work(model,protocol)
    if job:return 'collect_r2',job
    if not complete:return 'waiting_r2',None
    manifest=RUN/'pools'/model/'r2/manifest.json'
    if not manifest.exists():build(model,2)
    if find(f'cross-{model.lower()}-train-m2-v1') is None:return 'train_m2',None
    if not all(checkpoint(model,g) is not None for g in GROUPS+('m2',)):return 'waiting_training',None
    job=final_work(model,protocol)
    if job:return 'final_eval',job
    final=[(f,p) for f,p in plans() if (p.get('spec') or {}).get('stage')=='final-eval' and p['spec']['model']==model]
    assert len(final)==40
    return ('experiments_complete' if all(done(f.parent) for f,_ in final) else 'waiting_final'),None

def checked_phase(model,protocol):
    try:return phase(model,protocol)
    except PoolInsufficientError as error:
        write(RUN/(model+'-protocol-decision-required.json'),{'model':model,'reason':str(error),'scientific_thresholds_changed':False,'training_started':False,'other_model_continues':True})
        return 'needs_protocol_decision',None

def main():
    if (RUN/'B-user-closure.json').exists():
        print('User-directed closure guard: no new sampling, training or evaluation.',flush=True);return
    RUN.mkdir(parents=True,exist_ok=True);handle=(RUN/'pipeline.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);write(RUN/'pipeline-pid.json',{'pid':os.getpid()})
    protocol=read(RUN/'protocol.json');previous=None
    while True:
        if not initial_collector_active():
            for file,p in plans():
                if not (file.parent/'published.json').exists():ensure_published(file)
                if not (file.parent/'retrieval.json').exists():collect(file)
        phases={};work={}
        for model in 'AB':phases[model],work[model]=checked_phase(model,protocol)
        available=idle_slots()
        for slot in available:
            allowed=('A','B') if slot in (1,2,5) else ('B',)
            for model in allowed:
                if phases[model]=='needs_protocol_decision':continue
                stage,payload=checked_phase(model,protocol)
                if stage not in ('train_r1','collect_r2','train_m2','final_eval'):continue
                # Slots1/2 may retain both A and historical actors. Their B
                # inference fits; keep B's two-model training copies on3/4/5.
                if model=='B' and slot in (1,2) and stage in ('train_r1','train_m2'):continue
                try:
                    if not model_ready(model,slot):break
                    if stage=='train_r1':train(slot,model,payload,1,protocol)
                    elif stage=='collect_r2':collect_r2(slot,model,payload,protocol)
                    elif stage=='train_m2':train(slot,model,'m2',2,protocol)
                    else:eval_final(slot,model,payload,protocol)
                except SlotBusyError:break
                print(json.dumps({'dispatched':stage,'model':model,'slot':slot}),flush=True);break
        snapshot={'time':time.time(),'phases':phases,'physical_GPU_cap':5,'new_GPU_submissions':0,'old_processes_stopped':False,'blind_scores_used_for_decisions':False}
        write(RUN/'pipeline-status.json',snapshot)
        if phases!=previous:print(json.dumps(snapshot),flush=True);previous=phases
        if all(v in ('experiments_complete','stopped_by_predefined_train64_gate') for v in phases.values()):
            print('FIXED_EXPERIMENTS_COMPLETE; statistics, archive, report and dual publication remain',flush=True);return
        time.sleep(60)

if __name__=='__main__':main()
