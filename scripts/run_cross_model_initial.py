"""Autonomously complete pinned Step0/Step1, without reading blind-test scores."""
import fcntl,hashlib,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset,publish,collect,oss_json,ensure_published,mailboxes as load_mailboxes,SlotBusyError
from dispatch_cross_preflight import dispatch
from cross_model_recovery import logical_done,logical_files

REMOTE='/workspace/trace-base-closure-cuda'
def read(p):return json.loads(p.read_text())
def save(p,v):
    temporary=p.with_suffix('.pending');temporary.write_text(json.dumps(v,indent=2)+'\n');temporary.replace(p)

def operation(model,slot,role,split,items,operation='eval'):
    identity=f'cross-{model.lower()}-{role}-s{slot}-v1';spec={'id':identity,'model':model,'model_revision':read(RUN/(model+'-model-assets.json'))['revision'],
        'operation':operation,'carrier':'bare','split':split,'items':items}
    file=RUN/'specs'/(identity+'.json');file.parent.mkdir(exist_ok=True);save(file,spec)
    try:return publish(slot,identity,{'cross/specs/'+file.name:asset(file,file.name)},[REMOTE+'/.venv/bin/python',REMOTE+'/cross/runtime/cross_model_client.py',
        '--root',REMOTE+'/cross','--model',model,'--spec',REMOTE+'/cross/specs/'+file.name],timeout=172800 if operation=='collect' else 86400,
        env={'OMP_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'},spec=spec)
    except __import__('oss2').exceptions.RequestError:
        print(json.dumps({'network_retry_pending':True,'model':model,'role':role}),flush=True);return None
    except SlotBusyError:return None

def folder(model,slot,role):return RUN/'jobs'/f'slot{slot:02d}-cross-{model.lower()}-{role}-s{slot}-v1'
def done(path):
    return logical_done(path)

def main():
    if (RUN/'B-user-closure.json').exists():
        print('User-directed closure guard: no new sampling, training or evaluation.',flush=True);return
    lock=(RUN/'initial-coordinator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(RUN/'initial-coordinator.pid').write_text(str(os.getpid())+'\n')
    protocol=read(RUN/'protocol.json');mailboxes=load_mailboxes();pool=ThreadPoolExecutor(max_workers=4);pending={}
    while True:
        for k,future in list(pending.items()):
            if future.done():future.result();del pending[k]
        for file in (RUN/'jobs').glob('*/plan.json'):
            if not (file.parent/'published.json').exists():
                try:ensure_published(file)
                except __import__('oss2').exceptions.RequestError:
                    print(json.dumps({'publication_retry_pending':file.parent.name}),flush=True);continue
            if not (file.parent/'retrieval.json').exists() and file.parent.name not in pending:pending[file.parent.name]=pool.submit(collect,file)
        phases={}
        for model,slots in [('A',(1,2)),('B',(3,4))]:
            initial=RUN/f'jobs/slot{slots[0]:02d}-cross-model-{model.lower()}-asset-import-v1'
            if done(initial) and not (RUN/(model+'-model-assets.json')).exists():save(RUN/(model+'-model-assets.json'),read(initial/'retrieved/output/model-assets.json'))
            if not (RUN/(model+'-model-assets.json')).exists():phases[model]='asset_import';continue
            if not all((RUN/f'jobs/slot{s:02d}-cross-{model.lower()}-preflight-v1/plan.json').exists() for s in slots):dispatch(model,slots)
            expansion_slots=(*slots,5)
            gate=RUN/(model+'-train-gate.json');r1a=[folder(model,s,'collect-r1a') for s in slots];r1b=[folder(model,s,'collect-r1b') for s in expansion_slots]
            if gate.exists() and read(gate)['stop']:
                phases[model]='stopped_by_predefined_train64_gate';continue
            dynamic=RUN/(model+'-dynamic-collection.json')
            if dynamic.exists() and read(dynamic).get('enabled'):
                phases[model]=read(dynamic)['phase'];continue
            if all(done(p) for p in r1a):
                flips=set()
                for p in r1a:
                    for file in logical_files(p):
                        row=read(file)
                        for f in row.get('flips',[]):flips.add((f['task_id'],hashlib.sha256(f['student_prompt'].encode()).hexdigest()))
                if len(flips)>=160:phases[model]='R1_collection_complete_256';continue
                if all(done(p) for p in r1b):phases[model]='R1_collection_complete_512';continue
                ids=protocol['train_r1_order'][256:512]
                schedule=RUN/(model+'-r1b-sharding.json')
                if not schedule.exists():save(schedule,{'slots':list(expansion_slots),'items_per_slot':[len(ids[r::3]) for r in range(3)],'total_distinct_new_train_games':256,'scientific_parameters_changed':False})
                assert read(schedule)['slots']==list(expansion_slots)
                for rank,slot in enumerate(expansion_slots):
                    if (folder(model,slot,'collect-r1b')/'plan.json').exists():continue
                    pre=RUN/f'jobs/slot{slot:02d}-cross-{model.lower()}-preflight-v1'
                    if not done(pre):continue
                    state=oss_json(mailboxes[f'slot{slot:02d}']['status_object'])
                    if state is None or state.get('stage')!='idle':continue
                    if operation(model,slot,'collect-r1b','train',ids[rank::3],'collect'):
                        print(json.dumps({'model':model,'slot':slot,'dispatched':'collect-r1b','tasks':len(ids[rank::3]),'retained_GPU_cap':5}),flush=True)
                phases[model]='R1_expansion_512_in_progress';continue
            for rank,slot in enumerate(slots):
                state=oss_json(mailboxes[f'slot{slot:02d}']['status_object'])
                if state is None or state.get('stage')!='idle':continue
                outstanding=[read(f) for f in (RUN/'jobs').glob(f'slot{slot:02d}-*/plan.json') if not (f.parent/'retrieval.json').exists()]
                if any(p['id']!=state.get('last_result',{}).get('id') for p in outstanding):continue
                pre=RUN/f'jobs/slot{slot:02d}-cross-{model.lower()}-preflight-v1'
                if not done(pre):continue
                assert read(pre/'retrieved/output/preflight.json')['passed']
                next_role=None
                for role,split,items,op in [('bare-seen','valid_seen',protocol['eval']['valid_seen']['task_ids'][rank::2],'eval'),
                    ('bare-unseen','valid_unseen',protocol['eval']['valid_unseen']['task_ids'][rank::2],'eval'),
                    ('train-gate','train',protocol['train_r1_order'][:64][rank::2],'eval')]:
                    if not done(folder(model,slot,role)):next_role=(role,split,items,op);break
                if next_role:
                    role,split,items,op=next_role
                    if not (folder(model,slot,role)/'plan.json').exists() and operation(model,slot,role,split,items,op):print(json.dumps({'model':model,'slot':slot,'dispatched':role,'episodes':len(items)}),flush=True)
                    continue
                if not gate.exists() and all(done(folder(model,s,'train-gate')) for s in slots):
                    rows=[]
                    for s in slots:
                        for file in (folder(model,s,'train-gate')/'retrieved/output').glob('*.json'):
                            row=read(file)
                            if 'task_id' in row:rows.append(row)
                    assert len(rows)==len({r['task_id'] for r in rows})==64;rate=sum(r['success'] for r in rows)/64
                    save(gate,{'n':64,'successes':sum(r['success'] for r in rows),'success_rate':rate,'stop':rate>.85 or rate<.02,'data_role':'official train first64 only; no dev signal'})
                if not gate.exists() or read(gate)['stop']:continue
                role='collect-r1a';ids=protocol['train_r1_order'][:256]
                if not (folder(model,slot,role)/'plan.json').exists() and operation(model,slot,role,'train',ids[rank::2],'collect'):print(json.dumps({'model':model,'slot':slot,'dispatched':role,'tasks':len(ids[rank::2])}),flush=True)
            phases.setdefault(model,'baseline_or_R1_collection')
        snapshot={'time':time.time(),'phases':phases,'old_workers_stopped':False,'old_archives_modified':False,'blind_scores_used_for_decisions':False}
        save(RUN/'initial-status.json',snapshot);print(json.dumps(snapshot),flush=True)
        if all(p.startswith(('R1_collection_complete','stopped_by_')) for p in phases.values()):print('INITIAL_PHASE_COMPLETE; training and round2 remain',flush=True);return
        time.sleep(30)

if __name__=='__main__':main()
