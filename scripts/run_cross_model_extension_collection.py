"""Collect A's authorized, pre-reserved extension one game per resident job."""
import fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset,publish,collect,mailboxes,oss_json,SlotBusyError,slot_ready
from cross_model_extension import extension
from build_cross_model_pools import candidates

REMOTE='/workspace/trace-base-closure-cuda';CROSS=REMOTE+'/cross'
def read(path):return json.loads(path.read_text())
def write(path,value):
    temporary=path.with_suffix('.pending');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
def plans():return [(p,read(p)) for p in (RUN/'jobs').glob('*/plan.json')]

def install(slot,manifest):
    identity='cross-a-extra-train-install-v1';folder=RUN/f'jobs/slot{slot:02d}-{identity}'
    if not (folder/'plan.json').exists():
        spec={'id':identity,'stage':'install extra official train only','archive_path':'assets/A-extra-train-games.zip','archive_sha256':manifest['games_asset']['sha256'],'task_ids':manifest['extra_train_order']}
        file=RUN/'specs'/(identity+'.json');write(file,spec)
        publish(slot,identity,{'cross/assets/A-extra-train-games.zip':manifest['games_asset'],'cross/runtime/cross_model_install_games.py':asset(ROOT/'scripts/cross_model_install_games.py'),
            'cross/specs/'+file.name:asset(file)},[REMOTE+'/.venv/bin/python',CROSS+'/runtime/cross_model_install_games.py','--root',CROSS,'--spec',CROSS+'/specs/'+file.name],timeout=1800,spec={'stage':'install extra official train only'})
        return False
    receipt=folder/'retrieval.json'
    if not receipt.exists():return False
    assert read(receipt)['exit_code']==0 and read(receipt)['full_oss_readback_verified']
    return True

def main():
    handle=(RUN/'extension-collection.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);write(RUN/'extension-collection-pid.json',{'pid':os.getpid()})
    protocol=read(RUN/'protocol.json');manifest=extension('A',protocol);assert manifest
    cached_receipts=None;snapshot=None;last=None
    while True:
        for file,plan in plans():
            if not (file.parent/'retrieval.json').exists():collect(file)
        signature=tuple(sorted(f.parent.name for f,p in plans() if p['id'].startswith('cross-a-collect-r1') and (f.parent/'retrieval.json').exists()))
        if signature!=cached_receipts:snapshot=candidates('A',1);cached_receipts=signature
        wakes,anchors,sources,tasks=snapshot;assert tasks<=set(manifest['train_r1_order'])
        entries=plans();active=[p for f,p in entries if p['id'].startswith('cross-a-collect-r1x-') and not (f.parent/'retrieval.json').exists()]
        exhausted=tasks==set(manifest['train_r1_order']);target=len(wakes)>=160
        complete=(target or exhausted) and not active
        state={'model':'A','phase':'collection_complete' if complete else 'collecting','completed_train_games':len(tasks),'verified_unique_flips':len(wakes),
            'all_available_R1_games':manifest['all_R1_count'],'all_available_R1_exhausted':exhausted,'R2_reserved_count':manifest['R2_reserved_count'],
            'target_flips':160,'fallback_minimum_only_after_exhaustion':100,'time':time.time(),'new_GPU_submissions':0}
        write(RUN/'A-r1-extension-status.json',state)
        key=(len(tasks),len(wakes),complete)
        if key!=last:print(json.dumps(state),flush=True);last=key
        if complete:return
        if not target:
            assigned={task for _,p in entries if p['id'].startswith('cross-a-collect-r1x-') for task in p['spec']['items']}
            pending=[i for i in manifest['extra_train_order'] if i not in tasks and i not in assigned]
            for slot in (1,2,5):
                if not pending:break
                if any(p['slot']==slot and not (f.parent/'retrieval.json').exists() for f,p in plans()):continue
                state=oss_json(mailboxes()[f'slot{slot:02d}']['status_object'])
                if not slot_ready(slot,state,plans()):continue
                try:
                    if not install(slot,manifest):continue
                    task=pending[0];identity='cross-a-collect-r1x-dyn-'+hashlib.sha256(task.encode()).hexdigest()[:20]+'-v1'
                    spec={'id':identity,'model':'A','model_revision':protocol['models']['A']['revision'],'operation':'collect','carrier':'bare','split':'train','items':[task],
                        'stage':'authorized expanded R1','extension_protocol_sha256':manifest['frozen_protocol_asset']['sha256']}
                    file=RUN/'specs'/(identity+'.json');write(file,spec)
                    publish(slot,identity,{'cross/specs/'+file.name:asset(file)},[REMOTE+'/.venv/bin/python',CROSS+'/runtime/cross_model_client.py','--root',CROSS,'--model','A','--spec',CROSS+'/specs/'+file.name],timeout=172800,spec=spec)
                    pending.pop(0);print(json.dumps({'model':'A','slot':slot,'one_game_dispatched':identity}),flush=True)
                except (SlotBusyError,__import__('oss2').exceptions.RequestError):continue
        time.sleep(5)

if __name__=='__main__':main()
