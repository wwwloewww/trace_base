"""Drain only already-running jobs, stop B actors, keep all H20 holders."""
import concurrent.futures,fcntl,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset,publish,collect,mailboxes,oss_json

def main():
    assert (RUN/'B-user-closure.json').exists()
    lock=(RUN/'user-closure.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code=asset(ROOT/'scripts/cross_model_stop_b.py')
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        for file in (RUN/'jobs').glob('*/plan.json'):
            if not (file.parent/'retrieval.json').exists():collect(file)
        boxes=mailboxes()
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:states=list(ex.map(lambda i:oss_json(boxes[f'slot{i:02d}']['status_object']),range(1,6)))
        done=[]
        for slot,state in enumerate(states,1):
            identity=f'cross-b-user-closure-s{slot}-v1';folder=RUN/f'jobs/slot{slot:02d}-{identity}'
            receipt=folder/'retrieval.json'
            if receipt.exists():
                value=json.loads((folder/'retrieved/output/B-stop-verification.json').read_text());assert value['remaining_B_actor_or_client_pids']==[];done.append(slot);continue
            if state and state.get('stage')=='idle' and not (folder/'plan.json').exists():
                publish(slot,identity,{'cross/runtime/cross_model_stop_b.py':code},['/workspace/trace-base-closure-cuda/.venv/bin/python','/workspace/trace-base-closure-cuda/cross/runtime/cross_model_stop_b.py'],timeout=60,spec={'stage':'user-directed B closure','platform_GPU_retained':True});print('stop verification published',slot,flush=True)
        (RUN/'B-user-closure-progress.json').write_text(json.dumps({'time':time.time(),'B_actor_stop_verified_slots':done,'GPU_holders_retained':5,'new_sampling_training_evaluation_dispatched':0},indent=2)+'\n')
        if len(done)==5:print('ALL_B_ACTORS_STOPPED_H20_HOLDERS_RETAINED',flush=True);return
        time.sleep(5)
    raise TimeoutError('Closure not verified; do not claim stopped')
if __name__=='__main__':main()
