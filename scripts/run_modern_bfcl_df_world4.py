"""Four-card M1 recovery, then return to the fixed three-group dev stop."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from modern_control import LOCAL,dispatch,capability
from cross_model_control import collect,SlotBusyError
from run_modern_bfcl_thinking_r1 import write,payload
SLOTS=[1,4,5,9]
PREFIX='visual-intelligence/PROJECT_OWNER/trace-base/bfcl-thinking-action-focused-v1/world4-recovery-v3/'


def receive(pointer,name):
    if not pointer.exists():return None
    file=Path(json.loads(pointer.read_text())['plan']);r=collect(file)
    if r is None:return None
    if r['exit_code']!=0 or not r.get('full_oss_readback_verified'):raise RuntimeError('Four-card stage failed; preserve: '+file.parent.name)
    return payload(file,name),r


def tick():
    state={'time':time.time(),'test_tasks_read':0,'paid_API_requests':0,'physical_slots':SLOTS}
    smokes=[receive(LOCAL/f'df-four-gpu-smoke-r{r}-job.json','distributed-smoke.json')for r in range(4)]
    if not all(smokes):return {**state,'status':'world4_smoke_running','completed_ranks':sum(bool(x)for x in smokes)}
    proof=[x[0]for x in smokes]
    if not all(x['passed']and x['world_size']==4 and x['rank']==r and max(x['gradient_max_abs_errors'])<1e-5 for r,x in enumerate(proof)):raise ValueError('Four-card smoke not accepted')
    write(ROOT/'evidence/bfcl_v4_mt/df-world4-smoke.json',{'ranks':proof,'control_receipts':[x[1]for x in smokes]})
    original=json.loads((LOCAL/'bfcl-df-v1-training-m1-job.json').read_text())['spec'];spec=dict(original)
    spec['output']='/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/bfcl-thinking-action-focused-v1/training/m1-world4-recovery-v3'
    spec['infrastructure_recovery']={'user_requested_all8_cards_active':True,'physical_world_size':4,'logical_batch_unchanged':True,
        'same_pool_order_seed_loss_lr_epochs_updates':True,'restart_from_initialization':True,'superseded_single_card_exit_code':-15}
    parts=[]
    for rank,slot in enumerate(SLOTS):
        pointer=LOCAL/f'bfcl-df-world4-r{rank}-job.json';part=receive(pointer,'training-complete.json');parts.append(part)
        if not pointer.exists():
            env={'MODERN_DF_SPEC':json.dumps(spec),'MODERN_DF_WORLD4_SMOKE':json.dumps(proof),
                'MODERN_TRAIN_REQUIRED_FREE_GIB':'100','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True',
                'MODERN_TRAIN_ARCHIVE':json.dumps(capability(PREFIX+f'rank{rank}-training.tar.gz'))}
            try:p=dispatch(slot,f'cross-modern-bfcl-df-world4-r{rank}-v3','modern_train_bfcl_df_world4.py',['--rank',str(rank)],extra_env=env,
                spec={'phase':'A: four-card matched M1 logical8 batch,46 updates','physical_rank':rank,'scientific_spec':spec},timeout=86400)
            except SlotBusyError:continue
            write(pointer,{'plan':str(p),'spec':spec})
    if not all(parts):return {**state,'status':'world4_training_running','completed_ranks':sum(bool(x)for x in parts)}
    ranks=[x[0]for x in parts]
    pointer=LOCAL/'bfcl-df-world4-finalize-job.json';done=receive(pointer,'training-complete.json')
    if done is None:
        if not pointer.exists():
            p=dispatch(1,'cross-modern-bfcl-df-world4-finalize-v3','modern_finalize_bfcl_df_world4.py',
                extra_env={'MODERN_DF_WORLD4_FINAL':json.dumps({'rank_reports':ranks,'archive':capability(PREFIX+'all-ranks-training-and-gradients.tar.gz'),
                    'superseded_archive':capability(PREFIX+'superseded-single-card-partial.tar.gz')})},
                spec={'phase':'A: merge disjoint draw logs and freeze identical46-step final weights'},timeout=14400)
            write(pointer,{'plan':str(p),'spec':spec})
        return {**state,'status':'world4_final_archive_preparing'}
    pointer=LOCAL/'bfcl-df-v1-training-m1-job.json';backup=LOCAL/'bfcl-df-v1-training-m1-job-superseded-single.json'
    if not backup.exists():backup.write_bytes(pointer.read_bytes())
    write(pointer,{'plan':json.loads((LOCAL/'bfcl-df-world4-finalize-job.json').read_text())['plan'],'spec':spec})
    write(ROOT/'evidence/bfcl_v4_mt/df-world4-final.json',{'training':done[0],'control_receipt':done[1],'rank_control_receipts':[x[1]for x in parts]})
    log=(LOCAL/'bfcl-df-v1-coordinator.log').open('ab')
    child=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'scripts/run_modern_bfcl_df.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    return {**state,'status':'world4_complete_returned_to_fixed_dev','dev_coordinator_pid':child.pid}


def main():
    with (LOCAL/'bfcl-df-world4.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write(LOCAL/'bfcl-df-world4-process.json',{'pid':os.getpid()})
        while True:
            r=tick();write(LOCAL/'bfcl-df-world4-status.json',r);print(json.dumps(r),flush=True)
            if r['status']=='world4_complete_returned_to_fixed_dev':return
            time.sleep(60 if r['status']=='world4_smoke_running'else 600)

if __name__=='__main__':main()
