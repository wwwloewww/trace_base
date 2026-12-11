"""Recover only the startup-memory-failed shard on a proven free pair-capable GPU."""
import fcntl,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from modern_control import LOCAL,dispatch,capability
from run_modern_bfcl_thinking_r2 import available
from cross_model_control import collect
from run_modern_bfcl_thinking_r1 import payload,write


def tick():
    pointer=LOCAL/'tau2-local-determinism-s3-job.json';old=json.loads(pointer.read_text());oldplan=Path(old['plan'])
    if oldplan.parent.name!='slot02-cross-modern-tau2-local-determinism-s3-v1':return 'already_recovered_elsewhere'
    receipt=collect(oldplan)
    if receipt is None or receipt['exit_code']==0:return 'original_shard_not_eligible'
    idle=available();target=None
    for shard,slot in [(0,8),(1,6),(2,3)]:
        if slot not in idle:continue
        other=Path(json.loads((LOCAL/f'tau2-local-determinism-s{shard}-job.json').read_text())['plan']);done=collect(other)
        if done and done['exit_code']==0 and payload(other,'tau2-local-complete.json').get('passed')is True:target=slot;break
    if target is None:return 'waiting_for_completed_pair_capable_gpu'
    backup=LOCAL/'tau2-local-determinism-s3-memory-guard-failed-job.json'
    if not backup.exists():write(backup,old)
    package=json.loads((ROOT/'evidence/tau2_local_sim/train-only-package.json').read_text())
    identity='cross-modern-tau2-local-determinism-s3-serial-recovery-v2'
    spec={'package':{**package,'get':capability(package['object_key'])['get']},
        'output':'/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/results/determinism/shard3',
        'archive':capability('visual-intelligence/PROJECT_USER/trace-base/tau2-local-sim-step0-v1/'+identity+'/raw-train-only.tar.gz'),
        'support_assets':[{'path':'data/tau2/multilingual/en/pack.yaml','sha256':'6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435'}]}
    plan=dispatch(target,identity,'modern_tau2_bootstrap.py',['--phase','determinism','--shard','3','--shards','4'],
        extra_env={'TAU2_LOCAL_SPEC':json.dumps(spec)},spec={'phase':'B recover startup-only failure on proven pair-capable H20; old services retained'},timeout=86400)
    write(pointer,{'plan':str(plan),'previous_plan':str(oldplan)});write(ROOT/'evidence/tau2_local_sim/serial-recovery.json',
        {'status':'submitted','slot':target,'shard':3,'source_package_sha256':package['sha256'],'old_services_terminated':False,
         'models_or_data_or_decoding_changed':False,'previous_failure_before_model_load':True})
    return 'submitted'


def main():
    while True:
        with (LOCAL/'tau2-s3-recovery.lock').open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);state=tick()
        print(json.dumps({'state':state}),flush=True)
        if state in ('submitted','already_recovered_elsewhere','original_shard_not_eligible'):return
        time.sleep(60)

if __name__=='__main__':main()
