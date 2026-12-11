"""B-only retained-card queue: local determinism gate, train probe, report stop."""
import fcntl,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from modern_control import LOCAL,dispatch,capability
from cross_model_control import collect,bucket,SlotBusyError
from run_modern_bfcl_thinking_r1 import payload,write
from run_modern_bfcl_thinking_r2 import available
BASE='/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211'
PREFIX='visual-intelligence/PROJECT_USER/trace-base/tau2-local-sim-step0-v1/'


def receive(pointer):
    if not pointer.exists():return None
    plan=Path(json.loads(pointer.read_text())['plan']);receipt=collect(plan)
    if receipt is None:return None
    if receipt.get('full_oss_readback_verified')is not True:raise RuntimeError('Unverified B receipt: '+plan.parent.name)
    if receipt['exit_code']!=0:
        write(LOCAL/(pointer.stem+'-failed.json'),{'plan':str(plan),'receipt':receipt,'automatic_retry':False})
        return None
    return payload(plan,'tau2-local-complete.json'),receipt


def tick():
    result={'time':time.time(),'paid_API_requests':0,'test_tasks_read':0,'dev_tasks_read':0,'independent_test_manifest_opened':False}
    cpupointer=LOCAL/'tau2-local-sim-cpu-runtime-job.json';plan=Path(json.loads(cpupointer.read_text())['plan']);cpu=collect(plan)
    if cpu is None:return {**result,'status':'isolated_cpu_runtime_preparing'}
    if cpu['exit_code']!=0:raise RuntimeError('CPU runtime failed; inspect before recovery')
    runtime=payload(plan,'tau2-cpu-runtime.json')
    if not runtime['passed']or runtime['torch_modified']:raise ValueError('CPU runtime not accepted')
    write(ROOT/'evidence/tau2_local_sim/cpu-runtime.json',{'runtime':runtime,'control_receipt':cpu})
    package=json.loads((ROOT/'evidence/tau2_local_sim/train-only-package.json').read_text())
    readykey=PREFIX+'runtime/cpu-software-ready.json'
    try:ready=json.loads(bucket().get_object(readykey).read())
    except Exception as e:
        if getattr(e,'status',None)!=404:raise
        ready=None
    phases=['determinism','probe'];gate=None
    for phase in phases:
        if phase=='determinism':slots_allowed=(8,6,3,2);shards=4
        else:
            layoutfile=LOCAL/'tau2-local-probe-layout.json'
            if layoutfile.exists():layout=json.loads(layoutfile.read_text())
            else:
                verified=LOCAL/'tau2-pair-capable-slot2.json'
                extra=verified.exists()and json.loads(verified.read_text()).get('verified_free_GiB',0)>=100
                layout={'slots':[8,6,3]+([2]if extra else[]),'shards':4 if extra else 3,'seed':17,'frozen_before_first_probe':True}
                write(layoutfile,layout)
            slots_allowed=tuple(layout['slots']);shards=layout['shards']
        parts=[receive(LOCAL/f'tau2-local-{phase}-s{s}-job.json')for s in range(shards)]
        if all(parts):
            rows=[]
            for report,receipt in parts:
                if (report['phase']!=phase or report['source_package_sha256']!=package['sha256']
                    or any(report.get(k,0)!=0 for k in ('test_tasks_read','dev_tasks_read','paid_API_requests'))
                    or report['archive']['full_oss_readback_verified']is not True):raise ValueError('B phase scope/archive differs')
                rows+=report['pairs'if phase=='determinism'else'cases']
            if phase=='determinism':
                expected=json.loads((ROOT/'manifests/tau2_local_retail_train_scope_v1.json').read_text())['task_ids'][:10]
                if len(rows)!=10 or {r['task_id']for r in rows}!=set(expected):raise ValueError('Need exact first ten train pairs')
                messages=sum(r['user_messages']for r in rows);valid=sum(r['format_valid']for r in rows)
                gate={'pairs':10,'canonical_mismatches':sum(not r['canonical_equal']for r in rows),'reward_flips':sum(not r['reward_equal']for r in rows),
                    'quality_failed_tasks':sum(not r['quality_passed']for r in rows),'user_messages':messages,'format_valid':valid,
                    'format_valid_rate':valid/messages if messages else 0.,'source_package_sha256':package['sha256']}
                gate['passed']=gate['canonical_mismatches']==0 and gate['reward_flips']==0 and gate['quality_failed_tasks']==0 and gate['format_valid_rate']>=.95
                write(ROOT/'evidence/tau2_local_sim/determinism-gate.json',{'gate':gate,'pairs':rows,'sources':[r[1]for r in parts]})
                if not gate['passed']:return {**result,'status':'local_simulator_gate_failed_report_and_pause','gate':gate}
            else:
                write(ROOT/'evidence/tau2_local_sim/probe-final.json',{'cases':rows,'sources':[p[0]for p in parts]})
                return {**result,'status':'train_probe_complete_report_and_pause','cases':len(rows),'gate':gate}
            continue
        idle=[s for s in available()if s in slots_allowed]
        for shard in range(shards):
            pointer=LOCAL/f'tau2-local-{phase}-s{shard}-job.json'
            if pointer.exists():continue
            if phase=='determinism'and shard==0:
                if 8 not in idle:continue
                slot=8
            else:
                if ready is None:continue
                candidates=[s for s in idle if s in (2,3,6)]if phase=='determinism'else idle
                if not candidates:continue
                slot=candidates[0]
            identity=f'cross-modern-tau2-local-{phase}-s{shard}-v1'
            spec={'package':{**package,**{'get':capability(package['object_key'])['get']}},'output':BASE+f'/results/{phase}/shard{shard}',
                  'archive':capability(PREFIX+identity+'/raw-train-only.tar.gz'),'software_ready':capability(readykey)}
            if gate:spec['determinism_gate']=gate
            try:job=dispatch(slot,identity,'modern_tau2_bootstrap.py',['--phase',phase,'--shard',str(shard),'--shards',str(shards)],
                extra_env={'TAU2_LOCAL_SPEC':json.dumps(spec)},spec={'phase':'B: '+phase+' train-only local models; zero paid APIs'},timeout=86400)
            except SlotBusyError:continue
            write(pointer,{'plan':str(job)});idle.remove(slot)
        return {**result,'status':phase+'_running','completed_shards':sum(p is not None for p in parts),
                'submitted_shards':sum((LOCAL/f'tau2-local-{phase}-s{s}-job.json').exists()for s in range(shards)),
                'expected_shards':shards,'software_ready':ready is not None}


def main():
    with (LOCAL/'tau2-local-sim.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write(LOCAL/'tau2-local-sim-process.json',{'pid':os.getpid()})
        while True:
            r=tick();write(LOCAL/'tau2-local-sim-status.json',r);write(ROOT/'evidence/tau2_local_sim/progress.json',r)
            print(json.dumps(r),flush=True)
            if 'report_and_pause'in r['status']:return
            time.sleep(60 if r.get('submitted_shards',0)<4 else 600)

if __name__=='__main__':main()
