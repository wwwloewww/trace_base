"""Uniform Flash-v2 acceptance, no reuse of historical Math-SDPA attempts."""
import argparse,fcntl,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from modern_control import LOCAL,dispatch,capability
from cross_model_control import collect,bucket,SlotBusyError
from run_modern_bfcl_thinking_r1 import payload,write
from run_modern_bfcl_thinking_r2 import available
BASE='/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211'
PREFIX='visual-intelligence/PROJECT_OWNER/trace-base/tau2-local-sim-step0-v1/'


def receive(pointer):
    if not pointer.exists():return None
    plan=Path(json.loads(pointer.read_text())['plan']);receipt=collect(plan)
    if receipt is None:return None
    if receipt.get('full_oss_readback_verified')is not True:raise RuntimeError('Unverified B receipt: '+plan.parent.name)
    if receipt['exit_code']!=0:
        write(LOCAL/(pointer.stem+'-failed.json'),{'plan':str(plan),'receipt':receipt,'automatic_retry':False})
        return None
    return payload(plan,'tau2-local-complete.json'),receipt


def tick(user_profile=None):
    tag="review-v3-eof" if user_profile else "flash-v2"
    expected_driver=hashlib.sha256((ROOT/"scripts/modern_tau2_cpu_driver.py").read_bytes()).hexdigest()
    expected_helper=hashlib.sha256((ROOT/"scripts/modern_tau2_user_contract.py").read_bytes()).hexdigest()
    if user_profile:
        from modern_tau2_user_contract import AUDIT_SHA
        calibrated=json.loads((ROOT/"evidence/tau2_local_sim/auditor-calibration-v3.json").read_text())
        if not calibrated["calibration_passed"]or calibrated["audit_sha256"]!=AUDIT_SHA:raise PermissionError("Auditor calibration has not passed")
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
    eligible=[3,6,8]
    pair2=LOCAL/"tau2-pair-capable-slot2.json"
    if pair2.exists()and json.loads(pair2.read_text()).get("verified_free_GiB",0)>=100:eligible.append(2)
    una=LOCAL/'bfcl-df-v1-training-unanchored-kv-job.json'
    if una.exists()and not user_profile:
        producer=Path(json.loads(una.read_text())['plan']);r=collect(producer)
        if r and r['exit_code']==0 and not (ROOT/'evidence/bfcl_v4_mt/df-v1-final-groups.json').exists():eligible.append(9)
    expected_worker=hashlib.sha256((ROOT/'scripts/modern_tau2_model_worker.py').read_bytes()).hexdigest()
    for phase in phases:
        if phase=='determinism':slots_allowed=tuple(eligible);shards=4 if user_profile else 3
        else:
            layoutfile=LOCAL/f'tau2-local-{tag}-probe-layout.json'
            if layoutfile.exists():layout=json.loads(layoutfile.read_text())
            else:
                current=set(available());chosen=[slot for slot in eligible if slot in current]
                if len(chosen)<3:return {**result,'status':'waiting_for_three_proven_flash_GPUs'}
                layout={'slots':chosen,'shards':len(chosen),'seed':17,'frozen_before_first_probe':True,'variant':'flash-v2'}
                write(layoutfile,layout)
            slots_allowed=tuple(layout['slots']);shards=layout['shards']
        parts=[receive(LOCAL/f'tau2-local-{tag}-{phase}-s{s}-job.json')for s in range(shards)]
        failed_shards=[s for s in range(shards)if(LOCAL/f'tau2-local-{tag}-{phase}-s{s}-job-failed.json').exists()]
        if failed_shards:
            return {**result,'status':'local_simulator_execution_failed_report_and_pause',
                    'phase':phase,'failed_shards':failed_shards,'automatic_resampling':False}
        if all(parts):
            rows=[]
            for report,receipt in parts:
                if (report['phase']!=phase or report['source_package_sha256']!=package['sha256']
                    or any(report.get(k,0)!=0 for k in ('test_tasks_read','dev_tasks_read','paid_API_requests'))
                    or report['archive']['full_oss_readback_verified']is not True
                    or report.get('gpu_runtime_adapter',{}).get('worker_sha256')!=expected_worker
                    or report['gpu_runtime_adapter'].get('variant')!='flash-v2'):raise ValueError('B phase scope/archive differs')
                if user_profile and(report.get('user_profile')!=user_profile or report.get('cpu_driver_sha256')!=expected_driver
                                    or report.get('user_helper_sha256')!=expected_helper):raise ValueError('User profile/CPU driver/helper differs')
                rows+=report['pairs'if phase=='determinism'else'cases']
            if phase=='determinism':
                expected=json.loads((ROOT/'manifests/tau2_local_retail_train_scope_v1.json').read_text())['task_ids'][:10]
                if len(rows)!=10 or {r['task_id']for r in rows}!=set(expected):raise ValueError('Need exact first ten train pairs')
                messages=sum(r['user_messages']for r in rows);valid=sum(r['format_valid']for r in rows)
                gate={'pairs':10,'canonical_mismatches':sum(not r['canonical_equal']for r in rows),'reward_flips':sum(not r['reward_equal']for r in rows),
                    'quality_failed_tasks':sum(not r['quality_passed']for r in rows),'user_messages':messages,'format_valid':valid,
                    'format_valid_rate':valid/messages if messages else 0.,'source_package_sha256':package['sha256'],'user_profile':user_profile}
                gate['passed']=gate['canonical_mismatches']==0 and gate['reward_flips']==0 and gate['quality_failed_tasks']==0 and gate['format_valid_rate']>=.95
                record={'gate':gate,'pairs':rows,'sources':[r[1]for r in parts]}
                write(ROOT/f'evidence/tau2_local_sim/determinism-gate-{tag}.json',record)
                write(ROOT/'evidence/tau2_local_sim/determinism-gate.json',record)
                if not gate['passed']:return {**result,'status':'local_simulator_gate_failed_report_and_pause','gate':gate}
            else:
                write(ROOT/'evidence/tau2_local_sim/probe-final.json',{'cases':rows,'sources':[p[0]for p in parts]})
                return {**result,'status':'train_probe_complete_report_and_pause','cases':len(rows),'gate':gate}
            continue
        idle=[s for s in available()if s in slots_allowed]
        for shard in range(shards):
            pointer=LOCAL/f'tau2-local-{tag}-{phase}-s{shard}-job.json'
            if pointer.exists():continue
            if ready is None or not idle:continue
            slot=idle[0]
            identity=f'cross-modern-tau2-local-{phase}-{tag}-s{shard}-{expected_worker[:10]}'
            spec={'package':{**package,**{'get':capability(package['object_key'])['get']}},'output':BASE+f'/results/{phase}-{tag}-{expected_worker[:10]}/shard{shard}',
                  'archive':capability(PREFIX+identity+'/raw-train-only.tar.gz'),'software_ready':capability(readykey),
                  'gpu_runtime_adapter':'flash-v2','support_assets':[{'path':'data/tau2/multilingual/en/pack.yaml','sha256':'6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435'}]}
            if user_profile:spec['user_profile']=user_profile
            if gate:spec['determinism_gate']=gate
            try:job=dispatch(slot,identity,'modern_tau2_bootstrap.py',['--phase',phase,'--shard',str(shard),'--shards',str(shards)],
                extra_env={'TAU2_LOCAL_SPEC':json.dumps(spec)},spec={'phase':'B: '+phase+' train-only local models; zero paid APIs'},timeout=86400)
            except SlotBusyError:continue
            write(pointer,{'plan':str(job)});idle.remove(slot)
        return {**result,'status':phase+'_running','completed_shards':sum(p is not None for p in parts),
                'submitted_shards':sum((LOCAL/f'tau2-local-{tag}-{phase}-s{s}-job.json').exists()for s in range(shards)),
                'expected_shards':shards,'software_ready':ready is not None}


def main():
    p=argparse.ArgumentParser();p.add_argument('--review-profile',action='store_true');a=p.parse_args()
    profile=None
    if a.review_profile:
        from modern_tau2_user_contract import REVIEW_AUDIT_PROFILE_SHA
        profile={'name':'review-audit-v3','sha256':REVIEW_AUDIT_PROFILE_SHA}
    tag='review-v3-eof'if profile else'flash-v2'
    with (LOCAL/f'tau2-local-{tag}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write(LOCAL/f'tau2-local-{tag}-process.json',{'pid':os.getpid()})
        while True:
            r=tick(profile);r['runtime_variant']=tag;write(LOCAL/f'tau2-local-{tag}-status.json',r);write(ROOT/'evidence/tau2_local_sim/progress.json',r)
            print(json.dumps(r),flush=True)
            if 'report_and_pause'in r['status']:return
            time.sleep(60 if r.get('submitted_shards',0)<r.get('expected_shards',3)else 600)

if __name__=='__main__':main()
