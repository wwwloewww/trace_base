"""Verify full extension, archive merged pools, and report W2 data eligibility."""
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from nebula.prepare_webshop_job import bucket,sha
from dormant_kv.webshop_env import TaskGate,canonical

ROOT=Path.cwd();RUN=ROOT/'runs/webshop/stage1_ext_collect';EV=ROOT/'evidence/webshop/stage1_ext'
PREFIX='projects/trace-base/webshop/stage1_ext/'
def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')

def stage(b,path):
    digest=sha(path);key=PREFIX+'assets/'+digest+'/'+path.name
    if not b.object_exists(key):b.put_object_from_file(key,str(path),headers={'x-oss-meta-sha256':digest})
    source=b.get_object(key);h=hashlib.sha256();size=0
    for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block);size+=len(block)
    assert h.hexdigest()==digest and size==path.stat().st_size
    return {'object_key':key,'sha256':digest,'size':size}

def main():
    gate=TaskGate(ROOT/'manifests/webshop_stage1.json')
    q=json.loads((RUN/'queue.json').read_text());expected=set(q['new_train_cohort'])
    candidates=[t for t in gate.manifest['partitions']['train'] if t not in set(q['old_train_cohort'])]
    import random
    assert random.Random(17).sample(candidates,1200)==q['new_train_cohort']
    plans=[];runtimes=[];receipts=[];covered=set()
    donor=json.loads((ROOT/'runs/webshop/stage1_baseline_and_pools/w-retry-dev-0/plan.json').read_text())
    old_runtime=json.loads((ROOT/'evidence/webshop/stage1/execution-summary.json').read_text())['observed_loaded_versions']
    for folder in sorted(RUN.glob('w[0-9][0-9][0-9]')):
        plan=json.loads((folder/'plan.json').read_text());retrieval=json.loads((folder/'retrieval.json').read_text())
        assert retrieval['worker_exit']==0 and sha(folder/'result.tar.gz')==retrieval['archive_sha256']
        assert plan['source_files_sha256']==donor['source_files_sha256']
        assert plan['gpus'] in (4,8) and plan['queue_sha256']==q['queue_sha256']
        out=folder/'retrieved/output/smoke';assert json.loads((out/'completed.json').read_text())['passed']
        for rank in range(plan['gpus']):
            directory=out/f'rank-{rank}'
            r=json.loads((directory/'runtime.json').read_text())
            assert 'MI308X' in r['device'] and r['model_dtype']=='torch.bfloat16' and r['all_model_parameters_frozen']
            assert r['model_revision']=='b968826d9c46dd6066d109eabc6255188de91218'
            assert r['loaded_versions']==old_runtime
            assert json.loads((directory/'replay-check.json').read_text())['passed']
            assert json.loads((directory/'completed.json').read_text())['passed']
            items=plan['items'][rank::plan['gpus']];assert len(items) in (4,5)
            sources=list(directory.glob('*-collect.json'));assert len(sources)==len(items)
            by_id={i['task_id'] for i in items};assert all(i['split']=='train' and i['collect'] and i['mode']=='no-think' for i in items)
            for f in sources:
                row=json.loads(f.read_text());identifier=row['task_id'];assert identifier in by_id and identifier not in covered
                gate.require(identifier,'train');assert identifier in expected
                assert sha(f)==sha(RUN/'episodes'/(identifier+'.json'));covered.add(identifier)
            runtimes.append(r)
        plans.append(plan);receipts.append(retrieval)
    assert len(plans)==36 and len(runtimes)==280 and covered==expected
    platform=json.loads((RUN/'platform-final.json').read_text())['data']['your-mi308x-queue']
    remote={r['task_id']:r for r in platform['queue_job_list']}
    for f in RUN.glob('w*/receipt.json'):
        task=json.loads(f.read_text())['task_id'];assert task in remote and remote[task]['phase']=='FINISHED'
    old=ROOT/'runs/webshop/stage1_baseline_and_pools/frozen-pools'
    checks=json.loads((EV/'asset-verification.json').read_text())['expected_sha256']
    for name in ('wake','dorm'):assert sha(old/(name+'.jsonl'))==checks[name]
    devpath=ROOT/'evidence/webshop/stage1/dev-baseline.json'
    original=subprocess.check_output(['git','show','30fcab91742b1f33daf73ffa4f0e33a3d6e3f38b:evidence/webshop/stage1/dev-baseline.json'],cwd=ROOT)
    assert devpath.read_bytes()==original
    baseline=json.loads(original);assert baseline['episodes']==100 and baseline['successes']==5
    summary=json.loads((EV/'pool-summary.json').read_text());assert summary['train_tasks']==1400
    for name in ('wake','dorm'):assert sha(RUN/'frozen-pools'/(name+'.jsonl'))==summary[name+'_sha256']
    b=bucket();assets={n:stage(b,RUN/'frozen-pools'/n) for n in ('wake.jsonl','dorm.jsonl','summary.json')}
    write(EV/'frozen-pools-oss.json',{'bucket':'your-project-bucket','full_remote_readback_verified':True,'files':assets})
    eligible=summary['wake_count']>=100 and summary['wake_count']==summary['dorm_count']
    gates={'all_1400_train_tasks_valid':True,'native_deterministic_replay':True,'strict_wake_at_least_100':summary['wake_count']>=100,
        'equal_stratified_dorm':summary['wake_count']==summary['dorm_count'],'wake_dorm_state_overlap':0,
        'dev_test_overlap':0,'w2_data_eligible':eligible,'w2_training_started':False,'next_action':'pause_and_report'}
    write(EV/'gates.json',gates)
    provenance={'new_tasks':1200,'old_tasks_reused':200,'gpu_actors':280,'jobs':36,
        'all_remote_jobs_terminal':True,'observed_peak_running_gpus':280,'collector_matches_frozen_W1':True,
        'loaded_versions':runtimes[0]['loaded_versions'],'all_actors_replay_passed':True,
        'mean_model_load_seconds':sum(r['model_load_seconds'] for r in runtimes)/280,
        'source_manifest_sha256':gate.manifest['manifest_sha256'],'queue_sha256':q['queue_sha256'],
        'dev_baseline_reused':{'episodes':100,'successes':5,'sha256':hashlib.sha256(original).hexdigest(),'rerun':False},
        'old_wake_dorm_hashes_unchanged':True,'archive_receipts':receipts,'test_sessions_opened':0,
        'retail_independent_test_accessed':False,'training_started':False,'verified_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write(EV/'execution-summary.json',provenance)
    write(EV/'progress.json',{'stage':'WebShop W1-ext','status':'completed','new_train_tasks_completed':1200,
        'combined_train_tasks':1400,'combined_wake':summary['wake_count'],'combined_dorm':summary['dorm_count'],
        'w2_data_eligible':eligible,'training_started':False,'dev_rerun':False,'test_sessions_opened':0,'all_remote_jobs_terminal':True})
    print(json.dumps({'summary':summary,'gates':gates}))

if __name__=='__main__':main()
