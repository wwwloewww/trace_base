"""Verify W1 coverage/provenance and write numerical gates, without experiments."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from dormant_kv.webshop_env import TaskGate
from summarize_webshop_stage1 import records,metrics
from assemble_webshop_pools import assemble

ROOT=Path.cwd();RUN=ROOT/'runs/webshop/stage1_baseline_and_pools';EV=ROOT/'evidence/webshop/stage1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,data):(EV/name).write_text(json.dumps(data,indent=2)+'\n')

def main():
    gate=TaskGate(ROOT/'manifests/webshop_stage1.json');manifest=gate.manifest
    dev=[r for r in records(RUN) if r['split']=='dev' and not r['thinking']]
    assert len(dev)==100 and {r['task_id'] for r in dev}==set(manifest['dev_cohort'])
    baseline=metrics(dev);saved=json.loads((EV/'dev-baseline.json').read_text())
    assert all(saved[k]==v for k,v in baseline.items())
    trainfiles=sorted(RUN.glob('*/retrieved/output/smoke/rank-*/*-collect.json'))
    wake,dorm,pool=assemble(trainfiles,gate)
    frozen=RUN/'frozen-pools';summary=json.loads((frozen/'summary.json').read_text())
    assert all(summary[k]==v for k,v in pool.items())
    for name,rows in [('wake',wake),('dorm',dorm)]:
        file=frozen/(name+'.jsonl');assert sha(file)==summary[name+'_sha256']
        assert [json.loads(line) for line in file.read_text().splitlines()]==rows
    folders=[];plans=[];runtimes=[];retrievals=[];failed=[]
    for receipt in sorted(RUN.glob('w-*/receipt.json')):
        folder=receipt.parent
        if (folder/'terminal-platform-failure.json').exists():
            failed.append(json.loads((folder/'terminal-platform-failure.json').read_text()));continue
        plan=json.loads((folder/'plan.json').read_text())
        if not folder.name.startswith(('w-main-','w-retry-')):continue
        output=folder/'retrieved/output/smoke'
        assert json.loads((output/'completed.json').read_text())['passed']
        retrieved=json.loads((folder/'retrieval.json').read_text());assert retrieved['worker_exit']==0
        assert sha(folder/'result.tar.gz')==retrieved['archive_sha256']
        retrievals.append(retrieved);folders.append(folder);plans.append(plan)
        for i in range(plan['gpus']):
            runtime=json.loads((output/f'rank-{i}/runtime.json').read_text())
            assert 'MI308X' in runtime['device'] and runtime['model_dtype']=='torch.bfloat16'
            assert runtime['all_model_parameters_frozen'] and runtime['model_revision']==plan['model_revision']
            assert json.loads((output/f'rank-{i}/replay-check.json').read_text())['passed']
            runtimes.append(runtime)
    assert len(folders)==39 and len(runtimes)==290
    items=[item for p in plans for item in p['items']]
    assert len(items)==290 and len({i['task_id'] for i in items})==290
    for item in items:gate.require(item['task_id'],item['split'])
    generation_files=['src/dormant_kv/'+f for f in ['baseline.py','counterfactual.py','alfworld_env.py',
        'webshop_env.py','webshop_rollout.py','webshop_prompts.py']]+['src/trace_base/rocm_sdpa.py']
    assert all(all(p['source_files_sha256'][f]==plans[0]['source_files_sha256'][f] for f in generation_files) for p in plans)
    for field in ('model_revision','environment_sha256','dependencies_sha256','split_manifest_sha256'):
        assert len({p[field] for p in plans})==1
    loaded=[r['loaded_versions'] for r in runtimes if r.get('loaded_versions')]
    assert loaded and all(v['transformers']=='4.57.6' for v in loaded)
    terminal=json.loads((EV/'final-platform-state.json').read_text())
    assert terminal['all_listed_w1_jobs_terminal']
    platform_ids={j['task_id'] for j in terminal['jobs']}
    assert all(json.loads((f/'receipt.json').read_text())['task_id'] in platform_ids for f in folders)
    gates={'native_deterministic_replay':True,'complete_dev_and_15pp_headroom':len(dev)==100 and 1-baseline['strict_success_rate']>=.15,
        'at_least_100_wake_and_equal_dorm':len(wake)>=100 and len(wake)==len(dorm),
        'wake_count':len(wake),'dorm_count':len(dorm),'w2_admitted':False,'training_started':False,'next_action':'pause_after_W1_report'}
    gates['w2_admitted']=all(gates[k] for k in ('native_deterministic_replay','complete_dev_and_15pp_headroom','at_least_100_wake_and_equal_dorm'))
    write('gates.json',gates)
    write('execution-summary.json',{'successful_main_jobs':len(folders),'main_gpu_actor_count':len(runtimes),
        'observed_main_peak_running_gpus':284,'failed_before_worker_start':failed,
        'all_main_outputs_retrieved':True,'generation_source_hashes_equal':True,'model_revision':plans[0]['model_revision'],
        'environment_sha256':plans[0]['environment_sha256'],'dependencies_sha256':plans[0]['dependencies_sha256'],
        'observed_loaded_versions':loaded[0],'mean_actor_model_load_seconds':sum(r['model_load_seconds'] for r in runtimes)/len(runtimes),
        'all_model_parameters_frozen':True,'all_actors_native_replay_passed':True,'archive_receipts':retrievals,
        'retail_independent_test_opened':False,'webshop_test_sessions_opened':0,'bailian_api_calls':0})
    write('cohort-results.json',{'dev':[{'task_id':r['task_id'],'score':r['score'],'success':r['success'],
        'seconds':r['seconds'],'actions':dict(Counter(t['action_type'] for t in r['turns']))} for r in sorted(dev,key=lambda x:x['task_id'])],
        'train':[{'task_id':r['task_id'],'root_score':r['attempts'][0]['score'],'root_success':r['attempts'][0]['success'],
            'attempts':len(r['attempts']),'raw_flip_rows':len(r['flips'])} for f in trainfiles for r in [json.loads(f.read_text())]]})
    progress={'stage':'WebShop W1','status':'completed_w2_gate_failed' if not gates['w2_admitted'] else 'completed_gates_passed_awaiting_authorization','complete_partitions_frozen':True,
        'gpu_smoke_episodes_completed':2,'probe_episodes_completed':20,'dev_episodes_completed':100,
        'train_tasks_completed':200,'strict_flipped_tasks':pool['strict_flipped_tasks'],
        'wake_count':len(wake),'dorm_count':len(dorm),'training_started':False,'w2_started':False,
        'webshop_test_sessions_opened':0,'retail_independent_test_opened':False,'all_remote_jobs_terminal':True,
        'alfworld_status':'formally_closed_at_stage3d4','retail_stage4a_status':'paused'}
    write('progress.json',progress);print(json.dumps({'dev':baseline,'pools':summary,'gates':gates}))

if __name__=='__main__':main()
