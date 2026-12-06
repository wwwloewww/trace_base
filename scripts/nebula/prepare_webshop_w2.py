"""W2-only bundles and outputs, preserving all W1/ALFWorld/Retail archives."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
from prepare_webshop_job import bucket,sha,write

ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/webshop/stage2_anchor_2x2';EV=ROOT/'evidence/webshop/stage2'
PREFIX='projects/trace-base/webshop/stage2/'
GROUPS={
 'dormant-kv':{'carrier':'kv','anchored':True,'gpus':8,'learning_rate':.002,'objective':'online-kl'},
 'unanchored-kv':{'carrier':'kv','anchored':False,'gpus':4,'learning_rate':.002,'objective':'online-kl'},
 'dormant-lora':{'carrier':'lora','anchored':True,'gpus':8,'learning_rate':.0001,'objective':'online-kl'},
 'unanchored-lora':{'carrier':'lora','anchored':False,'gpus':4,'learning_rate':.0001,'objective':'online-kl'},
 'offline-sft-lora':{'carrier':'lora','anchored':True,'gpus':8,'learning_rate':.0001,'objective':'offline-sft'}}

def verify():
    from dormant_kv.webshop_env import TaskGate,canonical
    gate=TaskGate(ROOT/'manifests/webshop_stage1.json')
    assert gate.manifest['manifest_sha256']=='e6ac8fb3b90330875efa7ac6eca67e59cd3dd6556d2dafd703308f0a489b014a'
    assert hashlib.sha256(canonical(gate.manifest['dev_cohort']).encode()).hexdigest()=='62d98a407670d4b41746c3d0e0d0a29f1f2f4f555e27330a9efcbe5733aeac63'
    expected={'wake':'101b3cc78c9ec22981ca57e04efb2928645e5d0d8c46e70e51f280f7a357d680','dorm':'c0884831a65de4c9a16ceaece70d80bff82b1bd954c85296de0736133bc9f6f4'}
    for kind,digest in expected.items():assert sha(ROOT/'runs/webshop/stage1_ext_collect/frozen-pools'/f'{kind}.jsonl')==digest
    assert sha(ROOT/'work/webshop/webshop-environment-v2.tar.gz')=='2dbbceddd94bdd7f3fb5dd6a90ccde6f1aa58dd22db500cd3dab2dc5c18e9887'
    assert sha(ROOT/'runs/webshop/stage1_baseline_and_pools/w-smoke-v1/retrieved/output/smoke/webshop-python.tar.gz')=='f916b10fa2eaeb2b79dbe83b573721014c00a8aa313826724d81b96d9d086dc0'
    EV.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    write(EV/'protocol.json',{'groups':GROUPS,'updates':47,'wake_exposures':188,'dorm_exposures':188,'seed':17,
        'skip_tokens':0,'warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,'save_steps':[24,47],
        'evaluation_step':47,'dev_tasks':100,'dev_decoding':'greedy_no_think_96_tokens_15_steps',
        'test_sessions_opened':0,'assets_verified':True,'input_sha256':expected,
        'evaluation_gate':'finite training and no persistent all-empty visible completions; reference legal/KL thresholds do not block the predeclared grid'})
    protocol=json.loads((EV/'protocol.json').read_text())
    protocol.update(bootstrap_draws=20000,bootstrap_seed=17,paired_permutation_draws=200000,
        paired_permutation_seed=17,paired_permutation_method='exact if <=18 nonzero differences; otherwise sign flips with plus-one correction',
        comparisons=[['dormant-kv','unanchored-kv'],['dormant-lora','unanchored-lora']]+[
            [g,'bare'] for g in GROUPS]+[['dormant-lora','offline-sft-lora'],['dormant-kv','offline-sft-lora'],['dormant-kv','dormant-lora']],
        multiplicity='raw and Holm-adjusted p over the 10 predeclared comparisons',
        empty_generation_collapse='all visible completions empty for every sample in all final four updates')
    write(EV/'protocol.json',protocol)

def prepare(folder,name,*,preflight=False,eval_items=None,gpus=None,checkpoint=None):
    config=dict(GROUPS[name]);config.update(group=name,stage='eval' if eval_items else 'train',preflight=preflight)
    if gpus:config['gpus']=gpus
    assert config['gpus'] in (1,2,4,8)
    if eval_items:config['items']=eval_items
    folder.mkdir(parents=True,exist_ok=False);bundle=folder/'bundle';bundle.mkdir(mode=0o700)
    # Copy committed shared code; preserve unrelated worktree changes.
    core=['src/dormant_kv/'+f for f in ['__init__.py','baseline.py','alfworld_env.py','counterfactual.py','webshop_env.py',
        'webshop_rollout.py','webshop_prompts.py','residual_kv.py','online_distill.py']]
    core+=['src/trace_base/'+f for f in ['__init__.py','rocm_sdpa.py','lora.py','kv_prefix.py']]
    for f in core:
        dest=bundle/f;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(subprocess.check_output(['git','show','9b0cafc80adc205ffc931bcc0ece55df23f19879:'+f],cwd=ROOT))
    for f in ['webshop_training.py','train_webshop.py','generation.py']+(['webshop_w2_eval.py'] if eval_items else []):
        shutil.copy2(ROOT/'src/dormant_kv'/f,bundle/'src/dormant_kv'/f)
    (bundle/'manifests').mkdir();shutil.copy2(ROOT/'manifests/webshop_stage1.json',bundle/'manifests/webshop_stage1.json')
    for kind in ('wake','dorm'):shutil.copy2(ROOT/'runs/webshop/stage1_ext_collect/frozen-pools'/f'{kind}.jsonl',bundle/f'{kind}.jsonl')
    shutil.copy2(ROOT/'runs/webshop/stage1_baseline_and_pools/environment-replay.json',bundle/'replay-reference.json')
    (bundle/'scripts/nebula').mkdir(parents=True)
    shutil.copy2(ROOT/'scripts/nebula/mi308x_webshop_w2.py',bundle/'scripts/nebula/mi308x_smoke.py')
    (bundle/'bootstrap.py').write_text((ROOT/'scripts/nebula/mi308x_oss_bootstrap.py').read_text().replace('timeout=2400','timeout=28800'))
    write(bundle/'cluster.json',{'worker':{'cpu':6400,'gpu':config['gpus']*100,'memory':393216}})
    b=bucket();model=json.loads((ROOT/'manifests/student_assets_oss.json').read_text())
    assert model['revision']=='b968826d9c46dd6066d109eabc6255188de91218'
    assets=json.loads((ROOT/'work/webshop/transfer-assets.json').read_text())
    assets['webshop-python.tar.gz']=json.loads((ROOT/'work/webshop/linux-dependencies-asset.json').read_text())
    if checkpoint:assets['adapter.safetensors']=checkpoint
    config['model_revision']=model['revision'];config['checkpoint_sha256']=checkpoint['sha256'] if checkpoint else None
    write(bundle/'webshop-w2.json',config)
    run_id='trace-webshop-w2-'+folder.relative_to(RUN).as_posix().replace('/','-')
    prefix=PREFIX+run_id+'/'
    transfer={'api_base_url':'','assets':{name:{'url':b.sign_url('GET',a['object_key'],86400),'size':a['size'],'sha256':a['sha256']}
        for name,a in {**model['files'],**assets}.items()}}
    plan={**config,'run_id':run_id,'bundle':str(bundle.resolve()),'model_revision':model['revision']}
    if eval_items:
        transfer['episode_puts']={identifier:b.sign_url('PUT',prefix+'episodes/'+identifier+'.json',86400,
            headers={'Content-Type':'application/json'}) for identifier in eval_items}
    for field,file,typ in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=b.sign_url('PUT',prefix+file,86400,headers={'Content-Type':typ});plan[field+'_object']='oss://'+model['bucket']+'/'+prefix+file
    if not eval_items:
        transfer['progress_put']=b.sign_url('PUT',prefix+'training-progress.json',86400,headers={'Content-Type':'application/json'})
        plan['progress_object']='oss://'+model['bucket']+'/'+prefix+'training-progress.json'
    write(bundle/'private-transfer.json',transfer);(bundle/'private-transfer.json').chmod(0o600)
    plan['bundle_files_sha256']={str(p.relative_to(bundle)):sha(p) for p in bundle.rglob('*') if p.is_file() and p.name!='private-transfer.json'}
    write(folder/'plan.json',plan);return folder

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args();verify()
    if a.preflight:prepare(RUN/'preflight/w00','dormant-kv',preflight=True)
    else:
        for name in GROUPS:prepare(RUN/'train'/name/'w00',name)
