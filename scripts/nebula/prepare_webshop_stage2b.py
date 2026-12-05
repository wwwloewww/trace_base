"""Byte-reuse W2 workers; replace only dormant rows and their integrity digest."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path
from prepare_webshop_job import bucket,sha,write

ROOT=Path(__file__).resolve().parents[2];OLD=ROOT/'runs/webshop/stage2_anchor_2x2'
RUN=ROOT/'runs/webshop/stage2b_gap_aware_dorm';EV=ROOT/'evidence/webshop/stage2b'
PREFIX='projects/trace-base/webshop/stage2b/'
GROUPS=('dormant-kv','dormant-lora','offline-sft-lora')
OLD_DORM='c0884831a65de4c9a16ceaece70d80bff82b1bd954c85296de0736133bc9f6f4'

def stage_asset(path,name):
    import oss2
    b=bucket();digest=sha(path);key=PREFIX+'assets/'+digest+'/'+name
    if not b.object_exists(key):
        oss2.resumable_upload(b,key,str(path),headers={'x-oss-meta-sha256':digest},multipart_threshold=32*1024*1024,
            part_size=16*1024*1024,num_threads=8)
    h=hashlib.sha256();size=0;source=b.get_object(key)
    for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block);size+=len(block)
    assert digest==h.hexdigest() and size==path.stat().st_size
    return {'object_key':key,'sha256':digest,'size':size,'full_readback_verified':True}

def verify():
    from dormant_kv.webshop_env import TaskGate,canonical
    gate=TaskGate(ROOT/'manifests/webshop_stage1.json')
    assert gate.manifest['manifest_sha256']=='e6ac8fb3b90330875efa7ac6eca67e59cd3dd6556d2dafd703308f0a489b014a'
    assert hashlib.sha256(canonical(gate.manifest['dev_cohort']).encode()).hexdigest()=='62d98a407670d4b41746c3d0e0d0a29f1f2f4f555e27330a9efcbe5733aeac63'
    summary=json.loads((EV/'pool-summary.json').read_text())
    assert sha(RUN/'frozen-pools/wake.jsonl')==summary['wake_sha256']=='101b3cc78c9ec22981ca57e04efb2928645e5d0d8c46e70e51f280f7a357d680'
    assert sha(RUN/'frozen-pools/dorm_gap_aware.jsonl')==summary['dorm_gap_aware_sha256']
    assert sha(ROOT/'work/webshop/webshop-environment-v2.tar.gz')=='2dbbceddd94bdd7f3fb5dd6a90ccde6f1aa58dd22db500cd3dab2dc5c18e9887'
    assert sha(ROOT/'runs/webshop/stage1_baseline_and_pools/w-smoke-v1/retrieved/output/smoke/webshop-python.tar.gz')=='f916b10fa2eaeb2b79dbe83b573721014c00a8aa313826724d81b96d9d086dc0'
    comparisons=[(g,'w2-'+g) for g in GROUPS]+[(g,'bare') for g in GROUPS]+[
        ('dormant-lora','offline-sft-lora'),('dormant-kv','dormant-lora')]
    write(EV/'protocol.json',{'stage':'W2-b','groups':list(GROUPS),'sole_experimental_change':'dorm input distribution',
        'updates':47,'seed':17,'wake_exposures':188,'dorm_exposures':188,'warmup_steps':4,'min_lr_ratio':.1,
        'gradient_clip':1.,'ema_alpha':0.,'skip_tokens':0,'checkpoint_steps':[24,47],'evaluation_step':47,
        'dev_tasks':100,'max_new_tokens':96,'max_steps':15,'thinking':False,'decode':'greedy',
        'bootstrap_draws':20000,'permutation_draws':200000,'statistics_seed':17,'comparisons':comparisons,
        'multiplicity':'Holm over all 8 predeclared contrasts separately for success and mean-score tests',
        'gate':'finite and no persistent all-empty visible generations; reference legal/KL metrics are nonblocking',
        'wake_sha256':summary['wake_sha256'],'dorm_gap_aware_sha256':summary['dorm_gap_aware_sha256'],
        'dorm_quotas':summary['selected_action_types'],'candidate_count':1550,
        'model_revision':'b968826d9c46dd6066d109eabc6255188de91218',
        'environment_sha256':'2dbbceddd94bdd7f3fb5dd6a90ccde6f1aa58dd22db500cd3dab2dc5c18e9887',
        'dependencies_sha256':'f916b10fa2eaeb2b79dbe83b573721014c00a8aa313826724d81b96d9d086dc0',
        'dev_cohort_sha256':'62d98a407670d4b41746c3d0e0d0a29f1f2f4f555e27330a9efcbe5733aeac63',
        'source_w2_commit':'f6dfcf6f297c4a2a4653fcd14dd4ae7f6ff5d266','new_rollouts':0,'test_sessions_opened':0})
    return summary

def prepare(folder,group,*,items=None,gpus=8,checkpoint=None):
    assert group in GROUPS and gpus in (1,2,4,8)
    donor=OLD/'train'/group/'w02';prior=json.loads((donor/'plan.json').read_text())
    summary=json.loads((EV/'pool-summary.json').read_text());digest=summary['dorm_gap_aware_sha256']
    assert not folder.exists();folder.mkdir(parents=True)
    bundle=folder/'bundle';shutil.copytree(donor/'bundle',bundle,ignore=shutil.ignore_patterns('private-transfer.json','__pycache__'))
    bundle.chmod(0o700)
    for file,expected in prior['bundle_files_sha256'].items():assert sha(bundle/file)==expected
    # The original loader pins W2's dormant checksum. Change only that literal
    # in the isolated copy; the archived source and every learning operation stay unchanged.
    helper=bundle/'src/dormant_kv/webshop_training.py';original=helper.read_text()
    assert original.count(OLD_DORM)==1;helper.write_text(original.replace(OLD_DORM,digest))
    assert helper.read_text().replace(digest,OLD_DORM)==original
    shutil.copyfile(RUN/'frozen-pools/dorm_gap_aware.jsonl',bundle/'dorm.jsonl')
    assert sha(bundle/'wake.jsonl')==summary['wake_sha256']
    config=json.loads((bundle/'webshop-w2.json').read_text())
    config.update(stage='eval' if items else 'train',gpus=gpus,preflight=False,experiment_stage='W2-b',
        dorm_gap_aware_sha256=digest,source_w2_run=prior['run_id'])
    if items:config['items']=items
    config['checkpoint_sha256']=checkpoint['sha256'] if checkpoint else None
    if items:
        source='src/dormant_kv/webshop_w2_eval.py'
        (bundle/source).write_bytes(subprocess.check_output(['git','show','f6dfcf6f297c4a2a4653fcd14dd4ae7f6ff5d266:'+source],cwd=ROOT))
    write(bundle/'webshop-w2.json',config)
    write(bundle/'cluster.json',{'worker':{'cpu':6400,'gpu':gpus*100,'memory':393216}})
    model=json.loads((ROOT/'manifests/student_assets_oss.json').read_text())
    assert model['revision']=='b968826d9c46dd6066d109eabc6255188de91218'
    assets=json.loads((ROOT/'work/webshop/transfer-assets.json').read_text())
    assets['webshop-python.tar.gz']=json.loads((ROOT/'work/webshop/linux-dependencies-asset.json').read_text())
    if checkpoint:assets['adapter.safetensors']=checkpoint
    b=bucket();run_id='trace-webshop-w2b-'+folder.relative_to(RUN).as_posix().replace('/','-');prefix=PREFIX+run_id+'/'
    transfer={'api_base_url':'','assets':{n:{'url':b.sign_url('GET',a['object_key'],86400),'size':a['size'],'sha256':a['sha256']}
        for n,a in {**model['files'],**assets}.items()}}
    plan={**config,'run_id':run_id,'bundle':str(bundle.resolve()),'model_revision':model['revision'],
        'w2_bundle_source':str(donor.relative_to(ROOT)),'only_runtime_source_change':'expected dorm SHA-256 literal'}
    for field,file,typ in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),
        ('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=b.sign_url('PUT',prefix+file,86400,headers={'Content-Type':typ})
        plan[field+'_object']='oss://'+model['bucket']+'/'+prefix+file
    if items:
        transfer['episode_puts']={i:b.sign_url('PUT',prefix+'episodes/'+i+'.json',86400,headers={'Content-Type':'application/json'}) for i in items}
    else:
        transfer['progress_put']=b.sign_url('PUT',prefix+'training-progress.json',86400,headers={'Content-Type':'application/json'})
        plan['progress_object']='oss://'+model['bucket']+'/'+prefix+'training-progress.json'
    write(bundle/'private-transfer.json',transfer);(bundle/'private-transfer.json').chmod(0o600)
    plan['bundle_files_sha256']={str(p.relative_to(bundle)):sha(p) for p in bundle.rglob('*') if p.is_file() and p.name!='private-transfer.json'}
    write(folder/'plan.json',plan);return folder

if __name__=='__main__':
    verify();asset=stage_asset(RUN/'frozen-pools/dorm_gap_aware.jsonl','dorm_gap_aware.jsonl')
    write(EV/'frozen-pool-oss.json',asset)
    for group in GROUPS:prepare(RUN/'train'/group/'w00',group)
    print('Prepared three unchanged W2 workers with gap-aware dorm only.',flush=True)
