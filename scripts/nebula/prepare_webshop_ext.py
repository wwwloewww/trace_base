"""Reuse byte-frozen W1 bundles; create only independent W1-ext outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from prepare_webshop_job import bucket,sha,write
from dormant_kv.webshop_env import TaskGate,canonical

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/webshop/stage1_ext_collect'
EV=ROOT/'evidence/webshop/stage1_ext'
PREFIX='projects/trace-base/webshop/stage1_ext/'
EXPECTED={
 'manifest':'e6ac8fb3b90330875efa7ac6eca67e59cd3dd6556d2dafd703308f0a489b014a',
 'environment':'2dbbceddd94bdd7f3fb5dd6a90ccde6f1aa58dd22db500cd3dab2dc5c18e9887',
 'dependencies':'f916b10fa2eaeb2b79dbe83b573721014c00a8aa313826724d81b96d9d086dc0',
 'wake':'05281abff07b3a6bb3270bc4ca0b88704c45dc77f21d95e2e03fbdd46db055e5',
 'dorm':'5b6e1532b4c72df71e7862678748669f44ae116ba6c4ca4890fda4616bc4c9ab',
 'test_ids':'90665ea613cd0fbe228814e0eb5e94c0c3446c41b67652cd86fe66d261e77cb1'}
DONOR=ROOT/'runs/webshop/stage1_baseline_and_pools/w-retry-dev-0'

def freeze():
    RUN.mkdir(parents=True,exist_ok=True);EV.mkdir(parents=True,exist_ok=True)
    if (EV/'asset-verification.json').exists():return
    gate=TaskGate(ROOT/'manifests/webshop_stage1.json');m=gate.manifest
    assert m['manifest_sha256']==EXPECTED['manifest']
    # Inspect split ID metadata only: no test session, goal or observation is opened.
    assert hashlib.sha256(canonical(m['partitions']['test']).encode()).hexdigest()==EXPECTED['test_ids']
    old=ROOT/'runs/webshop/stage1_baseline_and_pools'
    for name in ('wake','dorm'):
        p=old/'frozen-pools'/f'{name}.jsonl'
        assert sha(p)==EXPECTED[name] and len(p.read_text().splitlines())==19
    env=ROOT/'work/webshop/webshop-environment-v2.tar.gz'
    deps=old/'w-smoke-v1/retrieved/output/smoke/webshop-python.tar.gz'
    assert sha(env)==EXPECTED['environment'] and sha(deps)==EXPECTED['dependencies']
    assets=json.loads((ROOT/'work/webshop/transfer-assets.json').read_text())
    dep=json.loads((ROOT/'work/webshop/linux-dependencies-asset.json').read_text())
    assert assets['webshop-environment.tar.gz']['sha256']==EXPECTED['environment'] and dep['sha256']==EXPECTED['dependencies']
    model=json.loads((ROOT/'manifests/student_assets_oss.json').read_text())
    assert model['model_id']=='Qwen/Qwen3-8B' and model['revision']=='b968826d9c46dd6066d109eabc6255188de91218'
    donor=json.loads((DONOR/'plan.json').read_text())
    for name,digest in donor['bundle_files_sha256'].items():assert sha(DONOR/'bundle'/name)==digest
    available=[t for t in m['partitions']['train'] if t not in set(m['train_cohort'])]
    new=random.Random(17).sample(available,1200)
    assert len(set(new))==1200 and not set(new)&set(m['train_cohort'])
    assert not set(new)&set(m['partitions']['dev']) and not set(new)&set(m['partitions']['test'])
    queue={'seed':17,'new_train_cohort':new,'old_train_cohort':m['train_cohort'],
        'source_manifest_sha256':EXPECTED['manifest'],'new_count':1200,'combined_count':1400}
    queue['queue_sha256']=hashlib.sha256(canonical(queue).encode()).hexdigest()
    write(RUN/'queue.json',queue)
    write(EV/'queue-audit.json',{'new_train_count':1200,'old_train_count':200,'combined_count':1400,
        'new_old_intersection':0,'new_dev_intersection':0,'new_test_intersection':0,
        'queue_sha256':queue['queue_sha256'],'new_ids_sha256':hashlib.sha256(canonical(new).encode()).hexdigest(),
        'population_order':'original frozen manifest train ID order, excluding W1 cohort','seed':17})
    write(EV/'asset-verification.json',{'expected_sha256':EXPECTED,'local_full_hashes_verified':True,
        'model_revision':model['revision'],'model_assets':len(model['files']),
        'model_shards_checked_by_each_worker_before_loading':True,'donor_bundle_files_verified':True,
        'dev_rerun':False,'test_sessions_opened':0,'training_started':False})

def prepare(number,gpus,items):
    folder=RUN/f'w{number:03d}'
    if (folder/'plan.json').exists():
        p=json.loads((folder/'plan.json').read_text());assert p['gpus']==gpus and p['items']==items;return folder
    assert gpus in (1,2,4,8) and 4*gpus<=len(items)<=5*gpus
    queue=json.loads((RUN/'queue.json').read_text());allowed=set(queue['new_train_cohort'])
    assert all(x['split']=='train' and x['mode']=='no-think' and x['collect'] and x['task_id'] in allowed for x in items)
    folder.mkdir(exist_ok=False);bundle=folder/'bundle';bundle.mkdir(mode=0o700)
    donor=json.loads((DONOR/'plan.json').read_text())
    files=list(donor['source_files_sha256'])+['bootstrap.py','scripts/nebula/mi308x_smoke.py',
        'manifests/webshop_stage1.json','replay-reference.json']
    for name in files:
        path=bundle/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(DONOR/'bundle'/name,path)
        assert sha(path)==donor['bundle_files_sha256'][name]
    write(bundle/'cluster.json',{'worker':{'cpu':6400,'gpu':gpus*100,'memory':262144}})
    model=json.loads((ROOT/'manifests/student_assets_oss.json').read_text())
    assets=json.loads((ROOT/'work/webshop/transfer-assets.json').read_text())
    assets['webshop-python.tar.gz']=json.loads((ROOT/'work/webshop/linux-dependencies-asset.json').read_text())
    b=bucket();run_id=f'trace-webshop-w1ext-w{number:03d}';prefix=PREFIX+run_id+'/'
    transfer={'api_base_url':'','assets':{name:{'url':b.sign_url('GET',r['object_key'],86400),
        'size':r['size'],'sha256':r['sha256']} for name,r in {**model['files'],**assets}.items()},'episode_puts':{}}
    episode_objects={}
    for item in items:
        name=item['task_id']+'-no-think-collect';key=prefix+'episodes/'+name+'.json'
        transfer['episode_puts'][name]=b.sign_url('PUT',key,86400,headers={'Content-Type':'application/json'})
        episode_objects[name]='oss://'+model['bucket']+'/'+key
    spec={'items':items,'gpus':gpus,'model_revision':model['revision'],
        'dependencies_sha256':EXPECTED['dependencies'],'environment_sha256':EXPECTED['environment'],
        'split_manifest_sha256':EXPECTED['manifest']}
    write(bundle/'webshop-run.json',spec)
    plan={**spec,'run_id':run_id,'bundle':str(bundle.resolve()),'episode_objects':episode_objects,
        'source_files_sha256':donor['source_files_sha256'],'source_role':'byte-frozen W1 donor bundle',
        'queue_sha256':queue['queue_sha256']}
    for field,filename,ctype in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),
        ('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=b.sign_url('PUT',prefix+filename,86400,headers={'Content-Type':ctype})
        plan[field+'_object']='oss://'+model['bucket']+'/'+prefix+filename
    private=bundle/'private-transfer.json';write(private,transfer);private.chmod(0o600)
    plan['bundle_files_sha256']={str(f.relative_to(bundle)):sha(f) for f in sorted(bundle.rglob('*'))
        if f.is_file() and f.name!='private-transfer.json'}
    write(folder/'plan.json',plan);return folder

if __name__=='__main__':freeze();print('W1-ext assets and 1200-task cohort verified/frozen.')
