"""Freeze and stage an isolated WebShop W1 inference/collection job."""
import argparse
import configparser
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import oss2

ROOT=Path(__file__).resolve().parents[2]
PREFIX='projects/trace-base/webshop/stage1/'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')

def bucket():
    c=configparser.ConfigParser();c.read(Path.home()/'.ossutilconfig');a=c['Credentials']
    session=oss2.Session();session.session.trust_env=False
    return oss2.Bucket(oss2.Auth(a['accesskeyid'],a['accesskeysecret']),
        'https://oss-cn-zhangjiakou.aliyuncs.com','your-project-bucket',session=session,connect_timeout=180)

def stage_asset(b,path,name):
    digest=sha(path);key=PREFIX+'assets/'+digest+'/'+name
    if not b.object_exists(key):
        oss2.resumable_upload(b,key,str(path),headers={'x-oss-meta-sha256':digest},
            multipart_threshold=32*1024*1024,part_size=16*1024*1024,num_threads=8)
    # Full remote read-back verifies every byte, including cached objects.
    h=hashlib.sha256();count=0
    source=b.get_object(key)
    for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block);count+=len(block)
    assert count==path.stat().st_size and h.hexdigest()==digest
    return {'object_key':key,'sha256':digest,'size':count}

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--items',type=Path,required=True)
    p.add_argument('--gpus',type=int,default=1);p.add_argument('--dependencies',type=Path)
    a=p.parse_args();assert re.fullmatch('trace-webshop-[a-z0-9-]+',a.run_id)
    assert a.gpus in (1,2,4,8),'Use platform-supported whole-GPU request sizes'
    from dormant_kv.webshop_env import TaskGate
    manifest=ROOT/'manifests/webshop_stage1.json';gate=TaskGate(manifest)
    items=json.loads(a.items.read_text());assert items and len(items)>=a.gpus
    for item in items:
        gate.require(item['task_id'],item['split']);assert item['mode'] in ('no-think','think')
        assert not item.get('collect') or item['split']=='train'
    assert json.loads((ROOT/'evidence/webshop/stage1/environment-preflight.json').read_text())['native_replay_passed']
    a.folder.mkdir(parents=True,exist_ok=False);bundle=a.folder/'bundle';bundle.mkdir(mode=0o700)
    files=['src/dormant_kv/'+x for x in ['__init__.py','baseline.py','alfworld_env.py','counterfactual.py',
        'webshop_env.py','webshop_rollout.py','webshop_prompts.py','webshop_worker.py']]
    files+=['src/trace_base/__init__.py','src/trace_base/rocm_sdpa.py','thirdparty/webshop-linux-requirements.txt']
    for name in files:
        dest=bundle/name;dest.parent.mkdir(parents=True,exist_ok=True)
        # Existing ALFWorld helpers come from committed source, excluding unrelated dirty edits.
        if name.endswith(('counterfactual.py','baseline.py','alfworld_env.py')):
            dest.write_bytes(subprocess.check_output(['git','show','HEAD:'+name],cwd=ROOT))
        else:shutil.copy2(ROOT/name,dest)
    (bundle/'manifests').mkdir();shutil.copy2(manifest,bundle/'manifests/webshop_stage1.json')
    shutil.copy2(ROOT/'runs/webshop/stage1_baseline_and_pools/environment-replay.json',bundle/'replay-reference.json')
    (bundle/'scripts/nebula').mkdir(parents=True)
    shutil.copy2(ROOT/'scripts/nebula/mi308x_webshop.py',bundle/'scripts/nebula/mi308x_smoke.py')
    bootstrap=(ROOT/'scripts/nebula/mi308x_oss_bootstrap.py').read_text().replace('timeout=2400','timeout=28800')
    (bundle/'bootstrap.py').write_text(bootstrap)
    write(bundle/'cluster.json',{'worker':{'cpu':1600 if a.gpus==1 else 6400,'gpu':a.gpus*100,
        'memory':98304 if a.gpus==1 else 262144}})
    envtar=ROOT/'work/webshop/webshop-environment-v2.tar.gz'
    if not envtar.exists():
        with tarfile.open(envtar,'w:gz',compresslevel=1) as tar:
            site=ROOT/'work/webshop/site'
            for path in sorted(site.rglob('*')):
                if not path.is_file() or '__pycache__' in path.parts or path.suffix=='.pyc':continue
                tar.add(path,arcname=Path('webshop-site')/path.relative_to(site),recursive=False)
            license=ROOT/'work/upstream/LEAFE/agent_system/environments/env_package/webshop/webshop/LICENSE.md'
            tar.add(license,arcname='webshop-site/LICENSE.md')
    with tarfile.open(envtar) as tar:
        names=set(tar.getnames())
        assert all('webshop-site/data/'+f in names for f in
            ('items_shuffle_1000.json','items_ins_v2_1000.json','items_human_ins.json'))
    b=bucket();cache=ROOT/'work/webshop/transfer-assets.json'
    assets=json.loads(cache.read_text()) if cache.exists() else {}
    for name,path in [('webshop-environment.tar.gz',envtar),
        ('en_core_web_sm-3.7.1-py3-none-any.whl',ROOT/'work/webshop/en_core_web_sm-3.7.1-py3-none-any.whl')]:
        if name not in assets or assets[name]['sha256']!=sha(path):
            assets[name]=stage_asset(b,path,name);write(cache,assets)
    if a.dependencies:
        dep=json.loads(a.dependencies.read_text());assert dep['object_key'].startswith(PREFIX)
        assets['webshop-python.tar.gz']=dep
    model=json.loads((ROOT/'manifests/student_assets_oss.json').read_text())
    assert model['revision']=='b968826d9c46dd6066d109eabc6255188de91218'
    all_assets={**model['files'],**assets};prefix=PREFIX+a.run_id+'/'
    transfer={'api_base_url':'','assets':{name:{'url':b.sign_url('GET',row['object_key'],86400),
        'size':row['size'],'sha256':row['sha256']} for name,row in all_assets.items()}}
    episode_objects={}
    transfer['episode_puts']={}
    for item in items:
        name=item['task_id']+'-'+item['mode']+('-collect' if item.get('collect') else '')
        key=prefix+'episodes/'+name+'.json'
        transfer['episode_puts'][name]=b.sign_url('PUT',key,86400,headers={'Content-Type':'application/json'})
        episode_objects[name]='oss://'+model['bucket']+'/'+key
    spec={'items':items,'gpus':a.gpus,'model_revision':model['revision'],
        'dependencies_sha256':assets.get('webshop-python.tar.gz',{}).get('sha256'),
        'split_manifest_sha256':gate.manifest['manifest_sha256'],'environment_sha256':assets['webshop-environment.tar.gz']['sha256']}
    write(bundle/'webshop-run.json',spec)
    plan={**spec,'run_id':a.run_id,'episode_objects':episode_objects,'bundle':str(bundle.resolve()),'source_git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_files_sha256':{f:sha(bundle/f) for f in files}}
    for field,filename,ctype in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),
        ('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=b.sign_url('PUT',prefix+filename,86400,headers={'Content-Type':ctype})
        plan[field+'_object']='oss://'+model['bucket']+'/'+prefix+filename
    private=bundle/'private-transfer.json';write(private,transfer);private.chmod(0o600)
    plan['bundle_files_sha256']={str(f.relative_to(bundle)):sha(f) for f in sorted(bundle.rglob('*'))
        if f.is_file() and f.name!='private-transfer.json'}
    write(a.folder/'plan.json',plan);print(json.dumps({'run_id':a.run_id,'items':len(items),'gpus':a.gpus}))

if __name__=='__main__':main()
