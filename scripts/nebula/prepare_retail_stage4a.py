"""Prepare one frozen 32B Retail smoke session and scoped OSS transport."""
from concurrent.futures import ThreadPoolExecutor
import configparser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import oss2
from trace_base.cli import load_config
from trace_base.storage import digest

ROOT=Path.cwd();RUN=ROOT/'runs/retail/stage4a_32b';EVIDENCE=ROOT/'evidence/retail/stage4a'
REVISION='9216db5781bf21249d130ec9da846c4624c16137'
MANIFEST_HASH='87b82eb905f2bcf68221bad381feeeea1953b569343ece416f6e9b45e796044f'

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--attempt',type=int,default=0)
    args=parser.parse_args();assert args.attempt>=0
    manifest=json.loads((ROOT/'manifests/retail_v1.json').read_text())
    assert manifest['manifest_hash']==digest({k:v for k,v in manifest.items() if k!='manifest_hash'})==MANIFEST_HASH
    splits=manifest['splits'];train,validation,test=map(lambda k:set(splits[k]),('train_demo','validation','test'))
    assert (len(train),len(validation),len(test))==(54,20,40) and not train&validation and not train&test and not validation&test
    model=json.loads((ROOT/'manifests/teacher_qwen3_32b_assets_oss.json').read_text())
    assert model['revision']==REVISION and model['model_id']=='Qwen/Qwen3-32B'
    assert len(model['files'])==24 and sum(n.endswith('.safetensors') for n in model['files'])==17
    cred=configparser.ConfigParser();cred.read(Path.home()/'.ossutilconfig');c=cred['Credentials']
    bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com',model['bucket'])
    def head(item):
        name,info=item;result=bucket.head_object(info['object_key'])
        assert int(result.headers['Content-Length'])==info['size']
        assert str(result.headers['x-oss-hash-crc64ecma'])==str(info['oss_crc64'])
        return name,{'sha256':info['sha256'],'size':info['size'],'oss_crc64':info['oss_crc64'],'head_verified':True}
    with ThreadPoolExecutor(max_workers=8) as pool:checks=dict(pool.map(head,model['files'].items()))
    RUN.mkdir(parents=True,exist_ok=True);EVIDENCE.mkdir(parents=True,exist_ok=True)
    cfg=load_config('configs/diag-d5-rollout.toml')
    cfg['student'].update(model_id=model['model_id'],revision=REVISION,tokenizer_revision=REVISION)
    config=cfg
    train_rows=[{'task_id':t,'seed':seed,'split':'train_demo','episode_id':f'stage4a-train-t{t}-s{seed}'} for t in sorted(train,key=int) for seed in (101,102)]
    val_rows=[{'task_id':t,'seed':seed,'split':'validation','episode_id':f'stage4a-validation-t{t}-s{seed}'} for t in sorted(validation,key=int) for seed in (101,102,103)]
    opening=RUN/'frozen-openings';opening.mkdir(exist_ok=True)
    copied=0
    for row in train_rows+val_rows:
        key=hashlib.sha256(f"{row['task_id']}:{row['seed']}".encode()).hexdigest()+'.json'
        existing=next((d/key for d in (ROOT/'runs/diag-d5/frozen-openings',ROOT/'runs/diag-d2/frozen-openings') if (d/key).is_file()),None)
        if existing:
            dest=opening/key
            if dest.exists():assert dest.read_bytes()==existing.read_bytes()
            else:shutil.copy2(existing,dest)
            copied+=1
        elif row['split']=='validation':
            raise ValueError('Frozen validation opening missing for '+row['episode_id'])
    protocol={'model_id':model['model_id'],'revision':REVISION,'asset_manifest_hash':digest(model),'model_assets':checks,
        'retail_manifest_canonical_sha256':MANIFEST_HASH,
        'retail_manifest_file_sha256':hashlib.sha256((ROOT/'manifests/retail_v1.json').read_bytes()).hexdigest(),
        'split_sizes':{'train_demo':54,'validation':20},'train_validation_overlap':[],'authorized_test_id_overlap':[],
        'episodes':train_rows+val_rows,'validation_episodes':60,'train_episodes':108,'frozen_openings_reused':copied,
        'budget':{'max_seconds':3600,'max_agent_calls':40,'max_total_calls':80,'max_new_tokens':4096},
        'decoding':{'enable_thinking':True,'temperature':.6,'top_p':.95,'top_k':20},
        'stage4b_training_authorized':False}
    (EVIDENCE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (RUN/'design.json').write_text(json.dumps({'episodes':train_rows+val_rows},indent=2)+'\n')
    suffix=f'-r{args.attempt}' if args.attempt else ''
    name='trace-d5-mi308x-stage4a-smoke'+suffix;folder=RUN/('smoke'+suffix)/'w00'
    assert not folder.exists(),'prepared smoke already exists'
    folder.mkdir(parents=True);bundle=folder/'bundle';bundle.mkdir(mode=0o700)
    shutil.copytree(ROOT/'src/trace_base',bundle/'src/trace_base',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (bundle/'scripts/nebula').mkdir(parents=True)
    shutil.copy2(ROOT/'scripts/nebula/mi308x_retail_stage4a.py',bundle/'scripts/nebula/mi308x_smoke.py')
    spec={'run_id':name,'config':config,'episodes':train_rows[:1]}
    for dest in (folder/'stage4a.json',bundle/'stage4a.json'):dest.write_text(json.dumps(spec,indent=2)+'\n')
    (bundle/'model-assets.json').write_text(json.dumps(model,indent=2)+'\n')
    prefix='visual-intelligence/example-namespace/trace-base/retail/stage4a_32b/'+name+'/'
    transfer={'api_base_url':'','assets':{n:{'url':bucket.sign_url('GET',v['object_key'],86400),'sha256':v['sha256'],'size':v['size']} for n,v in model['files'].items()}}
    for field,filename,content in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=bucket.sign_url('PUT',prefix+filename,86400,headers={'Content-Type':content})
    (bundle/'private-transfer.json').write_text(json.dumps(transfer));(bundle/'private-transfer.json').chmod(0o600)
    mailbox_prefix='visual-intelligence/example-namespace/trace-base/student-rpc/'+name+'/'
    (bundle/'mailbox.json').write_text(json.dumps({'request_get':[bucket.sign_url('GET',mailbox_prefix+'request/current.json',86400)],
        'response_put':[bucket.sign_url('PUT',mailbox_prefix+'response/current.json',86400,headers={'Content-Type':'application/octet-stream'})]}))
    (bundle/'ready-url.txt').write_text(bucket.sign_url('PUT',mailbox_prefix+'ready.json',86400,headers={'Content-Type':'application/octet-stream'}))
    for n in ('mailbox.json','ready-url.txt'):(bundle/n).chmod(0o600)
    bootstrap=(ROOT/'scripts/nebula/mi308x_oss_bootstrap.py').read_text()
    (bundle/'bootstrap.py').write_text(bootstrap.replace('timeout=2400','timeout=86400'))
    (bundle/'cluster.json').write_text(json.dumps({'worker':{'cpu':1600,'gpu':100,'memory':98304}}))
    plan={'run_id':name,'bundle':str(bundle.resolve()),'model_id':model['model_id'],'revision':REVISION,
          'status_object':'oss://'+model['bucket']+'/'+prefix+'status.json','result_object':'oss://'+model['bucket']+'/'+prefix+'result.tar.gz'}
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Prepared smoke task',train_rows[0]['task_id'],'verified model asset CRCs',len(checks),'reused openings',copied,flush=True)

if __name__=='__main__':main()
