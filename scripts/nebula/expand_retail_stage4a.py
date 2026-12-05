"""Expand a passed 32B smoke into disjoint resident episode workers."""
from concurrent.futures import ThreadPoolExecutor
import configparser
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import oss2

ROOT=Path.cwd();RUN=ROOT/'runs/retail/stage4a_32b'

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--pool-v2',action='store_true');args=parser.parse_args()
    passed=json.loads((RUN/'smoke-passed.json').read_text())
    report=json.loads((RUN/'episodes/train_demo'/(passed['episode_id']+'.json')).read_text())
    assert report['trajectory']['benchmark_score'] in (0,1)
    assert report['episode']['agent_calls']>0 and report['turn_traces']
    assert any(m.get('tool_calls') for m in report['episode']['messages']),'smoke must exercise tool parsing'
    assert passed['episode_id']==report['trajectory']['trajectory_id']
    source=Path(passed['folder'])/'bundle'
    model=json.loads((source/'model-assets.json').read_text())
    cfg=json.loads((source/'stage4a.json').read_text())['config']
    smoke_id=report['trajectory']['trajectory_id']
    design=json.loads((RUN/'design.json').read_text())['episodes']
    assert len(design)==168 and sum(r['episode_id']==smoke_id for r in design)==1
    indexed=list(enumerate(design))
    directory='pool-v2-workers' if args.pool_v2 else 'root-workers'
    if args.pool_v2:
        selected=[]
        for i,row in indexed:
            if row['split']!='train_demo':continue
            episode=RUN/'episodes/train_demo'/(row['episode_id']+'.json');label=RUN/'labels'/row['episode_id']/'labels.json'
            if not episode.exists() or not label.exists():continue
            if json.loads(episode.read_text())['trajectory']['benchmark_score']!=0:continue
            if not any(t[k]['label']=='fail' for t in json.loads(label.read_text())['turns'] for k in ('A','B')):continue
            if (RUN/'pool-candidates'/row['episode_id']/'v2-completed.json').exists():continue
            attempts=sorted((RUN/'root-workers').glob(f'w{i:03d}*'))
            if attempts:
                last=attempts[-1];status=last/'status.json'
                stopped=status.exists() and json.loads(status.read_text()).get('stage')=='finished'
                if not (last/'completed.json').exists() and not stopped:continue
            selected.append((i,row))
        indexed=selected
    # The smoke root is reused without a repeated rollout; its worker only collects labels/pools.
    c=configparser.ConfigParser();c.read(Path.home()/'.ossutilconfig');cred=c['Credentials']
    bucket=oss2.Bucket(oss2.Auth(cred['accesskeyid'],cred['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com',model['bucket'])
    def prepare(item):
        i,row=item;folder=RUN/f'{directory}/w{i:03d}'
        if (folder/'plan.json').exists():return folder
        folder.mkdir(parents=True,exist_ok=False);bundle=folder/'bundle'
        shutil.copytree(source,bundle,ignore=shutil.ignore_patterns('private-transfer.json','mailbox.json','ready-url.txt','__pycache__','*.pyc'))
        shutil.copytree(ROOT/'src/trace_base',bundle/'src/trace_base',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(ROOT/'scripts/nebula/mi308x_retail_stage4a.py',bundle/'scripts/nebula/mi308x_smoke.py')
        run=f'trace-d5-mi308x-stage4a-'+('poolv2' if args.pool_v2 else 'root')+f'-w{i:03d}'
        spec={'run_id':run,'config':cfg,'episodes':[row],'collect_pools':row['split']=='train_demo',
              'label_validation':row['split']=='validation'}
        for p in (folder/'stage4a.json',bundle/'stage4a.json'):p.write_text(json.dumps(spec,indent=2)+'\n')
        prefix='visual-intelligence/example-namespace/trace-base/retail/stage4a_32b/'+run+'/'
        transfer={'api_base_url':'','assets':{n:{'url':bucket.sign_url('GET',v['object_key'],86400),'sha256':v['sha256'],'size':v['size']} for n,v in model['files'].items()}}
        for field,filename,content in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),('worker_diagnostic','worker-diagnostic.json','application/json')]:
            transfer[field+'_put']=bucket.sign_url('PUT',prefix+filename,86400,headers={'Content-Type':content})
        (bundle/'private-transfer.json').write_text(json.dumps(transfer));(bundle/'private-transfer.json').chmod(0o600)
        mailbox='visual-intelligence/example-namespace/trace-base/student-rpc/'+run+'/'
        (bundle/'mailbox.json').write_text(json.dumps({'request_get':[bucket.sign_url('GET',mailbox+'request/current.json',86400)],
             'response_put':[bucket.sign_url('PUT',mailbox+'response/current.json',86400,headers={'Content-Type':'application/octet-stream'})]}))
        (bundle/'ready-url.txt').write_text(bucket.sign_url('PUT',mailbox+'ready.json',86400,headers={'Content-Type':'application/octet-stream'}))
        for name in ('mailbox.json','ready-url.txt'):(bundle/name).chmod(0o600)
        plan={'run_id':run,'bundle':str(bundle.resolve()),'model_id':model['model_id'],'revision':model['revision'],
              'status_object':'oss://'+model['bucket']+'/'+prefix+'status.json','result_object':'oss://'+model['bucket']+'/'+prefix+'result.tar.gz'}
        (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        return folder
    with ThreadPoolExecutor(max_workers=8) as pool:
        folders=list(pool.map(prepare,indexed))
    raw=subprocess.check_output(['curl','--noproxy','*','-fsSG','--connect-timeout','8','--max-time','30',
       'https://nebula-proxy.example.invalid/queue/queue_nop','--data-urlencode','queue_list=["example_research_queue_308x"]'])
    (RUN/f'root-pool-{time.time_ns()}.json').write_bytes(raw)
    pool=json.loads(raw)['data']['example_research_queue_308x']
    guaranteed=int(pool['guarantee_queue_detail']['free']['gpu'])
    shared=int(pool['shared_queue_detail']['resource_free']['gpu'])
    print('MI308X guaranteed/shared',guaranteed,shared,'root workers',len(folders),flush=True)
    pending=[f for f in folders if not (f/'receipt.json').exists()]
    selected=pending[:max(0,guaranteed+shared)]
    print('Submitting now',len(selected),'remaining after this batch',len(pending)-len(selected),flush=True)
    def launch(item):
        i,folder=item
        if (folder/'submission.log').exists():return (folder/'receipt.json').exists()
        x=subprocess.run([sys.executable,'scripts/nebula/launch_mi308x_prepared_job.py','--folder',str(folder),
               '--job-type','instant' if i<guaranteed else 'queuing'],capture_output=True,text=True,timeout=180)
        return x.returncode==0
    with ThreadPoolExecutor(max_workers=12) as pool:success=list(pool.map(launch,enumerate(selected)))
    print('Submitted',sum(success),'of',len(selected),flush=True)
    assert all(success)

if __name__=='__main__':main()
