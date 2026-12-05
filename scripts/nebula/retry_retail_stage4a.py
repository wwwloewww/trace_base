"""Retry one authoritatively failed Stage 4-a worker with an isolated mailbox."""
import argparse
import configparser
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import oss2

ROOT=Path.cwd();RUN=ROOT/'runs/retail/stage4a_32b'

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',required=True);p.add_argument('--attempt',type=int,required=True)
    p.add_argument('--unscored',action='store_true');a=p.parse_args()
    assert re.fullmatch(r'w\d{3}',a.worker) and 1<=a.attempt<=2
    original=RUN/'root-workers'/a.worker
    old=original if a.attempt==1 else original.with_name(a.worker+f'-r{a.attempt-1}')
    folder=original.with_name(a.worker+f'-r{a.attempt}');assert not folder.exists()
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env['NEBULA_USER_ID']='100001'
    receipt=json.loads((old/'receipt.json').read_text())
    state=subprocess.run(['nebula-cli','task','get',receipt['task_id']],capture_output=True,text=True,env=env,timeout=60)
    failed=bool(re.search(r'^\s*Status\s+FAILED\s*$',state.stdout,re.M))
    if a.unscored:
        spec=json.loads((old/'stage4a.json').read_text());assert len(spec['episodes'])==1
        row=spec['episodes'][0];root_result=RUN/'episodes'/row['split']/(row['episode_id']+'.json')
        result=json.loads(root_result.read_text())
        assert result['trajectory']['benchmark_score'] is None and result['episode']['termination']=='infrastructure_error'
        status=json.loads((old/'status.json').read_text())
        report=json.loads((old/'retrieved/output/smoke/report.json').read_text())
        assert status['stage']=='finished' and status['exit_code']==0 and report['status']=='stopped'
    else:assert failed,'retry requires official FAILED state'
    assert state.returncode==0
    (old/'platform-state.txt').write_text(state.stdout)
    assert not (old/'completed.json').exists()
    # The predecessor is terminal, so its exact waiting coordinator cannot make progress.
    pidfile=old/'controller-pid.json'
    if pidfile.exists():
        pidinfo=json.loads(pidfile.read_text());pid=pidinfo['pid']
        proc=subprocess.run(['ps','-p',str(pid),'-o','stat=,ppid=,command='],capture_output=True,text=True)
        if proc.returncode==0 and not proc.stdout.split()[0].startswith('Z'):
            assert ('retail_stage4a_controller.py' in proc.stdout and str(old.relative_to(ROOT)) in proc.stdout) or (
                'retail_stage4a_supervisor.py' in proc.stdout and int(proc.stdout.split()[1])==pidinfo.get('supervisor_pid'))
            os.kill(pid,signal.SIGTERM)
    if a.unscored:root_result.replace(old/'unscored-root.json')
    folder.mkdir();bundle=folder/'bundle'
    shutil.copytree(old/'bundle',bundle)
    spec=json.loads((old/'stage4a.json').read_text());spec['run_id']=json.loads((original/'plan.json').read_text())['run_id']+f'-r{a.attempt}'
    for dest in (folder/'stage4a.json',bundle/'stage4a.json'):dest.write_text(json.dumps(spec,indent=2)+'\n')
    c=configparser.ConfigParser();c.read(Path.home()/'.ossutilconfig');cred=c['Credentials']
    model=json.loads((bundle/'model-assets.json').read_text())
    bucket=oss2.Bucket(oss2.Auth(cred['accesskeyid'],cred['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com',model['bucket'])
    prefix='visual-intelligence/example-namespace/trace-base/retail/stage4a_32b/'+spec['run_id']+'/'
    transfer={'api_base_url':'','assets':{n:{'url':bucket.sign_url('GET',v['object_key'],86400),'sha256':v['sha256'],'size':v['size']} for n,v in model['files'].items()}}
    for field,name,mime in [('status','status.json','application/json'),('result','result.tar.gz','application/octet-stream'),('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=bucket.sign_url('PUT',prefix+name,86400,headers={'Content-Type':mime})
    mailbox='visual-intelligence/example-namespace/trace-base/student-rpc/'+spec['run_id']+'/'
    (bundle/'private-transfer.json').write_text(json.dumps(transfer))
    (bundle/'mailbox.json').write_text(json.dumps({'request_get':[bucket.sign_url('GET',mailbox+'request/current.json',86400)],
        'response_put':[bucket.sign_url('PUT',mailbox+'response/current.json',86400,headers={'Content-Type':'application/octet-stream'})]}))
    (bundle/'ready-url.txt').write_text(bucket.sign_url('PUT',mailbox+'ready.json',86400,headers={'Content-Type':'application/octet-stream'}))
    for name in ('private-transfer.json','mailbox.json','ready-url.txt'):(bundle/name).chmod(0o600)
    plan={'run_id':spec['run_id'],'bundle':str(bundle),'model_id':model['model_id'],'revision':model['revision'],
        'status_object':'oss://'+model['bucket']+'/'+prefix+'status.json','result_object':'oss://'+model['bucket']+'/'+prefix+'result.tar.gz'}
    (folder/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    pool=subprocess.check_output(['curl','--noproxy','*','-fsSG','--connect-timeout','8','--max-time','30','https://nebula-proxy.example.invalid/queue/queue_nop','--data-urlencode','queue_list=["example_research_queue_308x"]'])
    (folder/'pool-before-submit.json').write_bytes(pool);detail=json.loads(pool)['data']['example_research_queue_308x']
    base=int(detail['guarantee_queue_detail']['free']['gpu']);shared=int(detail['shared_queue_detail']['resource_free']['gpu'])
    print('Free base/shared',base,shared,flush=True)
    subprocess.run([sys.executable,'scripts/nebula/launch_mi308x_prepared_job.py','--folder',str(folder),'--job-type','instant' if base>0 else 'queuing'],check=True)
    with (folder/'controller.log').open('ab') as log:
        proc=subprocess.Popen([str(ROOT/'.venv/bin/python'),'scripts/retail_stage4a_controller.py','--folder',str(folder.relative_to(ROOT))],stdout=log,stderr=log,start_new_session=True)
    (folder/'controller-pid.json').write_text(json.dumps({'pid':proc.pid,'predecessor':receipt['task_id']}))
    print('Recovery controller',proc.pid,flush=True)

if __name__=='__main__':main()
