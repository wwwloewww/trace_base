"""Check live basic/shared capacity, then submit one prepared W1 job once."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import subprocess

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--job-type',choices=('instant','queuing'),required=True);a=p.parse_args()
    plan=json.loads((a.folder/'plan.json').read_text());assert plan['run_id'].startswith('trace-webshop-')
    assert plan['gpus'] in (1,2,4,8)
    assert not (a.folder/'receipt.json').exists() and not (a.folder/'submission.log').exists()
    raw=subprocess.check_output(['curl','--noproxy','*','-fsSG','--connect-timeout','8','--max-time','30',
        'https://nebula-api.example.invalid/queue/queue_nop','--data-urlencode',
        'queue_list=["your-mi308x-queue"]'],text=True)
    response=json.loads(raw);q=response['data']['your-mi308x-queue']
    basic=q['guarantee_queue_detail']['free']['gpu'];shared=q['shared_queue_detail']['resource_free']['gpu']
    snapshot={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'basic_free':basic,'shared_free':shared}
    (a.folder/'resources-before-submit.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    assert (basic if a.job_type=='instant' else shared)>=plan['gpus'],'Insufficient current selected-pool capacity'
    print(json.dumps(snapshot),flush=True)
    bundle=Path(plan['bundle']);worker=json.loads((bundle/'cluster.json').read_text())['worker']
    assert worker['gpu']==plan['gpus']*100
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    env['NEBULA_USER_ID']='YOUR_NEBULA_USER_ID'
    cmd=[str(Path.home()/'.local/bin/nebula-cli'),'run','mdl','--nebula_project','your-nebula-project',
        '--nebula_work_dir',str(bundle),'--queue','your-mi308x-queue','--worker_count','1',
        '--worker_gpu',str(plan['gpus']),'--worker_cpu',str(worker['cpu']//100),'--worker_memory',str(worker['memory']),
        '--algo_name','pytorch2100','--entry','bootstrap.py','--job_name',plan['run_id'],'--max_failover_times','0',
        '--public_pool_job_type='+a.job_type]
    with (a.folder/'submission.log').open('xb') as f:result=subprocess.run(cmd,env=env,stdout=f,stderr=f,timeout=180)
    result.check_returncode()
    ids=re.findall(r'Instance started: (\w+)',(a.folder/'submission.log').read_text());assert len(ids)==1
    receipt={'run_id':plan['run_id'],'task_id':ids[0],'job_type':a.job_type,'gpus':plan['gpus'],'status':'submitted'}
    (a.folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
