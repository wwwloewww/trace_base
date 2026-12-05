"""Store compact platform state for W2 tasks, without environment credentials."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

RUN=Path('runs/webshop/stage2_anchor_2x2');EV=Path('evidence/webshop/stage2')
def get(url):
    return json.loads(subprocess.check_output(['curl','--noproxy','*','-fsS','--connect-timeout','8','--max-time','30',url],text=True))
def task(receipt):
    data=get('https://nebula-meta.example.invalid/nebula/meta?'+urlencode({'task_id':receipt['task_id']}))['data']
    return {**receipt,'task_status':data.get('task',{}).get('status'),'error':data.get('task',{}).get('error'),
        'application_status':data.get('application',{}).get('status')}
def main():
    receipts=[json.loads(p.read_text()) for p in sorted(RUN.glob('*/'+'*/*/receipt.json'))]
    with ThreadPoolExecutor(max_workers=6) as pool:states=list(pool.map(task,receipts))
    queue=get('https://nebula-proxy.example.invalid/queue/queue_nop?'+urlencode({'queue_list':'["example_mi308x_queue"]'}))['data']['example_mi308x_queue']
    value={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'tasks':states,
        'basic_free':queue['guarantee_queue_detail']['free']['gpu'],
        'shared_free':queue['shared_queue_detail']['resource_free']['gpu'],
        'running_gpus':sum(r['gpus'] for r in states if r['application_status']=='RUNNING')}
    folder=EV/'platform-snapshots';folder.mkdir(exist_ok=True)
    (folder/(value['time_utc'].replace(':','-')+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value),flush=True)
if __name__=='__main__':main()
