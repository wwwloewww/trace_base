"""Confirm exact terminal states before retrying workers whose OSS status is absent."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).parent
stage=root/sys.argv[1]
checks={'status_pending','status_fetch_failed','runtime_incompatible','bootstrap_failed','archive_attempt_mismatch'}
paths=[]
for line in (stage/'oss-summary.txt').read_text().splitlines():
    name,state,*tail=line.split()
    if state in checks or state=='finished' and tail!=['0']:
        paths.append(stage/name)
env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
env['NEBULA_USER_ID']='100001'

def query(path):
    receipt=json.loads((path/'receipt.json').read_text())
    try:
        result=subprocess.run(['nebula-cli','task','get',receipt['task_id'],'--output','json'],env=env,
                              capture_output=True,text=True,timeout=30)
        detail=json.loads(result.stdout); task=detail['task']
    except (subprocess.TimeoutExpired,json.JSONDecodeError,KeyError):
        return path.name,'observation_unavailable',''
    (path/'task-status.json').write_text(result.stdout)
    error=task.get('error') or ''
    if "'list' object has no attribute 'get'" in error:
        kind='submit_list_error'
    elif 'exit code 143' in error.lower():
        kind='exit_143'
    elif error:
        kind='inspect_task_error'
    else:
        kind=''
    return path.name,task['status'],kind

with ThreadPoolExecutor(max_workers=6) as e:
    rows=list(e.map(query,paths))
print(stage.name,Counter(status for _,status,_ in rows))
for name,status,error in rows:
    if status not in ('queueing','running','pending','ready'):
        print(name,status,error)
