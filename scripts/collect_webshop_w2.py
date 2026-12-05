"""W2-only progress and archives via OSS CLI, retaining completed attempts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from collect_webshop_jobs import collect

RUN=Path('runs/webshop/stage2_anchor_2x2');EV=Path('evidence/webshop/stage2')

def job(folder):
    cached=folder/'retrieval.json'
    status=json.loads(cached.read_text()) if cached.exists() else collect(folder)
    plan=json.loads((folder/'plan.json').read_text())
    result={'group':plan['group'],'job':folder.name,'gpus':plan['gpus'],**status}
    if plan['stage']=='train' and plan.get('progress_object'):
        r=subprocess.run(['/usr/local/bin/ossutil','cat',plan['progress_object']],capture_output=True,text=True,timeout=30)
        if r.returncode==0:
            progress,_=json.JSONDecoder().raw_decode(r.stdout);result['training_progress']=progress
    if status['stage']=='retrieved' and plan['stage']=='eval':
        files=[p for p in (folder/'retrieved/output/smoke').glob('rank-*/webshop-*.json') if not p.name.endswith('-upload-error.json')]
        result['episodes']=len(files)
        if status.get('worker_exit')==0:assert len(files)==len(plan['items'])
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('train','eval'),required=True);a=p.parse_args()
    folders=[p.parent for p in sorted((RUN/a.stage).glob('*/*/receipt.json'))]
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(job,folders))
    value={'stage':a.stage,'jobs':results,'stages':dict(Counter(r['stage'] for r in results)),
        'submitted_gpus':sum(r['gpus'] for r in results),'episodes_retrieved':sum(r.get('episodes',0) for r in results)}
    (EV/f'{a.stage}-progress.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value),flush=True)

if __name__=='__main__':main()
