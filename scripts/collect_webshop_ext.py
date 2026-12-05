"""Read W1-ext logs/episodes via OSS CLI, without touching old W1 outputs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from collect_webshop_jobs import collect

RUN=Path('runs/webshop/stage1_ext_collect');EV=Path('evidence/webshop/stage1_ext')

def numeric(path,job):
    r=json.loads(path.read_text());assert r['split']=='train' and r['seed']==17
    assert r['model_revision']=='b968826d9c46dd6066d109eabc6255188de91218'
    a=r['attempts'];assert 1<=len(a)<=16 and a[0]['depth']==0 and max(x['depth'] for x in a)<=3
    assert all(math.isfinite(x['score']) and 0<=x['score']<=1 for x in a)
    return {'task_id':r['task_id'],'root_success':a[0]['score']==1.0,'root_score':a[0]['score'],
        'attempts':len(a),'raw_flips':len(r['flips']),'seconds':r['wall_seconds'],'source_job':job,
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def job(folder,known):
    plan=json.loads((folder/'plan.json').read_text());registry=RUN/'episodes';registry.mkdir(exist_ok=True)
    allowed={i['task_id'] for i in plan['items']}
    cached=folder/'retrieval.json'
    if cached.exists() and json.loads(cached.read_text()).get('worker_exit')==0:
        result=json.loads(cached.read_text())
    else:result=collect(folder)
    added=[]
    if result['stage']=='retrieved':
        assert result['worker_exit']==0,('Worker failure',folder.name)
        files=list((folder/'retrieved/output/smoke').glob('rank-*/*-collect.json'))
        assert len(files)==len(allowed)
        for source in files:
            identifier=source.name.removesuffix('-no-think-collect.json');assert identifier in allowed
            dest=registry/(identifier+'.json')
            if not dest.exists():shutil.copy2(source,dest)
            else:assert hashlib.sha256(source.read_bytes()).hexdigest()==hashlib.sha256(dest.read_bytes()).hexdigest()
            if identifier not in known:added.append(numeric(dest,folder.name))
    else:
        response=subprocess.run(['/usr/local/bin/ossutil','ls',plan['status_object'].rsplit('/',1)[0]+'/episodes/'],
            capture_output=True,text=True,timeout=30)
        if response.returncode==0:
            expected={url:name for name,url in plan['episode_objects'].items()}
            for url in re.findall(r'oss://[^\s]+\.json',response.stdout):
                assert url in expected
                identifier=expected[url].removesuffix('-no-think-collect');assert identifier in allowed
                if identifier in known:continue
                dest=registry/(identifier+'.json')
                if not dest.exists():
                    pending=dest.with_suffix('.pending')
                    copied=subprocess.run(['/usr/local/bin/ossutil','cp','-f',url,str(pending)],capture_output=True,timeout=60)
                    if copied.returncode:continue
                    pending.replace(dest)
                added.append(numeric(dest,folder.name))
    return result,added

def main():
    ledger=RUN/'episode-index.json';known=json.loads(ledger.read_text()) if ledger.exists() else {}
    folders=[f.parent for f in sorted(RUN.glob('w*/receipt.json'))]
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(lambda f:job(f,known),folders))
    for _,rows in results:
        for r in rows:
            if r['task_id'] in known:assert known[r['task_id']]['sha256']==r['sha256']
            else:known[r['task_id']]=r
    expected=set(json.loads((RUN/'queue.json').read_text())['new_train_cohort']);assert set(known)<=expected
    pending=ledger.with_suffix('.pending');pending.write_text(json.dumps(known,indent=2)+'\n');pending.replace(ledger)
    from collections import Counter
    progress={'stage':'WebShop W1-ext','status':'collecting','new_tasks_completed':len(known),'new_tasks_total':1200,
        'new_root_success':sum(r['root_success'] for r in known.values()),'new_raw_flips':sum(r['raw_flips'] for r in known.values()),
        'job_stages':dict(Counter(r['stage'] for r,_ in results)),'submitted_jobs':len(folders),
        'dev_rerun':False,'training_started':False,'test_sessions_opened':0}
    (EV/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)

if __name__=='__main__':main()
