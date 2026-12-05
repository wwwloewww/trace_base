"""Poll the exact Gate 1B-final worker receipts and verify new archives through OSS CLI."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path('scripts').resolve()))
from collect_alfworld_nebula import download

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('stages',nargs='+')
args=parser.parse_args()
root=Path(__file__).parent

def check(path):
    archived=path/'retrieved/output/bootstrap-status.json'
    state=path/'status.json'
    if archived.is_file() and state.is_file():
        a,b=map(lambda f:json.loads(f.read_text()),(archived,state))
        if b['stage']=='finished' and a['exit_code']==b['exit_code']==0 and a['attempt_id']==b['attempt_id']:
            return path.name,'retrieved'
    try:
        return download(path,'/usr/local/bin/ossutil',archive_timeout=480 if path.parent.name.startswith('train-') else 90)
    except subprocess.TimeoutExpired:
        return path.name,'observation_timeout'

for name in args.stages:
    stage=root/name
    paths=sorted(p.parent for p in stage.glob('w*/receipt.json'))
    plans=list(stage.glob('w*/plan.json'))
    with ThreadPoolExecutor(max_workers=16) as jobs:
        statuses=list(jobs.map(check,paths))
    saved='\n'.join(' '.join(map(str,s)) for s in statuses)+'\n'
    if stage.exists(): (stage/'oss-summary.txt').write_text(saved)
    print(name,f'{len(paths)}/{len(plans)} receipts',dict(Counter(s[1] for s in statuses)),flush=True)
    print('errors',[(s[0],s[1:]) for s in statuses if s[1] in ('finished','bootstrap_failed','runtime_incompatible','archive_attempt_mismatch')],flush=True) if any(s[1] in ('finished','bootstrap_failed','runtime_incompatible','archive_attempt_mismatch') for s in statuses) else None
