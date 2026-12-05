"""Index all current worker archives and verify the Stage 3-a summary copies on OSS."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from validate_training import ROOT,read

train=read(ROOT/'training-summary.json')
paired=read(ROOT/'paired-summary.json')


def verified_worker(folder):
    plan,receipt,status=[read(folder/x) for x in ('plan.json','receipt.json','status.json')]
    boot=read(folder/'retrieved/output/bootstrap-status.json')
    assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
    assert status['exit_code']==boot['exit_code']==0
    return {'task_id':receipt['task_id'],'attempt_id':status['attempt_id'],'run_id':plan['run_id'],
            'result_object':plan['result_object']}


training={k:verified_worker(ROOT/f'train-{k}'/'w00') for k in train}
evaluation={}
for k,message in train.items():
    if not message['eligible']:
        continue
    evaluation[k]=[verified_worker(f) for f in sorted((ROOT/f'eval-{k}').glob('w[0-9][0-9]'))]
    assert len(evaluation[k])==46 and paired['metrics'][k]['overall']['episodes']==92
summary=ROOT/'archive-manifest.json'
files=(ROOT/'mixed-182.jsonl',ROOT/'mixed-manifest.json',ROOT/'training-summary.json',ROOT/'paired-summary.json',
       Path('reports/alfworld_stage3a_results.md'))
manifest={'training':training,'evaluation':evaluation,'digests':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
summary.write_text(json.dumps(manifest,indent=2)+'\n')
target='oss://trace-example-bucket/visual-intelligence/example-namespace/trace-base/alfworld/stage3a/summary/'
with TemporaryDirectory(dir=ROOT) as scratch:
    for f in (*files,summary):
        copy=Path(scratch)/f.name
        uri=target+f.name
        subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(f),uri],check=True,capture_output=True)
        subprocess.run(['/usr/local/bin/ossutil','cp','-f',uri,str(copy)],check=True,capture_output=True)
        assert copy.read_bytes()==f.read_bytes()
        print(f.name,uri,flush=True)
