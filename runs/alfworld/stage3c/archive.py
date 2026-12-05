"""Index verified worker archives and read back the Stage 3-c deliverables."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from freeze_round2 import ROOT, read
from release import APPROVAL,released

train=read(ROOT/'training-summary.json')


def verified(folder):
    plan,receipt,status=[read(folder/name) for name in ('plan.json','receipt.json','status.json')]
    boot=read(folder/'retrieved/output/bootstrap-status.json')
    assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
    assert status['exit_code']==boot['exit_code']==0
    return {'task_id':receipt['task_id'],'attempt_id':status['attempt_id'],'run_id':plan['run_id'],
            'result_object':plan['result_object']}


counts={'eval-step16':46,'collect-m1':80,'train-m2':1}
if released(train):
    counts['eval-m2']=46
jobs={}
for stage,size in counts.items():
    jobs[stage]=[verified(folder) for folder in sorted((ROOT/stage).glob('w[0-9][0-9]'))]
    assert len(jobs[stage])==size
files=[ROOT/name for name in ('collection-cohort.json','collection-summary.json','round2-triggers.jsonl',
                               'training-summary.json','paired-summary.json')]
files.append(Path('reports/alfworld_stage3c_results.md'))
if APPROVAL.is_file():
    files.append(APPROVAL)
files.extend(Path(checkpoint['rollback']['path']) for checkpoint in train['checkpoints'].values())
manifest=ROOT/'archive-manifest.json'
manifest.write_text(json.dumps({'jobs':jobs,'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}},indent=2)+'\n')
prefix='oss://trace-example-bucket/visual-intelligence/example-namespace/trace-base/alfworld/stage3c/summary/'
with TemporaryDirectory(dir=ROOT) as work:
    for path in (*files,manifest):
        local=Path(work)/path.name
        object_name=prefix+path.name
        subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(path),object_name],check=True,capture_output=True)
        subprocess.run(['/usr/local/bin/ossutil','cp','-f',object_name,str(local)],check=True,capture_output=True)
        assert local.read_bytes()==path.read_bytes()
        print(path.name,object_name,flush=True)
