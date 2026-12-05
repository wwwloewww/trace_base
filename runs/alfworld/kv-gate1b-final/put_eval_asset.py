"""Validate and upload the preselected checkpoint for a single final evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from safetensors import safe_open

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('candidate',choices=['init','clean','heat','cool','picktwo'])
args=parser.parse_args()
root=Path(__file__).parent
candidate=args.candidate
out=root/f'eval-{candidate}'
out.mkdir(exist_ok=True)
if candidate=='init':
    source=root/'init-export/w00/retrieved/output/smoke'
    families=['Clean','Heat','Cool','PickTwo']
    step=0
    run=json.loads((source/'initialization.json').read_text())
    ref=json.loads(Path('runs/alfworld/kv-gate1b-v2b/w00/retrieved/output/smoke/training.json').read_text())
    for key in ('prefix_init_text','prefix_init_token_ids','prefix_init_shape'):
        assert run[key]==ref[key],key
    assert run['zero_residual'] is True and run['step']==0
    expected_sha=None
else:
    source=root/f'train-{candidate}/w00/retrieved/output/smoke'
    gate=json.loads((root/f'train-{candidate}/gate.json').read_text())
    assert gate['passed'] is True, gate
    families=[gate['family']]
    step=16
    expected_sha=gate['checkpoints']['16']
checkpoint=source/f'kv-prefix-step-{step:06d}.safetensors'
with safe_open(checkpoint,framework='np') as f:
    assert set(f.keys())=={'keys','values'}
    assert all(f.get_slice(k).get_shape()==[36,8,32,128] and f.get_slice(k).get_dtype()=='BF16' for k in f.keys())
with checkpoint.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
if expected_sha: assert sha==expected_sha
key=f'visual-intelligence/example-namespace/trace-base/alfworld/kv-gate1b-final/{candidate}/step{step}/{sha}/kv-prefix.safetensors'
subprocess.run(['/usr/local/bin/ossutil','cp','-f',str(checkpoint),f'oss://trace-example-bucket/{key}'],check=True)
asset={'object_key':key,'size':checkpoint.stat().st_size,'sha256':sha,'families':families,'step':step}
(out/'kv-asset.json').write_text(json.dumps(asset,indent=2)+'\n')
print(json.dumps(asset))
