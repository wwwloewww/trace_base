"""Run the specified training-level gate for one verified family checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from safetensors import safe_open

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('family',choices=['Clean','Heat','Cool','PickTwo'])
args=p.parse_args(); family=args.family
root=Path(__file__).parent
folder=root/f'train-{family.lower()}'/'w00'
output=folder/'retrieved/output/smoke'
plan=json.loads((folder/'plan.json').read_text())
status=json.loads((folder/'status.json').read_text())
assert status['stage']=='finished' and status['exit_code']==0
config=json.loads((output/'training.json').read_text()); shape=[36,8,32,128]
expected={'carrier':'kv-residual','family':family,'teacher':'frozen_bare','ema_alpha':0.0,'loss':'forward_kl',
          'world_size':8,'skip_tokens':0,'mode':'no-think','seed':17,'warmup_steps':3,'slots':32,'updates':16,
          'min_lr_ratio':0.1,'learning_rate':0.002,'lambda_dorm':0,'checkpoint_steps':[8,16],
          'input_sha256':plan['input_sha256'],'prefix_init_shape':shape,'examples':plan['examples'],
          'trainable_parameters':2*math.prod(shape)}
assert all(config[k]==v for k,v in expected.items()), config
v2b=Path('runs/alfworld/kv-gate1b-v2b/w00/retrieved/output/smoke/training.json')
ref=json.loads(v2b.read_text())
assert all(config[k]==ref[k] for k in ('prefix_init_text','prefix_init_token_ids'))
rows=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
assert [r['step'] for r in rows]==list(range(1,17))
assert all(0<=r['valid']<=r['samples']<=8 and r['scored_tokens']>=r['samples']-r['empty_completions'] for r in rows)
n=sum(r['samples'] for r in rows); valid=sum(r['valid'] for r in rows)
late_n=sum(r['samples'] for r in rows[-4:]); late_valid=sum(r['valid'] for r in rows[-4:])
kl=mean(r['loss'] for r in rows[-4:]); grad=max(r['gradient_norm'] for r in rows)
finite=all(math.isfinite(r[k]) for r in rows for k in ('loss','gradient_norm'))
passed=finite and valid/n>=.80 and late_valid/late_n>=.85 and kl<.25 and grad<20
hashes={}
for step in (8,16):
    path=output/f'kv-prefix-step-{step:06d}.safetensors'
    with safe_open(path,framework='np') as checkpoint:
        assert set(checkpoint.keys())=={'keys','values'}
        assert all(checkpoint.get_slice(k).get_shape()==shape and checkpoint.get_slice(k).get_dtype()=='BF16'
                   for k in checkpoint.keys())
    with path.open('rb') as handle: hashes[step]=hashlib.file_digest(handle,'sha256').hexdigest()
result={'family':family,'passed':passed,'overall_valid':[valid,n],'late_valid':[late_valid,late_n],
        'late_kl':kl,'peak_gradient':grad,'all_finite':finite,'checkpoints':hashes,
        'cohort_sha256':plan['input_sha256'],'examples':plan['examples']}
(folder.parent/'gate.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
