from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess,sys

from dormant_kv.alfworld_env import list_games

from validate_calibration import require_passing

root=Path(__file__).parent
locked, _ = require_passing()
data=Path('work/alfworld-assets/json_2.1.1');families=['Clean','Heat','Cool','PickTwo']
textworld=next(Path('work/alfworld-uv-cache/sdists-v11/index').glob('*/textworld/1.8.0/*/src'))
ref=root.parent/'bare-gate1-v1'; original=json.loads((ref/'w00/plan.json').read_text())
expected=Counter(json.loads(path.read_text())['task_id'] for path in ref.glob('w*/retrieved/output/smoke/no-think/*/*.json'))
cohort=[g for g in list_games(data,'valid_seen') if g.family in families]
assert len(cohort)==92 and expected==Counter(g.task_id for g in cohort)
assert not expected.keys() & set(locked['inputs']['background_ids'] + locked['inputs']['positive_task_ids'])
metadata={}
for phase in ('full','hot'):
    asset=root/f'eval-{phase}/fusion-asset.json';spec=json.loads(asset.read_text())
    assert spec['config_lock']==locked['locked'] and spec['sha256']==locked['artifact_sha256'][phase] and spec['families']==families
    metadata[phase]=asset,spec

def prepare(job):
    stage,shard=job;asset,spec=metadata[stage]; name=f'w{shard:02d}';folder=root/f'eval-{stage}'/name
    command=[sys.executable,'scripts/nebula/prepare_alfworld_baseline.py','--data-dir',str(data),
             '--textworld-source',str(textworld),'--run-dir',str(folder),'--run-id',f'trace-alfworld-gate2c-v3-{stage}-{name}',
             '--seed','101','--modes','no-think','--families',*families,'--environment-feedback','--per-family','0',
             '--shards','46','--shard',str(shard),'--fusion-asset',str(asset),
             '--dependencies-asset','runs/alfworld/dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json']
    if not (folder/'plan.json').is_file():subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    d=json.loads((folder/'plan.json').read_text());assert d['fusion_sha256']==spec['sha256'] and d['families']==families
    assert all(d[k]==original[k] for k in ('model_revision','data_zip_sha256','seed','modes','split','environment_feedback'))

with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(prepare,[(k,i) for i in range(46) for k in metadata]))
for phase,(_,spec) in metadata.items():print(phase,92,46,spec['mounted'],spec['sha256'])
