"""Use the frozen Gate 1A cohort for the initialization or target-family KV evaluations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from dormant_kv.alfworld_env import list_games
from dormant_kv.baseline import select_pilot

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('candidate',choices=['init','clean','heat','cool','picktwo'])
args=parser.parse_args()
root=Path(__file__).parent
family={'clean':'Clean','heat':'Heat','cool':'Cool','picktwo':'PickTwo'}.get(args.candidate)
families=[family] if family else ['Clean','Heat','Cool','PickTwo']
count={'Clean':13,'Heat':8,'Cool':13,'PickTwo':12,None:46}[family]
output=root / f'eval-{args.candidate}'
data=Path('work/alfworld-assets/json_2.1.1')
textworld=next(Path('work/alfworld-uv-cache/sdists-v11/index').glob('*/textworld/1.8.0/*/src'))
refs=Path('runs/alfworld/lora-step8-gate1a-v2')
cohort=select_pilot([game for game in list_games(data,'valid_seen') if game.family in families],0,101)
expected=Counter(game.task_id for game in cohort)
observed=Counter()
for path in refs.glob('w*/retrieved/output/smoke/no-think/*/*.json'):
    row=json.loads(path.read_text())
    if row['family'] in families: observed[row['task_id']]+=1
assert expected==observed and set(expected.values())=={1}
asset_path=output / 'kv-asset.json'
asset=json.loads(asset_path.read_text()); assert asset['families']==families
assert asset['step']==(16 if family else 0)
ref=json.loads((refs / 'w00/plan.json').read_text())

def prepare(shard):
    name=f'w{shard:02d}'
    folder=output/name
    command=[sys.executable,'scripts/nebula/prepare_alfworld_baseline.py','--data-dir',str(data),
             '--textworld-source',str(textworld),'--run-dir',str(folder),
             '--run-id',f'trace-alfworld-kv-final-eval-{args.candidate}-{name}',
             '--seed','101','--modes','no-think','--families',*families,'--environment-feedback',
             '--per-family','0','--shards',str(count),'--shard',str(shard),'--kv-asset',str(asset_path),
             '--dependencies-asset','runs/alfworld/dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json']
    if not (folder/'plan.json').is_file():
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    return json.loads((folder/'plan.json').read_text())

with ThreadPoolExecutor(max_workers=8) as pool:
    plans=list(pool.map(prepare,range(count)))
for field in ('model_revision','data_zip_sha256','seed','modes','environment_feedback','split'):
    assert all(plan[field]==ref[field] for plan in plans), field
assert all(plan['kv_sha256']==asset['sha256'] for plan in plans)
actual=Counter(game.task_id for plan in plans for game in cohort[plan['shard']::plan['shards']])
assert actual==expected
print(f'{len(expected)} exact games in {count} verified single-card shards.',flush=True)
