"""Prepare a disjoint ALFWorld train-only supplement from the frozen sampling protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from dormant_kv.alfworld_env import list_games
from dormant_kv.counterfactual import collection_cohort

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--round',required=True,type=int)
parser.add_argument('--per-family',required=True,type=int)
parser.add_argument('--families',required=True,nargs='+',choices=['Clean','Heat','Cool'])
args=parser.parse_args()
root=Path(__file__).parent
out=root/f'collect-wave{args.round}'
out.mkdir(exist_ok=True)
previous=Path('runs/alfworld/rollback-gate1-v1')
def ids_from(root):
    return {task for p in root.glob('w*/plan.json') for task in json.loads(p.read_text())['game_ids']}
excluded=ids_from(previous)
for wave in range(1,args.round):
    excluded.update(ids_from(root/f'collect-wave{wave}'))
assert len(ids_from(previous))==128
exclude_path=out/'excluded-train-games.json'
exclude_path.write_text(json.dumps(sorted(excluded),indent=2)+'\n')
data=Path('work/alfworld-assets/json_2.1.1')
textworld=next(Path('work/alfworld-uv-cache/sdists-v11/index').glob('*/textworld/1.8.0/*/src'))
seed=157
shards=len(args.families)*args.per_family

def prepare(shard):
    w=f'w{shard:03d}'
    folder=out/w
    command=[sys.executable,'scripts/nebula/prepare_alfworld_baseline.py',
             '--data-dir',str(data),'--textworld-source',str(textworld), '--run-dir',str(folder),
             '--run-id',f'trace-alfworld-kv-final-collect{args.round}-{w}', '--collect', '--modes','no-think',
             '--families',*args.families,'--per-family',str(args.per_family),'--seed',str(seed),
             '--sample-branches','--max-branches','16','--shards',str(shards),'--shard',str(shard),
             '--environment-feedback','--exclude-train-games',str(exclude_path),
             '--dependencies-asset','runs/alfworld/dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json']
    if not (folder/'plan.json').is_file():
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    return json.loads((folder/'plan.json').read_text())

with ThreadPoolExecutor(max_workers=10) as pool:
    plans=list(pool.map(prepare,range(shards)))
train=[g for g in list_games(data,'train') if g.task_id not in excluded]
seen={g.task_id for g in list_games(data,'valid_seen')}
expected={g.task_id:g.family for g in collection_cohort(train,args.families,args.per_family,seed)}
actual=[g for p in plans for g in p['game_ids']]
assert len(actual)==len(set(actual))==shards
assert not set(actual)&(excluded|seen)
assert set(actual)==expected.keys()
assert all(p['split']=='train' and p['sample_branches'] and len(p['game_ids'])==1 for p in plans)
print(dict(Counter(expected.values())), 'nonoverlapping official train games frozen.',flush=True)
