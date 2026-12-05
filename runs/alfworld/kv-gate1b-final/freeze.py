"""Verify terminal flips and freeze the training inputs for each family."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from dormant_kv.alfworld_env import list_games

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--waves',required=True,nargs='+',type=int)
parser.add_argument('--write',action='store_true')
parser.add_argument('--family',choices=['Clean','Heat','Cool'])
args=parser.parse_args()
root=Path(__file__).parent
frozen=root/'frozen'
data=Path('work/alfworld-assets/json_2.1.1')
train={g.task_id:g.family for g in list_games(data,'train')}
seen={g.task_id for g in list_games(data,'valid_seen')}
prior=Path('runs/alfworld/rollback-gate1-v1')
old_games={g for p in prior.glob('w*/plan.json') for g in json.loads(p.read_text())['game_ids']}
original=list(map(json.loads,(prior/'frozen-counterfactuals.jsonl').read_text().splitlines()))
assert len(original)==34
fresh=[]
collection={}
all_games=set()
for wave in args.waves:
    output=root/f'collect-wave{wave}'
    plans=[json.loads(p.read_text()) for p in output.glob('w*/plan.json')]
    games=[game for p in plans for game in p['game_ids']]
    assert not set(games)&(seen|all_games|old_games) and len(games)==len(set(games))
    assert set(games)<=train.keys()
    assert all(p['split']=='train' and p['sample_branches'] and p['max_branches']==16 for p in plans)
    all_games.update(games)
    if args.family:
        games=[game for game in games if train[game]==args.family]
        if not games:
            continue
    suffix=f'-{args.family.lower()}' if args.family else ''
    raw=output/f'verified-flips{suffix}.jsonl'
    if not raw.is_file():
        command=[sys.executable,'scripts/assemble_alfworld_counterfactuals.py',
                 '--run-dir',str(output),'--output',str(raw)]
        if args.family:
            selected=output/f'verify-games{suffix}.json'
            selected.write_text(json.dumps(games))
            command.extend(['--only-games',str(selected)])
        run=subprocess.run(command,check=True,capture_output=True,text=True)
        (output/f'verified-flips-summary{suffix}.json').write_text(run.stdout)
    collection[wave]=json.loads((output/f'verified-flips-summary{suffix}.json').read_text())
    items=list(map(json.loads,raw.read_text().splitlines()))
    assert all(r['task_id'] in games for r in items)
    fresh.extend(items)

registry={}
for family in ('Clean','Heat','Cool','PickTwo'):
    if args.family and family!=args.family:
        continue
    path=frozen/f'{family.lower()}.jsonl'
    if family=='PickTwo':
        data=path.read_bytes()
        assert hashlib.sha256(data).hexdigest()=='0158dd6ae0f559b9482bfd6428fd45a702b84e17272e26d2f28fcd59060bba6f'
        rows=list(map(json.loads,data.splitlines()))
        info={'frozen_examples':43,'sha256':hashlib.sha256(data).hexdigest(),'source':'exact prior verified PickTwo cohort'}
        assert len(rows)==43
    else:
        candidates=[r for r in original+fresh if r['family']==family]
        branch_ids=set()
        inputs=set()
        unique=[]
        for row in candidates:
            key=(row['task_id'],row['seed'],row['attempt'],row['step'])
            pair=(row['student_prompt'],row['teacher_prompt'])
            if key not in branch_ids and pair not in inputs:
                unique.append(row)
                branch_ids.add(key)
                inputs.add(pair)
        info={'initial_examples':sum(r['family']==family for r in original),
              'supplement_raw':sum(r['family']==family for r in fresh),
              'candidate_examples':len(candidates),'unique_candidates':len(unique)}
        old=[r for r in unique if r['task_id'] in old_games]
        new=[r for r in unique if r['task_id'] in all_games]
        assert len(old)+len(new)==len(unique)
        if len(unique)>50:
            new=random.Random(17).sample(new,50-len(old))
        rows=old+new
        data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
        info.update(frozen_examples=len(rows),sha256=hashlib.sha256(data).hexdigest())
        if args.write:
            if len(rows)<30: raise ValueError(f'{family}: {len(rows)} examples still require a bounded top-up')
            if path.exists(): assert path.read_bytes()==data
            else: path.write_bytes(data)
    assert all(train.get(r['task_id'])==family==r['family'] and r['task_id'] not in seen
               and r['terminal_reward']==1 and r['original_action']!=r['corrected_action']
               and r['corrected_action'] in r['admissible_actions'] for r in rows)
    assert len({(r['task_id'],r['seed'],r['attempt'],r['step']) for r in rows})==len(rows)
    info['distinct_train_games']=len({r['task_id'] for r in rows})
    info['distinct_state_action_corrections']=len({(r['task_id'],r['step'],r['student_prompt'],r['original_action'],r['corrected_action']) for r in rows})
    registry[family]=info
result={'families':registry,'supplement_waves':collection}
manifest_prefix='freeze-manifest' if args.write else 'candidate-counts'
family_suffix=f'-{args.family.lower()}' if args.family else ''
(root/f'{manifest_prefix}{family_suffix}.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
