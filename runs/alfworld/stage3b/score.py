"""Score Stage 3-b and the archived matched controls on exactly 92 developer tasks."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path('scripts').resolve()))
from summarize_alfworld_checkpoint import FAMILIES,read_results
from summarize_alfworld_baseline import group_metrics
from trace_base.evaluation import diagnostic_binary_summary
from dormant_kv.alfworld_env import list_games
from validate_training import ROOT, RUNTIME, read, verb

parent=ROOT.parent
expected={g.task_id:g.family for g in list_games(Path('work/alfworld-assets/json_2.1.1'),'valid_seen') if g.family in FAMILIES}
assert len(expected)==92
groups={'overall':expected,**{f:{task:k for task,k in expected.items() if k==f} for f in FAMILIES}}


def load(folder,key,cohort=expected,parts=46,families=FAMILIES):
    successful=[p.parent for p in folder.glob('w*/plan.json') if (p.parent/'retrieved/output/runtime-version.txt').is_file()]
    assert len(successful)==parts,(folder,len(successful))
    for path in successful:
        out=path/'retrieved/output'
        assert (out/'runtime-version.txt').read_text().strip()==RUNTIME
        if folder.parent==ROOT:
            status,boot=read(path/'status.json'),read(out/'bootstrap-status.json')
            assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
            assert status['exit_code']==boot['exit_code']==0
            assert read(path/'plan.json')['dependencies_sha256']==read(
                parent/'dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json')['sha256']
    return read_results(folder,cohort,families=families,adapter_key=key)


refs={}
bare,base=load(parent/'bare-gate1-v1','lora_sha256')
refs['bare']=bare
for name,folder,key in (
    ('pooled_kv34','kv-eval-gate1b-v2b','kv_sha256'),
    ('shared_sink','kv-gate2ba/eval-shared','kv_sha256'),
    ('sequential_lora','kv-gate2a/eval-stage4','lora_sha256')):
    rows,keyed=load(parent/folder,key)
    assert keyed[:3]==base[:3]
    refs[name]=rows
for name in ('kv','lora'):
    rows,keyed=load(parent/f'stage3a/eval-{name}',f'{name}_sha256')
    assert keyed[:3]==base[:3]
    refs[f'unanchored_{name}']=rows
refs['oracle']={}
for f,n in {'Clean':13,'Heat':8,'Cool':13,'PickTwo':12}.items():
    rows,keyed=load(parent/f'kv-gate1b-final/eval-{f.lower()}','kv_sha256',groups[f],n,[f])
    assert keyed[:3]==base[:3]
    assert keyed[3]==read(parent/f'kv-gate1b-final/train-{f.lower()}/gate.json')['checkpoints']['16']
    refs['oracle'].update(rows)
assert {k:sum(r['success'] for r in rows.values()) for k,rows in refs.items()}=={
    'bare':13,'pooled_kv34':32,'shared_sink':28,'sequential_lora':0,'oracle':38,'unanchored_kv':20,'unanchored_lora':0}
if '--references-only' in sys.argv:
    print('Verified 92 matched results for all archived references',base[:3])
    raise SystemExit(0)

train=read(ROOT/'training-summary.json')
candidates={}
for name,record in train.items():
    if not record['eligible']:
        continue
    rows,ident=load(ROOT/f'eval-{name}',f'{name}_sha256')
    assert ident[:3]==base[:3] and ident[3]==record['checkpoints']['46']['sha256']
    candidates[name]=rows


def pair(ref,candidate,ids):
    tasks=sorted(ids)
    for task in tasks:
        assert ref[task]['turns'][0]['state']==candidate[task]['turns'][0]['state'],task
    def scores(rows):
        return [{'task_id':task,'episode_seed':rows[task]['seed'],'score':int(rows[task]['success'])} for task in tasks]
    summary=diagnostic_binary_summary(scores(ref),scores(candidate),tasks,[base[2]],resamples=20_000)
    return {k:v for k,v in summary.items() if not k.startswith('replicate_')}


def actions(rows):
    items=[row for row in rows]
    distribution=Counter(verb(t.get('action')) for row in items for t in row['turns'])
    rejected=Counter(verb(t.get('action')) for row in items for t in row['turns'] if not t.get('admissible'))
    streaks=0
    same=0
    alternating=0
    for row in items:
        commands=[t.get('action') or '' for t in row['turns']]
        streaks+=any(len(list(g))>=5 for label,g in groupby(commands,lambda a:a.startswith('go to ')) if label)
        same+=any(len(list(g))>=3 for label,g in groupby(commands) if label.startswith('go to '))
        alternating+=any(a.startswith('go to ') and b.startswith('go to ') and a!=b and [a,b]*3==commands[i:i+6]
                         for i,(a,b) in enumerate(zip(commands,commands[1:])))
    return {'first_verbs':dict(distribution),'inadmissible_first_verbs':dict(rejected),
            'episodes_with_navigation_run_ge5':streaks,'episodes_with_same_go_ge3':same,
            'episodes_with_alternating_go_ge6':alternating}


all_runs={**refs,**candidates}
metrics={}
for name,rows in all_runs.items():
    metrics[name]={}
    for scope,ids in groups.items():
        collection=[rows[t] for t in ids]
        metrics[name][scope]={**group_metrics(collection),'actions':actions(collection)}
        for success in (True,False):
            subset=[r for r in collection if r['success']==success]
            metrics[name][scope]['success_actions' if success else 'failure_actions']=actions(subset)

comparisons={name:{scope:{key:pair(ref,rows,ids) for key,ref in refs.items()}
                   for scope,ids in groups.items()} for name,rows in candidates.items()}
if set(candidates)=={'kv','lora'}:
    comparisons['kv_vs_lora']={scope:pair(candidates['lora'],candidates['kv'],ids) for scope,ids in groups.items()}
output={'seed':base[2],'model_revision':base[0],'data_zip_sha256':base[1],'metrics':metrics,'comparisons':comparisons,
        'checkpoint_sha256':{name:train[name]['checkpoints']['46']['sha256'] for name in candidates}}
(ROOT/'paired-summary.json').write_text(json.dumps(output,indent=2)+'\n')
print({name:{scope:m['successes'] for scope,m in scopes.items()} for name,scopes in metrics.items()})
