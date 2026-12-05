"""Compare the frozen exposure control and the two residual rounds on 92 matched games."""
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

from freeze_round2 import ROOT,PARENT,RUNTIME,read
from release import APPROVAL,released

expected={g.task_id:g.family for g in list_games(Path('work/alfworld-assets/json_2.1.1'),'valid_seen') if g.family in FAMILIES}
assert len(expected)==92
groups={'overall':expected,**{f:{task:k for task,k in expected.items() if k==f} for f in FAMILIES}}


def load(folder,key):
    shards=[p.parent for p in folder.glob('w*/plan.json') if (p.parent/'retrieved/output/runtime-version.txt').is_file()]
    assert len(shards)==46,(folder,len(shards))
    for shard in shards:
        out=shard/'retrieved/output'
        assert (out/'runtime-version.txt').read_text().strip()==RUNTIME
        if folder.parent==ROOT:
            status,boot=read(shard/'status.json'),read(out/'bootstrap-status.json')
            assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
            assert status['exit_code']==boot['exit_code']==0
            assert read(shard/'plan.json')['dependencies_sha256']==read(
                PARENT/'dependencies-gate1b-v1/w00/retrieved/output/smoke/asset.json')['sha256']
    return read_results(folder,expected,adapter_key=key)


bare,identity=load(PARENT/'bare-gate1-v1','lora_sha256')
a32,a32_id=load(PARENT/'stage3a/eval-kv','kv_sha256')
m1,m1_id=load(PARENT/'stage3b/eval-kv','kv_sha256')
lora,lora_id=load(PARENT/'stage3b/eval-lora','lora_sha256')
a16,a16_id=load(ROOT/'eval-step16','kv_sha256')
assert all(ident[:3]==identity[:3] for ident in (a16_id,a32_id,m1_id,lora_id))
assert a16_id[3]==read(ROOT/'eval-step16/kv-asset.json')['sha256']=='04228849478cd37fd40441ab728eb674ecc7c88b0bd3826a082c0e586c1adf72'
assert m1_id[3]==read(ROOT/'collect-m1/kv-asset.json')['sha256']
assert lora_id[3]==read(PARENT/'stage3b/training-summary.json')['lora']['checkpoints']['46']['sha256']
assert [sum(r['success'] for r in rows.values()) for rows in (bare,a16,a32,m1,lora)]==[13,23,20,40,41]
cohorts={'bare':bare,'step16':a16,'step32':a32,'m1':m1,'lora':lora}
refs={'step16':('bare','step32','m1')}
training=None
if '--control-only' not in sys.argv:
    training=read(ROOT/'training-summary.json')
    if released(training):
        m2,m2_id=load(ROOT/'eval-m2','kv_sha256')
        assert m2_id[:3]==identity[:3] and m2_id[3]==training['checkpoints']['36']['sha256']
        cohorts['m2']=m2
        refs['m2']=('bare','step16','step32','m1','lora')
refs['m1']=('bare','step16','step32')


def summarize(collection):
    result=group_metrics(collection)
    verbs=Counter()
    same=0
    alternate=0
    for row in collection:
        actions=[t['action'] or '' for t in row['turns']]
        verbs.update(action.split()[0] if action else '(未提取动作)' for action in actions)
        same+=any(a.startswith('go to ') and len(list(run))>=3 for a,run in groupby(actions))
        alternate+=any(a.startswith('go to ') and b.startswith('go to ') and a!=b and [a,b]*3==actions[i:i+6]
                       for i,(a,b) in enumerate(zip(actions,actions[1:])))
    result.update(first_verbs=dict(verbs),same_go_ge3=same,alternating_go_ge6=alternate)
    return result


def pair(reference,candidate,ids):
    tasks=sorted(ids)
    for task in tasks:
        assert reference[task]['turns'][0]['state']==candidate[task]['turns'][0]['state'],task
    def scores(data):
        return [{'task_id':t,'episode_seed':data[t]['seed'],'score':int(data[t]['success'])} for t in tasks]
    paired=diagnostic_binary_summary(scores(reference),scores(candidate),tasks,[identity[2]],resamples=20_000)
    return {k:v for k,v in paired.items() if not k.startswith('replicate_')}


metrics={name:{f:summarize([rows[t] for t in tasks]) for f,tasks in groups.items()} for name,rows in cohorts.items()}
comparisons={name:{f:{ref:pair(cohorts[ref],cohorts[name],tasks) for ref in targets} for f,tasks in groups.items()}
             for name,targets in refs.items()}
out={'seed':identity[2],'model_revision':identity[0],'data_zip_sha256':identity[1],
     'metrics':metrics,'comparisons':comparisons,'m2_training_eligible':training['eligible'] if training else None,
     'm2_manual_release':read(APPROVAL) if training and APPROVAL.is_file() else None}
path=ROOT/('control-summary.json' if '--control-only' in sys.argv else 'paired-summary.json')
path.write_text(json.dumps(out,indent=2)+'\n')
print({n:m['overall']['successes'] for n,m in metrics.items()},flush=True)
