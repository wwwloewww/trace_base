"""Validate the exhaustive fresh train collection and freeze Round-2 triggers."""
from collections import Counter,defaultdict
from itertools import groupby
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys

ROOT=Path(__file__).parent
PARENT=ROOT.parent
RUNTIME='2.10.0+rocm7.2.0.gitb6ee5fde 7.2.26015 5.2.0'


def read(path):
    return json.loads(path.read_text())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def percentile_interval(k,n):
    z=NormalDist().inv_cdf(.975)
    p=k/n
    denom=1+z*z/n
    mid=(p+z*z/(2*n))/denom
    span=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [mid-span,mid+span]


def fisher_two_sided(a,n,b,m):
    successes=a+b
    total=math.comb(n+m,successes)
    def weight(x):
        return math.comb(n,x)*math.comb(m,successes-x)
    observed=weight(a)
    return min(1.0,sum(weight(x) for x in range(max(0,successes-m),min(n,successes)+1) if weight(x)<=observed)/total)


def verified_tree_files(root,*,kv=None):
    for folder in sorted(root.glob('w*')):
        out=folder/'retrieved/output'
        paths=sorted((out/'smoke').glob('*/*.json'))
        if not paths:
            continue
        spec,status,boot=[read(p) for p in (folder/'plan.json',folder/'status.json',out/'bootstrap-status.json')]
        assert spec['stage']=='collect' and spec['split']=='train' and spec.get('kv_sha256')==kv
        assert status['stage']=='finished' and status['attempt_id']==boot['attempt_id']
        assert status['exit_code']==boot['exit_code']==0 and (out/'runtime-version.txt').read_text().strip()==RUNTIME
        if kv:
            assert spec['sample_branches'] and spec['seed']==17 and spec['modes']==['no-think']
        files=[]
        for path in paths:
            data=read(path)
            assert not data['attempts'][0]['thinking']
            assert (Path('work/alfworld-assets/json_2.1.1/train') / data['task_id'] / 'game.tw-pddl').is_file()
            files.append((path,data))
        assert set(d['task_id'] for _,d in files)==set(spec['game_ids'])
        for path,data in files:
            yield path,data


def root_loop(turns):
    commands=[t['action'] or '' for t in turns]
    repeat=any(a.startswith('go to ') and len(list(run))>=3 for a,run in groupby(commands))
    alternate=any(a.startswith('go to ') and b.startswith('go to ') and a!=b and [a,b]*3==commands[i:i+6]
                  for i,(a,b) in enumerate(zip(commands,commands[1:])))
    return repeat or alternate


def freeze():
    cohort=read(ROOT/'collection-cohort.json')
    trees=list(verified_tree_files(ROOT/'collect-m1',kv=cohort['m1_sha256']))
    assert len(trees)==len({d['task_id'] for _,d in trees})==160
    assert {d['task_id'] for _,d in trees}==set(cohort['task_ids'])
    root_stats=defaultdict(Counter)
    candidates=[]
    seen=set()
    correction_stats=Counter()
    verb_counts=Counter()
    for path, data in trees:
        attempts=data['attempts']
        root=attempts[0]
        assert root['depth']==0 and root['parent'] is None and root['success']==root['terminal_state']['won']
        family=root['family'] # Stratified reporting only.
        stats=root_stats[family]
        stats['games']+=1
        stats['root_wins']+=root['success']
        stats['failed_root_with_navigation_loop']+=not root['success'] and root_loop(root['turns'])
        if root['success']:
            assert not data['flips']
            continue
        kept=0
        for row in data['flips']:
            child=attempts[row['attempt']]
            step=row['step']-1
            assert child['depth']>0 and child['parent']==row['parent'] and child['success'] and child['terminal_state']['won']
            turn=child['turns'][0]
            corrected=row['corrected_action']
            assert turn['admissible'] and turn['action']==corrected and corrected in row['admissible_actions']
            assert row['original_action']!=corrected and row['terminal_reward']==1
            parent=attempts[row['parent']]
            replay=parent['replayed_actions']
            visible=[v for v in parent['turns'] if v['action'] is not None]
            actions=[*replay,*(v['action'] for v in visible)]
            assert row['original_action']==actions[step] and row['task_id']==data['task_id']
            key=(row['task_id'],digest(row['student_prompt'].encode()),corrected)
            if key in seen:
                correction_stats['duplicate_corrections']+=1
                continue
            seen.add(key)
            label=corrected.split()[0]
            verb_counts[label]+=1
            original_index=step-len(replay)
            original_invalid=(original_index>=0 and not visible[original_index]['admissible'])
            original_go=row['original_action'].startswith('go to ')
            if original_go and original_invalid:
                correction_stats['inadmissible_go_corrected']+=1
                original=row['original_action']
                repeated=sum(v['action']==original and not v['admissible'] for v in visible)>=2
                correction_stats['repeated_inadmissible_go_corrected']+=repeated
                correction_stats['inadmissible_go_changed_to_interaction']+=label!='go'
            candidate={k:v for k,v in row.items() if k!='family'}
            candidate['source_tree']=str(path.relative_to(ROOT))
            candidates.append(candidate)
            kept+=1
        stats['tasks_with_verified_flip']+=kept>0
        stats['verified_flips']+=kept
    if len(candidates)<2:
        raise ValueError('The captured cohort cannot support two distinct Round-2 samples per step')
    candidates.sort(key=lambda r:(r['task_id'],r['seed'],r['attempt'],r['step']))
    raw=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in candidates).encode()
    path=ROOT/'round2-triggers.jsonl'
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError('The frozen Round-2 training pool cannot be replaced by a different sample set')
    path.write_bytes(raw)
    bare=list(verified_tree_files(PARENT/'rollback-gate1-v1'))
    assert len(bare)==128 and not {r['task_id'] for _,r in bare}&set(cohort['task_ids'])
    b=sum(r['attempts'][0]['success'] for _,r in bare)
    a=sum(f['root_wins'] for f in root_stats.values())
    result={'split':'train','checkpoint_sha256':cohort['m1_sha256'],'sha256':digest(raw),
            'unique_triggers':len(candidates),'verb_counts':dict(verb_counts),'correction_stats':dict(correction_stats),
            'family_stats':{k:dict(v) for k,v in root_stats.items()},
            'root_wins':a,'root_games':160,'root_wilson_95':percentile_interval(a,160),
            'archived_bare_wins':b,'archived_bare_games':len(bare),'archived_bare_wilson_95':percentile_interval(b,len(bare)),
            'independent_cohort_fisher_p':fisher_two_sided(a,160,b,len(bare)),
            'tasks_with_verified_flip':sum(f['tasks_with_verified_flip'] for f in root_stats.values())}
    (ROOT/'collection-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Round-2 collected',result,flush=True)


def train_bundle():
    folder=ROOT/'train-m2/w00'
    summary=read(ROOT/'collection-summary.json')
    replay=PARENT/'stage3a/mixed-182.jsonl'
    anchors=PARENT/'stage3b/anchor-182.jsonl'
    parent=ROOT/'collect-m1/kv-asset.json'
    assert digest(replay.read_bytes())==read(PARENT/'stage3a/mixed-manifest.json')['input_sha256']
    assert digest(anchors.read_bytes())==read(PARENT/'stage3b/anchor-manifest.json')['anchor_sha256']
    assert read(parent)['sha256']==summary['checkpoint_sha256']
    if not (folder/'plan.json').exists():
        subprocess.run([sys.executable,'scripts/nebula/prepare_alfworld_lora.py','--run-id','trace-alfworld-kv-stage3c-m2',
            '--run-dir',str(folder),'--inputs',str(ROOT/'round2-triggers.jsonl'),'--input-sha256',summary['sha256'],
            '--replay',str(replay),'--anchors',str(anchors),'--base-kv-asset',str(parent),'--mode','no-think',
            '--seed','17','--learning-rate','1e-3','--updates','36','--warmup-steps','4','--min-lr-ratio','.1',
            '--save-steps','18','36','--matched-schedule','--kv-residual','--slots','32'],
            check=True,stdout=subprocess.DEVNULL)
    spec=read(folder/'plan.json')
    assert spec['base_kv_sha256']==read(parent)['sha256'] and spec['world_size']==8
    for source,field in ((replay,'replay_sha256'),(anchors,'anchor_sha256'),(ROOT/'round2-triggers.jsonl','input_sha256')):
        assert digest(source.read_bytes())==spec[field]
    print('8-rank Round-2 training bundle verified',flush=True)


if __name__=='__main__':
    freeze()
    train_bundle()
