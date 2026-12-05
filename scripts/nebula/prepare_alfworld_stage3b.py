"""Freeze functional-dormancy anchors from verified train-only rollback archives."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


SOURCES=('rollback-gate1-v1','picktwo-gate1b-v1','kv-gate1b-final/collect-wave1','kv-gate1b-final/collect-wave2')
PRIORITY=('clean','cool','heat','take','put','open')
QUOTAS={**dict.fromkeys(PRIORITY,20),'examine':16,'close':16,'inventory':15,'look':15}
REFLECTION='Experience from the previous attempt:'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text())


def collect(runs, train, triggering):
    by_verb=defaultdict(list)
    seen=set()
    sources={}
    for source in SOURCES:
        counts=Counter()
        for folder in sorted((runs/source).glob('w*')):
            out=folder/'retrieved/output'
            paths=sorted((out/'smoke').glob('*/*.json'))
            if not paths:
                continue
            plan,status,boot=(read(p) for p in (folder/'plan.json',folder/'status.json',out/'bootstrap-status.json'))
            if (plan['split']!='train' or plan['stage']!='collect' or status['stage']!='finished'
                    or status['attempt_id']!=boot['attempt_id'] or status['exit_code']!=0 or boot['exit_code']!=0):
                raise ValueError(f'Unverified train collector: {folder.name}')
            for path in paths:
                raw=path.read_bytes()
                tree=json.loads(raw)
                task=tree['task_id']
                if task not in plan['game_ids'] or not (train/task/'game.tw-pddl').is_file():
                    raise ValueError('Archive task lacks verified train provenance')
                counts['task_archives']+=1
                archive_sha=sha(raw)
                for index, branch in enumerate(tree['attempts']):
                    if branch['success'] is not True:
                        continue
                    counts['successful_branches']+=1
                    if branch['task_id']!=task or branch['depth']<0:
                        raise ValueError('Invalid train tree branch identity')
                    depth=branch['depth']
                    start=int(depth>0)
                    counts['skipped_rewind_first_turns']+=start
                    for turn_index, turn in enumerate(branch['turns'][start:],start):
                        action=turn['action']
                        if turn['admissible'] is not True or not action:
                            continue
                        verb=action.split()[0]
                        prompt=turn['prompt']
                        if verb not in QUOTAS or REFLECTION in prompt or turn.get('reflection'):
                            continue
                        allowed=turn['state']['actions']
                        if action not in allowed:
                            raise ValueError('Archived admissibility disagrees with action list')
                        key=(task,sha(prompt.encode()))
                        if key in triggering:
                            counts['excluded_frozen_trigger_overlap']+=1
                            continue
                        if key in seen:
                            counts['deduplicated']+=1
                            continue
                        seen.add(key)
                        item={'task_id':task,'prompt_sha256':key[1],'student_prompt':prompt,'teacher_prompt':prompt,
                              'action':action,'admissible_actions':allowed}
                        origin={'task_id':task,'prompt_sha256':key[1],'source':str(path.relative_to(runs)),
                                'archive_json_sha256':archive_sha,'branch':index,'depth':depth,'turn_index':turn_index}
                        by_verb[verb].append((item,origin))
                        counts['eligible_unique']+=1
        sources[source]=dict(counts)
    return by_verb,sources


def main():
    repo=Path(__file__).resolve().parents[2]
    runs=repo/'runs/alfworld'
    stage=runs/'stage3b'
    wake=runs/'stage3a/mixed-182.jsonl'
    mixed=wake.read_bytes()
    wake_sha=sha(mixed)
    manifest=read(wake.parent/'mixed-manifest.json')
    wake_rows=[json.loads(line) for line in mixed.splitlines()]
    if wake_sha!=manifest['input_sha256'] or len(wake_rows)!=182 or any('family' in r for r in wake_rows):
        raise ValueError('Expected the frozen Stage 3-a unlabeled wake pool')
    triggering={(r['task_id'],sha(r['student_prompt'].encode())) for r in wake_rows}
    by_verb,sources=collect(runs,repo/'work/alfworld-assets/json_2.1.1/train',triggering)
    rng=random.Random(17)
    selected=[]
    for v,n in QUOTAS.items():
        if len(by_verb[v])<n:
            raise ValueError(f'Not enough verified {v} anchors: {len(by_verb[v])}/{n}')
        selected.extend(rng.sample(by_verb[v],n))
    rng.shuffle(selected)
    stage.mkdir(parents=True,exist_ok=True)
    anchors=stage/'anchor-182.jsonl'
    data=''.join(json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n' for row,_ in selected).encode()
    anchor_sha=sha(data)
    assert len(selected)==182
    if anchors.exists() and anchors.read_bytes()!=data:
        raise ValueError('The proposed anchors differ from the pre-existing frozen pool')
    anchors.write_bytes(data)
    evidence={'split':'train','seed':17,'examples':len(selected),'wake_sha256':wake_sha,'anchor_sha256':anchor_sha,
              'source_audit':sources,'eligible_by_verb':{k:len(v) for k,v in by_verb.items()},
              'selected_by_verb':QUOTAS,'provenance':[origin for _,origin in selected]}
    (stage/'anchor-manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
    for name,lr,opts in [('kv','2e-3',['--kv-residual','--slots','32']),('lora','1e-4',[])]:
        folder=stage/f'train-{name}/w00'
        if not (folder/'plan.json').exists():
            subprocess.run([sys.executable,str(repo/'scripts/nebula/prepare_alfworld_lora.py'),
                '--run-id',f'trace-alfworld-{name}-stage3b-functional-dormant','--run-dir',str(folder),
                '--inputs',str(wake),'--input-sha256',wake_sha,'--anchors',str(anchors),
                '--mode','no-think','--seed','17','--learning-rate',lr,'--updates','46','--epochs','2',
                '--warmup-steps','4','--min-lr-ratio','.1','--save-steps','23','46','--matched-schedule',*opts],
                check=True,stdout=subprocess.DEVNULL)
        plan=read(folder/'plan.json')
        bundle=Path(plan['bundle'])
        assert (bundle/'anchor-182.jsonl').read_bytes()==data and (bundle/'counterfactuals.jsonl').read_bytes()==mixed
        assert plan['anchor_sha256']==anchor_sha and plan['input_sha256']==wake_sha and plan['split']=='train'
    print('Anchor SHA-256',anchor_sha)
    print('Successful branches',sum(c['successful_branches'] for c in sources.values()))
    print('Strata',QUOTAS)


if __name__=='__main__':
    main()
