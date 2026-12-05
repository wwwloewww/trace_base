"""Freeze strict terminal-flip wake and balanced same-branch dormant states."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

from dormant_kv.webshop_env import TaskGate,canonical,legal_action
from dormant_kv.webshop_rollout import state_from_record

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def assemble(files,gate):
    roots=[];wake={};dorm={};flipped=set();tasks=set()
    for file in files:
        record=json.loads(file.read_text());identifier=record['task_id']
        gate.require(identifier,'train');assert identifier not in tasks;tasks.add(identifier)
        attempts=record['attempts'];assert attempts and attempts[0]['depth']==0
        root=attempts[0];roots.append(root)
        by_number={a['attempt']:a for a in attempts}
        traces={}
        for branch in attempts:
            prefix=traces[branch['parent']][:branch['replayed_steps']] if branch['depth'] else []
            traces[branch['attempt']]=prefix+branch['turns']
        for row in record['flips']:
            assert not root['success'] and root['score']!=1.0
            branch=by_number[row['attempt']];turn=branch['turns'][0]
            assert branch['depth']>0 and branch['success'] and branch['score']==row['terminal_score']==1.0
            assert turn['admissible'] and legal_action(row['corrected_action'],state_from_record(turn['state']))
            assert row['original_action']!=row['corrected_action'] and turn['reflection_injected']
            original=traces[branch['parent']][branch['replayed_steps']]
            assert row['original_action']==original['action'] and turn['state']==original['state']
            assert row['student_prompt']!=row['teacher_prompt'] and row['reflection'] in row['teacher_prompt']
            assert row['prefix_sha256']==turn['prefix_sha256']
            assert row['prefix_sha256']==hashlib.sha256(row['student_prompt'].encode()).hexdigest()
            key=(identifier,row['prefix_sha256'],row['corrected_action'])
            wake.setdefault(key,{**row,'source_sha256':sha(file),'source_attempt':branch['attempt']})
            flipped.add(identifier)
        for branch in attempts:
            if not branch['success'] or branch['score']!=1.0:continue
            for index,turn in enumerate(branch['turns']):
                if branch['depth']>0 and index==0:continue
                if not turn['admissible'] or turn['reflection_injected']:continue
                assert turn['generation_prompt']==turn['student_prompt']
                assert turn['prefix_sha256']==hashlib.sha256(turn['student_prompt'].encode()).hexdigest()
                key=(identifier,turn['prefix_sha256'])
                prompt=turn['student_prompt']
                dorm.setdefault(key,{'task_id':identifier,'split':'train','prefix_sha256':turn['prefix_sha256'],
                    'student_prompt':prompt,'teacher_prompt':prompt,'action':turn['action'],
                    'action_type':turn['action_type'],'admissible_actions':turn['state']['actions'],
                    'has_search_bar':turn['state']['has_search_bar'],'source_sha256':sha(file),
                    'source_attempt':branch['attempt'],'source_step':turn['step'],'terminal_score':1.0})
    expected=set(gate.manifest['train_cohort']);assert tasks==expected,('Incomplete train collection',len(tasks),len(expected))
    forbidden={(r['task_id'],r['prefix_sha256']) for r in wake.values()}
    candidates=[r for key,r in dorm.items() if key not in forbidden]
    # Equal allocation among available action strata; exhausted strata redistribute.
    groups=defaultdict(list)
    for row in sorted(candidates,key=lambda r:(r['task_id'],r['prefix_sha256'])):groups[row['action_type']].append(row)
    rng=random.Random(17)
    for group in groups.values():rng.shuffle(group)
    selected=[]
    while len(selected)<len(wake) and any(groups.values()):
        for kind in sorted(groups):
            if groups[kind] and len(selected)<len(wake):selected.append(groups[kind].pop())
    return list(wake.values()),selected,{'train_tasks':len(tasks),'root_success':sum(r['success'] for r in roots),
        'root_mean_score':sum(r['score'] for r in roots)/len(roots),'strict_flipped_tasks':len(flipped),
        'wake_count':len(wake),'dorm_count':len(selected),'dorm_candidates':len(candidates),
        'wake_action_types':dict(Counter(r['action_type'] for r in wake.values())),
        'dorm_action_types':dict(Counter(r['action_type'] for r in selected)),
        'candidate_action_types':dict(Counter(r['action_type'] for r in candidates)),
        'wake_dorm_state_overlap':0,'dev_test_overlap':0,'training_started':False,
        'pool_size_gate_passed':len(wake)>=100 and len(selected)==len(wake)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('manifests/webshop_stage1.json'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    gate=TaskGate(a.manifest)
    files=sorted(a.run_dir.glob('*/retrieved/output/smoke/rank-*/*-collect.json'))
    wake,dorm,summary=assemble(files,gate)
    a.output.mkdir(parents=True,exist_ok=False)
    for name,rows in [('wake',wake),('dorm',dorm)]:
        file=a.output/(name+'.jsonl');file.write_text(''.join(canonical(r)+'\n' for r in rows))
        summary[name+'_sha256']=sha(file)
    summary['manifest_sha256']=gate.manifest['manifest_sha256']
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
