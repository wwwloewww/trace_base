"""Reselect existing strict train continuation states; never collect new data."""
from collections import Counter,defaultdict
import hashlib,json,random
from pathlib import Path
from dormant_kv.webshop_env import TaskGate,canonical,legal_action,WebShopState,action_type

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/webshop/stage2b_gap_aware_dorm';EV=ROOT/'evidence/webshop/stage2b'
QUOTA={'click[Buy Now]':94,'click[details]':28,'click[Back/Next/Prev]':22,
       'click[product]':20,'click[option]':14,'search':10}
COUNTS={'click[Buy Now]':268,'click[details]':97,'click[Back/Next/Prev]':385,
        'click[product]':235,'click[option]':492,'search':73}
WAKE_SHA='101b3cc78c9ec22981ca57e04efb2928645e5d0d8c46e70e51f280f7a357d680'
OLD_DORM_SHA='c0884831a65de4c9a16ceaece70d80bff82b1bd954c85296de0736133bc9f6f4'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def choose(candidates,quota=QUOTA):
    # Preserve W1-ext's canonical stratum order and RNG rankings. Only quotas
    # change; the first min(old quota,new quota) members of each stratum match.
    groups=defaultdict(list)
    for row in sorted(candidates,key=lambda r:(r['task_id'],r['prefix_sha256'])):groups[row['action_type']].append(row)
    rng=random.Random(17)
    for group in groups.values():rng.shuffle(group)
    remaining=dict(quota);selected=[]
    assert all(len(groups[k])>=n for k,n in quota.items())
    while any(remaining.values()):
        for kind in sorted(groups):
            if remaining[kind]:selected.append(groups[kind].pop());remaining[kind]-=1
    return selected

def main():
    RUN.mkdir(parents=True,exist_ok=True);EV.mkdir(parents=True,exist_ok=True)
    out=RUN/'frozen-pools';assert not out.exists(),'Never replace a frozen pool';out.mkdir()
    base=ROOT/'runs/webshop/stage1_ext_collect';old=ROOT/'runs/webshop/stage1_baseline_and_pools'
    wakefile=base/'frozen-pools/wake.jsonl';dormfile=base/'frozen-pools/dorm.jsonl'
    assert sha(wakefile)==WAKE_SHA and sha(dormfile)==OLD_DORM_SHA
    wake=[json.loads(l) for l in wakefile.read_text().splitlines()]
    forbidden={(r['task_id'],r['prefix_sha256']) for r in wake};assert len(wake)==188
    gate=TaskGate(ROOT/'manifests/webshop_stage1.json');queue=json.loads((base/'queue.json').read_text())
    expected=set(queue['old_train_cohort']+queue['new_train_cohort']);assert len(expected)==1400
    files=sorted(old.glob('*/retrieved/output/smoke/rank-*/*-collect.json'))+sorted((base/'episodes').glob('*.json'))
    assert len(files)==1400
    candidates={};tasks=set();source_hashes={}
    for file in files:
        raw=file.read_bytes();record=json.loads(raw);identifier=record['task_id']
        assert identifier in expected and identifier not in tasks and record['split']=='train';tasks.add(identifier)
        gate.require(identifier,'train');digest=hashlib.sha256(raw).hexdigest();source_hashes[identifier]=digest
        for branch in record['attempts']:
            if not branch['success'] or branch['score']!=1.:continue
            for index,turn in enumerate(branch['turns']):
                if branch['depth']>0 and index==0:continue
                if not turn['admissible'] or turn['reflection_injected']:continue
                assert turn['generation_prompt']==turn['student_prompt']
                assert hashlib.sha256(turn['student_prompt'].encode()).hexdigest()==turn['prefix_sha256']
                assert turn['action_type']==action_type(turn['action'])
                key=(identifier,turn['prefix_sha256']);prompt=turn['student_prompt']
                candidates.setdefault(key,{'task_id':identifier,'split':'train','prefix_sha256':turn['prefix_sha256'],
                    'student_prompt':prompt,'teacher_prompt':prompt,'action':turn['action'],'action_type':turn['action_type'],
                    'admissible_actions':turn['state']['actions'],'has_search_bar':turn['state']['has_search_bar'],
                    'source_sha256':digest,'source_attempt':branch['attempt'],'source_step':turn['step'],'terminal_score':1.})
    assert tasks==expected
    candidates={k:r for k,r in candidates.items() if k not in forbidden}
    assert len(candidates)==1550 and Counter(r['action_type'] for r in candidates.values())==COUNTS
    prior=[json.loads(l) for l in dormfile.read_text().splitlines()]
    assert all(candidates[(r['task_id'],r['prefix_sha256'])]==r for r in prior)
    selected=choose(list(candidates.values()));assert len(selected)==188
    keys={(r['task_id'],r['prefix_sha256']) for r in selected};assert len(keys)==188 and not keys&forbidden
    dev=set(gate.manifest['partitions']['dev']);test=set(gate.manifest['partitions']['test']) # ID metadata only.
    assert not {r['task_id'] for r in selected}&(dev|test)
    for row in selected:
        assert row['student_prompt']==row['teacher_prompt']
        assert legal_action(row['action'],WebShopState('',tuple(row['admissible_actions']),row['has_search_bar'],()))
    assert Counter(r['action_type'] for r in selected)==QUOTA
    (out/'wake.jsonl').write_bytes(wakefile.read_bytes())
    target=out/'dorm_gap_aware.jsonl';target.write_text(''.join(canonical(r)+'\n' for r in selected))
    combined=Counter(r['action_type'] for r in wake+selected);assert combined['click[Buy Now]']/376==.25
    write(EV/'pool-summary.json',{'candidate_count':1550,'candidate_action_types':COUNTS,'selected_count':188,
        'selected_action_types':QUOTA,'wake_action_types':dict(Counter(r['action_type'] for r in wake)),
        'combined_action_types':dict(combined),'combined_buy_share':.25,'wake_sha256':WAKE_SHA,
        'dorm_gap_aware_sha256':sha(target),'old_dorm_sha256':OLD_DORM_SHA,
        'old_dorm_rows_reused':len(keys&{(r['task_id'],r['prefix_sha256']) for r in prior}),
        'wake_dorm_state_overlap':0,'dev_test_task_overlap':0,'seed':17,'new_rollouts':0,'test_sessions_opened':0,
        'selection':'identical W1-ext canonical stratum shuffle and round-robin pop; replace per-stratum quotas only'})
    write(RUN/'source-record-sha256.json',source_hashes)
    print(json.dumps(json.loads((EV/'pool-summary.json').read_text())),flush=True)

if __name__=='__main__':main()
