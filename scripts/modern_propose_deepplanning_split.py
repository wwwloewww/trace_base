"""ID-only scene-isolation proposal; never modify the authoritative frozen split."""
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))


def main():
    from dormant_kv.benchmark_data import stratified_split,canonical
    source=ROOT/'manifests/deepplanning_split.json';original=source.read_bytes();old=json.loads(original)
    allocation={'train_r1':50,'train_r2':20,'dev':20,'test':30}
    if old['allocation_per_stratum']!=allocation:raise ValueError('Unexpected frozen allocation')
    all_items=[item for rows in old['roles'].values() for item in rows]
    maps={category:{r['id'].split(':',1)[1]:r for r in all_items if r['category']==category}
          for category in ('Travel-EN','Travel-ZH')}
    if set(maps['Travel-EN'])!=set(maps['Travel-ZH']) or len(maps['Travel-EN'])!=120:
        raise ValueError('Shared scene identities do not match')
    grouped=stratified_split({'Travel-shared-scene':list(maps['Travel-EN'])},allocation,seed=17)
    proposed=copy.deepcopy(old);proposed['roles']={}
    for role in allocation:
        rows=[r for r in old['roles'][role] if r['category']=='Shopping-EN']
        for category in ('Travel-EN','Travel-ZH'):
            rows.extend(maps[category][item['id']] for item in grouped['roles'][role])
        proposed['roles'][role]=rows
        if any(sum(r['category']==category for r in rows)!=allocation[role] for category in old['strata']):
            raise ValueError('Proposal changed category counts')
    proposed.update(scene_grouping='Travel EN/ZH with the same official scene ID share one role',
                    previous_split_sha256=hashlib.sha256(original).hexdigest())
    assigned={r['id']:role for role,rows in proposed['roles'].items() for r in rows}
    if len(assigned)!=360 or any(assigned['Travel-EN:'+scene]!=assigned['Travel-ZH:'+scene] for scene in maps['Travel-EN']):
        raise ValueError('Proposed scene isolation failed')
    if source.read_bytes()!=original:raise ValueError('Authoritative frozen manifest changed')
    fingerprint=hashlib.sha256(canonical(proposed)).hexdigest()
    summary={'status':'proposal_awaiting_existing_user_confirmation','current_split_unchanged':True,
        'current_split_sha256':hashlib.sha256(original).hexdigest(),'proposed_split_sha256':fingerprint,
        'counts':{role:len(rows) for role,rows in proposed['roles'].items()},'shared_scene_ids':120,
        'proposed_shared_scene_cross_role_count':0,'shopping_assignment_unchanged':True,
        'selection_uses_task_content_or_model_outcomes':False,'task_payloads_read':0,'database_payloads_read':0}
    destination=ROOT/'runs/modern_benchmarks/deepplanning-scene-split-proposal.json'
    destination.write_bytes(canonical({'proposed_manifest':proposed,'summary':summary}))
    (ROOT/'evidence/deepplanning/scene-split-proposal.json').write_bytes(canonical(summary))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
