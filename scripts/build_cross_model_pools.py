"""Freeze model-specific verified flips and same-branch interaction anchors."""
import argparse,hashlib,json,random,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,asset

class PoolInsufficientError(RuntimeError):pass

def sha(text):return hashlib.sha256(text.encode()).hexdigest()

def candidates(model,round_id):
    protocol=json.loads((RUN/'protocol.json').read_text());allowed=set(protocol['train_r1_order'] if round_id==1 else protocol['train_r2_order']);forbidden=set(protocol['eval']['valid_seen']['task_ids'])|set(protocol['eval']['valid_unseen']['task_ids'])
    from cross_model_extension import extension
    expanded=extension(model,protocol) if round_id==1 else None
    if expanded:allowed=set(expanded['train_r1_order'])
    from cross_model_r2_extension import extension as r2_extension
    reassigned=r2_extension(model,protocol)
    if reassigned:allowed=set(reassigned['effective_train_r1_order'] if round_id==1 else reassigned['train_r2_order'])
    assert not allowed&forbidden;wakes={};anchors={};sources=[];tasks=set()
    prefix=f'cross-{model.lower()}-collect-r{round_id}'
    for planfile in sorted((RUN/'jobs').glob('*/plan.json')):
        plan=json.loads(planfile.read_text())
        if not plan['id'].startswith(prefix):continue
        retrieval=planfile.parent/'retrieval.json'
        if not retrieval.exists():continue
        receipt=json.loads(retrieval.read_text());assert receipt['full_oss_readback_verified']
        if receipt['exit_code']!=0:
            from cross_model_recovery import task_files
            if not task_files(planfile.parent):continue  # zero-data infrastructure attempts add no observations
            recovery=json.loads((planfile.parent/'partial-recovery.json').read_text())
            assert recovery['failure_class'] in ('temporary_disk_quota','planned_repartition') and recovery['original_archive_sha256']==receipt['archive_sha256']
            from cross_model_recovery import logical_done
            assert logical_done(planfile.parent),'Do not freeze before every missing task has recovered'
        sources.append({'archive_sha256':receipt['archive_sha256'],'producer_result_object':plan['result_object'],
            'worker_exit_code':receipt['exit_code'],'partial_infrastructure_attempt':receipt['exit_code']!=0})
        for file in sorted((planfile.parent/'retrieved/output').glob('*.json')):
            row=json.loads(file.read_text())
            if 'task_id' not in row:continue
            task=row['task_id'];assert task in allowed and task not in forbidden and task not in tasks;tasks.add(task)
            assert row['model']==model and row['model_revision']==protocol['models'][model]['revision']
            attempts=row['attempts'];assert attempts and attempts[0]['depth']==0
            for flip in row['flips']:
                assert not attempts[0]['success']
                branch=attempts[flip['attempt']];assert branch['success'] and branch['depth']>0 and not attempts[branch['parent']]['success']
                assert flip['terminal_reward']==1 and flip['corrected_action']!=flip['original_action'] and flip['corrected_action'] in flip['admissible_actions']
                assert flip['student_prompt']!=flip['teacher_prompt'] and flip['reflection'] in flip['teacher_prompt']
                assert 'Experience from the previous attempt:' not in flip['student_prompt']
                item={k:v for k,v in flip.items() if k!='family'};item['prompt_sha256']=sha(item['student_prompt']);item['source_branch']=sha(task+':'+str(flip['attempt']))
                key=(task,item['prompt_sha256']);wakes.setdefault(key,item)
                for turn in branch['turns'][1:]:
                    if not turn.get('admissible') or not turn['action'] or turn['action'].split()[0]=='go':continue
                    prompt=turn['prompt']
                    if 'Experience from the previous attempt:' in prompt:continue
                    h=sha(prompt);anchor={'task_id':task,'student_prompt':prompt,'teacher_prompt':prompt,'prompt_sha256':h,'action':turn['action'],
                        'admissible_actions':turn['state']['actions'],'source_branch':item['source_branch'],'seed':101,'attempt':flip['attempt']}
                    # Preserve branch provenance until the wake subset is fixed.
                    anchors.setdefault((task,h,item['source_branch']),anchor)
    return wakes,anchors,sources,tasks

def select_anchor_pool(rows,count):
    rng=random.Random(17);by_verb=defaultdict(list)
    for key in sorted(rows):by_verb[rows[key]['action'].split()[0]].append(rows[key])
    for values in by_verb.values():rng.shuffle(values)
    chosen=[];verbs=sorted(by_verb)
    while len(chosen)<count:
        changed=False
        for verb in verbs:
            if by_verb[verb]:chosen.append(by_verb[verb].pop());changed=True
            if len(chosen)==count:break
        if not changed:raise ValueError('Not enough same-flip-branch non-trigger anchors; do not silently replace the support')
    return chosen

def selected_branch_anchors(anchors,wake):
    selected={(r['task_id'],r['prompt_sha256']) for r in wake};branches={r['source_branch'] for r in wake};result={}
    for key in sorted(anchors):
        row=anchors[key];state=(row['task_id'],row['prompt_sha256'])
        if row['source_branch'] in branches and state not in selected:result.setdefault(state,row)
    return result

def build(model,round_id):
    out=RUN/'pools'/model/f'r{round_id}';out.mkdir(parents=True,exist_ok=True);receipt=out/'manifest.json'
    if receipt.exists():return json.loads(receipt.read_text())
    wakes,anchors,sources,tasks=candidates(model,round_id);minimum,maximum,width=(160,200,4) if round_id==1 else (60,96,2)
    fallback=False;expanded=None
    if round_id==1:
        from cross_model_extension import extension,selection_count
        expanded=extension(model,json.loads((RUN/'protocol.json').read_text()))
        exhausted=expanded is not None and tasks==set(expanded['train_r1_order'])
        n,fallback=selection_count(len(wakes),exhausted=exhausted,authorized=expanded is not None)
    else:n=min(maximum,len(wakes))//width*width
    if n is None or n<minimum and not fallback:raise PoolInsufficientError(f'{model} round{round_id}: {len(wakes)} verified unique flips below required{minimum}')
    order=sorted(wakes);random.Random(17).shuffle(order);wake=[wakes[k] for k in order[:n]]
    # Match the frozen protocol's selected successful rewind branches, rather
    # than allowing anchors from successful branches outside the selected wake.
    anchor_candidates=selected_branch_anchors(anchors,wake)
    if len(anchor_candidates)<n:raise PoolInsufficientError(f'{model} round{round_id}: {len(anchor_candidates)} selected-branch anchors below required{n}')
    dorm=select_anchor_pool(anchor_candidates,n)
    assert len(dorm)==len(wake)==n and not {(r['task_id'],r['prompt_sha256']) for r in dorm}&{(r['task_id'],r['prompt_sha256']) for r in wake}
    assert all(r['teacher_prompt']==r['student_prompt'] and 'family' not in r for r in dorm)
    assets={}
    for label,rows in [('wake',wake),('dorm',dorm)]:
        file=out/(label+f'_r{round_id}.jsonl');file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));assets[label]=asset(file,file.name)
    result={'model':model,'round':round_id,'examples':n,'source_train_tasks':len(tasks),'eligible_unique_flips':len(wakes),
        'exhausted_fallback_used':fallback,'all_available_R1_exhausted':bool(expanded and tasks==set(expanded['train_r1_order'])),
        'authorized_R1_game_count':len(expanded['train_r1_order']) if expanded else None,
        'extension_protocol_sha256':expanded['frozen_protocol_asset']['sha256'] if expanded else None,
        'eligible_anchor_states':len(anchor_candidates),'same_flip_branch_only':True,'selected_wake_branches_only':True,'root_success_anchors':0,'wake_anchor_state_overlap':0,
        'family_labels_in_training':False,'anchor_verb_counts':dict(Counter(r['action'].split()[0] for r in dorm)),
        'selection_seed':17,'anchor_selection':'same-source non-navigation continuation, deterministic verb-stratified seed17',
        'source_archives':sources,'assets':assets}
    if round_id==2:
        from cross_model_r2_extension import extension as r2_extension
        r2_plan=r2_extension(model,json.loads((RUN/'protocol.json').read_text()))
        result['authorized_R2_game_count']=r2_plan['all_R2_count'] if r2_plan else len(json.loads((RUN/'protocol.json').read_text())['train_r2_order'])
        result['round2_extension_protocol_sha256']=r2_plan['frozen_protocol_asset']['sha256'] if r2_plan else None
    receipt.write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=('A','B'),required=True);p.add_argument('--round',type=int,choices=(1,2),required=True);a=p.parse_args();print(json.dumps(build(a.model,a.round)))
