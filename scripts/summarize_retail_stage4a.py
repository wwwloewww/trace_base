"""Recompute Stage 4-a progress; --final freezes only fully verified train pools."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from summarize_diag_d2 import comparison
from trace_base.storage import canonical

ROOT=Path('runs/retail/stage4a_32b')
OUT=Path('evidence/retail/stage4a')

def quantile(values,q):
    if not values:return None
    values=sorted(values);x=(len(values)-1)*q;i=int(x)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i)

def main():
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');args=p.parse_args()
    design={r['episode_id']:r for r in json.loads((ROOT/'design.json').read_text())['episodes']}
    found={};labels={};bad=[]
    for path in (ROOT/'episodes').glob('*/*.json'):
        r=json.loads(path.read_text());t=r['trajectory'];eid=t['trajectory_id'];expected=design[eid]
        assert eid not in found
        assert (t['task_id'],t['seed'],t['split'])==(expected['task_id'],expected['seed'],expected['split'])
        assert r['model_identity']['model_id']=='Qwen/Qwen3-32B'
        found[eid]=r
        if t['benchmark_score'] not in (0,1):bad.append(eid)
        f=ROOT/'labels'/eid/'labels.json'
        if f.exists():labels[eid]=json.loads(f.read_text())
    failed_generations=defaultdict(list)
    for database in (ROOT/'root-workers').glob('w*/controller.sqlite'):
        db=sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True)
        try:
            for name,payload in db.execute("SELECT name,payload FROM stages WHERE name LIKE 'student_rpc%:response'"):
                response=json.loads(payload)['response']
                diag=response.get('generation_diagnostics')
                if not diag:continue
                req=db.execute('SELECT payload FROM stages WHERE name=?',(name.removesuffix(':response'),)).fetchone()
                if not req:continue
                request_id=json.loads(req[0])['request_id'];eid=request_id.split(':agent:')[0]
                if eid in design:
                    failed_generations[design[eid]['split']].append({'error_code':response.get('error_code'),
                        'generated_tokens':diag.get('generated_tokens',len(diag.get('generated_token_ids',[]))),
                        'finish_reason':diag.get('finish_reason')})
        finally:db.close()
    groups={}
    for split in ('validation','train_demo'):
        rows=[r for r in found.values() if r['trajectory']['split']==split]
        valid=[r for r in rows if r['trajectory']['benchmark_score'] in (0,1)]
        generations=[t['response'].get('local_generation',{}) for r in rows for t in r['turn_traces']]
        failures=failed_generations[split]
        tokens=[len(g.get('token_ids',[])) for g in generations]+[g['generated_tokens'] for g in failures]
        dist={k:Counter() for k in ('A','B')};violations={k:0 for k in dist}
        for r in rows:
            lab=labels.get(r['trajectory']['trajectory_id'])
            if lab:
                for k in dist:
                    dist[k].update(t[k]['label'] for t in lab['turns'])
                    violations[k]+=any(t[k]['label']=='fail' for t in lab['turns'])
        groups[split]={'found':len(rows),'valid':len(valid),'successes':sum(r['trajectory']['benchmark_score'] for r in valid),
            'terminations':dict(Counter(r['episode']['termination'] for r in rows)),
            'mean_seconds':sum(r['episode']['duration'] for r in rows)/len(rows) if rows else None,
            'p90_seconds':quantile([r['episode']['duration'] for r in rows],.9),
            'mean_agent_calls':sum(r['episode']['agent_calls'] for r in rows)/len(rows) if rows else None,
            'generation_count':len(tokens),'failed_generation_count':len(failures),
            'failed_generation_types':dict(Counter(g['error_code'] for g in failures)),
            'at_output_cap':sum(n>=4096 for n in tokens),
            'peak_allocated_bytes':max([g.get('peak_allocated_bytes',0) for g in generations],default=0),
            'labeled_episodes':sum(r['trajectory']['trajectory_id'] in labels for r in rows),
            'skill_turn_labels':{k:dict(v) for k,v in dist.items()},'skill_episode_violations':violations}
    wake=[];anchors=[];statuses=Counter();protocol_statuses=defaultdict(Counter)
    for path in (ROOT/'pool-candidates').glob('*/*.json'):
        if path.name.startswith('correction-'):
            r=json.loads(path.read_text());statuses[r['status']]+=1
            protocol_statuses[r.get('teacher_protocol','legacy_generic')][r['status']]+=1
            if r.get('teacher_protocol')=='postfix_rules_no_meta_v2' and r['status'] in ('terminal_flip_verified','single_step_verified'):wake.append(r)
        elif path.name.startswith('anchor-'):anchors.append(json.loads(path.read_text()))
    wake.sort(key=lambda r:(r['status']!='terminal_flip_verified',r['task_id'],r['seed'],r['message_index']))
    unique={};unchanged_excluded=0
    for r in wake:
        from retail_stage4a_pools import action_key
        if action_key(r['corrected_action'])==action_key(r['original_action']):
            unchanged_excluded+=1
            continue
        key=(r['task_id'],r['prefix_sha256'],action_key(r['corrected_action']))
        unique.setdefault(key,r)
    wake=list(unique.values());wake_prefix={(r['task_id'],r['prefix_sha256']) for r in wake}
    unique={}
    for r in anchors:
        key=(r['task_id'],r['prefix_sha256'])
        if key not in wake_prefix:unique.setdefault(key,r)
    anchors=list(unique.values())
    completed=list((ROOT/'root-workers').glob('w*/completed.json'))
    summary={'scope':'Stage 4-a; validation and train_demo only; zero training',
        'groups':groups,'unscored_infrastructure_cases':bad,'completed_root_workers':len(completed),
        'correction_statuses':dict(statuses),'semantically_unchanged_excluded':unchanged_excluded,
        'corrections_by_teacher_protocol':{k:dict(v) for k,v in protocol_statuses.items()},
        'verified_wake_deduplicated':len(wake),
        'terminal_flip_wake':sum(r['status']=='terminal_flip_verified' for r in wake),
        'accepted_wake_terminal_checks':{
            'success':sum(r.get('terminal_reward')==1 for r in wake),
            'scored_no_flip':sum(r.get('terminal_reward')==0 for r in wake),
            'unscored':sum('branch_termination' in r and r.get('terminal_reward') is None for r in wake),
            'not_attempted':sum('branch_termination' not in r for r in wake)},
        'eligible_dorm_deduplicated':len(anchors),'wake_action_types':dict(Counter(
            'tool:'+','.join(c['function']['name'] for c in r['corrected_action'].get('tool_calls',[]))
            if r['corrected_action'].get('tool_calls') else 'speech' for r in wake))}
    if groups['validation']['valid']==60:
        historical={}
        for path in Path('runs/diag-d5/mi308x/baseline-results/d2-4/a').glob('*.json'):
            t=json.loads(path.read_text())['trajectory'];historical[(t['task_id'],t['seed'])]=t['benchmark_score']
        current={(r['trajectory']['task_id'],r['trajectory']['seed']):r['trajectory']['benchmark_score']
                 for r in found.values() if r['trajectory']['split']=='validation'}
        assert len(historical)==60 and sum(historical.values())==19
        summary['paired_vs_historical_8b']=comparison(historical,current)
        summary['historical_budget_caveat']='Historical 8B results are reused, not a new matched-time rerun; inspect historical episode identity budgets before attributing differences solely to model size.'
    if args.final:
        assert set(found)==set(design) and not bad and len(labels)==168
        for directory in ('root-workers','pool-v2-workers'):
            for receipt in (ROOT/directory).glob('w*/receipt.json'):
                status=receipt.parent/'status.json'
                if status.exists():assert json.loads(status.read_text())['stage']=='finished','GPU worker still active'
                else:
                    platform=receipt.parent/'platform-state.txt'
                    assert platform.exists() and 'FAILED' in platform.read_text(),'unknown worker terminal state'
        for r in found.values():
            t=r['trajectory']
            if t['split']!='validation':continue
            key=hashlib.sha256(f"{t['task_id']}:{t['seed']}".encode()).hexdigest()+'.json'
            opening=json.loads((ROOT/'frozen-openings'/key).read_text())
            first=next(m for m in r['episode']['messages'] if m['role']=='user')
            assert first['content']==opening['response']['choices'][0]['message']['content'],'validation opening changed'
        summary['validation_original_frozen_openings_exactly_matched']=60
        eligible={eid for eid,r in found.items() if r['trajectory']['split']=='train_demo' and r['trajectory']['benchmark_score']==0
            and any(t[k]['label']=='fail' for t in labels[eid]['turns'] for k in ('A','B'))}
        v2_done={eid for f in (ROOT/'pool-v2-workers').glob('w*/completed.json') for eid in json.loads(f.read_text())['episodes']}
        # A root worker may already have loaded the corrected protocol before its collection stage.
        v2_done.update(eid for eid in eligible if (ROOT/'pool-candidates'/eid/'v2-completed.json').exists())
        assert eligible<=v2_done,'corrected teacher protocol must cover every eligible failed root'
        train_ids={r['task_id'] for r in design.values() if r['split']=='train_demo'}
        val_ids={r['task_id'] for r in design.values() if r['split']=='validation'}
        for r in wake+anchors:
            assert r['split']=='train_demo' and r['task_id'] in train_ids-val_ids
            assert hashlib.sha256(r['student_prompt'].encode()).hexdigest()==r['prefix_sha256']
        from retail_stage4a_pools import teacher_guidance,action_key
        for r in wake:
            assert r['teacher_messages']==r['student_messages']+[{'role':'system','content':teacher_guidance(r['skills'],r['hindsight'])}]
            verdict=r['judgment']
            assert verdict['correction_effective'] and verdict['action_valid'] and not verdict['meta_leak'] and not verdict['uncertain']
            if r['status']=='terminal_flip_verified':
                branch_file=ROOT/'pool-candidates'/r['source_episode']/f"branch-v2-m{r['message_index']}.json"
                branch=json.loads(branch_file.read_text())
                assert action_key(branch['messages'][r['message_index']])==action_key(r['corrected_action'])
                assert branch['evaluation']==r['branch_evaluation'] and r['terminal_reward']==1
                r['branch_sha256']=hashlib.sha256(branch_file.read_bytes()).hexdigest()
        # Round-robin action strata preserves interaction diversity without adding labels to training inputs.
        strata=defaultdict(list);rng=random.Random(17)
        for r in anchors:
            assert r['teacher_prompt']==r['student_prompt']
            strata[r['action_type']].append(r)
        for group in strata.values():rng.shuffle(group)
        selected=[]
        while len(selected)<len(wake) and any(strata.values()):
            for key in sorted(strata):
                if strata[key] and len(selected)<len(wake):selected.append(strata[key].pop())
        strict_wake=[r for r in wake if r['status']=='terminal_flip_verified']
        strict_dorm=selected[:len(strict_wake)]
        frozen=ROOT/'frozen-pools';frozen.mkdir(exist_ok=True)
        summary['frozen_files']={}
        for name,rows in [('wake',strict_wake),('dorm',strict_dorm),('wake_step_verified',wake),('dorm_step_verified',selected)]:
            raw=''.join(canonical(r)+'\n' for r in rows).encode();path=frozen/(name+'.jsonl')
            if path.exists():assert path.read_bytes()==raw,'frozen pool would change'
            else:path.write_bytes(raw)
            summary['frozen_files'][name]={'rows':len(rows),'sha256':hashlib.sha256(raw).hexdigest()}
        summary['strict_wake_rows']=len(strict_wake)
        summary['strict_dorm_rows']=len(strict_dorm)
        summary['strict_wake_action_types']=dict(Counter(
            'tool:'+','.join(c['function']['name'] for c in r['corrected_action'].get('tool_calls',[]))
            if r['corrected_action'].get('tool_calls') else 'speech' for r in strict_wake))
        summary['dorm_action_types']=dict(Counter(r['action_type'] for r in strict_dorm))
        summary['step_verified_dorm_action_types']=dict(Counter(r['action_type'] for r in selected))
        summary['stage4b_prerequisites']={'complete_valid_baseline':True,
            'headroom_at_least_15pp':groups['validation']['successes']/60<=.85,
            'at_least_40_verified_corrections':len(wake)>=40,
            'at_least_40_terminal_flips':sum(r['status']=='terminal_flip_verified' for r in wake)>=40,
            'equal_stratified_dorm':len(strict_dorm)==len(strict_wake),
            'strict_gate_passed':groups['validation']['successes']/60<=.85 and len(strict_wake)>=40 and len(strict_dorm)>=len(strict_wake),
            'training_authorized':False}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/('summary.json' if args.final else 'progress.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
