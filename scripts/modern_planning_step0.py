"""Real local-model planning sweet-spot / 15x2 runs after the scene decision.

No task or database is opened before the approved split receipt is verified.
All raw trajectories, mutable carts and official grader logs remain on Jindo
and are archived directly to OSS. Returned results contain only light metrics.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MODELS={
    '8B':('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/models/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218'),
    '14B':('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/B','40c069824f4251a91eefaf281ebe4c544efd3e18')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--split-decision',type=Path,required=True)
    p.add_argument('--phase',choices=['sweetspot','determinism'],required=True)
    p.add_argument('--model-size',choices=['8B','14B'],required=True);p.add_argument('--thinking',action='store_true')
    p.add_argument('--eightb-smoke',type=Path);p.add_argument('--fourteenb-smoke',type=Path)
    p.add_argument('--reflection-probe',action='store_true')
    p.add_argument('--thinking-output-cap',type=int,choices=(1536,4096),default=1536)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    if not a.data_root.is_relative_to(base) or not a.split_decision.is_relative_to(base):
        raise ValueError('Planning inputs must remain on the project Jindo mount')
    if a.thinking and a.model_size!='14B' and not a.reflection_probe:raise PermissionError('8B Thinking requires the newly approved four-mode probe')
    if a.reflection_probe and a.phase!='sweetspot':raise ValueError('The ten-failure probe belongs to the fixed 24-task sweetspot')
    manifest=a.data_root/'deepplanning_split.json'
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_planning_data import require_split_decision,PlanningScenarioStore,step0_rows,digest
    fingerprint=require_split_decision(manifest,a.split_decision)
    if a.reflection_probe and fingerprint!='816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0':
        raise PermissionError('The four-mode probe is bound to the explicitly approved scene proposal')
    budget=None
    if a.thinking_output_cap==4096:
        budget=json.loads(os.environ['MODERN_PLANNING_BUDGET_DECISION'])
        if (not a.thinking or a.model_size!='14B' or not a.reflection_probe or a.phase!='sweetspot'
                or budget.get('approved') is not True or budget.get('thinking_output_cap')!=4096
                or budget.get('split_sha256')!=fingerprint or budget.get('tasks')!=24
                or budget.get('reflection_first_failed_tasks')!=10 or budget.get('model_revision')!=MODELS['14B'][1]):
            raise PermissionError('4096-token rerun requires the specific approved fourteen-billion 24-task decision')
    if a.thinking and not a.reflection_probe:
        for size,proof,limit in [('8B',a.eightb_smoke,.08),('14B',a.fourteenb_smoke,.05)]:
            if proof is None or not proof.is_relative_to(base):raise PermissionError('Short thinking requires the prescribed no-think fallback evidence')
            evidence=json.loads(proof.read_text())
            if (evidence.get('passed') is not True or evidence.get('phase')!='sweetspot' or evidence.get('tasks')!=24
                    or evidence.get('thinking') is not False or evidence.get('model_revision')!=MODELS[size][1]
                    or evidence.get('split_sha256')!=fingerprint or evidence.get('full_OSS_readback_verified') is not True
                    or not evidence['success_rate']<limit):
                raise PermissionError('Short-thinking fallback is not admitted by completed no-think trials')
    # Check source approval before even importing tool/data libraries.
    dependency=Path('/dev/shm/trace-modern-benchmarks-20261210')/Path(os.environ.get('HOSTNAME','worker')).name/'deepplanning-deps'
    if not dependency.is_dir():raise FileNotFoundError('Restore the verified worker-specific planning dependencies first')
    sys.path.insert(0,str(dependency));os.environ['TZ']='UTC';__import__('time').tzset()
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.deepplanning_env import PlanningSession,run_planning_episode,planning_grade_signature
    from modern_collect_bfcl import archive_chunk,write
    import torch
    torch.set_num_threads(2)
    store=PlanningScenarioStore(a.data_root,manifest,a.split_decision,base/'sources/deepplanning',base/'scenarios'/Path(os.environ.get('HOSTNAME','worker')).name,role='train_r1')
    rows=step0_rows(store.rows,a.phase);repeats=2 if a.phase=='determinism' else 1
    if budget is not None and [r['id']for r in rows]!=budget['cohort_task_ids']:
        raise ValueError('The budget rerun must retain the exact original twenty-four-task cohort and order')
    chunks=json.loads(os.environ['MODERN_PLANNING_CHUNKS'])
    if len(chunks)<(len(rows)*repeats+4)//5+(2 if a.reflection_probe else 0):raise ValueError('Insufficient direct-to-OSS trajectory chunk destinations')
    model,revision=MODELS[a.model_size];mode='think' if a.thinking else 'no-think'
    protocol={'history_protocol':'planning-four-mode-reflection-v1' if a.reflection_probe else 'planning-native-v1','phase':a.phase,'split_sha256':fingerprint,
        'split_decision_sha256':digest(a.split_decision),'model_revision':revision,'thinking':a.thinking,
        'seed':17,'tool_output_cap':a.thinking_output_cap if a.thinking else 256,'final_output_cap':a.thinking_output_cap if a.thinking else 1024}
    if budget is not None:
        from dormant_kv.benchmark_data import canonical
        protocol.update(history_protocol='planning-think-budget4096-reflection-v1',budget_decision_sha256=hashlib.sha256(canonical(budget)).hexdigest())
    scope=base/'results'/('planning_budget4096_probe' if budget is not None else 'planning_four_mode_probe' if a.reflection_probe else 'planning_step0')/fingerprint[:16]/revision/mode/a.phase;scope.mkdir(parents=True,exist_ok=True)
    out=Path(os.environ['TRACE_JOB_OUTPUT'])
    if (scope/'summary.json').exists():
        saved=json.loads((scope/'summary.json').read_text())
        if any(saved.get(k)!=v for k,v in protocol.items()):raise ValueError('Completed planning summary belongs to a different protocol')
        for row in saved['rows']:
            if digest(scope/row['task_id']/f'repeat{row["repeat"]}'/'episode.json')!=row['trajectory_sha256']:
                raise ValueError('Completed planning trajectory changed')
        for row in saved.get('reflection_probe',{}).get('rows',[]):
            if digest(scope/'reflections'/row['task_id']/'result.json')!=row['result_sha256']:raise ValueError('Completed reflection cache changed')
        write(out/'planning-step0-complete.json',{**saved,'recovered_completed_experiment':True,'new_model_rollouts_this_attempt':0,'model_deployments_this_attempt':0})
        if not saved['passed']:raise RuntimeError('Previously completed determinism gate failed; refusing new samples')
        return
    policy=None;new_rollouts=0
    summaries=[];paired={};pending=[];receipts=[]
    for repeat in range(repeats):
        for row in rows:
            directory=scope/row['id']/f'repeat{repeat}';file=directory/'episode.json';directory.mkdir(parents=True,exist_ok=True)
            if file.exists():
                record=json.loads(file.read_text())
                if record['protocol']!=protocol or record['task_id']!=row['id']:raise ValueError('Completed planning cache does not match the fixed run')
                result=record['result']
            else:
                source=store.materialize(row);attempt=0
                while (directory/f'work-attempt{attempt}').exists():attempt+=1
                work=directory/f'work-attempt{attempt}'
                session=PlanningSession(row,base/'vendor/deepplanning',source,work)
                if policy is None:policy=LocalBenchmarkPolicy(model,thinking=a.thinking)
                result=run_planning_episode(session,policy,seed=17,thinking_token_cap=a.thinking_output_cap)
                new_rollouts+=1
                record={'protocol':protocol,'task_id':row['id'],'result':result,'completed_work_attempt':attempt}
                write(file,record)
            grade=result['grade']
            if type(grade['all_constraints']) is not int or grade['all_constraints'] not in (0,1) or not 0<=grade['score']<=1:
                raise ValueError('Programmatic validator returned an invalid strict outcome/score')
            paired.setdefault(row['id'],[]).append({'grade':planning_grade_signature(grade),
                'token_sequences_sha256':hashlib.sha256(json.dumps([s['token_ids'] for s in result['steps']],separators=(',',':')).encode()).hexdigest()})
            summary={'task_id':row['id'],'category':row['category'],'repeat':repeat,'success':result['success'],
                'all_constraints':grade['all_constraints'],'score':grade['score'],
                'tool_call_attempts':result['tool_call_attempts'],'legal_tool_calls':result['legal_tool_calls'],
                'forced_quit':result['forced_quit'],'trajectory_sha256':digest(file)}
            summaries.append(summary);pending.append(directory);print(json.dumps(summary),flush=True)
            if len(pending)==5 or len(summaries)==len(rows)*repeats:
                number=len(receipts);receipts.append(archive_chunk(scope,pending,scope/f'chunk-{number:03d}.tar.gz',chunks[number]));pending=[]
                write(out/'planning-progress.json',{'phase':a.phase,'completed_rollouts':len(summaries),
                    'expected_rollouts':len(rows)*repeats,'chunks':receipts,'paid_API_requests':0,'test_tasks_read':0})
    reflection_rows=[]
    if a.reflection_probe:
        from dormant_kv.bfcl_env import visible_reply
        from dormant_kv.benchmark_pools import branch_candidates
        targets=[row for row in summaries if not row['success']][:10];pending=[]
        for entry in targets:
            row=store.by_id[entry['task_id']];directory=scope/'reflections'/row['id'];directory.mkdir(parents=True,exist_ok=True);resultfile=directory/'result.json'
            if resultfile.exists():outcome=json.loads(resultfile.read_text())
            else:
                root=json.loads((scope/row['id']/'repeat0/episode.json').read_text())['result'];steps=root['steps']
                errors=[i for i,step in enumerate(steps) if step.get('parse_error')]
                final_steps=[i for i,step in enumerate(steps) if not step.get('calls')]
                index=(errors or final_steps or [len(steps)-1])[0]
                if index<0:raise ValueError('Failed planning case has no observed decision')
                state=steps[index]
                observed=[{'action':visible_reply(step['text']) if step.get('think_closed',True) else '',
                           'tool_results':step.get('execution_results',[])} for step in steps[index:]]
                if policy is None:policy=LocalBenchmarkPolicy(model,thinking=a.thinking)
                reflection=policy.generate([{'role':'system','content':'Reflect on the failed planning attempt and give one concise corrective strategy. Use only the supplied conversation, tool evidence and aggregate failure signal. Do not invent unavailable data or hidden expected answers.'},
                    {'role':'user','content':json.dumps({'visible_state':state['messages'],'available_tools':state['tools'],
                        'observed_failed_continuation':observed,'strict_pass':False,'constraint_score':float(root['grade']['score'])},ensure_ascii=False)}],
                    seed=18,sample=True,temperature=.7,max_new_tokens=a.thinking_output_cap if a.thinking else 256)
                write(directory/'reflection.json',reflection);guidance=visible_reply(reflection['text']) if reflection['think_closed'] else ''
                branch=None;wake=[];dorm=[]
                if guidance:
                    source=store.materialize(row);attempt=0
                    while (directory/f'work-attempt{attempt}').exists():attempt+=1
                    session=PlanningSession(row,base/'vendor/deepplanning',source,directory/f'work-attempt{attempt}')
                    branch=run_planning_episode(session,policy,seed=17,prefix_steps=steps[:index],reflection=guidance,thinking_token_cap=a.thinking_output_cap)
                    write(directory/'branch.json',branch);new_rollouts+=1
                    if branch['success']:wake,dorm=branch_candidates(branch,policy,source_split='train_r1',root_success=False,
                        source_sha256=digest(directory/'branch.json'),benchmark='deepplanning')
                write(directory/'pool-candidates.json',{'wake':wake,'dorm':dorm})
                outcome={'task_id':row['id'],'category':row['category'],'root_success':False,'strict_flip':bool(branch and branch['success']),
                    'root_constraint_score':float(root['grade']['score']),'branch_constraint_score':None if branch is None else float(branch['grade']['score']),
                    'wake_candidates':len(wake),'dorm_candidates':len(dorm),'rollback_depth':1,
                    'reflection_completed':bool(guidance),'hidden_expected_answers_in_reflection':False}
                write(resultfile,outcome)
            light={**outcome,'result_sha256':digest(resultfile)};reflection_rows.append(light);pending.append(directory)
            print(json.dumps({'reflection_probe':light}),flush=True)
            if len(pending)==5 or len(reflection_rows)==len(targets):
                number=len(receipts);receipts.append(archive_chunk(scope,pending,scope/f'chunk-{number:03d}.tar.gz',chunks[number]));pending=[]
                write(out/'reflection-progress.json',{'failed_tasks_completed':len(reflection_rows),'failed_tasks_target':len(targets),'rows':reflection_rows,'chunks':receipts})
    attempts=sum(r['tool_call_attempts'] for r in summaries);legal=sum(r['legal_tool_calls'] for r in summaries)
    report={**protocol,'passed':True,'model':model,'tasks':len(rows),'repeats':repeats,'real_model_rollouts':len(summaries),
        'successes':sum(r['success'] for r in summaries),'success_rate':sum(r['success'] for r in summaries)/len(summaries),
        'programmatic_score':sum(r['score'] for r in summaries)/len(summaries),
        'tool_parse_rate':legal/attempts if attempts else 0.,'rows':summaries,'chunks':receipts,
        'grading_backend':'pinned official pure-code functions; no LLM judge or conversion service',
        'data_root':str(a.data_root),'hardware':torch.cuda.get_device_name(0),
        'model_deployments_this_attempt':int(policy is not None),'new_model_rollouts_this_attempt':new_rollouts,
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'full_OSS_readback_verified':True}
    if a.reflection_probe:
        flips=sum(r['strict_flip'] for r in reflection_rows)
        report['reflection_probe']={'requested_first_failed_tasks':10,'actual_failed_tasks':len(reflection_rows),'strict_flips':flips,
            'strict_flip_rate':flips/len(reflection_rows) if reflection_rows else None,'rollback_depth_max':1,'reflection_seeds':1,
            'wake_candidates':sum(r['wake_candidates'] for r in reflection_rows),'dorm_candidates':sum(r['dorm_candidates'] for r in reflection_rows),
            'hidden_expected_answers_in_reflection':False,'rows':reflection_rows}
    if repeats==2:
        comparisons=[]
        for identifier,results in paired.items():
            comparisons.append({'task_id':identifier,'grade_identical':results[0]['grade']==results[1]['grade'],
                'token_sequences_identical':results[0]['token_sequences_sha256']==results[1]['token_sequences_sha256']})
        report.update(passed=all(r['grade_identical'] for r in comparisons),grading_flips=sum(not r['grade_identical'] for r in comparisons),
            all_token_sequences_identical=all(r['token_sequences_identical'] for r in comparisons),paired=comparisons)
    write(out/'planning-step0-complete.json',report)
    from dormant_kv.benchmark_data import freeze_manifest
    freeze_manifest(scope/'summary.json',report)
    if not report['passed']:raise RuntimeError('Actual planning rollout/grade determinism did not pass')


if __name__=='__main__':main()
