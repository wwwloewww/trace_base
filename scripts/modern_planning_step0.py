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
    '8B':('/workspace/trace-base-closure-cuda/models/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218'),
    '14B':('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/B','40c069824f4251a91eefaf281ebe4c544efd3e18')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--split-decision',type=Path,required=True)
    p.add_argument('--phase',choices=['sweetspot','determinism'],required=True)
    p.add_argument('--model-size',choices=['8B','14B'],required=True);p.add_argument('--thinking',action='store_true')
    p.add_argument('--eightb-smoke',type=Path);p.add_argument('--fourteenb-smoke',type=Path)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    if not a.data_root.is_relative_to(base) or not a.split_decision.is_relative_to(base):
        raise ValueError('Planning inputs must remain on the project Jindo mount')
    if a.thinking and a.model_size!='14B':raise PermissionError('Only the prescribed 14B fallback may think')
    manifest=a.data_root/'deepplanning_split.json'
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_planning_data import require_split_decision,PlanningScenarioStore,step0_rows,digest
    fingerprint=require_split_decision(manifest,a.split_decision)
    if a.thinking:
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
    store=PlanningScenarioStore(a.data_root,manifest,a.split_decision,base/'sources/deepplanning',base/'scenarios',role='train_r1')
    rows=step0_rows(store.rows,a.phase);repeats=2 if a.phase=='determinism' else 1
    chunks=json.loads(os.environ['MODERN_PLANNING_CHUNKS'])
    if len(chunks)<(len(rows)*repeats+4)//5:raise ValueError('Insufficient direct-to-OSS trajectory chunk destinations')
    model,revision=MODELS[a.model_size];mode='think' if a.thinking else 'no-think'
    protocol={'history_protocol':'planning-native-v1','phase':a.phase,'split_sha256':fingerprint,
        'split_decision_sha256':digest(a.split_decision),'model_revision':revision,'thinking':a.thinking,
        'seed':17,'tool_output_cap':1536 if a.thinking else 256,'final_output_cap':1536 if a.thinking else 1024}
    scope=base/'results/planning_step0'/fingerprint[:16]/revision/mode/a.phase;scope.mkdir(parents=True,exist_ok=True)
    out=Path(os.environ['TRACE_JOB_OUTPUT'])
    if (scope/'summary.json').exists():
        saved=json.loads((scope/'summary.json').read_text())
        if any(saved.get(k)!=v for k,v in protocol.items()):raise ValueError('Completed planning summary belongs to a different protocol')
        for row in saved['rows']:
            if digest(scope/row['task_id']/f'repeat{row["repeat"]}'/'episode.json')!=row['trajectory_sha256']:
                raise ValueError('Completed planning trajectory changed')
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
                result=run_planning_episode(session,policy,seed=17)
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
    attempts=sum(r['tool_call_attempts'] for r in summaries);legal=sum(r['legal_tool_calls'] for r in summaries)
    report={**protocol,'passed':True,'model':model,'tasks':len(rows),'repeats':repeats,'real_model_rollouts':len(summaries),
        'successes':sum(r['success'] for r in summaries),'success_rate':sum(r['success'] for r in summaries)/len(summaries),
        'programmatic_score':sum(r['score'] for r in summaries)/len(summaries),
        'tool_parse_rate':legal/attempts if attempts else 0.,'rows':summaries,'chunks':receipts,
        'grading_backend':'pinned official pure-code functions; no LLM judge or conversion service',
        'data_root':str(a.data_root),'hardware':torch.cuda.get_device_name(0),
        'model_deployments_this_attempt':int(policy is not None),'new_model_rollouts_this_attempt':new_rollouts,
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'full_OSS_readback_verified':True}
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
