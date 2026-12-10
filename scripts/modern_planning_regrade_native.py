"""Post-hoc native-format diagnostic on existing R1 outputs, never new rollouts."""
import argparse
import collections
import contextlib
import hashlib
import io
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    config=json.loads(os.environ['MODERN_PLANNING_NATIVE_REGRADE']);report=config['source_report'];receipt=config['source_control_receipt']
    if (receipt['exit_code']!=0 or receipt['full_oss_readback_verified']is not True
            or report['split_sha256']!='816328b459ef6b41448ac5cc72effc6c9e1db7b0b00b2e654eb76f2b8b9c82b0'
            or report['model_revision']!='40c069824f4251a91eefaf281ebe4c544efd3e18' or report['thinking']is not True
            or report['tool_output_cap']!=4096 or report['final_output_cap']!=4096 or report['tasks']!=24
            or report['repeats']!=1 or any(report.get(k)!=0 for k in ('test_tasks_read','dev_tasks_read','paid_API_requests'))):
        raise PermissionError('Only the completed approved fourteen-billion 4096 R1 probe is admitted')
    scope=BASE/'results/planning_budget4096_probe'/report['split_sha256'][:16]/report['model_revision']/'think/sweetspot'
    if json.loads((scope/'summary.json').read_text())!=report:raise ValueError('Completed source summary changed')
    hashes={};verified=[]
    if len(config['source_chunks'])!=len(report['chunks']):raise ValueError('Source archive inventory changed')
    for chunk,expected in zip(config['source_chunks'],report['chunks']):
        if not expected['full_oss_readback_verified']:raise ValueError('Source lacks a full producer readback')
        with urllib.request.urlopen(chunk['get'],timeout=180)as stream:data=stream.read(expected['bytes']+1)
        if len(data)!=expected['bytes']or hashlib.sha256(data).hexdigest()!=expected['sha256']:raise ValueError('Source raw archive SHA/size mismatch')
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz')as archive:
            for m in archive:
                if m.isfile()and (m.name.endswith('/repeat0/episode.json')or m.name.startswith('reflections/')and m.name.endswith('/branch.json')):
                    if m.name in hashes:raise ValueError('Duplicate source episode')
                    hashes[m.name]=hashlib.sha256(archive.extractfile(m).read()).hexdigest()
        verified.append({k:expected[k]for k in ('sha256','bytes','full_oss_readback_verified')});del data
    deps=Path('/dev/shm/trace-modern-benchmarks-20261210')/Path(os.environ['HOSTNAME']).name/'deepplanning-deps'
    if not deps.is_dir():raise FileNotFoundError('Worker-specific verified planning dependencies required')
    sys.path.insert(0,str(deps))
    from dormant_kv.benchmark_planning_data import PlanningScenarioStore
    from dormant_kv.deepplanning_env import travel_grade
    from dormant_kv.planning_text_format import parse_native_travel_plan,PlanFormatError
    from modern_collect_bfcl import write,archive_chunk
    data_root=BASE/'data/deepplanning-scene-v1'
    store=PlanningScenarioStore(data_root,data_root/'deepplanning_split.json',data_root/'split-decision.json',
        BASE/'sources/deepplanning',BASE/'scenarios'/Path(os.environ['HOSTNAME']).name,role='train_r1')
    expected={r['task_id']for r in report['rows']}
    if len(expected)!=24 or not expected<=set(store.by_id):raise ValueError('Source cohort is outside R1')
    destination=BASE/'diagnostics/planning-native-text-v1'/receipt['archive_sha256'][:16]/a.code_root.parent.name;destination.mkdir(parents=True,exist_ok=True)
    tasks=[('roots',r['task_id'],f"{r['task_id']}/repeat0/episode.json")for r in report['rows']]
    tasks += [('reflections',r['task_id'],f"reflections/{r['task_id']}/branch.json")for r in report['reflection_probe']['rows']if f"reflections/{r['task_id']}/branch.json"in hashes]
    rows=[];pending=[];archives=[];capabilities=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);errors=collections.Counter()
    for group,identifier,relative in tasks:
        file=scope/relative;raw=file.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=hashes[relative]:raise ValueError('Source episode differs from its verified raw archive')
        value=json.loads(raw);episode=value['result']if group=='roots'else value;old=episode['grade'];grade=old;converted=False;error=None
        if episode['task_id']!=identifier:raise ValueError('Archived episode identity changed')
        case=destination/group/identifier;case.mkdir(parents=True,exist_ok=True)
        row=store.by_id[identifier]
        if row['category']!='Shopping-EN'and not episode['forced_quit']and old.get('failure_type')=='invalid_plan_JSON':
            try:plan=parse_native_travel_plan(episode['final_text'])
            except PlanFormatError as exc:error=str(exc);errors[error]+=1
            else:
                write(case/'parsed-plan.json',plan);converted=True;source=store.materialize(row)
                try:
                    with (case/'official-grader.log').open('w')as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        grade=travel_grade(BASE/'vendor/deepplanning',row['task'],plan,source)
                except (KeyError,TypeError,ValueError,IndexError)as exc:
                    grade={'all_constraints':0,'score':0.,'failure_type':'converted_plan_fields_invalid','error_class':type(exc).__name__}
                write(case/'official-grade.json',grade)
        result={'task_id':identifier,'group':group,'category':row['category'],'source_episode_sha256':hashes[relative],
            'original_success':episode['success'],'original_score':float(old['score']),'original_failure_type':old.get('failure_type'),
            'converted':converted,'conversion_error':error,'diagnostic_success':bool(grade['all_constraints']and not episode['forced_quit']),
            'diagnostic_score':float(grade['score']),'diagnostic_failure_type':grade.get('failure_type')}
        write(case/'result.json',result);rows.append(result);pending.append(case)
        if len(pending)==5 or len(rows)==len(tasks):
            i=len(archives);archives.append(archive_chunk(destination,pending,destination/f'chunk-{i:03d}.tar.gz',capabilities[i]));pending=[]
    roots=[r for r in rows if r['group']=='roots'];branches=[r for r in rows if r['group']=='reflections'];by_id={r['task_id']:r for r in roots}
    result={'passed':True,'diagnostic_only':True,'source_control_archive_sha256':receipt['archive_sha256'],'source_model_execution_commit':config['source_model_execution_commit'],
        'diagnostic_code_commit':a.code_root.parent.name,'source_split_sha256':report['split_sha256'],'tasks':24,
        'original_root_successes':sum(r['original_success']for r in roots),'diagnostic_root_successes':sum(r['diagnostic_success']for r in roots),
        'converted_roots':sum(r['converted']for r in roots),'converted_reflections':sum(r['converted']for r in branches),
        'diagnostic_reflection_successes':sum(r['diagnostic_success']for r in branches),
        'diagnostic_flips_in_original_reflection_cohort':sum(r['diagnostic_success']and not by_id[r['task_id']]['diagnostic_success']for r in branches),
        'original_reflection_cohort_and_feedback_not_regenerated':True,'not_a_new_primary_admission_or_training_result':True,
        'conversion_errors':dict(errors),'rows':rows,'source_archives_verified':verified,'chunks':archives,
        'new_model_rollouts':0,'models_loaded':0,'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,'original_outputs_or_scores_overwritten':False}
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'native-format-regrade.json',result)
    print(json.dumps({k:v for k,v in result.items()if k not in ('rows','source_archives_verified','chunks')}),flush=True)


if __name__=='__main__':main()
