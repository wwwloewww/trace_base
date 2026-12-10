"""Summarize only completed approved probes; never launch further sampling/training."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_modern_thinking_probes import jobs,payload
REVISIONS={'8B':'b968826d9c46dd6066d109eabc6255188de91218','14B':'40c069824f4251a91eefaf281ebe4c544efd3e18'}


def summarize(*,benchmark='all'):
    if benchmark not in ('all','bfcl'):raise ValueError('Unknown probe scope')
    local=ROOT/'runs/modern_benchmarks';loaded={};sources={};missing=[]
    required=[item for item in jobs() if benchmark=='all' or item['benchmark']=='bfcl']
    for item in required:
        pointer=local/(item['key']+'-job.json')
        if not pointer.exists():missing.append(item['key']);continue
        plan=Path(json.loads(pointer.read_text())['plan']);receipt=plan.parent/'retrieval.json'
        if not receipt.exists():missing.append(item['key']);continue
        receipt=json.loads(receipt.read_text())
        if receipt.get('exit_code')!=0 or receipt.get('full_oss_readback_verified') is not True:
            missing.append(item['key']);continue
        name='thinking-probe-complete.json' if item['benchmark']=='bfcl' else 'planning-step0-complete.json'
        report=payload(plan,name)
        if report.get('passed') is not True:raise ValueError('Completed implementation gate failed')
        if any(report.get(k)!=0 for k in ('paid_API_requests','test_tasks_read','dev_tasks_read')):
            raise ValueError('Probe accessed an unauthorized role or paid API')
        if not report.get('chunks') or not all(x.get('full_oss_readback_verified') for x in report['chunks']):raise ValueError('Raw trajectory archives lack full OSS readback proof')
        loaded[item['key']]=report;sources[item['key']]={k:receipt[k] for k in ('archive_sha256','archive_size','exit_code','full_oss_readback_verified')}
        sources[item['key']].update(code_commit=json.loads(plan.read_text())['spec'].get('code_commit'),raw_archives=[{k:x[k] for k in ('sha256','bytes','full_oss_readback_verified')} for x in report['chunks']],
            published_marker_mtime=(plan.parent/'published.json').stat().st_mtime,executor_receipt_time=receipt['time'])
    if missing:return {'status':'incomplete','scope':benchmark,'missing':missing,'completed_jobs':len(loaded),'expected_jobs':len(required)}
    definition=json.loads((local/'bfcl-thinking-probe-definition.json').read_text());cohort=definition['cohort']
    expected={x['id'] for x in cohort['tasks']};cohort_sha=hashlib.sha256((json.dumps(cohort,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest()
    bfcl={};execution_files=('scripts/modern_bfcl_thinking_probe.py','src/dormant_kv/benchmark_policy.py',
        'src/dormant_kv/bfcl_env.py','src/dormant_kv/benchmark_pools.py','src/dormant_kv/generation.py',
        'src/dormant_kv/residual_kv.py','src/trace_base/kv_prefix.py')
    for name in execution_files:
        hashes={hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',record['code_commit']+':'+name])).hexdigest()
            for key,record in sources.items() if key.startswith('bfcl-')}
        if len(hashes)!=1:raise ValueError('BFCL shards used different scientific execution code: '+name)
        for key,record in sources.items():
            if key.startswith('bfcl-'):record.setdefault('execution_file_sha256',{})[name]=next(iter(hashes))
    for size in ('8B','14B'):
        parts=[loaded[f'bfcl-thinking-{size.lower()}-shard{i}'] for i in range(3)];rows=[r for p in parts for r in p['rows']]
        if len(rows)!=40 or {r['task_id'] for r in rows}!=expected:raise ValueError('BFCL exact forty-task cohort mismatch')
        for p in parts:
            c=p['carrier_check']
            if p['cohort_sha256']!=cohort_sha or p['step_token_cap']!=1024 or p['thinking'] is not True or p['model_revision']!=REVISIONS[size] or p['task_decode']!={'temperature':.6,'top_p':.95,'top_k':20}:
                raise ValueError('BFCL frozen decoding/cohort changed')
            if not(c['passed'] and c['thinking_template'] and c['slots']==32 and c['skip_tokens']==0
                   and c['max_native_segmented_logit_error']==0 and c['six_token_full_prefix_alignment']
                   and len(c['six_tokens'])==6 and c['all_six_positions_scored'] and c['hardware']=='NVIDIA H20-3e'
                   and c['torch']=='2.6.0+cu124' and c['transformers']=='5.2.0'):
                raise ValueError('Missing same-hardware native/complete-six-token proof')
        bare=sum(r['root_success'] for r in rows);flips=sum(r['strict_flip'] for r in rows);failures=40-bare
        if any(r['strict_flip'] and r['root_success'] for r in rows):raise ValueError('A strict flip must start from a failed root')
        wake=sum(r['wake_candidates'] for r in rows);p=flips/failures if failures else 0.
        categories={}
        for category in definition['split']['strata']:
            group=[r for r in rows if r['category']==category]
            if len(group)!=10:raise ValueError('BFCL strata must contain exactly ten tasks each')
            failed=sum(not r['root_success'] for r in group);count=sum(r['strict_flip'] for r in group)
            categories[category]={'tasks':10,'bare_successes':sum(r['root_success'] for r in group),'strict_flips':count,
                'failed_roots':failed,'flip_per_failed_root':count/failed if failed else None}
        bfcl[size]={'tasks':40,'bare_successes':bare,'bare_success_rate':bare/40,'failed_roots':failures,'strict_flips':flips,
            'strict_flip_per_failed_root':flips/failures if failures else None,'strict_flip_per_all_tasks':flips/40,
            'wake_candidates':wake,'dorm_candidates':sum(r['dorm_candidates'] for r in rows),'categories':categories,
            'bare_range_gate_passed':6<=bare<=26,'conditional_flip_gate_passed':failures>0 and flips*5>=failures,
            'native_and_six_token_gate_passed':True,'maximum_rollback_depth':2,
            'expected_wake_pool_under_constant_conditional_flip_rate':[{'rounds':n,'expected_distinct_flipped_tasks':320*(failures/40)*(1-(1-p)**n),
                'expected_wake_candidates':320*(failures/40)*(1-(1-p)**n)*(wake/flips if flips else 0)} for n in (1,2,3)],
            'projection_is_not_a_guarantee':'Assumes the 40-task rates transfer to R1 and independent rounds keep the same conditional rate; no evidence of stability from this small probe.',
            'shard_elapsed_seconds':[p['elapsed_seconds'] for p in parts],'requested_wall_target_seconds':900,
            'dispatch_to_receipt_seconds':max(sources[f'bfcl-thinking-{size.lower()}-shard{i}']['executor_receipt_time'] for i in range(3))-min(sources[f'bfcl-thinking-{size.lower()}-shard{i}']['published_marker_mtime'] for i in range(3)),
            'any_shard_exceeded_wall_target':any(p['elapsed_seconds']>900 for p in parts)}
        bfcl[size]['admitted']=bfcl[size]['bare_range_gate_passed'] and bfcl[size]['conditional_flip_gate_passed']
    selected=next((size for size in ('8B','14B') if bfcl[size]['admitted']),None)
    if benchmark=='bfcl':
        return {'status':'complete','scope':'bfcl','source_receipts':sources,'bfcl':bfcl,'BFCL_selected_model':selected,
            'flip_rate_primary_denominator':'failed bare roots; also report all forty tasks explicitly',
            'BFCL_pause_after_32B_feasibility_required':selected is None and bfcl['14B']['strict_flip_per_failed_root'] is not None and bfcl['14B']['strict_flip_per_failed_root']<.15,
            'planning_probes_not_required_for_this_BFCL_report':True,'no_new_full_R1_or_training_started':True,'paid_API_requests':0,'dev_tasks_read':0,'test_tasks_read':0}
    split=ROOT/'manifests/deepplanning_scene_split_v1.json';fingerprint=hashlib.sha256(split.read_bytes()).hexdigest();manifest=json.loads(split.read_text())
    role=manifest['roles']['train_r1'];expected_planning={r['id'] for cat in ('Travel-EN','Travel-ZH','Shopping-EN') for r in [r for r in role if r['category']==cat][:8]}
    planning={}
    for size in ('8B','14B'):
        for mode in ('no-think','think'):
            report=loaded[f'dp-{size.lower()}-{mode}-reflect10'];rows=report['rows'];ref=report['reflection_probe']
            if report['model_revision']!=REVISIONS[size] or report['split_sha256']!=fingerprint or report['tasks']!=24 or report['repeats']!=1 or len(rows)!=24 or {r['task_id'] for r in rows}!=expected_planning:
                raise ValueError('Planning fixed approved cohort mismatch')
            expected_failures=[r['task_id'] for r in rows if not r['success']][:10]
            if [r['task_id'] for r in ref['rows']]!=expected_failures or ref['actual_failed_tasks']!=len(expected_failures):raise ValueError('Planning first-ten-failure cohort changed')
            if report['thinking']!=(mode=='think') or (mode=='think' and (report['tool_output_cap']!=1536 or report['final_output_cap']!=1536)):
                raise ValueError('Planning thinking budget changed')
            planning[size+' '+mode]={'tasks':24,'bare_successes':report['successes'],'bare_success_rate':report['success_rate'],
                'reflection_failed_tasks':ref['actual_failed_tasks'],'strict_flips':ref['strict_flips'],'flip_per_failed_task':ref['strict_flip_rate'],
                'wake_candidates':ref['wake_candidates'],'dorm_candidates':ref['dorm_candidates'],'tool_parse_rate':report['tool_parse_rate'],
                'bare_range_gate_passed':.1<=report['success_rate']<=.65,'reflection_task_ids':expected_failures}
    baseline=planning['8B no-think']['flip_per_failed_task']
    for name,r in planning.items():
        r['reflection_rate_difference_vs_8B_no_think']=None if baseline is None or r['flip_per_failed_task'] is None else r['flip_per_failed_task']-baseline
        r['potential_candidate_requires_clear_improvement_review']=r['bare_range_gate_passed'] and r['reflection_rate_difference_vs_8B_no_think'] is not None and r['reflection_rate_difference_vs_8B_no_think']>0
    return {'status':'complete','source_receipts':sources,'bfcl':bfcl,'BFCL_selected_model':selected,
        'flip_rate_primary_denominator':'failed bare roots; also report all forty tasks explicitly',
        'BFCL_pause_after_32B_feasibility_required':selected is None and bfcl['14B']['strict_flip_per_failed_root'] is not None and bfcl['14B']['strict_flip_per_failed_root']<.15,
        'planning':planning,'DP_scene_split_sha256':fingerprint,'probe_jobs_start_full_R1_or_training':False,
        'subsequent_authorized_BFCL_full_R1_collection_started':any(local.glob('thinking-r1-collect-p0-s*-job.json')),
        'paid_API_requests':0,'dev_tasks_read':0,'test_tasks_read':0}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',choices=('all','bfcl'),default='all');args=parser.parse_args()
    report=summarize(benchmark=args.benchmark)
    filename='bfcl-thinking-probe-final.json' if args.benchmark=='bfcl' else 'thinking-probes-final.json'
    if report['status']=='complete':(ROOT/'evidence/modern_benchmarks'/filename).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
