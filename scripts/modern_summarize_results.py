"""Analyze a complete fixed final matrix using only verified lightweight result receipts."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    from cross_model_control import collect
    from dormant_kv.benchmark_data import canonical
    from dormant_kv.benchmark_final import validate_registry,validate_release
    from dormant_kv.benchmark_statistics import mean_ci,paired_binary,paired_score,holm_frozen_family
    spec=json.loads(a.spec.read_text());benchmark=spec['benchmark'];role=spec['role']
    if benchmark not in {'bfcl','deepplanning'} or role not in {'dev','test'}:raise ValueError('Unknown benchmark or evaluation role')
    frozen=json.loads(Path(spec['final_registry_receipt']).read_text());registry=frozen['registry']
    fingerprint=hashlib.sha256(canonical(registry)).hexdigest()
    if frozen.get('passed') is not True or fingerprint!=frozen['final_manifest_sha256']:raise ValueError('Final registry receipt fingerprint mismatch')
    manifest_file=ROOT/'manifests'/('bfcl_v4_mt_split.json' if benchmark=='bfcl' else 'deepplanning_split.json')
    split_sha=hashlib.sha256(manifest_file.read_bytes()).hexdigest();manifest=json.loads(manifest_file.read_text())
    groups=validate_registry(registry,benchmark=benchmark,base_sha=registry['base_selection_sha256'],split_sha=split_sha)
    if role=='test':
        permission=json.loads(Path(spec['test_release_receipt']).read_text())
        if permission.get('passed') is not True or hashlib.sha256(canonical(permission['release'])).hexdigest()!=permission['sha256']:
            raise ValueError('Blind release receipt fingerprint mismatch')
        validate_release(permission['release'],registry,registry_sha=fingerprint,split_sha=split_sha)
    protocol=json.loads((ROOT/'evidence/modern_benchmarks/statistical-protocol.json').read_text())
    pairs=list(itertools.combinations(protocol['groups'],2))
    if (len(pairs)!=36 or protocol['comparison_family']!=[list(pair) for pair in pairs]
            or protocol['family_size']!=36 or protocol['bootstrap']!={'confidence':.95,'replicates':20000,'seed':17,'unit':'task'}):
        raise ValueError('Prespecified statistical family changed')
    expected={r['id']:r['category'] for r in manifest['roles'][role]};rows={name:{} for name in groups};sources=[]
    for filename in spec['evaluation_plans']:
        plan_file=Path(filename);plan=json.loads(plan_file.read_text());receipt=collect(plan_file)
        if not receipt or receipt['exit_code']!=0 or not receipt.get('full_oss_readback_verified'):
            raise ValueError('Final matrix has an incomplete or failed source job')
        reports=list((plan_file.parent/'retrieved').rglob('eval-complete.json'))
        if len(reports)!=1:raise ValueError('Ambiguous evaluation receipt')
        report=json.loads(reports[0].read_text());name=report['group']
        if (report.get('passed') is not True or report['tasks']!=len(report['rows']) or name not in groups or report['role']!=role
                or report['artifact_sha256']!=groups[name]['sha256'] or report['final_manifest_sha256']!=fingerprint
                or report['split_sha256']!=split_sha or report['paid_API_requests']!=0 or 'H20' not in report['hardware']
                or any(chunk.get('full_oss_readback_verified') is not True for chunk in report['chunks'])):
            raise ValueError('Evaluation is not from this fixed same-hardware final matrix')
        for row in report['rows']:
            identifier=row['task_id']
            if (identifier not in expected or row['category']!=expected[identifier] or identifier in rows[name]
                    or type(row['success']) is not bool or not row.get('task_identity_sha256')):
                raise ValueError('Missing, duplicate or mismatched paired task identity')
            rows[name][identifier]=row
        sources.append({'archive_object':plan['archive_object'],'archive_sha256':receipt['archive_sha256'],
                        'full_oss_readback_verified':True,'group':name,'tasks':report['tasks']})
    for name,values in rows.items():
        if set(values)!=set(expected):raise PermissionError('Do not analyze a partial final matrix: '+name)
    identifiers=sorted(expected)
    for identifier in identifiers:
        if len({values[identifier]['task_identity_sha256'] for values in rows.values()})!=1:
            raise ValueError('Groups were not evaluated on the identical task specification')
    def metrics(values):
        result={'tasks':len(values),'successes':sum(r['success'] for r in values),
                'success':mean_ci([int(r['success']) for r in values]),
                'tool_call_attempts':sum(r['tool_call_attempts'] for r in values),
                'legal_tool_calls':sum(r['legal_tool_calls'] for r in values),
                'forced_quit_tasks':sum(r['forced_quit'] for r in values)}
        result['tool_parse_rate']=result['legal_tool_calls']/result['tool_call_attempts'] if result['tool_call_attempts'] else None
        for key in ['calls_above_reference','failed_turns_ending_without_enough_reference_calls','unreached_user_turns']:
            result[key]=sum(r.get(key,0) for r in values)
        if benchmark=='deepplanning':result['programmatic_score']=mean_ci([r['score'] for r in values])
        return result
    summary={'benchmark':benchmark,'role':role,'status':'complete_fixed_final_matrix','hardware':'LingJing H20',
        'final_manifest_sha256':fingerprint,'split_sha256':split_sha,'groups':{},'comparisons':[],
        'bootstrap_replicates':20000,'bootstrap_seed':17,'family_size':36,'m2_skip':registry.get('m2_skip'),
        'paid_API_requests':0,'source_archives':sources,'checkpoint_selection':'prespecified final only',
        'category_intervals':'descriptive task-bootstrap intervals; overall paired hypotheses use the frozen Holm36 family',
        'behavior_definition':'Operational call-count comparisons to official reference; not semantic unnecessary-call judgments.'}
    for name,values in rows.items():
        summary['groups'][name]={'overall':metrics(list(values.values())),
            'categories':{category:metrics([r for identifier,r in values.items() if expected[identifier]==category])
                          for category in sorted(set(expected.values()))}}
    for reference,candidate in pairs:
        comparison={'reference':reference,'candidate':candidate}
        if reference not in rows or candidate not in rows:
            comparison.update(status='not_run_predefined_M2_skip',binary=None)
            if benchmark=='deepplanning':comparison['score']=None
        else:
            comparison.update(status='complete',binary=paired_binary(
                [rows[candidate][i]['success'] for i in identifiers],[rows[reference][i]['success'] for i in identifiers]))
            if benchmark=='deepplanning':comparison['score']=paired_score(
                [rows[candidate][i]['score'] for i in identifiers],[rows[reference][i]['score'] for i in identifiers])
        summary['comparisons'].append(comparison)
    for metric,pkey in [('binary','mcnemar_exact_two_sided_p')]+([('score','paired_permutation_two_sided_p')] if benchmark=='deepplanning' else []):
        adjusted=holm_frozen_family([c[metric][pkey] if c.get(metric) else None for c in summary['comparisons']])
        for comparison,value in zip(summary['comparisons'],adjusted):
            if comparison.get(metric):comparison[metric]['Holm36_adjusted_p']=value
    directory=ROOT/'evidence'/('bfcl_v4_mt' if benchmark=='bfcl' else 'deepplanning')
    write(directory/(role+'-results.json'),summary)
    outcomes=[{'group':name,**{k:row[k] for k in ['task_id','success','category','task_identity_sha256']},
               **({'score':row['score']} if benchmark=='deepplanning' else {})} for name,values in rows.items() for row in values.values()]
    write(directory/(role+'-task-outcomes.json'),outcomes)
    print(json.dumps({'benchmark':benchmark,'role':role,'groups':len(groups),'tasks_per_group':len(expected),
        'successes':{name:values['overall']['successes'] for name,values in summary['groups'].items()},
        'full_matrix_verified':True,'test_payloads_read_for_analysis':0}))


if __name__=='__main__':main()
