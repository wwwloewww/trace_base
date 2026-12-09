"""Summarize all 400 already-generated R1 bare roots; never rerun a trajectory."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write,archive_chunk
    gatefile=base/'data/bfcl_v4_mt/base-selection.json';gate=json.loads(gatefile.read_text());gate_sha=sha(gatefile)
    manifest_file=base/'data/bfcl_v4_mt/bfcl_v4_mt_split.json'
    if sha(manifest_file)!=gate['split_sha256'] or gate.get('passed') is not True:raise ValueError('Frozen base/split mismatch')
    manifest=json.loads(manifest_file.read_text());expected=manifest['roles']['train_r1']
    if len(expected)!=400:raise ValueError('Unexpected R1 cohort')
    scope=base/'results/bfcl_r1'/gate['model_revision']/gate_sha[:16];results=[]
    config=json.loads((Path(gate['model'])/'config.json').read_text());native_context=config['max_position_embeddings']
    for item in expected:
        file=scope/'roots'/(item['id']+'.json')
        if not file.exists():raise RuntimeError('The full R1 root cohort is not yet complete')
        row=json.loads(file.read_text())
        if row['task_id']!=item['id'] or type(row['success']) is not bool:raise ValueError('Wrong cached root identity')
        results.append({'task_id':item['id'],'category':item['category'],'success':row['success'],
            'root_sha256':sha(file),'tool_call_attempts':row['tool_call_attempts'],'legal_tool_calls':row['legal_tool_calls'],
            'forced_quit':row['forced_quit'],'generated_tokens':sum(len(s['token_ids']) for s in row['steps']),
            'maximum_prompt_tokens':max((len(s.get('prompt_token_ids',[])) for s in row['steps']),default=0),
            'requests_beyond_nominal_context':sum(len(s.get('prompt_token_ids',[]))+len(s['token_ids'])>native_context for s in row['steps'])})
    categories={}
    for category in manifest['strata']:
        rows=[r for r in results if r['category']==category]
        categories[category]={'tasks':len(rows),'successes':sum(r['success'] for r in rows)}
        if len(rows)!=80:raise ValueError('R1 stratum coverage mismatch')
    attempts=sum(r['tool_call_attempts'] for r in results);legal=sum(r['legal_tool_calls'] for r in results)
    report={'passed':True,'role':'train_r1','group':'Bare','tasks':400,'successes':sum(r['success'] for r in results),
        'success_rate':sum(r['success'] for r in results)/400,'categories':categories,'tool_call_attempts':attempts,
        'legal_tool_calls':legal,'tool_parse_rate':legal/attempts if attempts else None,
        'forced_quit_tasks':sum(r['forced_quit'] for r in results),'generated_tokens':sum(r['generated_tokens'] for r in results),
        'maximum_prompt_tokens':max(r['maximum_prompt_tokens'] for r in results),
        'requests_beyond_nominal_context':sum(r['requests_beyond_nominal_context'] for r in results),
        'nominal_model_context':native_context,'base_selection_sha256':gate_sha,'split_sha256':gate['split_sha256'],
        'model_revision':gate['model_revision'],'new_model_inference_requests':0,'dev_tasks_read':0,'test_tasks_read':0,
        'paid_API_requests':0,'analysis_changes_model_or_sampling':False}
    directory=scope/'root-summary';directory.mkdir(exist_ok=True)
    write(directory/'summary.json',report);write(directory/'root-index.json',results)
    receipt=archive_chunk(directory,[directory/'summary.json',directory/'root-index.json'],directory/'root-summary.tar.gz',
                          json.loads(os.environ['MODERN_ROOT_SUMMARY_ARCHIVE']))
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'root-summary.json',{**report,'archive':receipt})
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
