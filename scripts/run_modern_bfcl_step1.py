"""Recover Step 1 receipts and automatically run only preauthorized extra seed passes."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from cross_model_control import RUN,collect,oss_json,mailboxes
from modern_control import LOCAL,REMOTE,dispatch,capability


def write(path,value):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def received(pointer):
    path=Path(json.loads(pointer.read_text())['plan']);record=collect(path)
    if record and record['exit_code']!=0:raise RuntimeError('New benchmark task failed: '+path.parent.name)
    return path if record else None


def payload(plan,name):
    files=list((plan.parent/'retrieved').rglob(name))
    if len(files)!=1:raise ValueError('Expected exactly one '+name)
    return json.loads(files[0].read_text())


def baseline():
    files=[LOCAL/f'bfcl-dev-s{s}-job.json' for s in (1,4)]
    plans=[received(file) for file in files]
    if not all(plans):return {'status':'running'}
    results=[payload(plan,'eval-complete.json') for plan in plans];rows=[r for result in results for r in result['rows']]
    if len(rows)!=150 or len({r['task_id'] for r in rows})!=150:raise ValueError('Bare development set is incomplete or duplicated')
    manifest=json.loads((ROOT/'manifests/bfcl_v4_mt_split.json').read_text())
    if {r['task_id'] for r in rows}!={r['id'] for r in manifest['roles']['dev']}:raise ValueError('Bare results do not match the frozen dev identities')
    if len({(r['model_revision'],r['split_sha256']) for r in results})!=1:raise ValueError('Bare shards use different frozen configurations')
    categories={}
    for row in rows:
        item=categories.setdefault(row['category'],{'tasks':0,'successes':0});item['tasks']+=1;item['successes']+=row['success']
    report={'status':'complete','group':'Bare','role':'dev','tasks':150,'successes':sum(r['success'] for r in rows),
        'success_rate':sum(r['success'] for r in rows)/150,'categories':categories,
        'model_revision':results[0]['model_revision'],'split_sha256':results[0]['split_sha256'],
        'tool_call_attempts':sum(r['tool_call_attempts'] for r in rows),'legal_tool_calls':sum(r['legal_tool_calls'] for r in rows),
        'forced_quit_tasks':sum(r['forced_quit'] for r in rows),'hardware':'NVIDIA H20','test_tasks_read':0,
        'paid_API_requests':0,'source_archive_sha256':[json.loads((p.parent/'retrieval.json').read_text())['archive_sha256'] for p in plans],
        'trajectory_chunks_full_OSS_readback_verified':all(c['full_oss_readback_verified'] for r in results for c in r['chunks'])}
    write(LOCAL/'bfcl-dev-bare-summary.json',report)
    write(ROOT/'evidence/bfcl_v4_mt/dev-bare.json',report)
    return report


def advance():
    state={'baseline':baseline(),'paid_API_requests':0,'test_tasks_read':0,'time':time.time()}
    prefill=[]
    for slot in (1,4):
        pointer=LOCAL/f'bfcl-r1-root-prefill-s{slot}-job.json'
        if pointer.exists():prefill.append(received(pointer))
    state['root_prefill_complete']=all(prefill) if prefill else None
    for number in range(3):
        count=3 if number==0 else 5
        pointers=[LOCAL/(f'bfcl-r1-shard{s}-job.json' if number==0 else f'bfcl-r1-pass{number}-shard{s}-job.json') for s in range(count)]
        if not all(file.exists() for file in pointers):raise ValueError('Seed pass has missing dispatch records')
        plans=[received(file) for file in pointers]
        completed=[payload(plan,'collection-complete.json') for plan in plans if plan]
        state['collection']={'reflection_pass':number,'complete_shards':len(completed),'shards':count,
            'completed_tasks_in_finished_shards':sum(r['tasks'] for r in completed)}
        if len(completed)!=count:return state
        pointer=LOCAL/f'bfcl-r1-pass{number}-audit-job.json'
        if not pointer.exists():
            # No replacement of an occupied slot. Baseline may finish after a
            # collection shard, so wait for its ordinary completion receipt.
            if state['baseline']['status']!='complete':return state
            if prefill and not all(prefill):return state
            proof=dispatch(1,f'cross-modern-bfcl-r1-pass{number}-pool-audit-v1','modern_finalize_bfcl_pool.py',
                ['--prerequisites',REMOTE+'/data/bfcl_v4_mt/base-selection.json','--through-pass',str(number)],
                extra_env={'MODERN_POOL_ARCHIVE':json.dumps(capability(
                    f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/pools/bfcl-r1-through-pass{number}.tar.gz'))},
                spec={'phase':'train-only completed global seed scan and frozen-pool admission','reflection_pass':number},timeout=1800)
            write(pointer,{'plan':str(proof)});return state
        result=received(pointer)
        if not result:return state
        audit=payload(result,'pool-audit.json');state['pool_audit']=audit
        write(ROOT/'evidence/bfcl_v4_mt/r1-pool-status.json',audit)
        if audit['status']=='collection_running':raise RuntimeError('Completed shard receipts disagree with global task coverage')
        if audit['status'] in {'frozen','three_passes_exhausted_target_unmet'}:
            state['status']=audit['status'];return state
        if audit['status']!='additional_seed_pass_required':raise ValueError('Unrecognized frozen protocol state')
        for shard in range(5):
            next_pointer=LOCAL/f'bfcl-r1-pass{number+1}-shard{shard}-job.json'
            if next_pointer.exists():continue
            slot=shard+1;identity=f'cross-modern-bfcl-r1-pass{number+1}-shard{shard}-s{slot}-v1'
            chunks=[capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/step1/{identity}/chunk-{i:03d}.tar.gz') for i in range(16)]
            plan=dispatch(slot,identity,'modern_collect_bfcl.py',
                ['--prerequisites',REMOTE+'/data/bfcl_v4_mt/base-selection.json','--shard',str(shard),'--shards','5',
                 '--reflection-pass',str(number+1),'--seed-pass-proof',audit['next_pass_proof'],
                 '--smoke-cache',REMOTE+'/results/bfcl_step0/Qwen3-8B/history-clean-v1/no-think'],
                extra_env={'MODERN_COLLECTION_CHUNKS':json.dumps(chunks)},spec={'phase':'additional authorized R1 reflection seed',
                    'previous_full_scan_complete':True,'reflection_pass':number+1,'logical_shard':shard,'shards':5})
            write(next_pointer,{'plan':str(plan)})
        return state
    return state


def main():
    import fcntl
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
    with (LOCAL/'bfcl-step1-coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(LOCAL/'bfcl-step1-coordinator-process.json',{'pid':os.getpid(),'created':time.time(),'scope':'new BFCL Step 1 only'})
        while True:
            try:state=advance()
            except Exception as exc:
                write(LOCAL/'bfcl-step1-coordinator-status.json',{'status':'needs_attention','error_class':type(exc).__name__,'message':str(exc),'time':time.time()})
                raise
            write(LOCAL/'bfcl-step1-coordinator-status.json',state)
            print(json.dumps({'baseline':state['baseline']['status'],'collection':state.get('collection'),'status':state.get('status','running')}),flush=True)
            if args.once or state.get('status') in {'frozen','three_passes_exhausted_target_unmet'}:return
            time.sleep(600)


if __name__=='__main__':main()
