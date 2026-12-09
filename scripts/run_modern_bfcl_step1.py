"""Recover Step 1 receipts and automatically run only preauthorized extra seed passes."""
import argparse
import json
import os
import re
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
    if record and record['exit_code']!=0:
        if recover_transfer(pointer,path,record):return None
        raise RuntimeError('New benchmark task failed: '+path.parent.name)
    return path if record else None


def recover_transfer(pointer,path,record):
    """Only bounded new-goal transfer/deadline recovery; model errors stay visible."""
    previous=json.loads(pointer.read_text());attempt=previous.get('infra_retries',0)+1
    if attempt>2:return False
    logs=list((path.parent/'retrieved').rglob('worker.log'));tail=logs[0].read_text()[-5000:] if len(logs)==1 else ''
    integrity=('archive_chunk' in tail and 'assert h.hexdigest()==digest' in tail and 'AssertionError' in tail
               or 'Archive full-readback SHA/size mismatch' in tail)
    if not integrity and record.get('error_type') not in {'TimeoutError','HTTPError','URLError'}:return False
    plan=json.loads(path.read_text());slot=plan['slot'];name=pointer.name
    prefill=re.fullmatch(r'bfcl-r1-root-prefill-s([14])-job\.json',name)
    collection=re.fullmatch(r'bfcl-r1-(?:pass([12])-)?shard([0-4])-job\.json',name)
    args=['--prerequisites',REMOTE+'/data/bfcl_v4_mt/base-selection.json']
    if prefill:
        start=previous.get('range_start',200);args+=['--shard','0' if slot==1 else '1','--shards','2','--min-index',str(start)]
        script='modern_prefill_bfcl_roots.py';chunk_count=20 if start==200 else 40
    elif collection:
        number=int(collection.group(1) or 0);shard=int(collection.group(2));shards=3 if number==0 else 5
        args+=['--shard',str(shard),'--shards',str(shards),'--reflection-pass',str(number),
               '--smoke-cache',REMOTE+'/results/bfcl_step0/Qwen3-8B/history-clean-v1/no-think']
        if number:
            import hashlib
            gatefile=ROOT/'runs/modern_benchmarks/bfcl-base-selection.json';gate=json.loads(gatefile.read_text())
            gate_sha=hashlib.sha256(gatefile.read_bytes()).hexdigest()
            args+=['--seed-pass-proof',f"{REMOTE}/results/bfcl_r1/{gate['model_revision']}/{gate_sha[:16]}/pass{number}-proof.json"]
        script='modern_collect_bfcl.py';chunk_count=27 if number==0 else 16
    else:return False
    identity=plan['id'].split('-infra-retry')[0]+f'-infra-retry{attempt}'
    chunks=[capability(f'visual-intelligence/PROJECT_USER/trace-base/modern-benchmarks-20261210/recovery/{identity}/chunk-{i:03d}.tar.gz') for i in range(chunk_count)]
    new=dispatch(slot,identity,script,args,extra_env={'MODERN_COLLECTION_CHUNKS':json.dumps(chunks)},
        spec={'phase':'bounded same-protocol infrastructure recovery','previous_plan':str(path),
              'reason':'archive_integrity' if integrity else record.get('error_type'),
              'completed_cases_reused':True,'model_or_split_or_seed_changes':False},timeout=86400)
    write(pointer,{**previous,'plan':str(new),'previous_plan':str(path),'infra_retries':attempt})
    print(json.dumps({'infrastructure_recovery_published':identity,'slot':slot,'completed_cases_reused':True}),flush=True)
    return True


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
            write(pointer,{'plan':str(proof)});state['pool_audit_pending']=True;return state
        result=received(pointer)
        if not result:state['pool_audit_pending']=True;return state
        audit=payload(result,'pool-audit.json');state['pool_audit']=audit
        write(ROOT/'evidence/bfcl_v4_mt/r1-pool-status.json',audit)
        if audit['status']=='collection_running':raise RuntimeError('Completed shard receipts disagree with global task coverage')
        if audit['status'] in {'frozen','three_passes_exhausted_target_unmet'}:
            state['status']=audit['status'];return state
        if audit['status']!='additional_seed_pass_required':raise ValueError('Unrecognized frozen protocol state')
        launched=False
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
            launched=True
        if launched:return state
        # An already-dispatched extra pass must be collected/audited on this
        # loop's next iteration; otherwise pass 0 masks all later passes.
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
            # Pool aggregation is a short CPU transition. Do not leave all
            # retained GPUs idle for another full collection polling interval.
            time.sleep(30 if state.get('pool_audit_pending') else 600)


if __name__=='__main__':main()
