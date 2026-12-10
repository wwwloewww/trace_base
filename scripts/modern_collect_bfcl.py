"""Train-only R1 self-reflection/rollback collection after verified Step 0 gates.

Raw cases and training rows stay on Jindo, with five-case OSS chunks verified
by full readback. Only progress/count/hash receipts enter the control output.
"""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.writing')
    pending.write_text(json.dumps(value,ensure_ascii=False)+'\n');pending.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def verified_archive_upload(target,capability):
    """Retry the same finalized bytes; never accept a mismatching readback."""
    digest=sha(target);size=target.stat().st_size
    for attempt in range(1,4):
        try:
            with target.open('rb') as stream:
                req=urllib.request.Request(capability['put'],data=stream,method='PUT',headers={
                    'Content-Type':'application/octet-stream','Content-Length':str(size)})
                with urllib.request.urlopen(req,timeout=180) as response:
                    if response.status!=200:raise OSError('Archive PUT did not complete')
            h=hashlib.sha256();observed=0
            with urllib.request.urlopen(capability['get'],timeout=180) as stream:
                while block:=stream.read(8*1024*1024):h.update(block);observed+=len(block)
            if observed!=size or h.hexdigest()!=digest:raise OSError('Archive full-readback SHA/size mismatch')
            return {'object_key':capability['object'],'sha256':digest,'bytes':size,
                    'full_oss_readback_verified':True,'transfer_attempts':attempt}
        except (OSError,TimeoutError):
            if attempt==3:raise
            print(json.dumps({'archive_transfer_retry':attempt,'same_archive_bytes':True}),flush=True);time.sleep(attempt)


def archive_chunk(directory,files,target,capability):
    # Jindo's immediate write/read/rename behavior must not change the archive
    # between hashing and upload. Use the already provisioned project tmpfs for
    # this transient compressed file; all durable cases remain on Jindo/OSS.
    worker=Path(os.environ.get('HOSTNAME','worker')).name
    work=Path('/dev/shm/trace-modern-benchmarks-20261210/archives')/worker/str(os.getpid())
    work.mkdir(parents=True,exist_ok=True);stat=os.statvfs(work)
    if stat.f_bavail*stat.f_frsize<64*1024**2:raise OSError('Insufficient project archive work-disk space')
    temporary=work/target.name
    try:
        with tarfile.open(temporary,'w:gz') as archive:
            for file in files:archive.add(file,arcname=file.relative_to(directory))
        return {**verified_archive_upload(temporary,capability),'cases':len(files),'archive_work_disk':'project_tmpfs'}
    finally:
        temporary.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prerequisites',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True);p.add_argument('--shard',type=int,required=True)
    p.add_argument('--shards',type=int,required=True);p.add_argument('--smoke-cache',type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--round',dest='round_id',type=int,choices=[1,2],default=1)
    p.add_argument('--parent-manifest',type=Path)
    p.add_argument('--reflection-pass',type=int,choices=[0,1,2],default=0)
    p.add_argument('--seed-pass-proof',type=Path)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path.insert(0,str(a.code_root/'src'))
    gate=json.loads(a.prerequisites.read_text())
    check=gate.get('actual_rollout_determinism',{})
    amended=gate.get('admission_amendment')
    if amended:
        from dormant_kv.bfcl_admission import validate_amendment,ORIGINAL_PROTOCOL_SHA,AMENDMENT_SHA
        validate_amendment(amended,split_sha=gate['split_sha256'])
        if (a.round_id!=2 or gate.get('passed') is not True or gate.get('thinking') is not True
                or gate.get('model_revision')!='40c069824f4251a91eefaf281ebe4c544efd3e18'
                or gate.get('protocol_sha256')!=ORIGINAL_PROTOCOL_SHA or gate.get('admission_amendment_sha256')!=AMENDMENT_SHA):
            raise PermissionError('Amended collection is restricted to R2 under the admitted Thinking base')
    elif (gate.get('passed') is not True or gate.get('history_protocol')!='history-clean-v1'
            or check.get('passed') is not True or check.get('run_tag')!='history-clean-v1'
            or check.get('grading_flips')!=0 or check.get('real_model_rollouts')!=40):
        raise PermissionError('A full valid Step 0 gate is required before R1 collection')
    if not 0<=a.shard<a.shards:raise ValueError('Invalid shard')
    parent_manifest=None
    if a.round_id==2:
        if a.reflection_pass or a.smoke_cache or a.parent_manifest is None:
            raise PermissionError('R2 needs its fixed M1 parent and cannot borrow R1 caches or extra seeds')
        parent_manifest=json.loads(a.parent_manifest.read_text())
        if (parent_manifest.get('group')!='m1' or parent_manifest.get('passed') is not True or parent_manifest.get('final_checkpoint_only') is not True
                or parent_manifest.get('base_selection_sha256')!=sha(a.prerequisites)):
            raise PermissionError('R2 needs a verified final M1 training receipt')
        checkpoint=Path(parent_manifest['checkpoint'])
        if (not checkpoint.is_relative_to(base) or checkpoint.name!='final.safetensors'
                or sha(checkpoint)!=parent_manifest['checkpoint_sha256']):raise ValueError('Frozen M1 parent changed')
    if a.reflection_pass:
        proof=json.loads(a.seed_pass_proof.read_text()) if a.seed_pass_proof else {}
        if (proof.get('previous_full_scan_complete') is not True or proof.get('training_pool_target_unmet') is not True
                or proof.get('approved_reflection_pass')!=a.reflection_pass
                or proof.get('base_selection_sha256')!=sha(a.prerequisites)):
            raise PermissionError('Additional reflection seeds require a completed global scan and unmet training-pool target')
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
    sys.path[:0]=[str(a.code_root/'src'),str(base/'vendor/bfcl-2026.3.23')]
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.benchmark_pools import branch_candidates
    from dormant_kv.bfcl_env import run_episode,official_grade,serializable_details,visible_reply
    import torch
    torch.set_num_threads(2)
    root=base/'data/bfcl_v4_mt';manifest=root/'bfcl_v4_mt_split.json'
    source_manifest=manifest if amended else None
    if amended:manifest=Path(gate['split_manifest'])
    if sha(manifest)!=gate['split_sha256']:raise ValueError('Frozen split changed')
    role='train_r1' if a.round_id==1 else 'train_r2'
    store=SealedTaskStore(root,manifest,source_manifest=source_manifest) if amended else SealedTaskStore(root,manifest)
    rows=store.load(role)[a.shard::a.shards]
    scope=base/'results'/f'bfcl_r{a.round_id}'/gate['model_revision']/sha(a.prerequisites)[:16]
    if parent_manifest:scope=scope/parent_manifest['checkpoint_sha256'][:16]
    if a.reflection_pass:
        pending_rows=[]
        for row in rows:
            previous=[scope/'status'/f'pass{prior}'/(row['task']['id']+'.json') for prior in range(a.reflection_pass)]
            needed=True
            for file in previous:
                if not file.exists():raise ValueError('Previous scan has missing task outcomes')
                prior=json.loads(file.read_text())
                if prior['root_success'] or prior['strict_flip']:needed=False;break
            if needed:pending_rows.append(row)
        rows=pending_rows
    if a.limit is not None:
        if a.limit<1:raise ValueError('Positive pilot limit required')
        rows=rows[:a.limit]
    if not rows:
        write(Path(os.environ['TRACE_JOB_OUTPUT'])/'collection-complete.json',{'passed':True,'tasks':0,
            'shard':a.shard,'shards':a.shards,'reflection_pass':a.reflection_pass,'chunks':[],'rows':[],
            'model_revision':gate['model_revision'],'reason':'No still-failed tasks in this shard'})
        return
    required_free=float(os.environ.get('MODERN_REQUIRED_INFERENCE_FREE_GIB','0'))
    if required_free and torch.cuda.mem_get_info()[0]<required_free*1024**3:
        raise RuntimeError('Allocated GPU does not have the required actually free inference memory')
    policy=LocalBenchmarkPolicy(gate['model'],thinking=gate['thinking'])
    if amended:
        generate=policy.generate
        def fixed_cap(*args,**kwargs):
            kwargs.setdefault('max_new_tokens',gate['step_token_cap']);return generate(*args,**kwargs)
        policy.generate=fixed_cap
    if parent_manifest:
        from safetensors.torch import load_file
        from trace_base.kv_prefix import FrozenKVPrefix
        state=load_file(parent_manifest['checkpoint']);adapter=FrozenKVPrefix(policy.model,slots=32,seed=17)
        params=adapter.adapter_state()
        if params.keys()!=state.keys():raise ValueError('M1 carrier keys changed')
        with torch.no_grad():
            for key,value in params.items():
                if value.shape!=state[key].shape:raise ValueError('M1 carrier shape changed')
                value.copy_(state[key])
        policy.prefix=adapter;policy.model.eval().requires_grad_(False)
    directory=scope/f'pass{a.reflection_pass}'/f'shard{a.shard:02d}-of-{a.shards:02d}'
    directory.mkdir(parents=True,exist_ok=True);output=Path(os.environ['TRACE_JOB_OUTPUT'])
    chunks=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);receipts=[];pending=[];summaries=[]
    def trigger_index(branch):
        turn=branch['grade'].get('failure_turn')
        choices=[i for i,s in enumerate(branch['steps']) if turn is None or s['turn']==turn]
        if not choices:raise ValueError('Failure has no observable rollback state')
        errors=[i for i in choices if branch['steps'][i].get('parse_error') or any(
            str(r).startswith('Error during execution:') for r in branch['steps'][i].get('execution_results',[]))]
        return (errors or choices)[0]
    for row in rows:
        task,answer=row['task'],row['answer'];case=directory/task['id'];complete=case/'completed.json'
        if complete.exists():summary=json.loads(complete.read_text())
        else:
            rootfile=case/'root.json';root_source='new_train_rollout'
            canonical_root=scope/'roots'/(task['id']+'.json')
            if rootfile.exists():episode=json.loads(rootfile.read_text())
            elif canonical_root.exists():
                episode=json.loads(canonical_root.read_text());root_source='cached_train_root';write(rootfile,episode)
            elif a.smoke_cache and (a.smoke_cache/(task['id']+'.json')).exists():
                episode=json.loads((a.smoke_cache/(task['id']+'.json')).read_text());root_source='matching_train_smoke'
                episode['grade']=serializable_details(official_grade(task,answer,episode['decoded']))
                write(rootfile,episode)
            else:
                episode=serializable_details(run_episode(task,answer,policy));write(rootfile,episode)
            if not canonical_root.exists():write(canonical_root,episode)
            candidates_w=[];candidates_d=[];attempted=0;flipped=False
            if not episode['success']:
                # Scan the entire frozen cohort with one seed first. Passes 1/2
                # are separate globally gated jobs, only for still-failed tasks.
                for trial,trial_seed in [(a.reflection_pass,(17,100017,200017)[a.reflection_pass])]:
                    failed_episode=episode
                    for depth in (1,2):
                        attempted+=1;start=trigger_index(failed_episode);state=failed_episode['steps'][start]
                        observed=[{'action':visible_reply(s['text']),'tool_results':s.get('execution_results',[])}
                            for s in failed_episode['steps'][start:] if s['turn']==state['turn']]
                        prompt=[{'role':'system','content':'Reflect on a failed tool-use attempt. Give one concise corrective strategy '
                                 'using only supplied conversation and observed tool evidence. Do not invent hidden expected answers.'},
                            {'role':'user','content':json.dumps({'visible_state':state['messages'],'available_tools':state['tools'],
                                'observed_failed_continuation':observed,'failure_type':failed_episode['grade'].get('error_type')},ensure_ascii=False)}]
                        reflection=policy.generate(prompt,None,seed=trial_seed+depth,sample=True,temperature=.7)
                        write(case/f'reflection-{trial}-{depth}.json',reflection)
                        guidance=visible_reply(reflection['text'])
                        if not guidance:break
                        branch=serializable_details(run_episode(task,answer,policy,seed=trial_seed,
                            prefix_steps=failed_episode['steps'][:start],reflection=guidance))
                        file=case/f'branch-{trial}-{depth}.json';write(file,branch)
                        if branch['success']:
                            candidates_w,candidates_d=branch_candidates(branch,policy,source_split=role,
                                root_success=False,source_sha256=sha(file))
                            if parent_manifest:
                                for sample in candidates_w+candidates_d:sample['parent_artifact_sha256']=parent_manifest['checkpoint_sha256']
                            flipped=True;break
                        failed_episode=branch
                    if flipped:break
            write(case/'pool-candidates.json',{'wake':candidates_w,'dorm':candidates_d})
            summary={'task_id':task['id'],'root_success':episode['success'],'root_source':root_source,
                'strict_flip':flipped,'branches_attempted':attempted,'wake_candidates':len(candidates_w),
                'dorm_candidates':len(candidates_d),'source_split':role,'model_revision':gate['model_revision']}
            if parent_manifest:summary['parent_artifact_sha256']=parent_manifest['checkpoint_sha256']
            summary.update(reflection_pass=a.reflection_pass,reflection_seed=(17,100017,200017)[a.reflection_pass])
            write(complete,summary)
        write(scope/'status'/f'pass{a.reflection_pass}'/(task['id']+'.json'),summary)
        summaries.append(summary);pending.append(case);print(json.dumps(summary),flush=True)
        if len(pending)==5 or len(summaries)==len(rows):
            number=len(receipts);receipt=archive_chunk(directory,pending,directory/f'chunk-{number:03d}.tar.gz',chunks[number])
            receipts.append(receipt);pending=[]
            write(output/'collection-progress.json',{'tasks_completed':len(summaries),'total_tasks':len(rows),
                'root_successes':sum(r['root_success'] for r in summaries),'strict_flips':sum(r['strict_flip'] for r in summaries),
                'wake_candidates':sum(r['wake_candidates'] for r in summaries),'dorm_candidates':sum(r['dorm_candidates'] for r in summaries),
                'chunks':receipts,'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0})
    write(output/'collection-complete.json',{'passed':True,'tasks':len(rows),'shard':a.shard,
        'shards':a.shards,'round':a.round_id,'reflection_pass':a.reflection_pass,'chunks':receipts,'rows':summaries,'model_revision':gate['model_revision'],
        'source_role':role,'base_selection_sha256':sha(a.prerequisites),'split_sha256':gate['split_sha256'],
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,
        'parent_artifact_sha256':parent_manifest['checkpoint_sha256'] if parent_manifest else None})


if __name__=='__main__':main()
