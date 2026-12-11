"""All frozen final groups on dev, then the single released paired BFCL test."""
import argparse
import hashlib
import json
import os
import sys
import time
import io
import tarfile
from pathlib import Path


def visible_bytes(path,*,attempts=31,expected=None):
    """Jindo rename can succeed before the new name becomes readable."""
    for attempt in range(attempts):
        try:
            data=path.read_bytes()
            if data and (expected is None or data==expected):return data
            if attempt+1==attempts:raise ValueError('Jindo object did not become the expected nonempty bytes')
        except FileNotFoundError:
            if attempt+1==attempts:raise
        time.sleep(1)


def persist_case(path,result,writer):
    expected=(json.dumps(result,ensure_ascii=False)+'\n').encode()
    writer(path,result)
    observed=visible_bytes(path,expected=expected)
    if observed!=expected:raise ValueError('Persisted trajectory bytes differ from the generated case')
    return hashlib.sha256(observed).hexdigest()


def write_case(path,result):
    # Jindo can retain the .writing object without publishing a readable rename.
    # Shards own disjoint case names; close and verify the final object itself.
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(result,ensure_ascii=False)+'\n').encode())


def cached_case(path):
    # exists() may be a stale negative even when the final object is readable.
    try:
        data=path.read_bytes()
        return data if data else visible_bytes(path)
    except FileNotFoundError:
        if path.exists() or path.with_name(path.name+'.writing').exists():return visible_bytes(path)
        return None


def archive_cases(directory,files,target,capability,expected):
    from modern_collect_bfcl import verified_archive_upload
    work=Path('/dev/shm/trace-modern-benchmarks-20261210/archives')/Path(os.environ.get('HOSTNAME','worker')).name/str(os.getpid())
    work.mkdir(parents=True,exist_ok=True);temporary=work/target.name
    try:
        with tarfile.open(temporary,'w:gz')as archive:
            for file in files:
                data=visible_bytes(file)
                if hashlib.sha256(data).hexdigest()!=expected[file.name]:raise ValueError('Dev case changed before archive')
                entry=tarfile.TarInfo(str(file.relative_to(directory)));entry.size=len(data)
                archive.addfile(entry,io.BytesIO(data))
        return {**verified_archive_upload(temporary,capability),'cases':len(files),'archive_work_disk':'project_tmpfs'}
    finally:temporary.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--group',required=True);p.add_argument('--role',choices=['dev','test'],required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True)
    p.add_argument('--base-selection',type=Path)
    p.add_argument('--final-sha256')
    p.add_argument('--decision-focused-registry',type=Path)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(base/'vendor/bfcl-2026.3.23'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import sha,write
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.benchmark_final import validate_registry,validate_release
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.bfcl_env import run_episode,serializable_details
    root=base/'data/bfcl_v4_mt';gate_file=root/'base-selection.json'
    data_root=root
    if a.base_selection:
        if not a.base_selection.is_relative_to(base):raise ValueError('Base selection escaped project disk')
        gate_file=a.base_selection;root=gate_file.parent
    gate=json.loads(gate_file.read_text())
    df_root=base/'bfcl-thinking-action-focused-v1'
    if a.decision_focused_registry:
        if a.role!='dev'or a.decision_focused_registry!=df_root/'final-groups.json':raise PermissionError('DF authorizes only the existing dev cohort')
    final_file=a.decision_focused_registry or root/'final-groups.json';final=json.loads(final_file.read_text());final_sha=sha(final_file)
    if a.final_sha256 and final_sha!=a.final_sha256:raise ValueError('Final registry differs from the dispatched identity')
    if a.decision_focused_registry:
        from dormant_kv.benchmark_decision_focused import validate_df_registry
        groups=validate_df_registry(final,base_sha=sha(gate_file),split_sha=gate['split_sha256'],root=df_root)
    else:groups=validate_registry(final,benchmark='bfcl',base_sha=sha(gate_file),split_sha=gate['split_sha256'])
    if a.group not in groups:raise PermissionError('Group is not in the frozen final registry')
    if not gate.get('passed') or gate.get('history_protocol')!='history-clean-v1':raise PermissionError('Invalid model gate')
    manifest=Path(gate['split_manifest']) if gate.get('admission_amendment') else root/'bfcl_v4_mt_split.json'
    if sha(manifest)!=gate['split_sha256'] or final['split_sha256']!=gate['split_sha256']:
        raise ValueError('Frozen split changed')
    group=groups[a.group];artifact_sha=group['sha256']
    if not 0<=a.shard<a.shards:raise ValueError('Invalid shard')
    release=root/'test-release.json' if a.role=='test' else None
    if release:
        permission=json.loads(release.read_text())
        validate_release(permission,final,registry_sha=final_sha,split_sha=gate['split_sha256'])
    store=SealedTaskStore(data_root,manifest,source_manifest=data_root/'bfcl_v4_mt_split.json' if gate.get('admission_amendment') else None)
    categories={r['id']:r['category'] for r in json.loads(manifest.read_text())['roles'][a.role]}
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
    import torch
    from safetensors.torch import load_file
    from trace_base.kv_prefix import FrozenKVPrefix
    from trace_base.lora import FrozenLoRA
    torch.set_num_threads(2)
    required_free=float(os.environ.get('MODERN_REQUIRED_INFERENCE_FREE_GIB','0'))
    if required_free and torch.cuda.mem_get_info()[0]<required_free*1024**3:
        raise RuntimeError('Allocated GPU does not have the required actually free inference memory')
    policy=LocalBenchmarkPolicy(gate['model'],thinking=gate['thinking'])
    if gate.get('admission_amendment'):
        generate=policy.generate
        def fixed_cap(*args,**kwargs):
            kwargs.setdefault('max_new_tokens',gate['step_token_cap']);return generate(*args,**kwargs)
        policy.generate=fixed_cap
    if group['kind']=='bare':
        if a.group!='Bare' or artifact_sha!=sha(gate_file):raise ValueError('Bare artifact must be the frozen base gate')
    else:
        file=Path(group['path'])
        if not file.is_relative_to(base) or sha(file)!=artifact_sha:raise ValueError('Final artifact changed or escaped project disk')
        if group['kind']=='playbook':
            if a.group!='Text Playbook':raise ValueError('Playbook group mismatch')
            policy.playbook=file.read_text()
        else:
            if file.name!='final.safetensors' or group.get('final_checkpoint_only') is not True:
                raise ValueError('Only the predeclared final training checkpoint is eligible')
            state=load_file(file)
            if group['kind']=='kv':adapter=FrozenKVPrefix(policy.model,slots=32,seed=17);policy.prefix=adapter
            elif group['kind']=='lora':adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17)
            else:raise ValueError('Unknown frozen carrier')
            params=adapter.adapter_state()
            if state.keys()!=params.keys():raise ValueError('Carrier parameter mismatch')
            with torch.no_grad():
                for key,value in params.items():
                    if value.shape!=state[key].shape:raise ValueError('Final carrier shape mismatch')
                    value.copy_(state[key])
    policy.model.eval().requires_grad_(False)
    rows=store.load(a.role,release=release)[a.shard::a.shards]
    if not rows:raise ValueError('Empty final-evaluation shard')
    # One immutable location per role/group/task permits infrastructure resume
    # without resampling any completed final-test trajectory.
    group_id=hashlib.sha256((a.group+':'+artifact_sha).encode()).hexdigest()
    directory=(df_root/'results'if a.decision_focused_registry else base/'results/bfcl_final')/final_sha/a.role/group_id
    directory.mkdir(parents=True,exist_ok=True);out=Path(os.environ['TRACE_JOB_OUTPUT'])
    case_directory=directory/f'cases-shard{a.shard:02d}-of-{a.shards:02d}'
    case_directory.mkdir(parents=True,exist_ok=True)
    capabilities=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);results=[];pending=[];receipts=[];case_hashes={}
    for index,row in enumerate(rows):
        identifier=row['task']['id'];file=case_directory/(identifier+'.json');cached=False
        legacy=directory/(identifier+'.json')
        data=cached_case(file)
        if data is None:
            data=cached_case(legacy)
            if data is not None:file=legacy
        if data is not None:
            result=json.loads(data);case_hashes[file.name]=hashlib.sha256(data).hexdigest();cached=True
        else:
            original=base/'results/bfcl_dev_bare'/sha(gate_file)[:16]/f'shard{(list(categories).index(identifier)%2):02d}-of-02'/(identifier+'.json')
            if a.role=='dev' and a.group=='Bare' and original.exists():
                result=json.loads(original.read_text())
                if result['model_revision']!=gate['model_revision'] or result['split_sha256']!=gate['split_sha256']:
                    raise ValueError('Original Bare development cache identity mismatch')
                cached=True
            else:result=serializable_details(run_episode(row['task'],row['answer'],policy,seed=17))
            result.update(group=a.group,role=a.role,artifact_sha256=artifact_sha,final_manifest_sha256=final_sha,
                model_revision=gate['model_revision'],split_sha256=gate['split_sha256'])
            case_hashes[file.name]=persist_case(file,result,write_case)
        if (result['artifact_sha256']!=artifact_sha or result['final_manifest_sha256']!=final_sha
                or result['group']!=a.group or result['role']!=a.role):raise ValueError('Final trajectory cache identity mismatch')
        actual=[sum(len(calls) for calls in turn) for turn in result['decoded']]
        reference=[len(calls) for calls in row['answer']['ground_truth']]
        final_by_turn={s['turn']:s for s in result['steps']}
        counts={'calls_above_reference':sum(max(0,n-r) for n,r in zip(actual,reference)),
            'unreached_user_turns':max(0,len(reference)-len(actual)),
            'failed_turns_ending_without_enough_reference_calls':sum(
                not result['success'] and actual[i]<reference[i] and not step['calls']
                for i,step in final_by_turn.items())}
        result_row={k:result[k] for k in ['task_id','success','tool_call_attempts','legal_tool_calls','forced_quit']}
        result_row.update(category=categories[identifier],trajectory_sha256=case_hashes[file.name],
            task_identity_sha256=hashlib.sha256(json.dumps(row['task'],sort_keys=True,ensure_ascii=False).encode()).hexdigest(),**counts)
        results.append(result_row);pending.append(file)
        print(json.dumps({'group':a.group,'role':a.role,'completed':index+1,'total':len(rows),'success':result['success'],'cached':cached}),flush=True)
        if len(pending)==5 or index+1==len(rows):
            number=len(receipts);bundle=directory/f'shard{a.shard:02d}-chunk-{number:03d}.tar.gz'
            receipts.append(archive_cases(directory,pending,bundle,capabilities[number],case_hashes));pending=[]
    report={'passed':True,'group':a.group,'role':a.role,'shard':a.shard,'shards':a.shards,
        'tasks':len(results),'successes':sum(r['success'] for r in results),'rows':results,'chunks':receipts,
        'artifact_sha256':artifact_sha,'final_manifest_sha256':final_sha,'split_sha256':gate['split_sha256'],
        'model_revision':gate['model_revision'],'thinking':gate['thinking'],
        'paid_API_requests':0,'hardware':torch.cuda.get_device_name(0),
        'behavior_definition':'Counts relative to official reference call counts; not semantic claims of unnecessary action.'}
    summaries=directory/'summaries';summaries.mkdir(exist_ok=True)
    persist_case(summaries/f'shard{a.shard:02d}-of-{a.shards:02d}.json',report,write_case)
    write(out/'eval-complete.json',report)


if __name__=='__main__':main()
