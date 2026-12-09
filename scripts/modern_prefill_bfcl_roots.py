"""Use finished dev workers to precompute future R1 roots, without extra reflection."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--prerequisites',type=Path,required=True);p.add_argument('--shard',type=int,required=True)
    p.add_argument('--shards',type=int,default=2);p.add_argument('--min-index',type=int,default=200)
    a=p.parse_args();base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    sys.path[:0]=[str(a.code_root/'src'),str(base/'vendor/bfcl-2026.3.23'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import write,sha,archive_chunk
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.bfcl_env import run_episode,serializable_details
    gate=json.loads(a.prerequisites.read_text());proof=gate.get('actual_rollout_determinism',{})
    if (gate.get('history_protocol')!='history-clean-v1' or not gate.get('passed')
            or proof.get('run_tag')!='history-clean-v1' or proof.get('real_model_rollouts')!=40 or proof.get('grading_flips')!=0):
        raise PermissionError('Valid frozen Step 0 required before R1 root prefill')
    if not 0<=a.shard<a.shards or a.min_index<0:raise ValueError('Invalid prefill partition')
    root=base/'data/bfcl_v4_mt';manifest=root/'bfcl_v4_mt_split.json'
    if sha(manifest)!=gate['split_sha256']:raise ValueError('Frozen split changed')
    rows=SealedTaskStore(root,manifest).load('train_r1')[a.min_index:][a.shard::a.shards][::-1]
    scope=base/'results/bfcl_r1'/gate['model_revision']/sha(a.prerequisites)[:16]
    directory=scope/'root-prefill'/f'shard{a.shard:02d}-of-{a.shards:02d}';directory.mkdir(parents=True,exist_ok=True)
    canonical=scope/'roots';canonical.mkdir(exist_ok=True)
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
    import torch
    torch.set_num_threads(2);policy=LocalBenchmarkPolicy(gate['model'],thinking=gate['thinking'])
    capabilities=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);chunks=[];pending=[];count=0;reused=0
    for index,row in enumerate(rows):
        identifier=row['task']['id'];target=canonical/(identifier+'.json');own=directory/(identifier+'.json')
        if target.exists():reused+=1
        else:
            result=serializable_details(run_episode(row['task'],row['answer'],policy,seed=17))
            write(own,result)
            if target.exists():
                if json.loads(target.read_text())!=result:raise ValueError('Concurrent deterministic roots differ')
                reused+=1
            else:
                # A unique temporary name and atomic rename prevent either
                # worker from seeing a partial canonical root. The ordinary
                # collector also checks existence before publishing its root.
                temporary=canonical/(identifier+'.'+os.environ.get('HOSTNAME','worker')+'.prefilling')
                temporary.write_bytes(own.read_bytes());temporary.replace(target);count+=1
            pending.append(own)
        print(json.dumps({'R1_root_prefill_completed':index+1,'total':len(rows),'new_roots':count,'already_cached':reused}),flush=True)
        if pending and (len(pending)==5 or index+1==len(rows)):
            chunks.append(archive_chunk(directory,pending,directory/f'chunk-{len(chunks):03d}.tar.gz',capabilities[len(chunks)]));pending=[]
    if pending:chunks.append(archive_chunk(directory,pending,directory/f'chunk-{len(chunks):03d}.tar.gz',capabilities[len(chunks)]))
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'root-prefill-complete.json',{'passed':True,'tasks':len(rows),
        'new_roots':count,'already_cached':reused,'chunks':chunks,'reflection_calls':0,
        'test_tasks_read':0,'dev_tasks_read':0,'source_split':'train_r1','base_selection_sha256':sha(a.prerequisites)})


if __name__=='__main__':main()
