"""Frozen Bare dev baseline; raw trajectories remain on Jindo/OSS."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--prerequisites',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True);p.add_argument('--shard',type=int,required=True)
    p.add_argument('--shards',type=int,required=True);a=p.parse_args()
    gate=json.loads(a.prerequisites.read_text());check=gate.get('actual_rollout_determinism',{})
    if (gate.get('passed') is not True or gate.get('history_protocol')!='history-clean-v1'
            or check.get('passed') is not True or check.get('run_tag')!='history-clean-v1'
            or check.get('grading_flips')!=0 or check.get('real_model_rollouts')!=40):
        raise PermissionError('A full valid Step 0 gate is required before dev access')
    if not 0<=a.shard<a.shards:raise ValueError('Invalid shard')
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
    sys.path[:0]=[str(a.code_root/'src'),str(base/'vendor/bfcl-2026.3.23'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.bfcl_env import run_episode,serializable_details
    from modern_collect_bfcl import sha,write,archive_chunk
    import torch
    torch.set_num_threads(2)
    root=base/'data/bfcl_v4_mt';manifest=root/'bfcl_v4_mt_split.json'
    if sha(manifest)!=gate['split_sha256']:raise ValueError('Frozen split changed')
    data=json.loads(manifest.read_text());categories={x['id']:x['category'] for x in data['roles']['dev']}
    rows=SealedTaskStore(root,manifest).load('dev')[a.shard::a.shards]
    if not rows:raise ValueError('Empty dev shard')
    policy=LocalBenchmarkPolicy(gate['model'],thinking=gate['thinking'])
    directory=base/'results/bfcl_dev_bare'/sha(a.prerequisites)[:16]/f'shard{a.shard:02d}-of-{a.shards:02d}'
    directory.mkdir(parents=True,exist_ok=True);out=Path(os.environ['TRACE_JOB_OUTPUT'])
    chunks=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);receipts=[];pending=[];results=[]
    for row in rows:
        identifier=row['task']['id'];file=directory/(identifier+'.json')
        if file.exists():result=json.loads(file.read_text())
        else:
            result=serializable_details(run_episode(row['task'],row['answer'],policy,seed=17))
            result.update(group='Bare',role='dev',model_revision=gate['model_revision'],
                split_sha256=gate['split_sha256'],history_protocol='history-clean-v1')
            write(file,result)
        results.append({k:result[k] for k in ['task_id','success','tool_call_attempts','legal_tool_calls','forced_quit']})
        results[-1].update(category=categories[identifier],trajectory_sha256=sha(file))
        pending.append(file);print(json.dumps({'group':'Bare','role':'dev','task_id':identifier,'success':result['success']}),flush=True)
        if len(pending)==5 or len(results)==len(rows):
            number=len(receipts);receipts.append(archive_chunk(directory,pending,directory/f'chunk-{number:03d}.tar.gz',chunks[number]));pending=[]
            write(out/'eval-progress.json',{'group':'Bare','role':'dev','completed':len(results),'total':len(rows),
                'successes':sum(r['success'] for r in results),'chunks':receipts,'test_tasks_read':0})
    write(out/'eval-complete.json',{'passed':True,'group':'Bare','role':'dev','shard':a.shard,'shards':a.shards,
        'tasks':len(results),'successes':sum(r['success'] for r in results),'rows':results,'chunks':receipts,
        'model_revision':gate['model_revision'],'split_sha256':gate['split_sha256'],
        'test_tasks_read':0,'paid_API_requests':0,'hardware':torch.cuda.get_device_name(0)})


if __name__=='__main__':main()
