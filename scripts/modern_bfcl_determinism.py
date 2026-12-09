"""Two full real-model runs on the first 20 frozen train_r1 identities."""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--code-root',required=True)
    p.add_argument('--thinking',action='store_true');p.add_argument('--run-tag',default='history-clean-v1');a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
    sys.path[:0]=[str(Path(a.code_root)/'src'),str(base/'vendor/bfcl-2026.3.23')]
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.bfcl_env import run_episode,serializable_details
    import torch
    torch.set_num_threads(2)
    root=base/'data/bfcl_v4_mt';manifest=root/'bfcl_v4_mt_split.json'
    rows=SealedTaskStore(root,manifest).load('train_r1')[:20]
    policy=LocalBenchmarkPolicy(a.model,thinking=a.thinking)
    artifacts=base/'results/bfcl_step0_determinism'/Path(a.model).name/a.run_tag
    paired={};detail=[]
    for repeat in range(2):
        for row in rows:
            identity=row['task']['id'];file=artifacts/f'repeat{repeat}'/(identity+'.json')
            if file.exists():result=json.loads(file.read_text())
            else:
                result=serializable_details(run_episode(row['task'],row['answer'],policy,seed=17))
                file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(result,ensure_ascii=False)+'\n')
            paired.setdefault(identity,[]).append(result)
            print(json.dumps({'repeat':repeat,'task_id':identity,'success':result['success']}),flush=True)
    for identity,results in paired.items():
        detail.append({'task_id':identity,'success_pair':[r['success'] for r in results],
                       'grade_identical':results[0]['success']==results[1]['success'],
                       'token_sequences_identical':([s['token_ids'] for s in results[0]['steps']]
                                                   ==[s['token_ids'] for s in results[1]['steps']])})
    bundle=artifacts.parent/(artifacts.name+'-determinism.tar.gz')
    with tarfile.open(bundle,'w:gz') as archive:archive.add(artifacts,arcname='rollouts')
    upload=json.loads(os.environ['MODERN_ROLLOUT_ARCHIVE']);sha=hashlib.sha256(bundle.read_bytes()).hexdigest()
    with bundle.open('rb') as stream:
        req=urllib.request.Request(upload['put'],data=stream,method='PUT',headers={
            'Content-Type':'application/octet-stream','Content-Length':str(bundle.stat().st_size)})
        with urllib.request.urlopen(req,timeout=120) as response:assert response.status==200
    h=hashlib.sha256()
    with urllib.request.urlopen(upload['get'],timeout=120) as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    assert h.hexdigest()==sha
    report={'passed':all(d['grade_identical'] for d in detail),'run_tag':a.run_tag,'tasks':20,'repeats':2,
        'real_model_rollouts':40,'grading_flips':sum(not d['grade_identical'] for d in detail),
        'all_token_sequences_identical':all(d['token_sequences_identical'] for d in detail),'rows':detail,
        'test_tasks_read':0,'dev_tasks_read':0,'rollout_archive_sha256':sha,'full_oss_readback_verified':True}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'determinism.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError('Actual rollout determinism gate failed')


if __name__=='__main__':main()
