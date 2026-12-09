"""Train-only official determinism and real-model sweet-spot gate."""
import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--thinking',action='store_true');p.add_argument('--run-tag',default='history-clean-v1');a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl')
    os.environ['TZ']='UTC';__import__('time').tzset()
    sys.path[:0]=[str(a.code_root/'src'),str(base/'vendor/bfcl-2026.3.23')]
    from dormant_kv.benchmark_data import SealedTaskStore
    from dormant_kv.bfcl_env import official_grade,run_episode,serializable_details
    root=base/'data/bfcl_v4_mt';manifest=json.loads((root/'bfcl_v4_mt_split.json').read_text())
    rows=SealedTaskStore(root,root/'bfcl_v4_mt_split.json').load('train_r1')
    by_id={r['task']['id']:r for r in rows}
    out=Path(os.environ['TRACE_JOB_OUTPUT'])
    # Exercise the official checker against known valid train trajectories only.
    determinism=[]
    for item in manifest['roles']['train_r1'][:20]:
        row=by_id[item['id']];oracle=[[calls] if calls else [] for calls in row['answer']['ground_truth']]
        results=[official_grade(row['task'],row['answer'],oracle) for _ in range(2)]
        if results[0]!=results[1] or not results[0]['valid']:raise AssertionError(('Official train checker determinism',item['id'],results))
        determinism.append({'task_id':item['id'],'grading_identical':True,'oracle_passed':True})
    (out/'checker-sanity.json').write_text(json.dumps({'passed':True,'tasks':20,'repeats':2,
        'checker_only':True,'model_rollout_determinism_pending':True,'rows':determinism})+'\n')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from dormant_kv.generation import generate_with_cache
    torch.set_num_threads(2)
    class Policy:
        def __init__(self):
            self.model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,
                attn_implementation='sdpa',local_files_only=True).to('cuda').eval().requires_grad_(False)
            self.tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
        def generate(self,messages,tools,seed):
            inputs=self.tokenizer.apply_chat_template(messages,tools=tools,tokenize=True,
                enable_thinking=a.thinking,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
            config=({'do_sample':True,'temperature':.6,'top_p':.95,'top_k':20,'max_new_tokens':1536}
                    if a.thinking else {'do_sample':False,'max_new_tokens':256})
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed);output=generate_with_cache(self.model,**inputs,**config)
            tokens=output[0,inputs.input_ids.shape[1]:].tolist()
            text=self.tokenizer.decode(tokens,skip_special_tokens=False)
            return {'text':text,'thinking':a.thinking,'think_closed':not a.thinking or '</think>' in text,'token_ids':tokens,
                    'prompt_token_ids':inputs.input_ids[0].tolist(),'truncated':len(tokens)==config['max_new_tokens']}
    policy=Policy();results=[]
    # Keep large trajectories on Jindo; only summaries are returned to the Mac.
    artifacts=base/'results/bfcl_step0'/Path(a.model).name/a.run_tag/('think' if a.thinking else 'no-think')
    artifacts.mkdir(parents=True,exist_ok=True)
    for category in manifest['strata']:
        selected=[x for x in manifest['roles']['train_r1'] if x['category']==category][:5]
        for item in selected:
            row=by_id[item['id']];file=artifacts/(item['id']+'.json')
            if file.exists():
                result=json.loads(file.read_text())
                assert result['task_id']==item['id']
            else:
                result=serializable_details(run_episode(row['task'],row['answer'],policy))
                file.write_text(json.dumps(result,ensure_ascii=False)+'\n')
            summary={k:result[k] for k in ['task_id','success','tool_call_attempts','legal_tool_calls','forced_quit']}
            summary.update(category=category,trajectory_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            results.append(summary);print(json.dumps(summary),flush=True)
            (out/'progress.json').write_text(json.dumps(results)+'\n')
    attempts=sum(r['tool_call_attempts'] for r in results);legal=sum(r['legal_tool_calls'] for r in results)
    upload=json.loads(os.environ['MODERN_ROLLOUT_ARCHIVE'])
    bundle=artifacts.parent/(artifacts.name+'-rollouts.tar.gz')
    with tarfile.open(bundle,'w:gz') as archive:archive.add(artifacts,arcname='rollouts')
    sha=hashlib.sha256(bundle.read_bytes()).hexdigest()
    with bundle.open('rb') as stream:
        req=urllib.request.Request(upload['put'],data=stream,method='PUT',headers={
            'Content-Type':'application/octet-stream','Content-Length':str(bundle.stat().st_size)})
        with urllib.request.urlopen(req,timeout=120) as response:assert response.status==200
    h=hashlib.sha256()
    with urllib.request.urlopen(upload['get'],timeout=120) as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    assert h.hexdigest()==sha
    report={'passed':True,'run_tag':a.run_tag,'model':a.model,'thinking':a.thinking,'tasks':len(results),
            'successes':sum(r['success'] for r in results),'success_rate':sum(r['success'] for r in results)/len(results),
            'tool_parse_rate':legal/attempts if attempts else 0,'rows':results,'remote_trajectory_directory':str(artifacts),
            'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0,
            'rollout_archive_object':upload['object'],'rollout_archive_sha256':sha,
            'full_oss_readback_verified':True,'model_rollout_determinism_pending':True}
    (out/'smoke-summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
