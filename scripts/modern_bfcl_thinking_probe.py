"""Independent main-four Thinking probe; old no-think assets are never modified."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

MODELS={'8B':('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/models/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218'),
        '14B':('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/B','40c069824f4251a91eefaf281ebe4c544efd3e18')}


def carrier_check(policy):
    import torch
    from dormant_kv.residual_kv import ResidualKVPrefix,neutral_prompt_ids
    from dormant_kv.generation import prepare_generation_inputs,generate_with_cache
    from dormant_kv.online_distill import PrefixLogits,completion_forward_kl
    model=policy.model;layers=model.model.layers
    query=policy.encode([{'role':'user','content':'Use the available evidence to choose the next valid tool action.'}])
    neutral=torch.tensor([neutral_prompt_ids(policy.tokenizer,32,domain='bfcl',model_type=model.config.model_type)],device='cuda')
    with torch.inference_mode():cache=model.model(input_ids=neutral,use_cache=True).past_key_values
    adapter=ResidualKVPrefix(model,neutral)
    try:
        with torch.inference_mode():
            native=model(input_ids=query.input_ids,attention_mask=torch.cat([query.attention_mask.new_ones((1,32)),query.attention_mask],dim=-1),
                position_ids=torch.arange(32,32+query.input_ids.shape[-1],device='cuda')[None],past_key_values=cache,use_cache=False).logits
            actual=adapter(query.input_ids,query.attention_mask);error=float((native-actual).abs().max())
            if error!=0:raise AssertionError('Zero residual native segmented logits differ')
            prepared=prepare_generation_inputs(query.input_ids,query.attention_mask,prefix=adapter)
            tokens=generate_with_cache(model,**prepared,max_new_tokens=6,do_sample=False,eos_token_id=None,forced_eos_token_id=None)[0,query.input_ids.shape[-1]:]
            if len(tokens)!=6:raise AssertionError('Expected exactly six parity tokens')
            scored=[]
            for i in range(6):
                ids=torch.cat([query.input_ids[0],tokens[:i]])[None]
                scored.append(int(adapter(ids,torch.ones_like(ids))[0,-1].argmax()))
            if tokens.tolist()!=scored:raise AssertionError('Thinking-prefix six-token full scoring differs')
            loss=completion_forward_kl(PrefixLogits(adapter),model,query.input_ids[0],torch.cat([neutral[0],query.input_ids[0]]),tokens,skip_tokens=0)
            if not torch.isfinite(loss):raise AssertionError('Full six-token KL is not finite')
        return {'passed':True,'thinking_template':True,'slots':32,'skip_tokens':0,'all_six_positions_scored':True,
            'max_native_segmented_logit_error':error,'six_tokens':tokens.tolist(),'six_token_full_prefix_alignment':True,
            'full_sequence_forward_KL':float(loss),'parity_decode':'greedy only for equivalence; task rollouts use 0.6/0.95/20',
            'hardware':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':__import__('transformers').__version__}
    finally:
        model.model.layers=layers;policy.prefix=None;del adapter;torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);p.add_argument('--model-size',choices=MODELS,required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=3);a=p.parse_args()
    if not 0<=a.shard<a.shards:raise ValueError('Invalid shard')
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210');sys.path[:0]=[str(a.code_root/'src'),str(base/'vendor/bfcl-2026.3.23'),str(Path(__file__).resolve().parent)]
    os.environ['BFCL_PROJECT_ROOT']=str(base/'runtime/bfcl');os.environ['TZ']='UTC';__import__('time').tzset()
    from dormant_kv.benchmark_data import canonical,freeze_manifest,SealedTaskStore
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.benchmark_pools import branch_candidates
    from dormant_kv.bfcl_env import run_episode,visible_reply,serializable_details
    from modern_collect_bfcl import write,sha,archive_chunk
    import torch
    torch.set_num_threads(2);definition=json.loads(os.environ['MODERN_BFCL_THINKING_PROBE'])
    source=base/'data/bfcl_v4_mt/bfcl_v4_mt_split.json'
    if sha(source)!=definition['cohort']['source_split_sha256']:raise ValueError('Original split changed')
    cohort=definition['cohort']['tasks'];allowed={r['id'] for r in definition['split']['roles']['train_r1']}
    if len(cohort)!=40 or len({r['id'] for r in cohort})!=40 or any(r['id'] not in allowed or r['category']=='Composite' for r in cohort):raise ValueError('Probe must contain forty authorized main-four R1 tasks')
    if any(sum(r['category']==c for r in cohort)!=10 for c in definition['split']['strata']):raise ValueError('Probe is not balanced 10/category')
    model,revision=MODELS[a.model_size];scope=base/'probes/bfcl-main4-thinking-v1'/revision/f'shard{a.shard:02d}-of-{a.shards:02d}';scope.mkdir(parents=True,exist_ok=True)
    freeze_manifest(scope/'main4-split.json',definition['split']);freeze_manifest(scope/'probe-cohort.json',definition['cohort'])
    class Policy(LocalBenchmarkPolicy):
        def generate(self,*args,**kwargs):
            kwargs['max_new_tokens']=min(kwargs.get('max_new_tokens') or 1024,1024)
            return super().generate(*args,**kwargs)
    policy=Policy(model,thinking=True);preflight=carrier_check(policy);out=Path(os.environ['TRACE_JOB_OUTPUT']);write(out/'thinking-carrier-check.json',preflight)
    rows={r['task']['id']:r for r in SealedTaskStore(source.parent,source).load('train_r1')}
    selected=cohort[a.shard::a.shards];chunks=json.loads(os.environ['MODERN_COLLECTION_CHUNKS']);pending=[];receipts=[];summaries=[];start=time.time()
    def trigger(episode):
        turn=episode['grade'].get('failure_turn');choices=[i for i,s in enumerate(episode['steps']) if turn is None or s['turn']==turn]
        if not choices:raise ValueError('Failure has no observed decision state')
        errors=[i for i in choices if episode['steps'][i].get('parse_error') or not episode['steps'][i].get('think_closed',True)]
        return (errors or choices)[0]
    for item in selected:
        row=rows[item['id']];case=scope/item['id'];case.mkdir(exist_ok=True);done=case/'completed.json'
        if done.exists():summary=json.loads(done.read_text())
        else:
            rootfile=case/'root.json'
            root=json.loads(rootfile.read_text()) if rootfile.exists() else serializable_details(run_episode(row['task'],row['answer'],policy,seed=17))
            if not rootfile.exists():write(rootfile,root)
            current=root;wake=[];dorm=[];attempts=0;flipped=False
            if not root['success']:
                for depth in (1,2):
                    index=trigger(current);state=current['steps'][index];attempts+=1
                    observed=[{'action':visible_reply(s['text']) if s.get('think_closed',True) else '',
                        'tool_results':s.get('execution_results',[])} for s in current['steps'][index:] if s['turn']==state['turn']]
                    reflection=policy.generate([{'role':'system','content':'Reflect on this failed tool-use attempt. Give one concise corrective strategy using only conversation and observed tool evidence. Do not invent hidden expected answers.'},
                        {'role':'user','content':json.dumps({'visible_state':state['messages'],'available_tools':state['tools'],'observed_failed_continuation':observed,'failure_type':current['grade'].get('error_type')},ensure_ascii=False)}],seed=17+depth,sample=True,temperature=.7)
                    write(case/f'reflection-{depth}.json',reflection)
                    guidance=visible_reply(reflection['text']) if reflection['think_closed'] else ''
                    if not guidance:break
                    branch=serializable_details(run_episode(row['task'],row['answer'],policy,seed=17,prefix_steps=current['steps'][:index],reflection=guidance))
                    file=case/f'branch-{depth}.json';write(file,branch)
                    if branch['success']:
                        wake,dorm=branch_candidates(branch,policy,source_split='train_r1',root_success=False,source_sha256=sha(file));flipped=True;break
                    current=branch
            write(case/'pool-candidates.json',{'wake':wake,'dorm':dorm})
            summary={'task_id':item['id'],'category':item['category'],'root_success':root['success'],'strict_flip':flipped,
                'branches_attempted':attempts,'wake_candidates':len(wake),'dorm_candidates':len(dorm),'root_tool_attempts':root['tool_call_attempts'],
                'root_legal_tools':root['legal_tool_calls'],'forced_quit':root['forced_quit'],'source_role':'train_r1','model_revision':revision,'thinking':True,'step_token_cap':1024}
            write(done,summary)
        summaries.append(summary);pending.append(case);print(json.dumps(summary),flush=True)
        if len(pending)==5 or len(summaries)==len(selected):
            number=len(receipts);receipts.append(archive_chunk(scope,pending,scope/f'chunk-{number:02d}.tar.gz',chunks[number]));pending=[]
            write(out/'probe-progress.json',{'tasks_completed':len(summaries),'total_tasks':len(selected),'rows':summaries,'chunks':receipts})
    report={'passed':True,'model_size':a.model_size,'model_revision':revision,'thinking':True,'step_token_cap':1024,
        'task_decode':{'temperature':.6,'top_p':.95,'top_k':20},'shard':a.shard,'shards':a.shards,'tasks':len(selected),
        'rows':summaries,'chunks':receipts,'carrier_check':preflight,'elapsed_seconds':time.time()-start,'wall_time_target_seconds':900,
        'all_required_cases_completed':True,'dev_tasks_read':0,'test_tasks_read':0,'Composite_tasks_evaluated':0,'paid_API_requests':0,
        'cohort_sha256':hashlib.sha256(canonical(definition['cohort'])).hexdigest()}
    write(out/'thinking-probe-complete.json',report)


if __name__=='__main__':main()
