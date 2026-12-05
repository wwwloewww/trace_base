"""W2 matched-exposure online KL and offline SFT; frozen bare teacher only."""
import argparse
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path
import time
import urllib.request
import torch
from torch import distributed as dist
from safetensors.torch import save_file
from trace_base.lora import FrozenLoRA
from .residual_kv import ResidualKVPrefix
from .online_distill import PrefixLogits,completion_forward_kl
from .webshop_env import TaskGate,action_type
from .webshop_training import TrainingPolicy,neutral_ids,schedule,draw_seed,learning_rate_ratio,load_pools,offline_target,completion_sft,generation_valid,NEUTRAL_PROMPT

def append(path,record):
    with path.open('a') as f:f.write(json.dumps(record)+'\n')

def publish_progress(repo,output,record):
    transfer=json.loads((repo/'private-transfer.json').read_text())
    if not transfer.get('progress_put'):return
    try:
        request=urllib.request.Request(transfer['progress_put'],data=json.dumps(record).encode(),
            method='PUT',headers={'Content-Type':'application/json'})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request,timeout=15) as response:assert response.status==200
    except Exception as error:append(output/'progress-upload-errors.jsonl',{'step':record['step'],'error':str(error)})

def train(a,spec,rank,world):
    start=time.monotonic();torch.manual_seed(17)
    gate=TaskGate(a.repo_dir/'manifests/webshop_stage1.json');pools=load_pools(a.repo_dir,gate)
    anchored=spec['anchored'];offline=spec['objective']=='offline-sft';kv=spec['carrier']=='kv'
    assert world==(8 if anchored else 4) and (not offline or anchored and not kv)
    if rank==0:a.output.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    policy=TrainingPolicy(a.model_dir);teacher=None if offline else copy.deepcopy(policy.model).requires_grad_(False).eval()
    initialization={}
    if kv:
        from torch.nn.attention import sdpa_kernel,SDPBackend
        ids=neutral_ids(policy.tokenizer)
        # Use the same ROCm attention implementation for neutral prefill,
        # equivalence validation, training and generation.
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            student=ResidualKVPrefix(policy.model,torch.tensor([ids],device='cuda'))
        policy.prefix=student;student_model=PrefixLogits(student)
        assert all(p.dtype==torch.float32 and not torch.count_nonzero(p) for p in student.adapter_state().values())
        probe=policy.encode('Choose one WebShop action.',False).input_ids
        with torch.no_grad(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            actual=student_model(input_ids=probe,use_cache=False,logits_to_keep=1).logits
            inline=teacher(input_ids=torch.cat((torch.tensor([ids],device='cuda'),probe),dim=1),use_cache=False,logits_to_keep=1).logits
            difference=(actual-inline).abs().max().item()
            native_cache=teacher.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=True).past_key_values
            for layer,item in enumerate(native_cache.layers):
                assert torch.equal(student.initial_keys[layer],item.keys[0])
                assert torch.equal(student.initial_values[layer],item.values[0])
            cached=teacher(input_ids=probe,past_key_values=native_cache,use_cache=True,logits_to_keep=1).logits
            cache_difference=(actual-cached).abs().max().item()
            print(json.dumps({'rank':rank,'step0_neutral_max_abs':difference,
                'step0_neutral_mean_abs':(actual-inline).abs().mean().item(),
                'step0_neutral_top1_match':bool(actual.argmax(-1).eq(inline.argmax(-1)).all()),
                'native_cached_max_abs':cache_difference}),flush=True)
            # BF16 split prefill differs numerically from one-shot full prefill.
            # Test the adapter against the native neutral cache at the same
            # segmentation, in addition to the FP32 inline-equivalence unit test.
            assert torch.allclose(actual,cached,atol=1e-4,rtol=1e-4),'Neutral cache position/forward mismatch'
        initialization={'neutral_prompt':NEUTRAL_PROMPT,'neutral_token_ids':ids,'neutral_token_count':32,
            'zero_residual_initialization':True,'neutral_inline_max_abs':difference,
            'neutral_native_cache_max_abs':cache_difference,'neutral_native_cache_exact':True,
            'step0_forward_equivalence_passed':True,'equivalence_reference':'native split neutral-cache prefill'}
    else:
        student=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17);student_model=student.backbone
    student.enable_gradient_checkpointing()
    parameters=list(student.adapter_state().values());count=sum(p.numel() for p in parameters)
    assert count==(2359296 if kv else 43646976)
    assert all(p.requires_grad for p in parameters)
    if teacher is not None:assert all(not p.requires_grad for p in teacher.parameters())
    config={**spec,**initialization,'updates':47,'warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,
        'seed':17,'seed_stride':8,'skip_tokens':0,'mode':'no-think','world_size':world,'ema_alpha':0.,
        'teacher':'none_offline_labels' if offline else 'frozen_bare','trainable_parameters':count,
        'wake_exposures':188,'dorm_exposures':188 if anchored else 0,'checkpoint_steps':[24,47],
        'sampling':None if offline else {'temperature':1.,'top_p':1.,'top_k':0,'max_new_tokens':1024},
        'loss_normalization':'equal per-example completion means; balanced batch mean',
        'loaded_torch':torch.__version__,'loaded_transformers':__import__('transformers').__version__}
    if rank==0:(a.output/'training.json').write_text(json.dumps(config,indent=2)+'\n')
    optimizer=torch.optim.AdamW(parameters,lr=spec['learning_rate'],weight_decay=0.)
    from torch.nn.attention import sdpa_kernel,SDPBackend
    for step,(wake,dorm) in enumerate(schedule(),1):
        if a.limit and step>a.limit:break
        dorm_rank=anchored and rank>=4;kind='dorm' if dorm_rank else 'wake'
        index=dorm[rank-4] if dorm_rank else wake[rank];row=pools[kind][index];seed=draw_seed(step,rank)
        optimizer.zero_grad(set_to_none=True)
        if offline:
            action=row['corrected_action'] if kind=='wake' else row['action']
            ids=offline_target(policy.tokenizer,action);sample={'token_ids':ids,'text':f'<action>{action}</action>',
                'visible_empty':False,'truncated':False};valid=True
        else:
            sample=policy.generate(row['student_prompt'],False,seed,training_sample=True)
            action,valid=generation_valid(sample['text'],row)
        completion=torch.tensor(sample['token_ids'],device='cuda',dtype=torch.long)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            prompt=policy.encode(row['student_prompt'],False).input_ids[0]
            if not completion.numel():loss=sum(p.flatten()[0]*0 for p in parameters)
            elif offline:loss=completion_sft(student_model,prompt,completion)
            else:loss=completion_forward_kl(student_model,teacher,prompt,
                policy.encode(row['teacher_prompt'],False).input_ids[0],completion,skip_tokens=0)
            assert torch.isfinite(loss),'Nonfinite training objective'
            loss.backward()
        for p in parameters:
            if p.grad is None:p.grad=torch.zeros_like(p)
        packed=torch.cat([p.grad.reshape(-1) for p in parameters]);dist.all_reduce(packed);packed.div_(world)
        offset=0
        for p in parameters:
            p.grad.copy_(packed[offset:offset+p.numel()].view_as(p));offset+=p.numel()
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        lr=spec['learning_rate']*learning_rate_ratio(step)
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.step()
        append(a.output/f'draws-rank-{rank:02d}.jsonl',{'step':step,'row_index':index,'task_id':row['task_id'],
            'stream':kind,'seed':seed,'sampling_performed':not offline,'action':action,'admissible':bool(valid),
            'generated_text':sample['text'],'token_ids':sample['token_ids'],
            'tokens':len(sample['token_ids']),'visible_empty':sample['visible_empty'],'truncated':sample['truncated'],
            'action_type':action_type(action) if valid else 'illegal/unparsed'})
        values=torch.tensor([float(loss.detach()),int(valid),int(sample['visible_empty']),completion.numel(),
            float(loss.detach()) if kind=='wake' else 0.,float(loss.detach()) if kind=='dorm' else 0.,
            int(valid) if kind=='wake' else 0,int(valid) if kind=='dorm' else 0],device='cuda')
        dist.all_reduce(values)
        if rank==0:
            record={'step':step,'loss':float(values[0]/world),'samples':world,'valid':int(values[1]),
                'visible_empty_completions':int(values[2]),'scored_tokens':int(values[3]),'gradient_norm':float(norm),
                'loss_wake':float(values[4]/4),'loss_dorm':float(values[5]/4) if anchored else None,
                'valid_wake':int(values[6]),'valid_dorm':int(values[7]) if anchored else None,'lr':lr}
            append(a.output/'steps.jsonl',record);print(json.dumps(record),flush=True)
            publish_progress(a.repo_dir,a.output,{**record,'group':spec['group'],'elapsed_seconds':time.monotonic()-start})
            if step in (24,47) or a.limit and step==a.limit:
                name='kv-prefix' if kv else 'lora'
                state=student.materialize() if kv else student.adapter_state()
                save_file({k:v.detach().cpu().contiguous() for k,v in state.items()},a.output/f'{name}-step-{step:06d}.safetensors')
        dist.barrier()
    if rank==0:(a.output/'completed.json').write_text(json.dumps({'completed_steps':a.limit or 47,'seconds':time.monotonic()-start})+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    spec=json.loads((a.repo_dir/'webshop-w2.json').read_text());rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    try:train(a,spec,rank,world)
    finally:dist.destroy_process_group()

if __name__=='__main__':main()
