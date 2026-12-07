"""Predeclared same-pool offline SFT and non-trajectory KL controls, fixed 46 updates."""
import argparse,copy,hashlib,json,math,os
from pathlib import Path
import torch
from torch import distributed as dist
from torch.nn import functional as F
from .baseline import QwenPolicy
from .train_lora import training_rows,anchor_rows,balanced_batches,lr_multiplier,sync_gradients,save_checkpoint
from .alfworld_env import parse_action
from .residual_kv import ResidualKVPrefix,neutral_prompt_ids
from .online_distill import PrefixLogits,completion_forward_kl
from trace_base.lora import FrozenLoRA

def train(a,spec,rank):
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']));torch.cuda.set_device(device);torch.set_num_threads(2)
    torch.manual_seed(17)
    wake=training_rows(a.repo_dir/'counterfactuals.jsonl')
    dorm=anchor_rows(a.repo_dir/'anchor-182.jsonl') if spec['objective']=='offline-sft' else None
    assert len(wake)==182 and (dorm is None or len(dorm)==182)
    generic=json.loads((a.repo_dir/'generic-182.json').read_text()) if spec['objective']=='generic' else None
    if rank==0:a.output_dir.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    policy=QwenPolicy(a.model_dir)
    teacher=copy.deepcopy(policy.model).requires_grad_(False).eval() if spec['objective']!='offline-sft' else None
    if spec['carrier']=='kv':
        neutral=torch.tensor([neutral_prompt_ids(policy.tokenizer,32)],device=device)
        adapter=ResidualKVPrefix(policy.model,neutral);policy.prefix=adapter;student=PrefixLogits(adapter)
    else:
        adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17);student=policy.model
    params=list(adapter.adapter_state().values());optimizer=torch.optim.AdamW(params,lr=spec['learning_rate'],weight_decay=0)
    if rank==0:
        config={**spec,'teacher':'none_offline_labels' if teacher is None else 'frozen_bare','ema_alpha':0,
            'world_size':8,'seed':17,'updates':46,'warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,
            'skip_tokens':0,'wake_examples':182,'anchor_examples':182,'rank_streams':'4 wake + 4 control',
            'trainable_parameters':sum(p.numel() for p in params),'loss_normalization':'token mean per completion, rank mean; .5 wake + .5 control',
            'checkpoint_steps':[46],'input_sha256':hashlib.sha256((a.repo_dir/'counterfactuals.jsonl').read_bytes()).hexdigest()}
        (a.output_dir/'training.json').write_text(json.dumps(config,indent=2)+'\n')
    for step,(widx,didx) in enumerate(balanced_batches(182,182,17,46),1):
        control=rank>=4;row_index=(widx[rank-4] if spec['objective']=='same-state' else didx[rank-4]) if control else widx[rank]
        if not control:row=wake[row_index];prompt=row['student_prompt'];teacher_prompt=row['teacher_prompt']
        elif spec['objective']=='same-state':row=wake[row_index];prompt=row['student_prompt'];teacher_prompt=prompt
        elif spec['objective']=='generic':row=generic[row_index];prompt=row['student_prompt'];teacher_prompt=prompt
        else:row=dorm[row_index];prompt=row['student_prompt'];teacher_prompt=prompt
        optimizer.zero_grad(set_to_none=True);sample_seed=17+step*8+rank
        if spec['objective']=='offline-sft':
            action=row['action'] if control else row['corrected_action']
            tokens=policy.tokenizer.encode('<action>'+action+'</action>',add_special_tokens=False)+[policy.tokenizer.eos_token_id]
            completion=torch.tensor(tokens,device=device);input_ids=policy.encode(prompt,False).input_ids[0]
            inputs=torch.cat((input_ids,completion[:-1]))[None]
            logits=student(input_ids=inputs,use_cache=False,logits_to_keep=completion.numel()).logits[0].float()
            loss=F.cross_entropy(logits,completion);valid=True
        else:
            generated=policy.generate(prompt,False,sample_seed,training_sample=True)
            completion=torch.tensor(generated['token_ids'],device=device,dtype=torch.long)
            action=parse_action(generated['text'],tuple(row.get('admissible_actions',[])))
            valid=bool(completion.numel()) if spec['objective']=='generic' and control else action is not None
            if completion.numel():
                loss=completion_forward_kl(student,teacher,policy.encode(prompt,False).input_ids[0],
                    policy.encode(teacher_prompt,False).input_ids[0],completion,skip_tokens=0)
            else:loss=sum(p.view(-1)[0]*0 for p in params)
        assert torch.isfinite(loss)
        loss.backward();sync_gradients(params,8,8)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.param_groups[0]['lr']=spec['learning_rate']*lr_multiplier(step,46,4,.1);optimizer.step()
        draw={'step':step,'rank':rank,'row_index':row_index,'seed':sample_seed,'stream':'control' if control else 'wake',
            'tokens':completion.numel(),'valid':valid,'action':action,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
            'teacher_prompt_sha256':hashlib.sha256(teacher_prompt.encode()).hexdigest(),'loss':float(loss.detach())}
        with (a.output_dir/f'draws-rank-{rank:02d}.jsonl').open('a') as stream:stream.write(json.dumps(draw)+'\n')
        stats=torch.tensor([0. if control else float(loss.detach()),float(loss.detach()) if control else 0.,
            int(valid and not control),int(valid and control),completion.numel()],device=device,dtype=torch.float64)
        dist.all_reduce(stats)
        if rank==0:
            record={'step':step,'loss':float((stats[0]+stats[1])/8),'loss_wake':float(stats[0]/4),'loss_control':float(stats[1]/4),
                'valid_wake':int(stats[2]),'valid_control':int(stats[3]),'scored_tokens':int(stats[4]),'gradient_norm':float(norm),
                'lr':optimizer.param_groups[0]['lr'],'samples_wake':4,'samples_control':4}
            with (a.output_dir/'steps.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            if step==46:save_checkpoint(adapter.materialize() if spec['carrier']=='kv' else adapter.adapter_state(),a.output_dir,
                'kv-prefix' if spec['carrier']=='kv' else 'lora',46)

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();spec=json.loads((a.repo_dir/'closure-control.json').read_text())
    assert int(os.environ['WORLD_SIZE'])==8 and spec['objective'] in ('offline-sft','same-state','generic')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    try:train(a,spec,int(os.environ['RANK']))
    finally:dist.destroy_process_group()

if __name__=='__main__':main()
