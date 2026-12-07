"""Eight logical rank samples per update, accumulated over two or four CUDA GPUs."""
import argparse,copy,hashlib,json,os,sys
from contextlib import nullcontext
from pathlib import Path
import torch
from torch import distributed as dist

def logical_ranks(rank,world_size):
    if world_size not in (1,2,4) or not 0<=rank<world_size:raise ValueError('Invalid physical rank layout')
    return list(range(rank,8,world_size))

def average_logical_gradients(params,world_size):
    packed=torch.cat([p.grad.reshape(-1) for p in params])
    if world_size>1:dist.all_reduce(packed)
    packed.div_(8);offset=0
    for param in params:
        size=param.numel();param.grad.copy_(packed[offset:offset+size].view_as(param));offset+=size

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--rank',type=int,required=True)
    p.add_argument('--world-size',type=int,required=True);p.add_argument('--master',default='127.0.0.1:29555');a=p.parse_args()
    root=a.root;sys.path[:0]=[str(root/'frozen/src'),str(root/'frozen/thirdparty'),str(root/'alfworld-python')]
    from dormant_kv.baseline import QwenPolicy
    from dormant_kv.train_lora import training_rows,balanced_batches,lr_multiplier,save_checkpoint
    from dormant_kv.alfworld_env import parse_action
    from dormant_kv.online_distill import completion_forward_kl
    from trace_base.lora import FrozenLoRA
    assert a.world_size in (1,2,4);torch.cuda.set_device(0);torch.set_num_threads(2);torch.manual_seed(17)
    if a.world_size>1:dist.init_process_group('nccl',init_method='tcp://'+a.master,rank=a.rank,world_size=a.world_size)
    out=Path(os.environ['TRACE_JOB_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    rows=training_rows(root/'data/wake-182.jsonl');generic=json.loads((root/'data/generic-182.json').read_text());assert len(rows)==len(generic)==182
    policy=QwenPolicy(root/'models/Qwen3-8B');teacher=copy.deepcopy(policy.model).requires_grad_(False).eval()
    adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17);params=list(adapter.adapter_state().values())
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    config={'objective':'generic','carrier':'lora','seed':17,'updates':46,'learning_rate':1e-4,'warmup_steps':4,'min_lr_ratio':.1,
        'gradient_clip':1.,'physical_world_size':a.world_size,'logical_world_size':8,'logical_ranks':logical_ranks(a.rank,a.world_size),
        'global_batch':'4 wake + 4 generic','teacher':'frozen_bare','ema_alpha':0,'skip_tokens':0,
        'trainable_parameters':sum(p.numel() for p in params),'input_sha256':hashlib.sha256((root/'data/wake-182.jsonl').read_bytes()).hexdigest(),
        'generic_sha256':hashlib.sha256((root/'data/generic-182.json').read_bytes()).hexdigest(),'hardware':torch.cuda.get_device_name(0),
        'torch':torch.__version__,'transformers':__import__('transformers').__version__,'gradient_normalization':'sum all eight logical gradients / 8, clip once, optimizer once'}
    (out/'training.json').write_text(json.dumps(config,indent=2)+'\n')
    from torch.nn.attention import sdpa_kernel,SDPBackend
    for step,(wake,anchor) in enumerate(balanced_batches(182,182,17,46),1):
        optimizer.zero_grad(set_to_none=True);stats=torch.zeros(5,device='cuda',dtype=torch.float64)
        for logical in logical_ranks(a.rank,a.world_size):
            is_anchor=logical>=4;index=anchor[logical-4] if is_anchor else wake[logical];row=(generic if is_anchor else rows)[index]
            prompt=row['student_prompt'];teacher_prompt=prompt if is_anchor else row['teacher_prompt'];sample_seed=17+step*8+logical
            with nullcontext():
                sample=policy.generate(prompt,False,sample_seed,training_sample=True)
                completion=torch.tensor(sample['token_ids'],device='cuda',dtype=torch.long)
                if len(completion):loss=completion_forward_kl(policy.model,teacher,policy.encode(prompt,False).input_ids[0],policy.encode(teacher_prompt,False).input_ids[0],completion,skip_tokens=0)
                else:loss=sum(p.view(-1)[0]*0 for p in params)
                assert torch.isfinite(loss);loss.backward()
            action=parse_action(sample['text'],tuple(row.get('admissible_actions',[])));valid=bool(len(completion)) if is_anchor else action is not None
            draw={'step':step,'rank':logical,'physical_rank':a.rank,'row_index':index,'seed':sample_seed,'stream':'control' if is_anchor else 'wake',
                'tokens':len(completion),'valid':valid,'action':action,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                'teacher_prompt_sha256':hashlib.sha256(teacher_prompt.encode()).hexdigest(),'loss':float(loss.detach())}
            with (out/f'draws-logical-rank-{logical:02d}.jsonl').open('a') as log:log.write(json.dumps(draw)+'\n')
            stats[1 if is_anchor else 0]+=loss.detach();stats[3 if is_anchor else 2]+=int(valid);stats[4]+=len(completion)
        average_logical_gradients(params,a.world_size)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.param_groups[0]['lr']=1e-4*lr_multiplier(step,46,4,.1);optimizer.step()
        if a.world_size>1:dist.all_reduce(stats)
        if a.rank==0:
            record={'step':step,'loss':float((stats[0]+stats[1])/8),'loss_wake':float(stats[0]/4),'loss_control':float(stats[1]/4),
                'valid_wake':int(stats[2]),'valid_control':int(stats[3]),'scored_tokens':int(stats[4]),'gradient_norm':float(norm),
                'lr':optimizer.param_groups[0]['lr'],'samples_wake':4,'samples_control':4}
            with (out/'steps.jsonl').open('a') as log:log.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            if step==46:save_checkpoint(adapter.adapter_state(),out,'lora',46)
    if a.world_size>1:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
