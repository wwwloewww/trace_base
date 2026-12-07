"""Fixed full-forward-KL 2x2 and round-two residual training on retained H20s."""
import argparse,copy,hashlib,json,math,os,sys
from pathlib import Path

def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def average_logical_gradients(parameters,count):
    assert 1<=count<=8
    for param in parameters:
        assert param.grad is not None;param.grad.div_(count)

def logical_draws(round_id,group,n1,n2,seed=17):
    from dormant_kv.train_lora import balanced_batches,rotating_batches
    if round_id==1:
        assert 100<=n1<=200;updates=math.ceil(n1/4)
        for step,(wake,dorm) in enumerate(balanced_batches(n1,n1,seed,updates),1):
            active=min(4,n1-(step-1)*4);wake=wake[:active];dorm=dorm[:active]
            yield step,[(rank,'wake_r1',idx) for rank,idx in enumerate(wake)]+([] if group.startswith('unanchored') else [(rank+4,'dorm_r1',idx) for rank,idx in enumerate(dorm)])
    else:
        assert 60<=n2<=96;updates=max(40,math.ceil(1.1*n2/2));assert updates<=54
        streams=((n2,2),(n1,2),(n1,2),(n2,2))
        for step,indices in enumerate(rotating_batches(streams,seed,updates),1):
            yield step,[(stream*2+column,label,idx) for stream,(label,deck) in enumerate(zip(('wake_r2','wake_r1','dorm_r1','dorm_r2'),indices)) for column,idx in enumerate(deck)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    temporary=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/temp/training');temporary.mkdir(parents=True,exist_ok=True)
    os.environ.update(TMPDIR=str(temporary),TMP=str(temporary),TEMP=str(temporary))
    import tempfile
    tempfile.tempdir=str(temporary)
    import torch
    root=a.root;sys.path[:0]=[str(root/'source/src'),str(root/'runtime'),'/workspace/trace-base-closure-cuda/alfworld-python','/workspace/trace-base-closure-cuda/frozen/thirdparty']
    from cross_model_policy import build_policy
    from dormant_kv.residual_kv import ResidualKVPrefix,neutral_prompt_ids
    from dormant_kv.online_distill import PrefixLogits,completion_forward_kl
    from dormant_kv.train_lora import lr_multiplier
    from dormant_kv.alfworld_env import parse_action
    from trace_base.lora import FrozenLoRA
    from safetensors.torch import load_file,save_file
    spec=json.loads(a.spec.read_text());out=Path(os.environ['TRACE_JOB_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    pools={}
    for name,entry in spec['pools'].items():
        file=root/entry['path'];assert digest(file)==entry['sha256'];pools[name]=[json.loads(line) for line in file.read_text().splitlines()]
    n1=len(pools['wake_r1']);n2=len(pools.get('wake_r2',[]));round_id=spec['round'];group=spec['group'];sequence=list(logical_draws(round_id,group,n1,n2))
    if n1<160:
        proof=spec['round1_pool_policy']
        assert spec['model']=='A' and proof['exhausted_fallback_used'] and proof['all_available_R1_exhausted']
        assert proof['source_train_tasks']==proof['authorized_R1_game_count'] and proof['extension_protocol_sha256'] and 100<=n1<160
    updates=len(sequence)
    assert (round_id==1 and group in ('unanchored-kv','m1','unanchored-lora','dormant-lora')) or (round_id==2 and group=='m2')
    if not group.startswith('unanchored'):assert len(pools['dorm_r1'])==n1
    if round_id==2:assert len(pools['dorm_r2'])==n2
    torch.set_num_threads(2);torch.manual_seed(17)
    policy=build_policy(Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207')/spec['model'])
    teacher=copy.deepcopy(policy.model).requires_grad_(False).eval()
    carrier='lora' if group.endswith('lora') else 'kv';parent=None
    if carrier=='kv':
        if round_id==2:
            parent_path=root/spec['parent']['path'];assert digest(parent_path)==spec['parent']['sha256'];parent=load_file(parent_path)
            adapter=ResidualKVPrefix(policy.model,base_state=parent)
            assert all(torch.equal(adapter.materialize()[k].view(torch.int16).cpu(),parent[k].view(torch.int16)) for k in parent)
        else:
            neutral=neutral_prompt_ids(policy.tokenizer,32,domain='alfworld',model_type=policy.model.config.model_type)
            adapter=ResidualKVPrefix(policy.model,torch.tensor([neutral],device='cuda'))
        assert all(p.dtype==torch.float32 and not p.count_nonzero() for p in adapter.adapter_state().values())
        adapter.enable_gradient_checkpointing();policy.prefix=adapter;student=PrefixLogits(adapter)
    else:
        adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17);adapter.enable_gradient_checkpointing();student=policy.model
    params=list(adapter.adapter_state().values());lr=.00075 if round_id==2 else .0001 if carrier=='lora' else .002
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=0)
    config={**spec,'updates':updates,'learning_rate':lr,'seed':17,'teacher':'frozen_bare','ema_alpha':0,'skip_tokens':0,
        'warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,'logical_rank_seed_stride':8,'physical_world_size':1,
        'logical_global_batch':len(sequence[0][1]),'final_logical_batch':len(sequence[-1][1]),'exact_one_epoch_R1':round_id==1,
        'gradient_accumulation':'sum all logical sample gradients, divide by active count, clip once, update once; final R1 batch uses only remaining rows, no wrap/repeat/drop',
        'trainable_parameters':sum(p.numel() for p in params),'gradient_checkpointing':True,'rank':16 if carrier=='lora' else None,'alpha':32 if carrier=='lora' else None,
        'slots':32 if carrier=='kv' else None,'torch':torch.__version__,'transformers':__import__('transformers').__version__,'hardware':torch.cuda.get_device_name(0)}
    write(out/'training.json',config)
    for step,draws in sequence:
        optimizer.zero_grad(set_to_none=True);losses={};valids={}
        for rank,stream,index in draws:
            row=pools[stream][index];prompt=row['student_prompt'];target=row['teacher_prompt'];sample_seed=17+step*8+rank
            generated=policy.generate(prompt,False,sample_seed,training_sample=True);tokens=torch.tensor(generated['token_ids'],device='cuda',dtype=torch.long)
            loss=completion_forward_kl(student,teacher,policy.encode(prompt,False).input_ids[0],policy.encode(target,False).input_ids[0],tokens,skip_tokens=0) if len(tokens) else sum(p.view(-1)[0]*0 for p in params)
            assert torch.isfinite(loss);loss.backward();value=float(loss.detach());losses.setdefault(stream,[]).append(value)
            valid=parse_action(generated['text'],tuple(row['admissible_actions'])) is not None;valids.setdefault(stream,[]).append(valid)
            record={'step':step,'logical_rank':rank,'stream':stream,'row_index':index,'seed':sample_seed,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                'teacher_prompt_sha256':hashlib.sha256(target.encode()).hexdigest(),'tokens':generated['token_ids'],'valid':valid,'loss':value}
            with (out/'draws.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        average_logical_gradients(params,len(draws))
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.param_groups[0]['lr']=lr*lr_multiplier(step,updates,4,.1);optimizer.step()
        record={'step':step,'loss':sum(sum(v) for v in losses.values())/len(draws),'loss_by_stream':{k:sum(v)/len(v) for k,v in losses.items()},
            'valid_by_stream':{k:sum(v) for k,v in valids.items()},'gradient_norm':float(norm),'lr':optimizer.param_groups[0]['lr'],'samples':len(draws)}
        with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    state=adapter.materialize() if carrier=='kv' else adapter.adapter_state();checkpoint=out/'final.safetensors';save_file({k:v.detach().cpu().contiguous() for k,v in state.items()},checkpoint)
    if round_id==2:
        child=load_file(checkpoint);payload={};exceptions={}
        for key,base in parent.items():
            effective=child[key].double()-base.double();restored=(child[key].double()-effective).to(base.dtype)
            indices=(restored.view(torch.int16).flatten()!=base.view(torch.int16).flatten()).nonzero().flatten();exceptions[key]=len(indices)
            assert exceptions[key]==0,('Required exact final-child rollback failed',key,len(indices))
            payload[key+'.effective_delta']=effective.contiguous()
            assert torch.equal(restored.view(torch.int16),base.view(torch.int16))
        save_file(payload,out/'effective-delta-rollback.safetensors');save_file({k:v.detach().cpu().contiguous() for k,v in adapter.adapter_state().items()},out/'learned-delta-fp32.safetensors')
        write(out/'rollback.json',{'bitwise_verified':True,'exception_elements':exceptions,'parent_sha256':spec['parent']['sha256'],'child_sha256':digest(checkpoint),
            'rollback_sha256':digest(out/'effective-delta-rollback.safetensors'),'arithmetic':'final child minus float64 effective residual, BF16 cast; no exception patching'})
    write(out/'completed.json',{'passed':True,'updates':updates,'group':group,'checkpoint_sha256':digest(checkpoint),'final_checkpoint_only':True})

if __name__=='__main__':main()
