"""Matched R1 SDFT/SFT and fixed-slot M2 training; large outputs stay on Jindo/OSS."""
import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    return h.hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    spec=json.loads(a.spec.read_text());sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from dormant_kv.benchmark_training import R1_GROUPS,logical_batches,validate_pools,lr_multiplier,completion_cross_entropy
    from dormant_kv.bfcl_admission import validate_base_binding
    from dormant_kv.benchmark_policy import LocalBenchmarkPolicy
    from dormant_kv.generation import generate_with_cache,prepare_generation_inputs
    from dormant_kv.online_distill import PrefixLogits,completion_forward_kl
    from dormant_kv.residual_kv import ResidualKVPrefix,neutral_prompt_ids
    from trace_base.lora import FrozenLoRA
    from modern_collect_bfcl import archive_chunk
    import torch
    distribution=json.loads(os.environ.get('MODERN_LOGICAL_DISTRIBUTION','null'));logical_group=None
    if distribution:
        from dormant_kv.benchmark_file_group import LogicalFileGroup
        logical_group=LogicalFileGroup(distribution['root'],distribution['rank'],distribution['world'])
    from safetensors.torch import load_file,save_file
    group=spec['group'];round_id=2 if group=='m2' else 1;benchmark=spec['benchmark']
    focused=spec.get('experiment_variant')=='decision_focused_wake_v1'
    if logical_group and(not focused or group!='m1'):raise PermissionError('Four-card recovery only supports the fixed DF M1')
    if focused:
        from dormant_kv.benchmark_decision_focused import POOL_SHA,GROUPS,closing_token,decision_weights
        if (benchmark!='bfcl' or group not in GROUPS or spec['pool_manifest']['sha256']!=POOL_SHA
                or not Path(spec['output']).is_relative_to(base/'bfcl-thinking-action-focused-v1')):
            raise PermissionError('Decision-focused run escaped its fixed pool, groups or independent namespace')
    elif spec.get('experiment_variant') is not None:raise ValueError('Unknown experiment variant')
    if group not in (*R1_GROUPS,'m2') or benchmark not in {'bfcl','deepplanning'}:raise ValueError('Unknown fixed experiment')
    def project_path(value):
        path=Path(value)
        if not path.is_relative_to(base):raise ValueError('New artifact path escaped project Jindo disk')
        return path
    gate_file=project_path(spec['base_selection']['path'])
    if digest(gate_file)!=spec['base_selection']['sha256']:raise ValueError('Base selection changed')
    gate=json.loads(gate_file.read_text())
    if gate.get('passed') is not True:raise ValueError('Base not admitted')
    pool_manifest_file=project_path(spec['pool_manifest']['path'])
    if digest(pool_manifest_file)!=spec['pool_manifest']['sha256']:raise ValueError('Pool manifest changed')
    pool_manifest=json.loads(pool_manifest_file.read_text())
    if pool_manifest['base_selection_sha256']!=spec['base_selection']['sha256']:raise ValueError('Pool belongs to a different base gate')
    amendment,r1_epochs,r2_epochs=validate_base_binding(gate,pool_manifest)
    pools={}
    for stream,entry in pool_manifest['pools'].items():
        file=project_path(entry['path'])
        if digest(file)!=entry['sha256']:raise ValueError('Frozen training pool changed')
        pools[stream]=[json.loads(line) for line in file.read_text().splitlines() if line]
        if len(pools[stream])!=entry['rows']:raise ValueError('Pool row count mismatch')
    validate_pools(pools,benchmark=benchmark,round_id=round_id,amendment=amendment,r1_through_pass=pool_manifest.get('r1_through_pass'))
    data_root=base/'data'/('bfcl_v4_mt' if benchmark=='bfcl' else 'deepplanning')
    manifest=data_root/('bfcl_v4_mt_split.json' if benchmark=='bfcl' else 'deepplanning_split.json')
    if amendment:manifest=project_path(gate['split_manifest'])
    if digest(manifest)!=gate['split_sha256']:raise ValueError('Split changed')
    roles=json.loads(manifest.read_text())['roles']
    for stream,rows in pools.items():
        role='train_r2' if stream.endswith('r2') else 'train_r1';allowed={r['id'] for r in roles[role]}
        if any(r['task_id'] not in allowed for r in rows):raise ValueError('Training row is outside its frozen role')
    epochs=r1_epochs if round_id==1 else r2_epochs
    sequence=list(logical_batches(group,len(pools['wake_r1']),len(pools.get('wake_r2',[])),epochs=epochs))
    updates=len(sequence);out=project_path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if focused and (updates!=46 or epochs!=2 or not gate['thinking']):raise ValueError('Decision-focused schedule changed')
    if (out/'completed.json').exists():
        # A transfer interruption must not repeat a scientifically completed
        # training run. Re-archive the exact frozen final state instead.
        summary=json.loads((out/'completed.json').read_text());config=json.loads((out/'training.json').read_text())
        if (summary['group']!=group or summary['updates']!=updates
                or digest(out/'final.safetensors')!=summary['checkpoint_sha256']
                or config['pool_manifest']!=spec['pool_manifest'] or config['base_selection']!=spec['base_selection']):
            raise ValueError('Completed training receipt does not match this frozen run')
        receipt=archive_chunk(out,[p for p in out.iterdir() if p.name!='training.tar.gz'],out/'training.tar.gz',
                              json.loads(os.environ['MODERN_TRAIN_ARCHIVE']))
        write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-complete.json',{**summary,'archive':receipt,
            'pool_manifest_sha256':spec['pool_manifest']['sha256'],'physical_world_size':config.get('physical_world_size',1),
            'logical_batch':len(sequence[0]),'recovered_archive_without_retraining':True})
        return
    if any(out.iterdir()):raise FileExistsError('Refusing to overwrite an existing training attempt')
    required_free=float(os.environ.get('MODERN_TRAIN_REQUIRED_FREE_GIB','0'))
    if required_free and torch.cuda.mem_get_info()[0]<required_free*1024**3:
        raise RuntimeError('Allocated GPU does not have the required actually free training memory')
    torch.set_num_threads(2);torch.manual_seed(17)
    policy=LocalBenchmarkPolicy(gate['model'],thinking=gate['thinking'])
    close_id=closing_token(policy.tokenizer)if focused else None
    teacher=copy.deepcopy(policy.model).requires_grad_(False).eval()
    carrier='lora' if group.endswith('lora') else 'kv';parent=None
    if carrier=='kv':
        if round_id==2:
            if amendment and pool_manifest.get('parent_artifact_sha256')!=spec['parent']['sha256']:
                raise ValueError('M2 spec does not use the fixed M1 parent of its R2 pool')
            parent_file=project_path(spec['parent']['path'])
            if digest(parent_file)!=spec['parent']['sha256']:raise ValueError('Frozen M1 parent changed')
            parent=load_file(parent_file)
            adapter=ResidualKVPrefix(policy.model,base_state=parent)
            for key,value in adapter.materialize().items():
                if not torch.equal(value.view(torch.int16).cpu(),parent[key].view(torch.int16)):
                    raise ValueError('Zero delta did not reproduce parent bitwise')
        else:
            neutral=neutral_prompt_ids(policy.tokenizer,32,domain=benchmark,model_type=policy.model.config.model_type)
            adapter=ResidualKVPrefix(policy.model,torch.tensor([neutral],device='cuda'))
        if adapter.slots!=32:raise ValueError('Only the fixed 32-slot carrier is allowed')
        adapter.allow_context_extrapolation=True
        policy.prefix=adapter;student=PrefixLogits(adapter)
    else:
        adapter=FrozenLoRA(policy.model,rank=16,alpha=32,seed=17);student=policy.model
    adapter.enable_gradient_checkpointing();parameters=list(adapter.adapter_state().values())
    if carrier=='kv' and any(p.dtype!=torch.float32 or p.count_nonzero() for p in parameters):
        raise ValueError('KV residual must start at exactly zero FP32')
    lr=.00075 if round_id==2 else .0001 if carrier=='lora' else .002
    if focused:lr=.00005 if carrier=='lora'else .0005
    optimizer=torch.optim.AdamW(parameters,lr=lr,weight_decay=0)
    config={**spec,'updates':updates,'learning_rate':lr,'seed':17,'teacher':'frozen_bare','ema_alpha':0,
        'skip_tokens':0,'loss':'completion_CE_including_EOS' if group.startswith('offline') else 'full_vocabulary_forward_KL',
        'warmup_steps':4,'min_lr_ratio':.1,'gradient_clip':1.,'physical_world_size':logical_group.world if logical_group else 1,
        'logical_global_batch':len(sequence[0]),'last_logical_batch':len(sequence[-1]),
        'gradient_accumulation':'sum all logical sample gradients, divide by active logical sample count, clip once, update once',
        'epochs':epochs if epochs is not None else 1.1,'exact_one_epoch_R1':round_id==1 and epochs==1,
        'generation':'fixed local seeds; full-support T=1, top_p=1, top_k=0; frozen gate token cap',
        'trainable_parameters':sum(p.numel() for p in parameters),'gradient_checkpointing':True,
        'hardware':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':__import__('transformers').__version__,
        'test_tasks_read':0,'dev_tasks_read':0,'paid_API_requests':0}
    config.update(preserve_full_prompts=True,rope_configuration_changed=False,
                  nominal_model_context=policy.model.config.max_position_embeddings,
                  context_policy='same native HF positions as Bare, including prompts beyond nominal configuration; no truncation')
    if focused:config.update(closing_think_token_id=close_id,wake_thought_weight=.05,wake_decision_weight=1.,
        dorm_token_weight=1.,weight_normalization='original_completion_token_count',
        loss='decision_focused_wake_full_dorm_forward_KL',comparison_caveat='Approved recipe changes both wake weighting and learning rate relative to archived controls')
    write(out/'training.json',config)
    def tensor(values):return torch.tensor(values,device='cuda',dtype=torch.long)
    for step,draws in enumerate(sequence,1):
        optimizer.zero_grad(set_to_none=True);losses={};wake_diagnostics=[]
        for rank,stream,index in draws:
            if logical_group and rank%logical_group.world!=logical_group.rank:continue
            row=pools[stream][index];s=tensor(row['student_input_ids']);t=tensor(row['teacher_input_ids'])
            cap=gate.get('step_token_cap',1536) if gate['thinking'] else (1024 if benchmark=='deepplanning' and row['action_class']=='submission' else 256)
            sample_seed=17+step*8+rank
            weight_info=None
            if group.startswith('offline'):
                completion=tensor(row['completion_ids'])
                eos=policy.model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
                if completion[-1].item() not in eos:raise ValueError('Offline target lacks actual EOS')
                loss=completion_cross_entropy(student,s,completion)
            else:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(sample_seed)
                    prepared=prepare_generation_inputs(s.unsqueeze(0),prefix=policy.prefix)
                    generated=generate_with_cache(policy.model,**prepared,do_sample=True,temperature=1.,top_p=1.,top_k=0,max_new_tokens=cap)
                # Re-create a normal tensor outside inference mode for autograd.
                completion=tensor(generated[0,s.numel():].tolist())
                weights=None
                if focused and stream.startswith('wake')and completion.numel():
                    weights,weight_info=decision_weights(completion,close_id);wake_diagnostics.append(weight_info)
                loss=(completion_forward_kl(student,teacher,s,t,completion,skip_tokens=0,token_weights=weights) if completion.numel()
                      else sum(p.flatten()[0]*0 for p in parameters))
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();value=float(loss.detach());losses.setdefault(stream,[]).append(value)
            with (out/'draws.jsonl').open('a') as file:
                file.write(json.dumps({'step':step,'logical_rank':rank,'stream':stream,'row_index':index,
                    'seed':sample_seed,'prompt_sha256':row['prompt_sha256'],'tokens':completion.tolist(),'loss':value,
                    **({'decision_weighting':weight_info}if focused else {})})+'\n')
        if logical_group:
            logical_group.average_gradients(parameters,len(draws),step)
            losses,wake_diagnostics=logical_group.metrics(losses,wake_diagnostics,step)
        else:
            for parameter in parameters:
                if parameter.grad is None:raise RuntimeError('Missing carrier gradient')
                parameter.grad.div_(len(draws))
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.param_groups[0]['lr']=lr*lr_multiplier(step,updates);optimizer.step()
        record={'step':step,'samples':len(draws),'loss_by_stream':{k:sum(v)/len(v) for k,v in losses.items()},
                'gradient_norm':float(norm),'lr':optimizer.param_groups[0]['lr']}
        if focused:record.update(wake_completions=len(wake_diagnostics),wake_think_closed=sum(r['think_closed']for r in wake_diagnostics),
            wake_decision_tokens=sum(r['decision_tokens']for r in wake_diagnostics))
        with (out/'steps.jsonl').open('a') as file:file.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    state=adapter.materialize() if carrier=='kv' else adapter.adapter_state()
    checkpoint=out/'final.safetensors';save_file({k:v.detach().cpu().contiguous() for k,v in state.items()},checkpoint)
    torch.save(optimizer.state_dict(),out/'optimizer.pt')
    if round_id==2:
        child=load_file(checkpoint);payload={};exceptions={}
        for key,value in parent.items():
            delta=child[key].double()-value.double();restored=(child[key].double()-delta).to(value.dtype)
            exceptions[key]=int((restored.view(torch.int16)!=value.view(torch.int16)).sum())
            if exceptions[key]:raise ValueError('Final-child bitwise rollback failed')
            payload[key+'.effective_delta']=delta.contiguous()
        save_file(payload,out/'effective-delta-rollback.safetensors')
        save_file({k:v.detach().cpu().contiguous() for k,v in adapter.adapter_state().items()},out/'learned-delta-fp32.safetensors')
        write(out/'rollback.json',{'bitwise_verified':True,'exception_elements':exceptions,
            'parent_sha256':spec['parent']['sha256'],'child_sha256':digest(checkpoint),
            'arithmetic':'final BF16 child minus FP64 effective delta, then BF16 cast; learned FP32 delta saved separately'})
    summary={'passed':True,'group':group,'updates':updates,'checkpoint_sha256':digest(checkpoint),
        'checkpoint':str(checkpoint),'final_checkpoint_only':True,'test_tasks_read':0,'dev_tasks_read':0,
        'paid_API_requests':0,
        'base_selection_sha256':spec['base_selection']['sha256'],'pool_manifest_sha256':spec['pool_manifest']['sha256']}
    if focused:summary.update(experiment_variant=spec['experiment_variant'],display_group=GROUPS[group],closing_think_token_id=close_id)
    if round_id==2:summary.update(bitwise_rollback_verified=True,rollback_exception_elements=exceptions,
        parent_checkpoint_sha256=spec['parent']['sha256'])
    write(out/'completed.json',summary)
    capability=json.loads(os.environ['MODERN_TRAIN_ARCHIVE'])
    receipt=archive_chunk(out,list(out.iterdir()),out/'training.tar.gz',capability)
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'training-complete.json',{**summary,'archive':receipt,
        'pool_manifest_sha256':spec['pool_manifest']['sha256'],'physical_world_size':logical_group.world if logical_group else 1,'logical_batch':len(sequence[0])})


if __name__=='__main__':main()
