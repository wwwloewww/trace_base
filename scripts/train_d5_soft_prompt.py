"""Train a D5 carrier on accepted complete-thinking caches.

This entry point requires an explicit optimization budget. It does not select
checkpoints using the independent test set or claim a completed carrier study.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--asset-manifest', type=Path, required=True)
    p.add_argument('--cache-index', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--skill', choices=['A', 'B'], required=True)
    p.add_argument('--carrier', choices=['soft_prompt','kv_prefix','lora'], default='soft_prompt')
    p.add_argument('--anchor-weight', type=float, choices=[0., .5, 1., 2.], required=True)
    p.add_argument('--learning-rate', type=float, required=True)
    p.add_argument('--weight-decay', type=float, required=True)
    p.add_argument('--max-steps', type=int, required=True)
    p.add_argument('--batch-per-population', type=int, default=8)
    p.add_argument('--microbatch', type=int, default=1)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--backend', choices=['math', 'efficient'], default='math')
    p.add_argument('--gradient-checkpointing', action='store_true')
    p.add_argument('--stop-after-steps', type=int)
    p.add_argument('--checkpoint-interval', type=int, default=10)
    p.add_argument('--recipe', choices=['d5-v1','d5-v2'], default='d5-v1')
    p.add_argument('--trim-memory-cache', action='store_true',help='Release only unused allocator cache around each microbatch')
    args = p.parse_args()
    from trace_base.training_schedule import warmup_cosine_factor
    import common_io
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file, save_file
    from trace_base.soft_prompt import FrozenSoftPrompt
    from trace_base.kv_prefix import FrozenKVPrefix
    from trace_base.lora import FrozenLoRA
    from trace_base.onpolicy_distill import soft_prompt_sequence_losses,kv_prefix_sequence_losses,lora_sequence_losses

    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    assert torch.version.hip and world in (1, 2, 4, 8)
    assert torch.cuda.device_count() == world  # Single-node torchrun only.
    assert 0 <= rank < world and local_rank == rank
    assert '308' in torch.cuda.get_device_name(local_rank)
    torch.cuda.set_device(local_rank)
    if world > 1:
        torch.distributed.init_process_group('nccl')
    assert args.max_steps > 0 and args.learning_rate > 0 and args.weight_decay >= 0
    assert args.checkpoint_interval > 0
    assert args.batch_per_population > 0 and args.microbatch > 0
    assert args.batch_per_population % args.microbatch == 0
    assert args.batch_per_population % world == 0
    assert (args.batch_per_population // world) % args.microbatch == 0
    entries = json.loads(args.cache_index.read_text())['entries']
    populations = {'failure': [], 'anchor': []}
    for entry in entries:
        meta = entry['metadata']
        assert meta['split'] == 'train_demo'
        assert meta['supervision'] == 'full_thinking_and_action_including_EOS'
        if meta['kind'] == 'failure' and meta['skill'] != args.skill:
            continue
        path = args.cache_index.parent/entry['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
        cache = load_file(str(path))
        assert len(cache['target_ids']) == len(cache['top_ids']) == entry['target_tokens']
        populations[meta['kind']].append(cache)
    assert populations['failure']
    if args.anchor_weight:
        assert populations['anchor']
    assets = json.loads(args.asset_manifest.read_text())
    assert assets['model_id'] == 'Qwen/Qwen3-8B'
    for name, entry in assets['files'].items():
        assert Path(name).name == name
        path = args.model_dir/name
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8*1024*1024), b''):
                digest.update(block)
        assert path.stat().st_size == entry['size'] and digest.hexdigest() == entry['sha256']
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    backbone = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
        trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(f'cuda:{local_rank}')
    if args.carrier == 'soft_prompt':
        model = FrozenSoftPrompt(backbone, 256, seed=args.seed, special_token_ids=tokenizer.all_special_ids,
            system_header_ids=tokenizer.encode('<|im_start|>system\n', add_special_tokens=False))
        sequence_losses = soft_prompt_sequence_losses
    elif args.carrier == 'kv_prefix':
        model = FrozenKVPrefix(backbone,16,seed=args.seed)
        sequence_losses = kv_prefix_sequence_losses
    else:
        model = FrozenLoRA(backbone,16,32,seed=args.seed)
        sequence_losses = lora_sequence_losses
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    model.train()
    parameters = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if args.carrier == 'soft_prompt':
        assert set(parameters) == {'prompt'}
    elif args.carrier == 'kv_prefix':
        assert set(parameters) == {'keys','values'}
    else:
        assert len(parameters) == 14*backbone.config.num_hidden_layers
        assert all(n.endswith(('lora_a','lora_b')) for n in parameters)
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=args.learning_rate, weight_decay=args.weight_decay)
    # A resumed segment may run on another worker with different mount paths.
    # Bind data/model contents below, not temporary filesystem locations.
    source_paths = {k:str(v) for k,v in vars(args).items() if isinstance(v,Path)}
    identity_fields = {k:v for k,v in vars(args).items()
                       if k not in ('stop_after_steps', 'microbatch', 'trim_memory_cache') and not isinstance(v,Path)}
    if args.recipe == 'd5-v1':
        identity_fields.pop('recipe')  # Preserve historical checkpoint identities.
    else:
        identity_fields['failure_loss'] = 'forward_partition_kl_half_think_half_action_eos'
        identity_fields['schedule'] = 'linear_warmup_10pct_cosine_decay'
    identity_fields['cache_sha256'] = hashlib.sha256(args.cache_index.read_bytes()).hexdigest()
    identity_fields['student_asset_sha256'] = hashlib.sha256(args.asset_manifest.read_bytes()).hexdigest()
    identity = hashlib.sha256(json.dumps(identity_fields,sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir/'state.pt'
    start = 0
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        assert state['identity'] == identity
        assert set(state['adapter']) == set(parameters)
        with torch.no_grad():
            for name,parameter in parameters.items():
                assert state['adapter'][name].shape == parameter.shape
                assert torch.isfinite(state['adapter'][name]).all()
                parameter.copy_(state['adapter'][name].to(parameter.device))
        optimizer.load_state_dict(state['optimizer'])
        start, history = state['step'], state['history']
    if world > 1:
        # Replicas start from exactly the same adapter, including fresh runs.
        for parameter in parameters.values():
            torch.distributed.broadcast(parameter.data, src=0)
    backend = SDPBackend.MATH if args.backend == 'math' else SDPBackend.EFFICIENT_ATTENTION
    end = min(args.max_steps, start+args.stop_after_steps) if args.stop_after_steps else args.max_steps
    think_end = tokenizer.encode('</think>', add_special_tokens=False)
    assert len(think_end) == 1
    for step in range(start, end):
        if args.recipe == 'd5-v2':
            factor = warmup_cosine_factor(step, args.max_steps)
            for group in optimizer.param_groups:
                group['lr'] = args.learning_rate*factor
        generator = torch.Generator().manual_seed(args.seed+step*100003)
        optimizer.zero_grad(set_to_none=True)
        measured = {}
        torch.cuda.reset_peak_memory_stats()
        for kind, weight in [('failure', 1.), ('anchor', args.anchor_weight)]:
            if weight == 0:
                continue
            pool = populations[kind]
            choices = torch.randint(len(pool),(args.batch_per_population,),generator=generator).tolist()
            # Each rank draws the same global list, then takes disjoint positions.
            # Sampling and total loss normalization are unchanged from one GPU.
            choices = choices[rank::world]
            total = 0.
            for offset in range(0,len(choices),args.microbatch):
                batch = [pool[i] for i in choices[offset:offset+args.microbatch]]
                if args.trim_memory_cache:
                    torch.cuda.empty_cache()
                with sdpa_kernel(backend):
                    losses = sequence_losses(model,batch,pad_token_id=tokenizer.pad_token_id,
                        failure_v2=args.recipe=='d5-v2' and kind=='failure',think_end_id=think_end[0])
                    loss = losses.sum()*weight/args.batch_per_population
                    if not torch.isfinite(loss):
                        raise ValueError('nonfinite KL loss')
                    if args.trim_memory_cache:
                        torch.cuda.empty_cache()
                    loss.backward()
                total += losses.detach().sum().item()/args.batch_per_population
                if args.trim_memory_cache:
                    del loss, losses
                    torch.cuda.empty_cache()
            measured[kind] = total
        if world > 1:
            for parameter in parameters.values():
                if parameter.grad is None:
                    raise ValueError('missing trainable gradient before synchronization')
                # Local losses were already divided by GLOBAL population size.
                # SUM, not DDP's mean, yields the single-GPU global gradient.
                torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
            for kind in measured:
                value = torch.tensor(measured[kind], device=f'cuda:{local_rank}', dtype=torch.float64)
                torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)
                measured[kind] = value.item()
        norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()),1.,error_if_nonfinite=True)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in parameters.values())
        record = {'step':step+1,**measured,'gradient_norm':float(norm),'world_size':world,
                  'microbatch_per_rank':args.microbatch,
                  'trim_memory_cache':args.trim_memory_cache,
                  'learning_rate':optimizer.param_groups[0]['lr'],
                  'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        if world > 1:
            for field in ('peak_allocated_bytes', 'peak_reserved_bytes'):
                value = torch.tensor(record[field], device=f'cuda:{local_rank}', dtype=torch.int64)
                torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX)
                record[field] = value.item()
        history.append(record)
        if rank != 0:
            continue
        temporary = args.output_dir/'state.pt.pending'
        adapter_state = {name:p.detach().cpu().contiguous() for name,p in parameters.items()}
        torch.save({'identity':identity,'step':step+1,'adapter':adapter_state,
                    'optimizer':optimizer.state_dict(),'history':history},temporary)
        os.replace(temporary,state_path)
        save_file(adapter_state,str(args.output_dir/'adapter.safetensors'),
                  metadata={'identity':identity,'carrier':args.carrier,'format':'d5-adapter-v1'})
        if (step+1)%args.checkpoint_interval == 0 or step+1 == end:
            checkpoint_path=args.output_dir/f'adapter-step-{step+1:06d}.safetensors'
            if checkpoint_path.exists():
                raise ValueError('refusing to overwrite an evaluated checkpoint')
            save_file(adapter_state,str(checkpoint_path),
                      metadata={'identity':identity,'carrier':args.carrier,'format':'d5-adapter-v1'})
        if args.carrier == 'soft_prompt':
            model.save_prompt(args.output_dir/'prompt.safetensors',identity)
        (args.output_dir/'training.json').write_text(json.dumps({'identity':identity,
            'configuration':identity_fields,'source_paths':source_paths,
            'execution_options':{'trim_memory_cache':args.trim_memory_cache},
            'completed_steps':step+1,'planned_steps':args.max_steps,
            'trainable_parameters':sum(p.numel() for p in parameters.values()),
            'status':'budget_complete' if step+1 == args.max_steps else 'partial',
            'history':history},indent=2)+'\n')
        print(json.dumps(record),flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
