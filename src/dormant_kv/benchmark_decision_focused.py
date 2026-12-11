"""The one approved BFCL action-focused recipe; no task data collection."""
import torch

POOL_SHA='ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c'
VARIANT='decision_focused_wake_v1'
GROUPS={'unanchored-kv':'DF-Unanchored KV','m1':'DF-Dormant KV M1','dormant-lora':'DF-Dormant LoRA'}


def closing_token(tokenizer):
    ids=tokenizer.encode('</think>',add_special_tokens=False)
    if len(ids)!=1 or tokenizer.decode(ids,skip_special_tokens=False)!='</think>':
        raise ValueError('Closing thought marker is not the verified single Qwen3 token')
    return ids[0]


def decision_weights(completion,token_id):
    if completion.ndim!=1 or not completion.numel():raise ValueError('Nonempty completion required')
    weights=torch.full_like(completion,.05,dtype=torch.float32)
    positions=(completion==token_id).nonzero(as_tuple=True)[0]
    closed=bool(positions.numel())
    end=int(positions[0])if closed else completion.numel()-1
    if closed:weights[end+1:]=1.
    return weights,{'think_closed':closed,'closing_marker_count':int(positions.numel()),
        'thought_and_boundary_tokens':end+1,'decision_tokens':completion.numel()-end-1,
        'weight_sum':float(weights.sum()),'weight_normalization':'original_completion_token_count'}


def validate_df_registry(registry,*,base_sha,split_sha,root):
    from pathlib import Path
    if (registry.get('experiment_variant')!=VARIANT or registry.get('pool_manifest_sha256')!=POOL_SHA
            or registry.get('base_selection_sha256')!=base_sha or registry.get('split_sha256')!=split_sha
            or registry.get('all_final_checkpoints_frozen')is not True or registry.get('dev_selection_used')is not False
            or set(registry.get('groups',{}))!=set(GROUPS.values())):raise ValueError('Not the frozen three-group DF registry')
    for key,name in GROUPS.items():
        entry=registry['groups'][name]
        allowed=[Path(root)/'training'/key/'final.safetensors']
        if key=='m1':
            allowed.append(Path(root)/'training/m1-clean9-recovery-v2/final.safetensors')
            allowed.append(Path(root)/'training/m1-world4-recovery-v3/final.safetensors')
        if (Path(entry['path'])not in allowed
                or entry.get('kind')!=('lora'if key.endswith('lora')else'kv')
                or entry.get('final_checkpoint_only')is not True):raise ValueError('DF carrier escaped its independent namespace')
    return registry['groups']
