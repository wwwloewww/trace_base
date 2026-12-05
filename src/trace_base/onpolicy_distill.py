"""Full-thinking reverse-KL objectives for frozen-backbone D5 adapters."""
import torch
from .distillation import reverse_partition_kl, forward_partition_kl


def soft_prompt_sequence_losses(adapter, caches, *, pad_token_id, failure_v2=False, think_end_id=None):
    """One token-mean KL per state, with only bare student context as input."""
    return _sequence_losses(adapter,caches,pad_token_id=pad_token_id,carrier='soft_prompt',failure_v2=failure_v2,think_end_id=think_end_id)


def kv_prefix_sequence_losses(adapter, caches, *, pad_token_id, failure_v2=False, think_end_id=None):
    return _sequence_losses(adapter,caches,pad_token_id=pad_token_id,carrier='kv_prefix',failure_v2=failure_v2,think_end_id=think_end_id)


def lora_sequence_losses(adapter, caches, *, pad_token_id, failure_v2=False, think_end_id=None):
    return _sequence_losses(adapter,caches,pad_token_id=pad_token_id,carrier='lora',failure_v2=failure_v2,think_end_id=think_end_id)


def _sequence_losses(adapter,caches,*,pad_token_id,carrier,failure_v2=False,think_end_id=None):
    if not caches:
        raise ValueError('nonempty cache batch required')
    device = adapter.backbone.get_input_embeddings().weight.device
    prefixes = [c['student_input_ids'].tolist() for c in caches]
    targets = [c['target_ids'].tolist() for c in caches]
    if any(not x for x in prefixes+targets):
        raise ValueError('nonempty prefixes and full targets required')
    sequences = [p+y[:-1] for p,y in zip(prefixes,targets)]
    width = max(map(len,sequences))
    ids = torch.full((len(caches),width),pad_token_id,dtype=torch.long,device=device)
    mask = torch.zeros_like(ids)
    for i,row in enumerate(sequences):
        ids[i,:len(row)] = torch.tensor(row,device=device)
        mask[i,:len(row)] = 1
    if carrier == 'soft_prompt':
        hidden = adapter.backbone.model(**adapter.prepare(ids,mask)).last_hidden_state
        prefix_offset = len(adapter.prompt)
    else:
        hidden = adapter.hidden_states(ids,mask)
        prefix_offset = 0
    losses = []
    for i,(prefix,target,cache) in enumerate(zip(prefixes,targets,caches)):
        start = len(prefix)-1+prefix_offset
        selected = hidden[i,start:start+len(target)]
        if selected.shape[0] != len(target):
            raise ValueError('full target hidden-state alignment failed')
        total = selected.new_zeros((),dtype=torch.float32)
        if failure_v2:
            if think_end_id is None or target.count(think_end_id) != 1:
                raise ValueError('exactly one thinking boundary required')
            boundary = target.index(think_end_id)+1
            if boundary == len(target):
                raise ValueError('action plus EOS required after thinking boundary')
        for offset in range(0,len(target),128):
            end = min(offset+128,len(target))
            logits = adapter.backbone.lm_head(selected[offset:end])
            teacher = {key:cache[key][offset:end].to(device) for key in
                       ('top_ids','top_logits','log_normalizer','tail_logprob')}
            if failure_v2:
                values = forward_partition_kl(logits,teacher)
                positions = torch.arange(offset,end,device=device)
                weights = torch.where(positions < boundary, 0.5/boundary, 0.5/(len(target)-boundary))
                total = total+(values*weights).sum()
            else:
                total = total+reverse_partition_kl(logits,teacher).sum()
        losses.append(total if failure_v2 else total/len(target))
    return torch.stack(losses)


def failure_anchor_objective(failure_losses, anchor_losses, anchor_weight):
    """Separate state means preserve lambda regardless of anchor pool size."""
    if failure_losses.numel()==0 or anchor_weight<0:
        raise ValueError('failure examples and nonnegative weight required')
    result = failure_losses.mean()
    if anchor_weight:
        if anchor_losses is None or anchor_losses.numel()==0:
            raise ValueError('positive weight requires anchor examples')
        result = result+anchor_weight*anchor_losses.mean()
    return result
