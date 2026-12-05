"""Explicit Top-K-plus-tail approximation of reverse token KL.

The cached teacher's K token IDs and one complementary tail bucket define a
partition of the vocabulary. KL is computed on this K+1 categorical space,
student || teacher. This is a lower bound to full-vocabulary reverse KL, not
an exact full KL and not a renormalized Top-K loss. Gradients reach tail logits.
"""
import torch


def topk_teacher_cache(logits, k=64):
    if not 1 <= k < logits.shape[-1]:
        raise ValueError("Top-K cache requires a nonempty complement")
    values, ids = torch.topk(logits.float(), k, dim=-1)
    normalizer = torch.logsumexp(logits.float(), dim=-1)
    tail_logits = logits.float().clone().scatter(-1, ids, -torch.inf)
    tail_logprob = torch.logsumexp(tail_logits, dim=-1) - normalizer
    return {'top_ids': ids, 'top_logits': values,
            'log_normalizer': normalizer, 'tail_logprob': tail_logprob}


def reverse_partition_kl(student_logits, cache):
    """Return one differentiable KL value per supervised token, no reduction."""
    student = student_logits.float()
    ids = cache['top_ids'].long()
    normalizer = torch.logsumexp(student, dim=-1)
    selected = student.gather(-1, ids) - normalizer.unsqueeze(-1)
    tail = torch.logsumexp(student.scatter(-1, ids, -torch.inf), dim=-1) - normalizer
    student_logprobs = torch.cat((selected, tail.unsqueeze(-1)), dim=-1)
    teacher_selected = cache['top_logits'].float() - cache['log_normalizer'].float().unsqueeze(-1)
    teacher_logprobs = torch.cat((teacher_selected, cache['tail_logprob'].float().unsqueeze(-1)), dim=-1)
    # Underflowed zero student probabilities contribute exactly zero.
    probabilities = student_logprobs.exp()
    terms = probabilities * (student_logprobs - teacher_logprobs)
    terms = torch.where(probabilities > 0, terms, torch.zeros_like(terms))
    return terms.sum(-1)


@torch.no_grad()
def cache_full_sequences(backbone, prefixes, targets, *, pad_token_id, k=64, chunk_tokens=128):
    """Teacher-force every generated token, including reasoning and final EOS.

    Left padding aligns sequence ends. Each row's last len(target) output
    positions predict that row's entire target; no action-only truncation.
    Returns CPU tensors suitable for safetensors persistence.
    """
    if not prefixes or len(prefixes)!=len(targets) or any(not x for x in prefixes+targets):
        raise ValueError('nonempty prefixes and full targets required')
    if chunk_tokens<1:raise ValueError('invalid chunk size')
    sequences=[p+y[:-1] for p,y in zip(prefixes,targets)]
    width=max(map(len,sequences));count=len(sequences);nmax=max(map(len,targets))
    if width>backbone.config.max_position_embeddings:raise ValueError('native context exceeded')
    device=backbone.get_input_embeddings().weight.device
    ids=torch.full((count,width),pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(ids)
    for i,row in enumerate(sequences):
        ids[i,-len(row):]=torch.tensor(row,device=device);mask[i,-len(row):]=1
    backbone.eval()
    output=backbone(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False,logits_to_keep=nmax)
    cached=[]
    for index,target in enumerate(targets):
        logits=output.logits[index,-len(target):,:]
        parts=[]
        for start in range(0,len(target),chunk_tokens):
            piece=topk_teacher_cache(logits[start:start+chunk_tokens],k=k)
            parts.append({key:value.cpu() for key,value in piece.items()})
        row={key:torch.cat([part[key] for part in parts]) for key in parts[0]}
        row['target_ids']=torch.tensor(target,dtype=torch.long)
        if row['top_ids'].shape[0]!=len(target):raise ValueError('target cache alignment failed')
        cached.append(row)
    return cached


def forward_partition_kl(student_logits, cache):
    """Teacher || student KL on cached Top-K plus the complementary tail.

    Teacher entropy is constant: gradients equal partition soft cross-entropy.
    Bounded logit gradients do not imply bounded adapter parameter gradients.
    """
    student = student_logits.float()
    ids = cache['top_ids'].long()
    normalizer = torch.logsumexp(student, dim=-1)
    selected = student.gather(-1, ids) - normalizer.unsqueeze(-1)
    tail = torch.logsumexp(student.scatter(-1, ids, -torch.inf), dim=-1) - normalizer
    student_logprobs = torch.cat((selected, tail.unsqueeze(-1)), dim=-1)
    teacher_selected = cache['top_logits'].float() - cache['log_normalizer'].float().unsqueeze(-1)
    teacher_logprobs = torch.cat((teacher_selected, cache['tail_logprob'].float().unsqueeze(-1)), dim=-1)
    probability = teacher_logprobs.exp()
    terms = probability * (teacher_logprobs - student_logprobs)
    return torch.where(probability > 0, terms, torch.zeros_like(terms)).sum(-1)
