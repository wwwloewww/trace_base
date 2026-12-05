"""Left-padded resident inference with an independent sampling RNG per example."""
import torch


@torch.no_grad()
def sampled_batch_decode(backbone, sequences, *, eos_token_ids, seeds,
                         max_new_tokens=4096, pad_token_id, observer=None):
    if not sequences or len(sequences)!=len(seeds) or any(not row for row in sequences):
        raise ValueError('nonempty sequences and one seed per row required')
    if not 1 <= max_new_tokens <= 4096:
        raise ValueError('unsupported output budget')
    device=backbone.get_input_embeddings().weight.device
    width=max(map(len,sequences)); batch=len(sequences)
    if width+max_new_tokens>backbone.config.max_position_embeddings:
        raise ValueError('context plus output reservation exceeds native limit')
    ids=torch.full((batch,width),pad_token_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,row in enumerate(sequences):
        ids[i,-len(row):]=torch.tensor(row,device=device);mask[i,-len(row):]=1
    positions=(mask.cumsum(-1)-1).clamp_min(0)
    generators=[torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    generated=[[] for _ in sequences];finished=[False]*batch;stop=set(eos_token_ids)
    prepared={'input_ids':ids,'attention_mask':mask,'position_ids':positions,'use_cache':True}
    backbone.eval()
    for step in range(max_new_tokens):
        # Qwen3 accepts logits_to_keep; avoid materializing [batch,prefix,vocab].
        result=backbone(**prepared,logits_to_keep=1)
        logits=result.logits[:,-1,:].float()
        if not torch.isfinite(logits).all():raise ValueError('nonfinite batch logits')
        values,indices=torch.topk(logits/0.6,min(20,logits.shape[-1]),dim=-1)
        probabilities=values.softmax(-1)
        probabilities.masked_fill_(probabilities.cumsum(-1)-probabilities>=0.95,0)
        tokens=torch.full((batch,1),pad_token_id,dtype=torch.long,device=device)
        was_active=[not value for value in finished]
        for i in range(batch):
            if finished[i]:continue
            choice=torch.multinomial(probabilities[i],1,generator=generators[i])
            token=int(indices[i].gather(0,choice).item());tokens[i,0]=token
            generated[i].append(token)
            if token in stop:finished[i]=True
        if observer is not None and (step%64==0 or all(finished) or step+1==max_new_tokens):
            observer(step+1,[len(row) for row in generated],list(finished))
        if all(finished):break
        mask=torch.cat((mask,torch.tensor(was_active,dtype=mask.dtype,device=device)[:,None]),dim=-1)
        positions=(mask.sum(-1)-1).clamp_min(0)[:,None]
        prepared={'input_ids':tokens,'attention_mask':mask,'position_ids':positions,
                  'past_key_values':result.past_key_values,'use_cache':True}
    return [{'token_ids':row,'finish_reason':'stop' if done else 'length',
             'input_positions':len(original)} for row,done,original in zip(generated,finished,sequences)]
