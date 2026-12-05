"""Padding-correct batched Qwen3 using native SDPA without a kernel mask.

Projection/MLP operations remain batched. For unequal lengths, attention removes
padding per row before calling native SDPA, then restores padded output positions.
It never lets real tokens attend to padding. No third-party CUDA extension.
"""
import torch
from torch.nn import functional as F


def ragged_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if kwargs.get('sliding_window') is not None:
        raise ValueError('ragged adapter supports full attention only')
    qlen,klen=query.shape[-2],key.shape[-2]
    if qlen!=1 and qlen!=klen:
        raise ValueError('only full prefill and single-token cached decode supported')
    common={'dropout_p':dropout,'scale':scaling,'enable_gqa':query.shape[1]!=key.shape[1]}
    if attention_mask is None:
        output=F.scaled_dot_product_attention(query,key,value,is_causal=qlen>1,**common)
        return output.transpose(1,2).contiguous(),None
    if attention_mask.ndim!=2 or attention_mask.shape!=(query.shape[0],klen):
        raise ValueError('requires the original two-dimensional padding mask')
    rows=[]
    for i in range(query.shape[0]):
        keep_k=torch.nonzero(attention_mask[i].bool(),as_tuple=False).flatten()
        keep_q=torch.nonzero(attention_mask[i,-qlen:].bool(),as_tuple=False).flatten()
        padded=query.new_zeros((1,query.shape[1],qlen,query.shape[-1]))
        if keep_q.numel():
            if not keep_k.numel():raise ValueError('query without valid keys')
            q=query[i:i+1].index_select(2,keep_q)
            k=key[i:i+1].index_select(2,keep_k);v=value[i:i+1].index_select(2,keep_k)
            attended=F.scaled_dot_product_attention(q,k,v,is_causal=qlen>1,**common)
            padded=padded.index_copy(2,keep_q,attended)
        rows.append(padded)
    return torch.cat(rows,dim=0).transpose(1,2).contiguous(),None


def install_ragged_sdpa(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS,flash_attention_mask
    if model.config.model_type!='qwen3' or getattr(model.config,'use_sliding_window',False):
        raise ValueError('adapter verified only for full-attention Qwen3')
    ALL_ATTENTION_FUNCTIONS.register('trace_ragged_sdpa',ragged_sdpa)
    ALL_MASK_ATTENTION_FUNCTIONS.register('trace_ragged_sdpa',flash_attention_mask)
    model.config._attn_implementation='trace_ragged_sdpa'
    return model
