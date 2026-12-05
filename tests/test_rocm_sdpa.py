import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from transformers.integrations import sdpa_attention
from trace_base.rocm_sdpa import enable_explicit_kv_repeat


class ExplicitKVRepeat(unittest.TestCase):
    def test_native_gqa_equivalence_with_and_without_mask(self):
        original=sdpa_attention.use_gqa_in_sdpa
        try:
            enable_explicit_kv_repeat()
            torch.manual_seed(43)
            module=SimpleNamespace(num_key_value_groups=4,is_causal=True)
            for masked in (False,True):
                q=torch.randn(1,4,5,8,requires_grad=True)
                k=torch.randn(1,1,5,8,requires_grad=True)
                v=torch.randn(1,1,5,8,requires_grad=True)
                mask=torch.ones(5,5,dtype=torch.bool).tril()[None,None] if masked else None
                expected=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=not masked,enable_gqa=True)
                actual,_=sdpa_attention.sdpa_attention_forward(module,q,k,v,mask)
                actual=actual.transpose(1,2)
                self.assertTrue(torch.allclose(actual,expected,atol=1e-6))
                expected_grads=torch.autograd.grad(expected.square().sum(),(q,k,v),retain_graph=True)
                actual_grads=torch.autograd.grad(actual.square().sum(),(q,k,v))
                self.assertTrue(all(torch.allclose(a,b,atol=2e-6) for a,b in zip(actual_grads,expected_grads)))
        finally:
            sdpa_attention.use_gqa_in_sdpa=original


if __name__=='__main__':unittest.main()
