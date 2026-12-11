import torch
from types import SimpleNamespace
from dormant_kv.benchmark_decision_focused import decision_weights
from dormant_kv.online_distill import completion_forward_kl


class Tiny(torch.nn.Module):
    def __init__(self,offset):super().__init__();self.p=torch.nn.Parameter(torch.tensor([offset,0.,0.]))
    def forward(self,*,input_ids,use_cache,logits_to_keep):
        return SimpleNamespace(logits=self.p.expand(1,logits_to_keep,3))


def test_closing_marker_is_low_weight_but_decision_and_eos_are_full():
    w,d=decision_weights(torch.tensor([1,9,2,0]),9)
    torch.testing.assert_close(w,torch.tensor([.05,.05,1.,1.]));assert d['think_closed']and d['decision_tokens']==2


def test_unclosed_completion_keeps_five_percent_loss_and_gradient():
    s=Tiny(1.);t=Tiny(0.);prompt=torch.tensor([0]);completion=torch.tensor([1,2,0])
    w,d=decision_weights(completion,9);assert not d['think_closed']
    full=completion_forward_kl(s,t,prompt,prompt,completion);full.backward();g=s.p.grad.clone();s.p.grad=None
    weighted=completion_forward_kl(s,t,prompt,prompt,completion,token_weights=w);weighted.backward()
    torch.testing.assert_close(weighted,full*.05);torch.testing.assert_close(s.p.grad,g*.05)


def test_uniform_dorm_weights_are_exactly_the_original_objective():
    s=Tiny(1.);t=Tiny(0.);p=torch.tensor([0]);c=torch.tensor([1,0])
    a=completion_forward_kl(s,t,p,p,c);b=completion_forward_kl(s,t,p,p,c,token_weights=torch.ones(2))
    torch.testing.assert_close(a,b,rtol=0,atol=0)
