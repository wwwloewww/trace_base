import torch
from types import SimpleNamespace
from dormant_kv.benchmark_decision_focused import decision_weights,validate_df_registry,GROUPS,POOL_SHA,VARIANT
import pytest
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


def test_df_registry_cannot_select_other_carriers_or_old_output_paths(tmp_path):
    registry={'experiment_variant':VARIANT,'pool_manifest_sha256':POOL_SHA,'base_selection_sha256':'a',
        'split_sha256':'b','all_final_checkpoints_frozen':True,'dev_selection_used':False,
        'groups':{name:{'kind':'lora'if key.endswith('lora')else'kv','path':str(tmp_path/'training'/key/'final.safetensors'),
            'final_checkpoint_only':True}for key,name in GROUPS.items()}}
    assert len(validate_df_registry(registry,base_sha='a',split_sha='b',root=tmp_path))==3
    registry['groups']['DF-Dormant KV M1']['path']=str(tmp_path/'old-M1/final.safetensors')
    with pytest.raises(ValueError):validate_df_registry(registry,base_sha='a',split_sha='b',root=tmp_path)


def test_exact_paired_statistics():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/modern_report_bfcl_df.py'
    spec=importlib.util.spec_from_file_location('df_report',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    bare={str(i):False for i in range(120)};other=dict(bare)
    for i in range(6):other[str(i)]=True
    r=module.paired(bare,other)
    assert r['wins']==6 and r['losses']==0 and r['exact_mcnemar_p']==.03125
    assert r['independent_task_clusters']==120
    assert module.paired(bare,bare)['paired_task_bootstrap_95_CI_pp']==[0.,0.]
