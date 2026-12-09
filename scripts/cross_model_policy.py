"""Pinned native CUDA policy for cross-family/size ALFWorld replication."""
import json,time
from pathlib import Path

def build_policy(model_dir):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from dormant_kv.baseline import QwenPolicy
    class Policy(QwenPolicy):
        def __init__(self):
            self.torch=torch;self.max_think_tokens=512;self.prefix=None
            assert torch.cuda.is_available() and not torch.version.hip
            self.model=AutoModelForCausalLM.from_pretrained(model_dir,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval().requires_grad_(False)
            self.tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
            eos=self.model.generation_config.eos_token_id;eos=[] if eos is None else eos if isinstance(eos,list) else [eos]
            if self.tokenizer.eos_token_id is not None:eos.append(self.tokenizer.eos_token_id)
            if self.model.config.model_type=='llama':
                eot=self.tokenizer.convert_tokens_to_ids('<|eot_id|>');assert eot is not None and eot!=self.tokenizer.unk_token_id;eos.append(eot)
            self.model.generation_config.eos_token_id=sorted(set(eos));self.model.generation_config.pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        def encode(self,prompt,thinking):
            assert thinking is False,'Cross-model protocol is frozen to no-think'
            kwargs={'enable_thinking':False} if self.model.config.model_type=='qwen3' else {}
            return self.tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,
                return_dict=True,return_tensors='pt',**kwargs).to('cuda')
    return Policy()

def preflight(policy, *, domain='alfworld', query_text=None):
    import torch
    from dormant_kv.residual_kv import ResidualKVPrefix,neutral_prompt_ids
    from dormant_kv.generation import generate_with_cache,prepare_generation_inputs
    from trace_base.lora import FrozenLoRA
    model=policy.model;native_layers=model.model.layers;config=model.config;torch.manual_seed(17)
    assert 'H20' in torch.cuda.get_device_name(0) and torch.__version__=='2.6.0+cu124'
    assert __import__('transformers').__version__=='5.2.0'
    neutral=neutral_prompt_ids(policy.tokenizer,slots=32,domain=domain,model_type=config.model_type)
    neutral_ids=torch.tensor([neutral],device='cuda');query=policy.encode(query_text or 'Complete the household task. Choose an available command inside action tags.',False)
    with torch.inference_mode():native_cache=model.model(input_ids=neutral_ids,use_cache=True).past_key_values
    adapter=ResidualKVPrefix(model,neutral_ids);policy.prefix=adapter
    assert all(p.dtype==torch.float32 and not p.count_nonzero() for p in adapter.adapter_state().values())
    with torch.inference_mode():
        native=model(input_ids=query.input_ids,attention_mask=torch.cat([query.attention_mask.new_ones((1,32)),query.attention_mask],dim=-1),
            position_ids=torch.arange(32,32+query.input_ids.shape[-1],device='cuda')[None],past_key_values=native_cache,use_cache=False).logits
        actual=adapter(query.input_ids,query.attention_mask);error=float((actual-native).abs().max());assert error==0,('Native segmented logits mismatch',error)
    def six(prefix):
        inputs=prepare_generation_inputs(query.input_ids,query.attention_mask,prefix=prefix)
        generated=generate_with_cache(model,**inputs,max_new_tokens=6,do_sample=False,eos_token_id=None,forced_eos_token_id=None)[0,query.input_ids.shape[-1]:]
        assert len(generated)==6;scored=[]
        with torch.inference_mode():
            for i in range(6):
                ids=torch.cat([query.input_ids[0],generated[:i]])[None]
                logits=prefix(ids,torch.ones_like(ids)) if prefix is not None else model(input_ids=ids,use_cache=False).logits
                scored.append(int(logits[0,-1].argmax()))
        assert generated.tolist()==scored,('Full-prefix six-token alignment failed',generated.tolist(),scored)
        return generated.tolist()
    kv_tokens=six(adapter);model.model.layers=native_layers;policy.prefix=None
    lora=FrozenLoRA(model,rank=16,alpha=32,seed=17);bases={n:model.get_submodule(n).base for n in lora.adapted_names}
    with torch.no_grad():
        for name,p in lora.adapter_state().items():
            if 'lora_b' in name:p.normal_(std=.001)
    lora_tokens=six(None)
    for name,base in bases.items():parent,attribute=name.rsplit('.',1);setattr(model.get_submodule(parent),attribute,base)
    del lora,adapter;model.requires_grad_(False).eval();torch.cuda.empty_cache()
    head_dim=getattr(config,'head_dim',config.hidden_size//config.num_attention_heads)
    qk_norm=hasattr(native_layers[0].self_attn,'q_norm') or hasattr(native_layers[0].self_attn,'k_norm')
    return {'passed':True,'domain':domain,'neutral_tokens':neutral,'slots':32,'kv_parameters':2*config.num_hidden_layers*config.num_key_value_heads*32*head_dim,
        'model_type':config.model_type,'layers':config.num_hidden_layers,'kv_heads':config.num_key_value_heads,'qk_norm':qk_norm,
        'max_native_segmented_logit_error':error,'KV_six_tokens':kv_tokens,'LoRA_six_tokens':lora_tokens,
        'KV_and_LoRA_full_prefix_token_alignment':True,'eos_token_ids':model.generation_config.eos_token_id,
        'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':__import__('transformers').__version__}
