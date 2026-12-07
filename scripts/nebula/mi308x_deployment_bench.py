"""Single-GPU heterogeneous-module systems benchmark, never a capability evaluation."""
import argparse,gc,json,statistics,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

def quantiles(values):
    ordered=sorted(values)
    def q(p):
        pos=(len(ordered)-1)*p;i=int(pos);return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*(pos-i)
    return {'median':statistics.median(values),'q25':q(.25),'q75':q(.75),'iqr':q(.75)-q(.25)}

class GroupedLoRA(nn.Module):
    def __init__(self,base,a,b,count):
        super().__init__();self.base=base
        # Independent owned banks; nonzero distinct updates, not aliases or one shared adapter.
        self.register_buffer('a',a.to(base.weight.device,dtype=base.weight.dtype)[None].repeat(count,1,1))
        self.register_buffer('b',torch.stack([b*(1+.01*i) for i in range(count)]).to(base.weight.device,dtype=base.weight.dtype))
    def forward(self,x):
        assert x.shape[0]==len(self.a)
        return self.base(x)+torch.bmm(torch.bmm(x,self.a.transpose(1,2)),self.b.transpose(1,2))*2

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--api-base-url',default='');a=p.parse_args()
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from safetensors.torch import load_file
    from trace_base.rocm_sdpa import enable_explicit_kv_repeat
    enable_explicit_kv_repeat();torch.set_num_threads(2);torch.manual_seed(17)
    assert 'MI308X' in torch.cuda.get_device_name(0)
    tokenizer=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(a.model_dir,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa',local_files_only=True).requires_grad_(False).eval()
    ordinary=tokenizer.encode('Explain the reasoning carefully using the evidence provided. '*100,add_special_tokens=False)
    base=torch.tensor(ordinary[:512],device='cuda',dtype=torch.long);assert base.numel()==512
    books={name:(a.model_dir/f'playbook-{name}.txt').read_text() for name in ('compact','family')}
    kv=load_file(a.model_dir/'kv.safetensors');lora=load_file(a.model_dir/'lora.safetensors')
    targets=[(name,module) for name,module in model.named_modules() if name.rsplit('.',1)[-1] in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')]
    assert len(targets)==36*7
    def set_module(name,module):parent,attribute=name.rsplit('.',1);setattr(model.get_submodule(parent),attribute,module)
    output=[];a.output_dir.mkdir(parents=True,exist_ok=True)
    for method in ('bare','kv','lora-grouped','lora-merged-upper','text-compact','text-family'):
        for count in (1,8,32):
            wrappers=[];backups={};banks=None
            if method=='lora-grouped':
                for name,module in targets:
                    wrapped=GroupedLoRA(module,lora['backbone.'+name+'.lora_a'],lora['backbone.'+name+'.lora_b'],count)
                    set_module(name,wrapped);wrappers.append((name,wrapped))
            elif method=='lora-merged-upper':
                for name,module in targets:
                    backups[name]=module.weight.detach().cpu().clone()
                    update=lora['backbone.'+name+'.lora_b'].float()@lora['backbone.'+name+'.lora_a'].float()*2
                    with torch.no_grad():module.weight.copy_((module.weight.float()+update.to('cuda')).to(module.weight.dtype))
            elif method=='kv':
                banks={key:torch.stack([(value.float()*(1+.01*i)).to(torch.bfloat16) for i in range(count)]).to('cuda') for key,value in kv.items()}
                assert all(not torch.equal(banks['keys'][i],banks['keys'][j]) for i in range(count) for j in range(i))
            prefix=32 if method=='kv' else 0
            if method.startswith('text-'):
                name=method.split('-',1)[1]
                # The fixed playbook is a real system turn; the common request remains 512 tokens.
                systems=[tokenizer.encode('<|im_start|>system\n'+f'Skill instance {i:02d}.\n'+books[name]+'<|im_end|>\n',add_special_tokens=False) for i in range(count)]
                assert len({len(s) for s in systems})==1
                ids=torch.stack([torch.cat((torch.tensor(s,device='cuda'),base)) for s in systems])
            else:ids=base[None].repeat(count,1)
            length=ids.shape[1]
            def iteration():
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                cache=DynamicCache(config=model.config)
                if banks is not None:
                    for layer in range(36):cache.update(banks['keys'][:,layer],banks['values'][:,layer],layer)
                mask=torch.ones(count,length+prefix,device='cuda',dtype=torch.long)
                positions=torch.arange(prefix,prefix+length,device='cuda')
                first=model(input_ids=ids,attention_mask=mask,position_ids=positions[None].expand(count,-1),
                    cache_position=positions,past_key_values=cache,use_cache=True,logits_to_keep=1)
                token=first.logits[:,-1].argmax(-1,keepdim=True);cache=first.past_key_values
                torch.cuda.synchronize();prefill=time.perf_counter()-start;start=time.perf_counter()
                for step in range(63):
                    position=prefix+length+step
                    mask=torch.ones(count,position+1,device='cuda',dtype=torch.long)
                    result=model(input_ids=token,attention_mask=mask,position_ids=torch.full((count,1),position,device='cuda'),
                        cache_position=torch.tensor([position],device='cuda'),past_key_values=cache,use_cache=True,logits_to_keep=1)
                    token=result.logits[:,-1].argmax(-1,keepdim=True);cache=result.past_key_values
                torch.cuda.synchronize();decode=time.perf_counter()-start
                return {'prefill_ms':prefill*1000,'decode_tokens_per_second':count*63/decode,
                    'decode_ms':decode*1000,'peak_allocated_GB':torch.cuda.max_memory_allocated()/1e9,
                    'end_to_end_ms':(prefill+decode)*1000}
            from torch.nn.attention import sdpa_kernel,SDPBackend
            with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                for _ in range(3):iteration()
                measurements=[iteration() for _ in range(10)]
            row={'method':method,'K':count,'batch_size':count,'base_input_tokens':512,'actual_input_tokens':length,
                'generated_tokens_per_request':64,'decode_tokens_measured_per_request':63,
                'warmups':3,'measured_repetitions':10,'measurements':measurements,
                'summary':{key:quantiles([r[key] for r in measurements]) for key in measurements[0]},
                'distinct_module_instances':count if method in ('kv','lora-grouped') or method.startswith('text-') else 0,
                'bank_design':'frozen learned module with deterministic distinct scaled copies for system-cost stress; not 32 trained skills',
                'merged_reference_only':method=='lora-merged-upper'}
            output.append(row);(a.output_dir/'results.json').write_text(json.dumps(output,indent=2)+'\n')
            for name,wrapped in wrappers:set_module(name,wrapped.base)
            for name,backup in backups.items():
                with torch.no_grad():model.get_submodule(name).weight.copy_(backup)
            del wrappers,backups,banks;gc.collect();torch.cuda.empty_cache()
            print(json.dumps({'method':method,'K':count,'summary':row['summary']}),flush=True)
    for row in output:
        reference=next(r for r in output if r['method']=='bare' and r['K']==row['K'])
        row['relative_to_bare']={key:row['summary'][key]['median']/reference['summary'][key]['median']-1 for key in ('prefill_ms','end_to_end_ms','peak_allocated_GB')}
        row['decode_throughput_ratio']=row['summary']['decode_tokens_per_second']['median']/reference['summary']['decode_tokens_per_second']['median']
    (a.output_dir/'results.json').write_text(json.dumps(output,indent=2)+'\n')
    metadata={'passed':True,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':transformers.__version__,
        'hardware':'single MI308X','BF16':True,'attention':'sdpa','external_api_calls':0,'configuration_search':False,
        'single_skill_disk_MB':{'kv':(a.model_dir/'kv.safetensors').stat().st_size/1e6,'lora':(a.model_dir/'lora.safetensors').stat().st_size/1e6,
            **{f'text-{name}':len(text.encode())/1e6 for name,text in books.items()}},
        'single_skill_runtime_MB':{'kv':sum(v.numel()*2 for v in kv.values())/1e6,'lora-grouped':sum(v.numel()*2 for v in lora.values())/1e6,
            'text':'no learned parameters; active token-cache cost included in peak memory'},
        'limitations':['Heterogeneous parameter-bank stress uses distinct synthetic module instances derived from one frozen checkpoint, not 32 separately trained capabilities.',
            'Merged LoRA is a single-adapter optimistic reference and cannot serve different adapters in one batch.',
            'Text uses independently tagged frozen compact/family playbook instances; these are not 32 independently learned rule sets.']}
    (a.output_dir/'completed.json').write_text(json.dumps(metadata,indent=2)+'\n')

if __name__=='__main__':main()
