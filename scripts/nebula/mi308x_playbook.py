"""One offline, train-only Qwen3-8B generation; length-only deterministic rendering."""
import argparse,hashlib,json,time
from pathlib import Path

INSTRUCTION='''Distill reusable ALFWorld decision rules ONLY from the provided training corrections.
Return one valid JSON object and nothing else, with keys "compact" and "families".
compact must contain EXACTLY 12 cross-family rules. families must contain EXACTLY
four keys Clean, Heat, Cool, PickTwo, each with EXACTLY 7 family-specific rules.
Each rule is an object with "principle" (one short imperative sentence, 10-18 words)
and "explanation" (40-60 words of concrete operational advice grounded in evidence).
Avoid task identifiers, memorized object/location answers and unsupported commands.
Prioritize matching required object types, evidence-based search, object possession,
state-changing interactions, correct receptacles, finishing all requirements and
escaping repeated navigation. Distinguish Clean/Heat/Cool and collecting two objects.
No task-family labels will be provided at inference: the entire fixed playbook is
always included. Principles should be self-contained; explanations are optional
clarification. This is a single offline distillation, not an interactive optimization.
Training corrections:\n'''

def render(bank,tokenizer):
    assert len(bank['compact'])==12 and set(bank['families'])=={'Clean','Heat','Cool','PickTwo'}
    assert all(len(bank['families'][f])==7 for f in bank['families'])
    results={}
    for name,lo,hi in [('compact',400,600),('family',1200,1500)]:
        groups=[('General decisions',bank['compact'])] if name=='compact' else [(f,bank['families'][f]) for f in ('Clean','Heat','Cool','PickTwo')]
        rows=[(heading,index,row) for heading,values in groups for index,row in enumerate(values,1)]
        assert all(isinstance(row.get(k),str) and row[k].strip() for _,_,row in rows for k in ('principle','explanation'))
        included=set()
        def text():
            lines=['Use the following experience-based decision principles when relevant.']
            for heading,values in groups:
                lines.append('\n'+heading+':')
                for i,row in enumerate(values,1):
                    lines.append(f'{i}. '+row['principle'].strip()+(' '+row['explanation'].strip() if (heading,i) in included else ''))
            return '\n'.join(lines)+'\n'
        for heading,index,row in rows:
            if len(tokenizer.encode(text(),add_special_tokens=False))>=lo:break
            included.add((heading,index))
            if len(tokenizer.encode(text(),add_special_tokens=False))>hi:included.remove((heading,index))
        body=text();count=len(tokenizer.encode(body,add_special_tokens=False))
        if name=='family' and count<lo:
            # Formatting-only recovery: reuse the SAME single generated bank,
            # never ask for another generation or inspect validation outcomes.
            body+='\nCross-family decision checks:\n'
            for index,row in enumerate(bank['compact'],1):
                addition=f'{index}. '+row['principle'].strip()+' '+row['explanation'].strip()+'\n'
                proposed=body+addition
                if len(tokenizer.encode(proposed,add_special_tokens=False))<=hi:body=proposed
                if len(tokenizer.encode(body,add_special_tokens=False))>=lo:break
            count=len(tokenizer.encode(body,add_special_tokens=False))
        assert lo<=count<=hi,(name,count,'Frozen format gate failed; no evaluation allowed')
        results[name]={'text':body,'tokens':count,'sha256':hashlib.sha256(body.encode()).hexdigest(),
            'rules':len(rows),'renderer':'all principles, explanations in fixed order until minimum token count; no score access'}
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--api-base-url',default='');a=p.parse_args()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from trace_base.rocm_sdpa import enable_explicit_kv_repeat
    enable_explicit_kv_repeat();torch.set_num_threads(2);torch.manual_seed(17)
    assert 'MI308X' in torch.cuda.get_device_name(0)
    corpus=(a.repo_dir/'training-corrections.json').read_text();rows=json.loads(corpus);assert len(rows)==182
    tokenizer=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(a.model_dir,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa',local_files_only=True).eval()
    messages=[{'role':'user','content':INSTRUCTION+corpus}]
    prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ids=tokenizer(prompt,return_tensors='pt').to(model.device)
    assert ids.input_ids.shape[-1]+8192<=40960
    from torch.nn.attention import sdpa_kernel,SDPBackend
    start=time.monotonic()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        output=model.generate(**ids,max_new_tokens=8192,do_sample=False)
    raw=tokenizer.decode(output[0,ids.input_ids.shape[-1]:],skip_special_tokens=True).strip()
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/'raw-generation.txt').write_text(raw)
    if raw.startswith('```'):raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
    bank=json.loads(raw);result=render(bank,tokenizer)
    for name,row in result.items():(a.output_dir/f'playbook-{name}.txt').write_text(row['text'])
    metadata={'playbooks':result,'generation_calls':1,'external_api_calls':0,'seed':17,'thinking':False,
        'greedy':True,'max_new_tokens':8192,'input_tokens':ids.input_ids.shape[-1],'generated_tokens':output.shape[-1]-ids.input_ids.shape[-1],
        'corpus_sha256':hashlib.sha256(corpus.encode()).hexdigest(),'seconds':time.monotonic()-start,
        'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'transformers':__import__('transformers').__version__,
        'evaluation_data_read':False,'passed':True}
    (a.output_dir/'completed.json').write_text(json.dumps(metadata,indent=2)+'\n')

if __name__=='__main__':main()
