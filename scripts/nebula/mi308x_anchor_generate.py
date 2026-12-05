"""Generate full-thinking corrections on frozen training prefixes; no acceptance claims."""
import argparse
import json
from pathlib import Path
import re
import time


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--backend',choices=('math','efficient'),default='math'); p.add_argument('--repo-dir',type=Path,required=True); p.add_argument('--batch-size',type=int,default=1); args=p.parse_args()
    if not 1<=args.batch_size<=32:raise ValueError('invalid batch size')
    import common_io  # platform initialization before torch
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from trace_base.soft_prompt import FrozenSoftPrompt
    from trace_base.generation import student_turn,split_thinking_completion,parse_student_action
    from trace_base.batched_generation import sampled_batch_decode
    from trace_base.tokenization import render_context
    from mi308x_smoke import verify_assets
    assert torch.version.hip and torch.cuda.device_count()==1
    assert '308' in torch.cuda.get_device_name(0)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(args.backend=='efficient');torch.backends.cuda.enable_math_sdp(args.backend=='math')
    verify_assets(args.model_dir,args.repo_dir)
    rows=[json.loads(line) for line in args.inputs.read_text().splitlines()]
    assert rows and all(r['split']=='train_demo' for r in rows)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True,trust_remote_code=False)
    backbone=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    wrapper=FrozenSoftPrompt(backbone,256,seed=17,special_token_ids=tokenizer.all_special_ids,system_header_ids=tokenizer.encode('<|im_start|>system\n',add_special_tokens=False))
    generated_batches={}
    # Longest-first grouping reduces padding without selecting by outcomes.
    rendered={r['probe_id']:render_context(tokenizer,r['student_messages'],r['tools'],enable_thinking=True) for r in rows}
    encoded={key:tokenizer.encode(value,add_special_tokens=False) for key,value in rendered.items()}
    ordered=sorted(rows,key=lambda r:len(encoded[r['probe_id']]),reverse=True)
    stop=backbone.generation_config.eos_token_id
    stop=[stop] if isinstance(stop,int) else list(stop or [])
    if tokenizer.eos_token_id not in stop:stop.append(tokenizer.eos_token_id)
    if args.batch_size>1:
        for offset in range(0,len(ordered),args.batch_size):
            batch=ordered[offset:offset+args.batch_size]
            torch.cuda.reset_peak_memory_stats();start=time.monotonic()
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION if args.backend=='efficient' else SDPBackend.MATH):
                outputs=sampled_batch_decode(backbone,[encoded[r['probe_id']] for r in batch],eos_token_ids=stop,seeds=[r['sampling_seed'] for r in batch],max_new_tokens=4096,pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            metadata={'batch_size':len(batch),'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
            for row,output in zip(batch,outputs):generated_batches[row['probe_id']]=(output,metadata)
    for row in rows:
        result={'probe_id':row['probe_id'],'id':row['id'],'skill':row['skill'],'started_at':time.time(),'status':'generation_pending',
                'model_id':'Qwen/Qwen3-8B','attention_backend':args.backend,'purpose':'bare_success_anchor','sampling_seed':row['sampling_seed']}
        try:
            text=render_context(tokenizer,row['student_messages'],row['tools'],enable_thinking=True)
            if args.batch_size==1:
                turn=student_turn(wrapper,tokenizer,row['student_messages'],row['tools'],call_id_prefix=row['probe_id'],use_prompt=False,max_new_tokens=4096,max_length='model',enable_thinking=True,sampling={'temperature':0.6,'top_p':0.95,'top_k':20},sampling_seed=row['sampling_seed'])
            else:
                generation,batch_metadata=generated_batches[row['probe_id']]
                result['batch_metadata']=batch_metadata
                result['generation']=generation
                if generation['finish_reason']!='stop':raise ValueError('truncated teacher action')
                decoded=tokenizer.decode(generation['token_ids'][:-1],skip_special_tokens=False)
                _,action=split_thinking_completion(decoded,prompt_has_open_think=text.rstrip().endswith('<think>'))
                turn={'generation':generation,'message':parse_student_action(action,call_id_prefix=row['probe_id'])}
            ids=turn['generation']['token_ids'];raw=tokenizer.decode(ids[:-1],skip_special_tokens=False)
            prompt_open=text.rstrip().endswith('<think>')
            reasoning,action=split_thinking_completion(raw,prompt_has_open_think=prompt_open)
            # Exact generated IDs and the prompt are retained separately: if the
            # template supplies <think>, do not invent an extra generated token.
            full=('<think>' if prompt_open else '')+raw
            result.update(status='generated_requires_action_validation',generation=turn['generation'],message=turn['message'],
                generated_text=raw,full_thinking_and_action=full,prompt_has_open_think=prompt_open,
                teacher_input_ids=tokenizer.encode(text,add_special_tokens=False),
                meta_word_hits=sorted(set(re.findall(r'\b(?:hindsight|hint|hints|rule|rules|package|packages|privileged|guidance)\b',reasoning,re.I))))
        except Exception as exc:
            result.update(status='generation_failed',error_type=type(exc).__name__,error=str(exc),diagnostics=getattr(exc,'generation_diagnostics',None))
        result['finished_at']=time.time()
        (args.output_dir/(row['probe_id']+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({'probe_id':row['probe_id'],'status':result['status']}),flush=True)
        import io,tarfile,urllib.request
        transfer=json.loads((args.repo_dir/'private-transfer.json').read_text())
        snapshot=io.BytesIO()
        with tarfile.open(fileobj=snapshot,mode='w:gz') as archive:archive.add(args.output_dir,arcname='output/anchors')
        try:
            req=urllib.request.Request(transfer['result_put'],data=snapshot.getvalue(),method='PUT',headers={'Content-Type':'application/octet-stream'})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=30) as response:assert response.status in (200,201,204)
        except Exception:print('{"snapshot_upload":"failed"}',flush=True)

    (args.output_dir/'complete.json').write_text(json.dumps({'rows':len(rows),'semantic_correction_validation':'pending'}))

if __name__=='__main__':main()
