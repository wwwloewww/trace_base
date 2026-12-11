"""Python 3.10 CUDA child, JSON-lines pipe only; no tau2 or network imports."""
import json,os,sys,time,traceback
from pathlib import Path


def main():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    # Frozen inference only: Flash forward is deterministic. Math's float32
    # attention matrix exhausted the pair-capable GPU's remaining memory.
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False)
    paths=json.loads(os.environ['TAU2_LOCAL_MODEL_PATHS']);models={};tokenizers={}
    if torch.cuda.mem_get_info()[0]<100*1024**3:raise RuntimeError('Need 100 GiB free for resident 14B+32B pair')
    for name,path in paths.items():
        if not Path(path).is_dir():raise FileNotFoundError(path)
        tokenizers[name]=AutoTokenizer.from_pretrained(path,local_files_only=True)
        models[name]=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda'},local_files_only=True).to('cuda').eval().requires_grad_(False)
        print(json.dumps({'model_loaded':name,'free_bytes':torch.cuda.mem_get_info()[0]}),file=sys.stderr,flush=True)
    print(json.dumps({'ready':True,'models':list(models),'torch':torch.__version__,'device':torch.cuda.get_device_name(0),'attention_backend':'native_flash_only_sdpa','strict_determinism':True}),flush=True)
    for line in sys.stdin:
        try:
            r=json.loads(line);name=r['model'];model=models[name];tokenizer=tokenizers[name]
            if r.get('op')=='close':break
            thinking=bool(r.get('thinking',False));maximum=r['max_new_tokens']
            if not 1<=maximum<=4096:raise ValueError('Per-step cap outside frozen local protocol')
            inputs=tokenizer.apply_chat_template(r['messages'],tools=r.get('tools'),tokenize=True,add_generation_prompt=True,
                enable_thinking=thinking,return_dict=True,return_tensors='pt').to('cuda')
            if inputs.input_ids.shape[1]+maximum>model.config.max_position_embeddings:raise ValueError('Context exceeds native fixed model capacity; no truncation applied')
            config={'do_sample':True,'temperature':.6,'top_p':.95,'top_k':20}if thinking else{'do_sample':False}
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(r['seed'])
                with torch.inference_mode():
                    output=model.generate(**inputs,**config,max_new_tokens=maximum,use_cache=True,pad_token_id=tokenizer.eos_token_id)
            ids=output[0,inputs.input_ids.shape[1]:].tolist();raw=tokenizer.decode(ids,skip_special_tokens=False)
            result={'text':raw,'token_ids':ids,'prompt_tokens':inputs.input_ids.shape[1],
                    'thinking':thinking,'think_closed':not thinking or '</think>'in raw,
                    'truncated':len(ids)>=maximum,'model':name,'seed':r['seed']}
            del inputs,output
            print(json.dumps({'result':result}),flush=True)
        except Exception as e:
            traceback.print_exc(file=sys.stderr);print(json.dumps({'error':type(e).__name__,'detail':str(e)}),flush=True)

if __name__=='__main__':main()
