"""Measure real padded-batch throughput and memory on frozen training prefixes."""
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--asset-manifest',type=Path,required=True);args=p.parse_args()
    import common_io
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from trace_base.tokenization import render_context
    from trace_base.batched_generation import sampled_batch_decode
    import hashlib
    from torch.nn.attention import sdpa_kernel,SDPBackend
    assert torch.version.hip and torch.cuda.device_count()==1 and '308' in torch.cuda.get_device_name(0)
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(False)
    manifest=json.loads(args.asset_manifest.read_text());assert manifest['model_id']=='Qwen/Qwen3-32B' and manifest['revision']=='9216db5781bf21249d130ec9da846c4624c16137'
    assert manifest['status']=='all_assets_source_sha256_and_oss_crc64_verified'
    for name,entry in manifest['files'].items():
        path=args.model_dir/name;sha=hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(8*1024*1024),b''):sha.update(chunk)
        assert path.stat().st_size==entry['size'] and sha.hexdigest()==entry['sha256']
    args.output_dir.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(s) for s in args.inputs.read_text().splitlines()];assert all(r['split']=='train_demo' for r in rows)
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    sequences=[tok.encode(render_context(tok,r['teacher_messages'],r['tools'],enable_thinking=True),add_special_tokens=False) for r in rows]
    # Repeat the longest *real prefix* only for sizing. These are not scientific
    # correction results and never enter the teacher-acceptance denominator.
    longest=max(sequences,key=len)
    model=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').eval()
    total=torch.cuda.get_device_properties(0).total_memory
    report={'teacher_model_id':manifest['model_id'],'teacher_revision':manifest['revision'],'attention_backend':'native_rocm_flash','scope':'performance_probe_only_not_teacher_results','device':torch.cuda.get_device_name(0),'total_memory_bytes':total,'longest_input_tokens':len(longest),'decode_tokens':128,'full_output_budget':4096,'measurements':[]}
    c=model.config;head_dim=getattr(c,'head_dim',c.hidden_size//c.num_attention_heads)
    for batch in (1,2,4,8,16,32):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
        try:
            # Empty EOS set forces the measured length for comparable throughput.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                outputs=sampled_batch_decode(model,[longest]*batch,eos_token_ids=[],seeds=list(range(101,101+batch)),max_new_tokens=128,pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize();elapsed=time.monotonic()-start
            peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
            extra_kv=batch*(4096-128)*c.num_hidden_layers*c.num_key_value_heads*head_dim*2*2
            measured={'batch_size':batch,'seconds':elapsed,'tokens_per_second':sum(len(o['token_ids']) for o in outputs)/elapsed,'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved,'extra_KV_bytes_to_4096':extra_kv,'projected_allocated_bytes':peak+extra_kv,'projection_under_80_percent':peak+extra_kv<total*0.8}
            report['measurements'].append(measured);del outputs
        except torch.OutOfMemoryError:
            report['measurements'].append({'batch_size':batch,'status':'OOM'});torch.cuda.empty_cache();break
        finally:
            (args.output_dir/'batch_report.json').write_text(json.dumps(report,indent=2)+'\n')
        if not measured['projection_under_80_percent']:break
    safe=[r for r in report['measurements'] if r.get('projection_under_80_percent')]
    report['candidate_batch_size']=max(safe,key=lambda r:r['tokens_per_second'])['batch_size'] if safe else None
    report['limitation']='128-token measurement plus KV projection; full-4096 real generation must still confirm stability. Padding/kernel overhead at longer decode is not fully captured.'
    (args.output_dir/'batch_report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
