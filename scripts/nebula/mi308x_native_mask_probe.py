"""Weight-free real variable-length Qwen3/GQA SDPA backend compatibility probe."""
import argparse,json,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 import common_io
 import torch,transformers
 from torch.nn.attention import sdpa_kernel,SDPBackend
 from transformers import Qwen3Config,Qwen3ForCausalLM
 from trace_base.batched_generation import sampled_batch_decode
 assert torch.version.hip and torch.cuda.device_count()==1 and '308' in torch.cuda.get_device_name(0)
 torch.manual_seed(20261203)
 config=Qwen3Config(vocab_size=128,hidden_size=512,intermediate_size=1024,num_hidden_layers=2,num_attention_heads=64,num_key_value_heads=8,head_dim=128,max_position_embeddings=256,attention_dropout=0.,bos_token_id=1,eos_token_id=2,pad_token_id=0)
 config._attn_implementation='sdpa';model=Qwen3ForCausalLM(config).to(device='cuda:0',dtype=torch.bfloat16).eval()
 sequences=[list(range(3,35)),list(range(8,25))]
 report={'scope':'synthetic_tiny_qwen3_native_backend_mask_compatibility_not_teacher_quality','runtime':{'torch':torch.__version__,'hip':torch.version.hip,'transformers':transformers.__version__},'device':torch.cuda.get_device_name(0),'config':config.to_dict(),'batch_size':2,'input_lengths':list(map(len,sequences)),'decode_tokens':8,'mask_policy':'left padding retained in real model path; never delete or replace mask','backends':[]}
 for name in ('MATH','EFFICIENT_ATTENTION','FLASH_ATTENTION','CUDNN_ATTENTION'):
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.monotonic();row={'backend':name}
  try:
   with sdpa_kernel(getattr(SDPBackend,name)):
    outputs=sampled_batch_decode(model,sequences,eos_token_ids=[],seeds=[101,102],max_new_tokens=8,pad_token_id=0)
   torch.cuda.synchronize();assert all(len(r['token_ids'])==8 for r in outputs)
   row.update(status='passed_prefill_and_multistep_decode',outputs=outputs,seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated())
  except Exception as exc:row.update(status='unavailable_or_failed',error_type=type(exc).__name__,error=str(exc)[:1000])
  report['backends'].append(row);(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'backend':name,'status':row['status']}),flush=True)
if __name__=='__main__':main()
