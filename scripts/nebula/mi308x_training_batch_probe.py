"""Measure real cached-sequence backward batches without optimizer updates."""
import argparse,hashlib,json,gc,time
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--asset-manifest',type=Path,required=True);p.add_argument('--cache-index',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--carrier',choices=('soft_prompt','kv_prefix','lora'),required=True);a=p.parse_args()
 import common_io
 import torch
 from torch.nn.attention import sdpa_kernel,SDPBackend
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from safetensors.torch import load_file
 from trace_base.soft_prompt import FrozenSoftPrompt
 from trace_base.kv_prefix import FrozenKVPrefix
 from trace_base.lora import FrozenLoRA
 from trace_base.onpolicy_distill import soft_prompt_sequence_losses,kv_prefix_sequence_losses,lora_sequence_losses
 assert torch.version.hip and '308' in torch.cuda.get_device_name(0)
 assets=json.loads(a.asset_manifest.read_text());assert assets['model_id']=='Qwen/Qwen3-8B'
 for name,e in assets['files'].items():
  path=a.model_dir/name;assert path.stat().st_size==e['size'];h=hashlib.sha256()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  assert h.hexdigest()==e['sha256']
 tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True)
 backbone=AutoModelForCausalLM.from_pretrained(a.model_dir,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
 if a.carrier=='soft_prompt':
  adapter=FrozenSoftPrompt(backbone,256,seed=17,special_token_ids=tok.all_special_ids,system_header_ids=tok.encode('<|im_start|>system\n',add_special_tokens=False));loss_fn=soft_prompt_sequence_losses
 elif a.carrier=='kv_prefix':adapter=FrozenKVPrefix(backbone,16,seed=17);loss_fn=kv_prefix_sequence_losses
 else:adapter=FrozenLoRA(backbone,16,32,seed=17);loss_fn=lora_sequence_losses
 adapter.enable_gradient_checkpointing();adapter.train();pools={'failure':[],'anchor':[]}
 for entry in json.loads(a.cache_index.read_text())['entries']:
  path=a.cache_index.parent/entry['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'];cache=load_file(str(path));pools[entry['metadata']['kind']].append((entry['probe_id'],cache))
 for pool in pools.values():pool.sort(key=lambda item:len(item[1]['student_input_ids'])+len(item[1]['target_ids']),reverse=True)
 a.output_dir.mkdir(parents=True,exist_ok=False);measurements=[];report={'scope':'performance_only_no_optimizer_update','carrier':a.carrier,'backend':'math','checkpointing':True,'measurements':measurements,'runtime':{'torch':torch.__version__,'hip':torch.version.hip}}
 for batch_size in (1,2,4):
  if any(len(pool)<batch_size for pool in pools.values()):break
  gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.monotonic();record={'microbatch':batch_size,'sample_ids':{},'lengths':{}}
  try:
   for kind,pool in pools.items():
    adapter.zero_grad(set_to_none=True);selected=pool[:batch_size];record['sample_ids'][kind]=[x[0] for x in selected];record['lengths'][kind]=[len(x[1]['student_input_ids'])+len(x[1]['target_ids']) for x in selected]
    with sdpa_kernel(SDPBackend.MATH):loss=loss_fn(adapter,[x[1] for x in selected],pad_token_id=tok.pad_token_id).mean();assert torch.isfinite(loss);loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in adapter.parameters() if p.requires_grad)
    assert all(p.grad is None for p in backbone.parameters() if not p.requires_grad)
   torch.cuda.synchronize();record.update(status='passed',seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
  except torch.OutOfMemoryError:record.update(status='OOM',peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
  measurements.append(record);(a.output_dir/'batch-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(record),flush=True)
  if record['status']=='OOM' or record['peak_reserved_bytes']>torch.cuda.get_device_properties(0).total_memory*.85:break
if __name__=='__main__':main()
