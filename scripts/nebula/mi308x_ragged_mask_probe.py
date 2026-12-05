"""Tiny real-GPU ragged native flash check against masked math and single rows."""
import argparse,json,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 import common_io
 import torch,transformers
 from transformers import Qwen3Config,Qwen3ForCausalLM
 from torch.nn.attention import sdpa_kernel,SDPBackend
 from trace_base.ragged_sdpa import install_ragged_sdpa
 from trace_base.batched_generation import sampled_batch_decode
 assert torch.version.hip and torch.cuda.device_count()==1 and '308' in torch.cuda.get_device_name(0)
 report={'scope':'synthetic_heterogeneous_padding_native_flash_adapter_check','status':'running','torch':torch.__version__,'hip':torch.version.hip,'transformers':transformers.__version__,'heads':{'q':64,'kv':8,'head_dim':128},'input_lengths':[32,17],'decode_steps':8,'mask_policy':'retained; real tokens never attend padded positions'}
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save()
 try:
  torch.manual_seed(20261203);config=Qwen3Config(vocab_size=128,hidden_size=512,intermediate_size=1024,num_hidden_layers=2,num_attention_heads=64,num_key_value_heads=8,head_dim=128,max_position_embeddings=256,attention_dropout=0.,bos_token_id=1,eos_token_id=2,pad_token_id=0);config._attn_implementation='sdpa';model=Qwen3ForCausalLM(config).to(device='cuda:0',dtype=torch.bfloat16).eval()
  sequences=[list(range(3,35)),list(range(8,25))]
  @torch.no_grad()
  def trace(seqs,row_ids):
   width=max(map(len,seqs));ids=torch.zeros((len(seqs),width),dtype=torch.long,device='cuda');mask=torch.zeros_like(ids)
   for i,row in enumerate(seqs):ids[i,-len(row):]=torch.tensor(row,device='cuda');mask[i,-len(row):]=1
   pos=(mask.cumsum(-1)-1).clamp_min(0);prepared={'input_ids':ids,'attention_mask':mask,'position_ids':pos,'use_cache':True};values=[]
   for step in range(8):
    output=model(**prepared,logits_to_keep=1);values.append(output.logits[:,-1,:].float().cpu());nxt=torch.tensor([[40+row_id*20+step] for row_id in row_ids],device='cuda');mask=torch.cat((mask,torch.ones((len(seqs),1),dtype=mask.dtype,device='cuda')),dim=-1);pos=(mask.sum(-1)-1)[:,None];prepared={'input_ids':nxt,'attention_mask':mask,'position_ids':pos,'past_key_values':output.past_key_values,'use_cache':True}
   return torch.stack(values)
  with sdpa_kernel(SDPBackend.MATH):reference=trace(sequences,[0,1])
  install_ragged_sdpa(model)
  with sdpa_kernel(SDPBackend.FLASH_ATTENTION):actual=trace(sequences,[0,1])
  model.config._attn_implementation='sdpa'
  with sdpa_kernel(SDPBackend.FLASH_ATTENTION):singles=torch.cat([trace([row],[i]) for i,row in enumerate(sequences)],dim=1)
  differences={'math_max_abs':(actual-reference).abs().max().item(),'single_flash_max_abs':(actual-singles).abs().max().item(),'math_allclose':torch.allclose(actual,reference,atol=.03,rtol=.03),'single_flash_allclose':torch.allclose(actual,singles,atol=.03,rtol=.03),'atol':.03,'rtol':.03}
  install_ragged_sdpa(model);options={'eos_token_ids':[],'max_new_tokens':8,'pad_token_id':0}
  with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
   batch=sampled_batch_decode(model,sequences,seeds=[101,102],**options);individual=[sampled_batch_decode(model,[row],seeds=[seed],**options)[0] for row,seed in zip(sequences,[101,102])];options['eos_token_ids']=[batch[0]['token_ids'][0]];early=sampled_batch_decode(model,sequences,seeds=[101,102],**options);early_singles=[sampled_batch_decode(model,[row],seeds=[seed],**options)[0] for row,seed in zip(sequences,[101,102])]
  report.update(logit_comparison=differences,sampled_batch=batch,sampled_single=individual,sampled_exact_match=batch==individual,early_eos_batch=early,early_eos_single=early_singles,early_eos_exact_match=early==early_singles)
  report['status']='passed' if differences['math_allclose'] and differences['single_flash_allclose'] and batch==individual and early==early_singles and len(early[0]['token_ids'])==1 else 'validation_failed'
 except Exception as exc:report.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:1000])
 save();print(json.dumps({'status':report['status']}),flush=True);return 0 if report['status']=='passed' else 1
if __name__=='__main__':raise SystemExit(main())
