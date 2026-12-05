"""Explicit-identity 32B ROCm teacher, with measured native SDPA backend selection."""
import argparse,hashlib,json,time,gc,re,urllib.request
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--asset-manifest',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--backend',choices=('probe','math','flash','efficient'),default='probe');p.add_argument('--batch-size',type=int,default=1);p.add_argument('--sizing-inputs',type=Path);args=p.parse_args();assert 1<=args.batch_size<=32
 if args.backend=='probe':assert args.batch_size==1
 import common_io
 import torch,transformers
 from transformers import AutoModelForCausalLM,AutoTokenizer
 from torch.nn.attention import sdpa_kernel,SDPBackend
 if args.backend == 'efficient':
  from trace_base.rocm_sdpa import enable_explicit_kv_repeat
  enable_explicit_kv_repeat()
 from trace_base.batched_generation import sampled_batch_decode
 from trace_base.tokenization import render_context
 from trace_base.generation import split_thinking_completion,parse_student_action
 args.output_dir.mkdir(parents=True,exist_ok=False)
 manifest=json.loads(args.asset_manifest.read_text());assert manifest['model_id']=='Qwen/Qwen3-32B' and manifest['revision']=='9216db5781bf21249d130ec9da846c4624c16137'
 assert manifest['status']=='all_assets_source_sha256_and_oss_crc64_verified'
 report={'status':'verifying_assets','teacher_identity':{'model_id':manifest['model_id'],'revision':manifest['revision'],'asset_manifest_sha256':hashlib.sha256(args.asset_manifest.read_bytes()).hexdigest()},'backend_attempts':[],'runtime':{'torch':torch.__version__,'hip':torch.version.hip,'transformers':transformers.__version__}}
 def save():
  (args.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status']}),flush=True)
 progress_url=None
 transfer=Path(__file__).resolve().parents[2]/'private-transfer.json'
 if transfer.exists():progress_url=json.loads(transfer.read_text()).get('status_put')
 class NoRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,*unused,**unused_kwargs):return None
 progress_opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
 def observer_for(batch,backend,phase):
  last_sent=[0.0]
  def observer(step,counts,done):
   now=time.time()
   if now-last_sent[0]<30 and not all(done) and step<(4096 if phase=='formal_generation' else 128):return
   last_sent[0]=now
   record={'stage':'generation_progress','phase':phase,'backend':backend,'time':now,'step':step,'probe_ids':[r['probe_id'] for r in batch],'generated_tokens':counts,'finished':done}
   (args.output_dir/'generation-progress.json').write_text(json.dumps(record)+'\n');print(json.dumps(record),flush=True)
   if progress_url:
    try:
     request=urllib.request.Request(progress_url,data=json.dumps(record).encode(),method='PUT',headers={'Content-Type':'application/json'})
     with progress_opener.open(request,timeout=3) as response:assert response.status in (200,201,204)
    except Exception:print('{"progress_upload":"failed"}',flush=True)
  return observer
 save();assert torch.version.hip and torch.cuda.device_count()==1
 device=torch.cuda.get_device_properties(0);assert '308' in device.name and torch.cuda.is_bf16_supported();report['device']={'name':device.name,'total_memory_bytes':device.total_memory}
 for name,entry in manifest['files'].items():
  assert Path(name).name==name
  f=args.model_dir/name;sha=hashlib.sha256()
  with f.open('rb') as h:
   for b in iter(lambda:h.read(8*1024*1024),b''):sha.update(b)
  assert f.stat().st_size==entry['size'] and sha.hexdigest()==entry['sha256'],name
 report['verified_files']=len(manifest['files']);report['config']=json.loads((args.model_dir/'config.json').read_text());report['status']='loading_bf16';save()
 tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True,trust_remote_code=False)
 model=AutoModelForCausalLM.from_pretrained(args.model_dir,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').eval()
 report['parameter_dtype']=str(next(model.parameters()).dtype);report['loaded_allocated_bytes']=torch.cuda.memory_allocated()
 rows=[json.loads(line) for line in args.inputs.read_text().splitlines()];assert rows and all(r['split']=='train_demo' for r in rows)
 rendered={r['probe_id']:render_context(tok,r['teacher_messages'],r['tools'],enable_thinking=True) for r in rows};encoded={key:tok.encode(text,add_special_tokens=False) for key,text in rendered.items()}
 rows.sort(key=lambda r:len(encoded[r['probe_id']]),reverse=True)
 if args.backend=='probe':rows=rows[:1]
 stop=model.generation_config.eos_token_id;stop=[stop] if isinstance(stop,int) else list(stop or [])
 if tok.eos_token_id not in stop:stop.append(tok.eos_token_id)
 backends={'math':SDPBackend.MATH,'flash':SDPBackend.FLASH_ATTENTION,'efficient':SDPBackend.EFFICIENT_ATTENTION}
 chosen=args.backend if args.backend!='probe' else None
 for offset in range(0,len(rows),args.batch_size):
  batch=rows[offset:offset+args.batch_size]
  candidates=[chosen] if chosen else ['math','flash','efficient'];generations=None
  for backend in candidates:
   gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();started=time.monotonic();report['status']='generating_'+backend;save()
   try:
    with sdpa_kernel(backends[backend]):
     generations=sampled_batch_decode(model,[encoded[r['probe_id']] for r in batch],eos_token_ids=stop,seeds=[r['sampling_seed'] for r in batch],max_new_tokens=4096,pad_token_id=tok.pad_token_id,observer=observer_for(batch,backend,'formal_generation'))
    torch.cuda.synchronize();measurement={'backend':backend,'status':'completed','batch_size':len(batch),'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'input_tokens':[len(encoded[r['probe_id']]) for r in batch],'output_tokens':sum(len(g['token_ids']) for g in generations)};report['backend_attempts'].append(measurement);chosen=backend;break
   except torch.OutOfMemoryError:
    report['backend_attempts'].append({'backend':backend,'status':'OOM','peak_allocated_bytes':torch.cuda.max_memory_allocated()});save()
    if args.backend!='probe':raise
   except RuntimeError as exc:
    report['backend_attempts'].append({'backend':backend,'status':'backend_error','error':str(exc)[:500]});save()
    if backend=='math' or args.backend!='probe':raise
  if generations is None:raise RuntimeError('no_native_SDPA_backend_passed')
  for row,generation in zip(batch,generations):
   ids=generation['token_ids'];raw=tok.decode(ids[:-1] if generation['finish_reason']=='stop' else ids,skip_special_tokens=False);prompt_open=rendered[row['probe_id']].rstrip().endswith('<think>')
   output={'probe_id':row['probe_id'],'id':row['id'],'skill':row['skill'],'status':'generated_requires_correction_judge','teacher_identity':report['teacher_identity'],'backend':chosen,'generation':generation,'generated_text':raw,'full_thinking_and_action':('<think>' if prompt_open else '')+raw,'prompt_has_open_think':prompt_open,'teacher_input_ids':encoded[row['probe_id']],'batch_metadata':measurement,'sampling_seed':row['sampling_seed']}
   try:
    if generation['finish_reason']!='stop':raise ValueError('truncated teacher action')
    thinking,action=split_thinking_completion(raw,prompt_has_open_think=prompt_open);output['message']=parse_student_action(action,call_id_prefix=row['probe_id']);output['meta_word_hits']=sorted(set(re.findall(r'\b(?:hindsight|hint|hints|rule|rules|package|packages|privileged|guidance)\b',thinking,re.I)))
   except Exception as exc:output.update(status='generation_failed',error_type=type(exc).__name__,error=str(exc))
   (args.output_dir/(row['probe_id']+'.json')).write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
  # Snapshot completed batches to the already-authorized exact result object.
  if transfer.exists():
   import io,tarfile
   snapshot=io.BytesIO()
   with tarfile.open(fileobj=snapshot,mode='w:gz') as archive:archive.add(args.output_dir,arcname='output/teacher')
   try:
    url=json.loads(transfer.read_text()).get('result_put')
    request=urllib.request.Request(url,data=snapshot.getvalue(),method='PUT',headers={'Content-Type':'application/octet-stream'})
    with progress_opener.open(request,timeout=30) as response:assert response.status in (200,201,204)
   except Exception:print('{"batch_snapshot_upload":"failed"}',flush=True)
 if args.sizing_inputs:
  assert args.backend!='probe' and chosen in backends
  sizing_rows=[json.loads(line) for line in args.sizing_inputs.read_text().splitlines()];assert len(sizing_rows)>=8 and all(r['split']=='train_demo' for r in sizing_rows)
  sizing_encoded=[(r,tok.encode(render_context(tok,r['teacher_messages'],r['tools'],enable_thinking=True),add_special_tokens=False)) for r in sizing_rows];sizing_encoded.sort(key=lambda pair:len(pair[1]),reverse=True)
  c=model.config;head_dim=getattr(c,'head_dim',c.hidden_size//c.num_attention_heads);report['heterogeneous_sizing']={'scope':'128_token_performance_only_not_semantic_examples','backend':chosen,'measurements':[]}
  for batch_size in (4,8):
   pairs=sizing_encoded[:batch_size];assert len({r['probe_id'] for r,_ in pairs})==batch_size and len({len(seq) for _,seq in pairs})>1
   gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic();report['status']=f'sizing_{chosen}_batch{batch_size}';save()
   try:
    with sdpa_kernel(backends[chosen]):sizing_outputs=sampled_batch_decode(model,[seq for _,seq in pairs],eos_token_ids=[],seeds=[r['sampling_seed'] for r,_ in pairs],max_new_tokens=128,pad_token_id=tok.pad_token_id,observer=observer_for([r for r,_ in pairs],chosen,'performance_only'))
    torch.cuda.synchronize();elapsed=time.monotonic()-start;peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();extra=batch_size*(4096-128)*c.num_hidden_layers*c.num_key_value_heads*head_dim*2*2
    measure={'batch_size':batch_size,'input_lengths':[len(seq) for _,seq in pairs],'input_ids':[r['probe_id'] for r,_ in pairs],'seconds':elapsed,'tokens_per_second':sum(len(o['token_ids']) for o in sizing_outputs)/elapsed,'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved,'extra_KV_bytes_to_4096':extra,'projected_allocated_bytes':peak+extra,'projected_reserved_bytes':reserved+extra,'projection_under_80_percent':max(peak,reserved)+extra<device.total_memory*.8}
    report['heterogeneous_sizing']['measurements'].append(measure);del sizing_outputs;save()
    if not measure['projection_under_80_percent']:break
   except torch.OutOfMemoryError:
    report['heterogeneous_sizing']['measurements'].append({'batch_size':batch_size,'status':'OOM'});save();break
   except RuntimeError as exc:
    report['heterogeneous_sizing']['measurements'].append({'batch_size':batch_size,'status':'backend_error','error':str(exc)[:500]});save();break
 report.update(status='complete',selected_backend=chosen,examples=len(rows),scope='single_longest_prefix_backend_smoke' if args.backend=='probe' else '32b_teacher_probe');save()
if __name__=='__main__':main()
