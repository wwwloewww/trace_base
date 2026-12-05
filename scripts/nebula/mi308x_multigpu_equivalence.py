"""Single-node two-GPU communication, global-batch and cross-world resume check."""
import argparse,json,os,subprocess,sys,shutil,time,urllib.request
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--world-size',type=int,choices=(2,4),default=2);p.add_argument('--carrier',choices=('soft_prompt','kv_prefix','lora'),required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 report={'world_size':a.world_size,'carrier':a.carrier,'status':'starting','global_failure_batch':8,'global_anchor_batch':8,'microbatch_per_rank':1,'adapter_atol':2e-5,'adapter_rtol':1e-3,'loss_atol':1e-4};transfer=json.loads((a.repo_dir/'private-transfer.json').read_text())
 def emit(stage):
  report['status']=stage;(a.output_dir/'equivalence.json').write_text(json.dumps(report,indent=2));print(json.dumps({'stage':stage,'carrier':a.carrier}),flush=True)
  try:
   req=urllib.request.Request(transfer['status_put'],data=json.dumps({'stage':stage,'carrier':a.carrier,'time':time.time()}).encode(),method='PUT',headers={'Content-Type':'application/json'})
   with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=5) as response:assert response.status in (200,201,204)
  except Exception:pass
 comm=a.repo_dir/'communication.py';comm.write_text("import common_io\nimport os,torch\nimport torch.distributed as d\nr=int(os.environ['LOCAL_RANK']);w=int(os.environ['WORLD_SIZE']);assert torch.cuda.device_count()==w;torch.cuda.set_device(r);d.init_process_group('nccl');x=torch.tensor([r+1.],device=f'cuda:{r}');d.all_reduce(x);assert x.item()==w*(w+1)/2;d.barrier();d.destroy_process_group();print('RCCL_ALL_REDUCE_OK',r,flush=True)\n")
 launch=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',f'--nproc_per_node={a.world_size}']
 subprocess.run(launch+[str(comm)],check=True);emit('communication_passed')
 args=[str(a.repo_dir/'scripts/train_d5_soft_prompt.py'),'--model-dir',str(a.model_dir),'--asset-manifest',str(a.repo_dir/'student-assets.json'),'--cache-index',str(a.repo_dir/'training-cache/index.json'),'--skill','A','--carrier',a.carrier,'--anchor-weight','1','--learning-rate','.0001' if a.carrier=='lora' else '.003','--weight-decay','.01','--max-steps','2','--batch-per-population','8','--microbatch','1','--backend','math','--gradient-checkpointing','--stop-after-steps','1']
 reference=a.output_dir/'single';dual=a.output_dir/'dual';env=os.environ.copy();env['HIP_VISIBLE_DEVICES']='0';env['CUDA_VISIBLE_DEVICES']='0'
 subprocess.run([sys.executable]+args+['--output-dir',str(reference)],env=env,check=True);emit('single_step_complete')
 subprocess.run(launch+args+['--output-dir',str(dual)],check=True);emit('dual_step_complete')
 import torch
 from safetensors.torch import load_file
 one=load_file(str(reference/'adapter.safetensors'));two=load_file(str(dual/'adapter.safetensors'));assert one.keys()==two.keys();report['adapter_max_abs_diff']=max((one[k]-two[k]).abs().max().item() for k in one);report['adapter_allclose']=all(torch.allclose(one[k],two[k],atol=report['adapter_atol'],rtol=report['adapter_rtol']) for k in one)
 r1=json.loads((reference/'training.json').read_text());r2=json.loads((dual/'training.json').read_text());assert r1['identity']==r2['identity'];report['loss_abs_diff']={k:abs(r1['history'][0][k]-r2['history'][0][k]) for k in ('failure','anchor')};report['gradient_norm_abs_diff']=abs(r1['history'][0]['gradient_norm']-r2['history'][0]['gradient_norm']);report['gradient_norm_relative_diff']=report['gradient_norm_abs_diff']/max(abs(r1['history'][0]['gradient_norm']),1e-12);report['identity_equal']=True
 resumed=a.output_dir/'resumed';shutil.copytree(reference,resumed);subprocess.run(launch+args+['--output-dir',str(resumed)],check=True);r=json.loads((resumed/'training.json').read_text());assert r['completed_steps']==2 and [x['world_size'] for x in r['history']]==[1,a.world_size];report['single_to_dual_resume']=True
 report['passed']=report['adapter_allclose'] and max(report['loss_abs_diff'].values())<=report['loss_atol'] and report['gradient_norm_relative_diff']<=1e-3;emit('passed' if report['passed'] else 'numeric_difference_requires_review')
if __name__=='__main__':main()
