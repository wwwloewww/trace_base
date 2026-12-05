"""Eight-GPU Skill B stability run with the full 30-step learning-rate schedule."""
import argparse,json,os,subprocess,sys,tarfile,shutil
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--carrier',choices=['soft_prompt','kv_prefix','lora'],required=True);a=p.parse_args();spec=json.loads((a.repo_dir/'study-v2.json').read_text());assert spec['recipe']=='d5-v2' and spec['max_steps']==30 and spec['smoke_steps']==5 and spec['world_size']==8 and spec['microbatch']==1
 cache=a.model_dir.parent/'v2-cache';cache.mkdir()
 with tarfile.open(a.model_dir/'d5-v2-cache.tar.gz') as t:t.extractall(cache,filter='data')
 index=json.loads((cache/'index.json').read_text());fail=[e for e in index['entries'] if e['metadata']['kind']=='failure'];assert fail and all(e['metadata']['skill']=='B' for e in fail);assert any(e['metadata']['kind']=='anchor' for e in index['entries'])
 start=0;extra_steps=int(spec.get('run_steps',5));assert 1<=extra_steps<=5
 resume=a.model_dir/'d5-v2-resume.tar.gz'
 if resume.exists():
  restore=a.model_dir.parent/'v2-restore';restore.mkdir()
  with tarfile.open(resume) as t:t.extractall(restore,filter='data')
  previous=restore/'output/training';prior=json.loads((previous/'training.json').read_text());start=prior['completed_steps'];assert start==int(spec.get('resume_step',5)) and (previous/'state.pt').is_file();shutil.copytree(previous,a.output_dir)
 os.environ['NCCL_P2P_DISABLE']='1'
 if spec.get('allocator_config'):
  for key in ['PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF','PYTORCH_HIP_ALLOC_CONF']:os.environ[key]=spec['allocator_config']
  print(json.dumps({'allocator_config':os.environ['PYTORCH_ALLOC_CONF'],'resume_step':start,'run_steps':extra_steps}),flush=True)
 cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=8',str(a.repo_dir/'scripts/train_d5_soft_prompt.py'),'--model-dir',str(a.model_dir),'--asset-manifest',str(a.repo_dir/'student-assets.json'),'--cache-index',str(cache/'index.json'),'--output-dir',str(a.output_dir),'--skill','B','--carrier',a.carrier,'--anchor-weight','1','--learning-rate',str(spec['learning_rate'][a.carrier]),'--weight-decay','0.01','--max-steps','30','--batch-per-population','8','--microbatch','1','--seed','17','--backend','math','--gradient-checkpointing','--stop-after-steps',str(extra_steps),'--checkpoint-interval','10','--recipe','d5-v2']
 if spec.get('trim_memory_cache'):cmd.append('--trim-memory-cache')
 subprocess.run(cmd,check=True);report=json.loads((a.output_dir/'training.json').read_text());assert report['completed_steps']==start+extra_steps;assert (a.output_dir/'state.pt').is_file();print(json.dumps({'stage':'v2_smoke_complete','carrier':a.carrier,'completed_steps':report['completed_steps'],'schedule_max_steps':30,'identity':report['identity']}),flush=True)
if __name__=='__main__':main()
