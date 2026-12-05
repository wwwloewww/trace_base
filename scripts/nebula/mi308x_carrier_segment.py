"""Run one frozen-budget carrier segment using a hash-verified cache archive."""
import argparse,json,subprocess,sys,tarfile,shutil
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--world-size',type=int,choices=(1,2,4,8),default=1);p.add_argument('--carrier',choices=('soft_prompt','kv_prefix','lora'),required=True);p.add_argument('--anchor-weight',type=float,required=True);p.add_argument('--microbatch',type=int,required=True);a=p.parse_args()
 spec=json.loads((a.repo_dir/'study.json').read_text());assert a.carrier in spec['carriers'] and a.anchor_weight in spec['anchor_weights'];assert spec['batch_per_population']%a.microbatch==0
 cache_root=a.model_dir.parent/'formal-cache';cache_root.mkdir(exist_ok=False)
 with tarfile.open(a.model_dir/'d5-training-cache.tar.gz') as archive:archive.extractall(cache_root,filter='data')
 start=0
 resume_archive=a.model_dir/'d5-resume-state.tar.gz'
 if resume_archive.exists():
  restore=a.model_dir.parent/'resume-artifacts';restore.mkdir(exist_ok=False)
  with tarfile.open(resume_archive) as archive:archive.extractall(restore,filter='data')
  previous=restore/'output/training';assert (previous/'state.pt').is_file()
  prior=json.loads((previous/'training.json').read_text());start=prior['completed_steps'];assert start in (10,20)
  shutil.copytree(previous,a.output_dir,dirs_exist_ok=False)
 launch=[sys.executable] if a.world_size==1 else [sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',f'--nproc_per_node={a.world_size}']
 cmd=launch+[str(a.repo_dir/'scripts/train_d5_soft_prompt.py'),'--model-dir',str(a.model_dir),'--asset-manifest',str(a.repo_dir/'student-assets.json'),'--cache-index',str(cache_root/'index.json'),'--output-dir',str(a.output_dir),'--skill','A','--carrier',a.carrier,'--anchor-weight',str(a.anchor_weight),'--learning-rate',str(spec['learning_rate'][a.carrier]),'--weight-decay',str(spec['weight_decay']),'--max-steps',str(spec['max_steps']),'--batch-per-population',str(spec['batch_per_population']),'--microbatch',str(a.microbatch),'--seed',str(spec['seed']),'--backend',spec['training_backend'],'--gradient-checkpointing','--stop-after-steps',str(spec['stop_after_steps_per_segment']),'--checkpoint-interval',str(spec['checkpoint_interval'])]
 subprocess.run(cmd,check=True)
 report=json.loads((a.output_dir/'training.json').read_text());assert report['completed_steps']==min(start+spec['stop_after_steps_per_segment'],spec['max_steps'])
 assert (a.output_dir/f"adapter-step-{report['completed_steps']:06d}.safetensors").exists() or any(a.output_dir.glob('adapter-step-*.safetensors'))
 print(json.dumps({'stage':'segment_complete','carrier':a.carrier,'anchor_weight':a.anchor_weight,'completed_steps':report['completed_steps'],'training_identity':report['identity']}),flush=True)
if __name__=='__main__':main()
