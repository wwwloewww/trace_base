"""Read-only inventory of retained H20 assets; new scratch lives on Jindo."""
import os,json,hashlib,shutil,platform,time
from pathlib import Path

def main():
 base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
 scratch=base/'scratch'/os.environ.get('HOSTNAME','worker');scratch.mkdir(parents=True,exist_ok=True)
 roots=[Path('/workspace/trace-base-closure-cuda/models/Qwen3-8B'),Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/B')]
 models=[]
 for p in roots:
  cfg=p/'config.json';entry={'path':str(p),'config_exists':cfg.is_file()}
  if cfg.is_file():
   c=json.loads(cfg.read_text());entry.update(model_type=c.get('model_type'),layers=c.get('num_hidden_layers'),config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),weight_shards=[x.name for x in p.glob('*.safetensors')],total_weight_bytes=sum(x.stat().st_size for x in p.glob('*.safetensors')))
  models.append(entry)
 import torch,transformers
 result={'time':time.time(),'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0),'free_GPU_bytes':torch.cuda.mem_get_info()[0],
   'new_project_mount':str(base),'mount_writable':os.access(scratch,os.W_OK),'existing_models':models,
   'new_model_weights_downloaded':False,'new_GPU_submissions':0,'existing_GPU_holders_untouched':True,
   'scratch_environment':{k:os.environ.get(k) for k in ['TMPDIR','HF_HOME','UV_CACHE_DIR','PIP_CACHE_DIR']}}
 (Path(os.environ['TRACE_JOB_OUTPUT'])/'modern-inventory.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
