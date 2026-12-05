"""W2 isolated dependency reuse; launch train ranks or resident dev actors."""
import argparse,json,os,subprocess,sys,tarfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--api-base-url',default='');a=p.parse_args()
    scratch=a.model_dir.parent
    for name in ('webshop-environment.tar.gz','webshop-python.tar.gz'):
        with tarfile.open(a.model_dir/name) as tar:tar.extractall(scratch,filter='data')
    env={**os.environ,'PYTHONPATH':os.pathsep.join([str(scratch/'webshop-python'),str(a.repo_dir/'src')]),
        'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
        'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONHASHSEED':'0'}
    spec=json.loads((a.repo_dir/'webshop-w2.json').read_text())
    if spec['stage']=='train':
        command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node',str(spec['gpus']),
            '--module','dormant_kv.train_webshop','--repo-dir',str(a.repo_dir),'--model-dir',str(a.model_dir),'--output',str(a.output_dir)]
        if spec.get('preflight'):command+=['--limit','1']
    else:
        command=[sys.executable,'-m','dormant_kv.webshop_w2_eval','--repo-dir',str(a.repo_dir),
            '--model-dir',str(a.model_dir),'--site',str(scratch/'webshop-site'),'--output-dir',str(a.output_dir)]
    subprocess.run(command,env=env,check=True)

if __name__=='__main__':main()
