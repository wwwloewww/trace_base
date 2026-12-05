"""Prepare isolated CPU dependencies and run native WebShop GPU actors."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-dir',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--api-base-url',default='');a=p.parse_args()
    spec=json.loads((a.repo_dir/'webshop-run.json').read_text())
    scratch=a.model_dir.parent;deps=scratch/'webshop-python';a.output_dir.mkdir(parents=True,exist_ok=True)
    with tarfile.open(a.model_dir/'webshop-environment.tar.gz') as tar:tar.extractall(scratch,filter='data')
    if spec.get('dependencies_sha256'):
        with tarfile.open(a.model_dir/'webshop-python.tar.gz') as tar:tar.extractall(scratch,filter='data')
    else:
        deps.mkdir(exist_ok=True)
        subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-input',
            '--retries','2','--timeout','30','--target',str(deps),'--no-deps',
            '-r',str(a.repo_dir/'thirdparty/webshop-linux-requirements.txt'),
            str(a.model_dir/'en_core_web_sm-3.7.1-py3-none-any.whl')],check=True)
        with tarfile.open(a.output_dir/'webshop-python.tar.gz','w:gz',compresslevel=1) as tar:
            tar.add(deps,arcname='webshop-python')
    env={**os.environ,'PYTHONPATH':os.pathsep.join([str(deps),str(a.repo_dir/'src')]),
        'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
        'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2','PYTHONHASHSEED':'0'}
    subprocess.run([sys.executable,'-m','dormant_kv.webshop_worker','--repo-dir',str(a.repo_dir),
        '--model-dir',str(a.model_dir),'--site',str(scratch/'webshop-site'),
        '--output-dir',str(a.output_dir)],env=env,check=True)

if __name__=='__main__':main()
