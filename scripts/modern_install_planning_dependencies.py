"""Install small pinned planning dependencies into Jindo, leaving CUDA intact."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

PACKAGES=['pandas==2.2.3','json5==0.12.1','jsonschema==4.25.1','rank-bm25==0.2.2',
          'python-dateutil==2.9.0.post0','pytz==2025.2','tzdata==2025.2','six==1.17.0',
          'attrs==25.4.0','referencing==0.36.2','jsonschema-specifications==2025.9.1',
          'rpds-py==0.27.1','typing-extensions==4.15.0']


def main():
    base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')
    config=json.loads(os.environ['MODERN_DEPENDENCIES'])
    source=base/'sources/software';source.mkdir(parents=True,exist_ok=True)
    for key in ('TMPDIR','UV_CACHE_DIR','PIP_CACHE_DIR','HF_HOME'):
        path=Path(os.environ[key])
        if not str(path).startswith(str(base)+'/'):raise ValueError('Cache escaped project mount')
        path.mkdir(parents=True,exist_ok=True)
    wheel=source/config['pip']['name']
    if not wheel.exists():
        with urllib.request.urlopen(config['pip']['url'],timeout=60) as src,wheel.open('wb') as dst:
            while block:=src.read(8*1024*1024):dst.write(block)
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==config['pip']['sha256']
    target=base/'vendor/deepplanning-deps'
    command="import sys;sys.path.insert(0,"+repr(str(wheel))+");from pip._internal.cli.main import main;sys.exit(main(sys.argv[1:]))"
    subprocess.run([sys.executable,'-c',command,'--no-cache-dir','install','--target',str(target),'--no-deps','--upgrade',
        '--only-binary=:all:','--no-warn-script-location',*PACKAGES],check=True)
    bundle=source/'deepplanning-dependencies.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        archive.add(target,arcname='deepplanning-deps')
        archive.add(wheel,arcname=wheel.name)
    sha=hashlib.sha256(bundle.read_bytes()).hexdigest()
    with bundle.open('rb') as stream:
        req=urllib.request.Request(config['put'],data=stream,method='PUT',headers={
            'Content-Type':'application/octet-stream','Content-Length':str(bundle.stat().st_size)})
        with urllib.request.urlopen(req,timeout=180) as response:assert response.status==200
    h=hashlib.sha256()
    with urllib.request.urlopen(config['get'],timeout=120) as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    assert h.hexdigest()==sha
    output=Path(os.environ['TRACE_JOB_OUTPUT'])
    (output/'dependency-install.json').write_text(json.dumps({'passed':True,'packages':PACKAGES,
        'target':str(target),'archive_sha256':sha,'full_oss_readback_verified':True,
        'torch_or_transformers_replaced':False,'benchmark_payloads_read':0})+'\n')
    sys.path.insert(0,str(target))
    sys.path.insert(0,'/workspace/trace-base-closure-cuda/cross/modern')
    import modern_deepplanning_runtime_probe
    modern_deepplanning_runtime_probe.main()


if __name__=='__main__':main()
