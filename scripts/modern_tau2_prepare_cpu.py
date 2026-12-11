"""Separate Python 3.12 CPU runtime; never replace the existing CUDA wheels."""
import argparse,json,os,subprocess,sys,zipfile
from pathlib import Path

DEPS=['rich==15.0.0','tabulate==0.10.0','fastapi==0.165.0','uvicorn==0.54.0','pandas==3.1.1','psutil==7.2.2',
      'loguru==0.8.0','docstring-parser==0.18.0','litellm==1.82.6','tenacity==9.2.1','deepdiff==9.2.1',
      'addict==2.4.0','PyYAML==6.0.4','toml==0.10.2','python-dotenv==1.2.4','typer==0.29.2',
      'requests==2.34.2','numpy==2.5.5','httpx==0.28.1','pydantic==2.14.4']


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root');p.parse_args()
    root=Path('/dev/shm/trace-tau2-local-sim-runtime');root.mkdir(parents=True,exist_ok=True)
    durable=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/runtime')/os.environ['HOSTNAME'];durable.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items()if k not in ('VIRTUAL_ENV','PYTHONPATH','PYTHONHOME')}
    env.update(UV_PYTHON_INSTALL_DIR=str(root/'python'),UV_CACHE_DIR=str(durable/'uv-cache'),
               PIP_CACHE_DIR=str(durable/'pip-cache'),TMPDIR=str(root/'tmp'),LITELLM_LOCAL_MODEL_COST_MAP='True',
               UV_NO_CACHE='1',UV_HTTP_TIMEOUT='60',UV_HTTP_RETRIES='2')
    Path(env['TMPDIR']).mkdir(exist_ok=True)
    uv=root/'uv'
    if not uv.exists():
        candidates=[Path('/dev/shm/trace-modern-benchmarks-20261210')/os.environ['HOSTNAME']/'modern-runtime/uv']
        existing=next((f for f in candidates if f.is_file()),None)
        if existing:uv.write_bytes(existing.read_bytes())
        else:
            spec=json.loads(Path('cross/extra/uv.json').read_text())
            with zipfile.ZipFile('cross/extra/uv.whl')as z:uv.write_bytes(z.read(spec['executable_member']))
        uv.chmod(0o700)
    python=root/'cpu/bin/python'
    if not python.exists():subprocess.run([str(uv),'venv','--python','3.12',str(root/'cpu')],env=env,check=True)
    subprocess.run([str(uv),'pip','install','--python',str(python),'--index-url','https://mirrors.aliyun.com/pypi/simple',*DEPS],env=env,check=True)
    check=json.loads(subprocess.check_output([str(python),'-c',"import sys,json,litellm,pandas,pydantic;print(json.dumps({'version':sys.version,'prefix':sys.prefix}))"],env=env,text=True).splitlines()[-1])
    report={'passed':True,**check,'python':str(python),'gpu_python':sys.executable,'torch_modified':False,
            'dependencies':DEPS,'runtime_on_executable_tmpfs':True,'durable_cache':str(durable),'uv_cache_disabled_for_Jindo_lock_compatibility':True,
            'paid_API_requests':0,'task_payloads_read':0}
    (durable/'cpu-runtime.json').write_text(json.dumps(report,indent=2)+'\n')
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-cpu-runtime.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
