"""Project uv environment on Jindo, reusing the official image's CUDA PyTorch."""
import json,os,subprocess,sys,zipfile
from pathlib import Path


def main():
    root=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210')/'runtime'/os.environ['HOSTNAME']
    root.mkdir(parents=True,exist_ok=True)
    import torch
    if torch.__version__!='2.6.0+cu124' or not torch.cuda.is_available():
        raise RuntimeError('Official image CUDA framework differs; no replacement CUDA wheel is installed')
    spec=json.loads(Path('cross/extra/uv.json').read_text())
    uv=root/'uv'
    with zipfile.ZipFile('cross/extra/uv.whl') as archive:uv.write_bytes(archive.read(spec['executable_member']))
    uv.chmod(0o700);venv=root/'.venv'
    env={k:v for k,v in os.environ.items() if k not in ('VIRTUAL_ENV','PYTHONPATH','PYTHONHOME')}
    env.update({key:str(root/key.lower()) for key in ('TMPDIR','UV_CACHE_DIR','PIP_CACHE_DIR')})
    for key in ('TMPDIR','UV_CACHE_DIR','PIP_CACHE_DIR'):Path(env[key]).mkdir(parents=True,exist_ok=True)
    if not (venv/'bin/python').exists():
        subprocess.run([str(uv),'venv','--system-site-packages','--python',sys.executable,str(venv)],check=True,env=env)
    subprocess.run([str(uv),'pip','install','--python',str(venv/'bin/python'),'--index-url','https://mirrors.aliyun.com/pypi/simple',
        'transformers==5.2.0','safetensors==0.7.0','numpy==1.26.4','setuptools==80.9.0'],check=True,env=env)
    code="import json,sys,torch,transformers;assert torch.__version__=='2.6.0+cu124';assert transformers.__version__=='5.2.0';print(json.dumps({'prefix':sys.prefix,'torch':torch.__version__,'transformers':transformers.__version__,'hardware':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,'official_image_torch_reused':True}))"
    receipt=subprocess.check_output([str(venv/'bin/python'),'-c',code],env=env,text=True)
    alias=Path('/workspace/trace-base-closure-cuda/.venv')
    if alias.is_symlink():assert alias.resolve()==venv.resolve()
    elif alias.exists():raise RuntimeError('Refuse to replace an existing runtime')
    else:alias.symlink_to(venv,target_is_directory=True)
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'runtime.json').write_text(receipt)
    print(receipt,flush=True)

if __name__=='__main__':main()
