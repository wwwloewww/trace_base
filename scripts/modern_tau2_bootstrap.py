"""Launch the isolated CPU tau2 driver with the pre-existing CUDA child."""
import argparse,hashlib,io,json,os,subprocess,sys,tarfile,time,urllib.request
from pathlib import Path
BASE=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211')
CPU=Path('/dev/shm/trace-tau2-local-sim-runtime')


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root');p.add_argument('--phase',choices=['determinism','probe'],required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=4);a=p.parse_args()
    spec=json.loads(os.environ['TAU2_LOCAL_SPEC']);package=spec['package']
    durable_source=BASE/'source'/package['sha256'];durable_source.mkdir(parents=True,exist_ok=True)
    root=CPU/'source'/package['sha256'];root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(package['get'],timeout=180)as response:data=response.read()
    if len(data)!=package['bytes']or hashlib.sha256(data).hexdigest()!=package['sha256']:raise ValueError('Train source archive changed')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz')as archive:
        for m in archive:
            name=Path(m.name)
            if not m.isfile()or name.is_absolute()or '..'in name.parts:raise ValueError('Unsafe source archive')
            file=(durable_source if name.parts[0]=='data'else root)/name;file.parent.mkdir(parents=True,exist_ok=True);payload=archive.extractfile(m).read()
            try:old=file.read_bytes()
            except FileNotFoundError:old=None
            if old is not None and old!=payload:raise ValueError('Immutable source file changed')
            if old is None:file.write_bytes(payload)
    for support in spec.get('support_assets',[]):
        file=durable_source/support['path']
        if hashlib.sha256(file.read_bytes()).hexdigest()!=support['sha256']:raise ValueError('Official static support asset changed')
    data_link=root/'data'
    if not data_link.exists():data_link.symlink_to(durable_source/'data',target_is_directory=True)
    print(json.dumps({'train_source_unpacked':True,'software_on_tmpfs':True,'data_on_Jindo':True}),flush=True)
    # A validated CPU runtime can be shared as software, restored to executable
    # tmpfs on each other card. CUDA venv/Torch remain untouched.
    ready=BASE/'runtime/cpu-software-ready.json';software=BASE/'runtime/cpu-software.tar.gz';python=CPU/'cpu/bin/python'
    if not python.exists():
        record=json.loads(ready.read_text())
        if not record['passed']:raise ValueError('CPU runtime has no verified producer')
        h=hashlib.sha256()
        with software.open('rb')as stream:
            while block:=stream.read(8*1024*1024):h.update(block)
        if h.hexdigest()!=record['sha256']:raise ValueError('CPU software archive changed')
        CPU.mkdir(parents=True,exist_ok=True)
        with tarfile.open(software)as archive:
            for m in archive:
                name=Path(m.name)
                if name.is_absolute()or '..'in name.parts:raise ValueError('Unsafe runtime member')
                # CPython/uv venv contain trusted internal links from our own archive.
                if m.issym()and Path(m.linkname).is_absolute()and not m.linkname.startswith(str(CPU)+'/'):raise ValueError('External runtime symlink')
            archive.extractall(CPU)
    elif not ready.exists():
        temp=CPU/'cpu-software.tar.gz'
        with tarfile.open(temp,'w:gz')as archive:
            for name in ('python','cpu'):archive.add(CPU/name,arcname=name)
        h=hashlib.sha256(temp.read_bytes()).hexdigest();software.parent.mkdir(parents=True,exist_ok=True)
        with temp.open('rb')as src,software.open('wb')as dst:
            import shutil
            shutil.copyfileobj(src,dst,8*1024*1024)
        for attempt in range(31):
            try:
                if hashlib.sha256(software.read_bytes()).hexdigest()==h:break
            except FileNotFoundError:pass
            if attempt==30:raise ValueError('CPU software readback failed')
            time.sleep(1)
        ready.write_text(json.dumps({'passed':True,'sha256':h,'bytes':software.stat().st_size,'python':'3.12','CUDA_modified':False})+'\n');temp.unlink()
    record=json.loads(ready.read_text())
    if spec.get('software_ready'):
        cap=spec['software_ready'];payload=(json.dumps(record)+'\n').encode()
        request=urllib.request.Request(cap['put'],data=payload,method='PUT',headers={'Content-Type':'application/octet-stream'})
        with urllib.request.urlopen(request,timeout=120)as response:
            if response.status!=200:raise OSError('CPU software readiness PUT failed')
        with urllib.request.urlopen(cap['get'],timeout=120)as response:
            if response.read()!=payload:raise OSError('CPU software readiness readback failed')
    print(json.dumps({'cpu_software_ready':True,'sha256':record['sha256']}),flush=True)
    out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if spec.get('existing_root_hashes'):
        import re
        hashes=spec['existing_root_hashes']
        if a.phase!='probe' or len(hashes) not in (17,18):
            raise ValueError('Probe recovery requires the complete cached root set')
        for name,expected in hashes.items():
            if not re.fullmatch(r'(retail|airline)-[a-zA-Z0-9_.-]+-think[01]-student-root\.json',name):
                raise ValueError('Unexpected cached root path')
            if hashlib.sha256((out/name).read_bytes()).hexdigest()!=expected:
                raise ValueError('Cached probe root differs from the failed attempt archive')
        print(json.dumps({'verified_cached_roots':len(hashes)}),flush=True)
    env=dict(os.environ,TAU2_GPU_PYTHON=sys.executable,PYTHONPATH=str(root/'project/src')+':'+str(root/'upstream/src'),
             LITELLM_LOCAL_MODEL_COST_MAP='True',TAU2_DATA_DIR=str(root/'data'),PYTHONDONTWRITEBYTECODE='1')
    adapter=spec.get('gpu_runtime_adapter')
    if adapter:
        if adapter!='flash-v2':raise ValueError('Unknown local GPU runtime adapter')
        import shlex
        worker=Path(__file__).resolve().with_name('modern_tau2_model_worker.py')
        launcher=CPU/'flash-v2-gpu-python'
        launcher.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' -u '+shlex.quote(str(worker))+'\n');launcher.chmod(0o700)
        env['TAU2_GPU_PYTHON']=str(launcher);env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    env['TAU2_LOCAL_MODEL_PATHS']=json.dumps({'student':'/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/B',
        'simulator':str(BASE/'models/Qwen3-32B')})
    command=[str(python),'-u']
    if adapter:command += [str(Path(__file__).resolve().with_name('modern_tau2_cpu_driver.py')),'--source',str(root/'project/scripts/modern_tau2_run_local.py')]
    else:command += [str(root/'project/scripts/modern_tau2_run_local.py')]
    command += ['--root',str(root),'--phase',a.phase,'--shard',str(a.shard),'--shards',str(a.shards)]
    process=subprocess.run(command,env=env,check=False)
    # Raw outputs stay on shared storage and private OSS, never control/Git.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from modern_collect_bfcl import archive_chunk
    files=sorted(f for f in out.iterdir()if f.is_file()and f.suffix in ('.json','.jsonl','.log'))
    receipt=archive_chunk(out,files,out/'archive.tar.gz',spec['archive'])
    if process.returncode:
        failed={'passed':False,'phase':a.phase,'shard':a.shard,'exit_code':process.returncode,'archive':receipt,
                'source_package_sha256':package['sha256'],'paid_API_requests':0,'test_tasks_read':0,'dev_tasks_read':0}
        (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-local-failed.json').write_text(json.dumps(failed,indent=2)+'\n')
        raise SystemExit(process.returncode)
    complete=json.loads((out/'completed.json').read_text())
    report={k:v for k,v in complete.items()if k not in ('records','models')}
    if a.phase=='determinism':
        report['pairs']=[{'task_id':r['task_id'],'canonical_equal':r['canonical_equal'],'reward_equal':r['reward_equal'],
            'rewards':r['rewards'],'quality_passed':r['quality']['quality_passed'],
            'user_messages':r['quality']['user_messages'],'format_valid':r['quality']['format_valid'],
            'trajectory_sha256':r['trajectory_sha256']}for r in complete['records']]
    else:
        report['cases']=complete['records'];report['model_selection']=json.loads((out/'model-selection.json').read_text())
    report['archive']=receipt;report['source_package_sha256']=package['sha256']
    if adapter:report['gpu_runtime_adapter']={'variant':adapter,'worker_sha256':hashlib.sha256(worker.read_bytes()).hexdigest(),'attention_backend':'native_flash_only_sdpa','strict_determinism':True}
    if spec.get('user_profile'):
        report['user_profile']=spec['user_profile']
        report['cpu_driver_sha256']=hashlib.sha256(Path(__file__).resolve().with_name('modern_tau2_cpu_driver.py').read_bytes()).hexdigest()
        report['user_helper_sha256']=hashlib.sha256(Path(__file__).resolve().with_name('modern_tau2_user_contract.py').read_bytes()).hexdigest()
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-local-complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
