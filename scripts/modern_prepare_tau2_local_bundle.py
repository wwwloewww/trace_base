"""Bundle pinned source plus allowlisted train tasks in RAM, upload only to OSS."""
import hashlib,io,json,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from trace_base.tau2_local_protocol import train_projection
from cross_model_control import bucket


def prepare():
    if list((ROOT/'runs/modern_benchmarks').glob('tau2-local-determinism-s*-job.json')):
        raise RuntimeError('Local simulator source is frozen by submitted shards; never overwrite its active package')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    upstream=ROOT/'work/upstream/tau2-bench';upstream_commit='768f3d8fe8528b4f32a5096f9ed008ae50f48ead'
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()
    if actual!=upstream_commit:raise ValueError('Official source moved')
    # Only source code is taken from upstream git; no upstream data directory.
    raw=subprocess.check_output(['git','archive',upstream_commit,'src','pyproject.toml','README.md','LICENSE'],cwd=upstream)
    members={}
    with tarfile.open(fileobj=io.BytesIO(raw))as archive:
        for m in archive:
            if m.isfile():members['upstream/'+m.name]=archive.extractfile(m).read()
    members['upstream/src/tau2-2.0.0.dist-info/METADATA']=b'Metadata-Version: 2.1\nName: tau2\nVersion: 2.0.0\n'
    sourcefiles=['src/trace_base/__init__.py','src/trace_base/storage.py','src/trace_base/native_bridge.py',
        'src/trace_base/student_context.py','src/trace_base/tau2_local_protocol.py',
        'scripts/modern_tau2_model_worker.py','scripts/modern_tau2_run_local.py']
    for name in sourcefiles:members['project/'+name]=subprocess.check_output(['git','show',commit+':'+name],cwd=ROOT)
    retail=json.loads((ROOT/'manifests/tau2_local_retail_train_scope_v1.json').read_text())['task_ids'][:20]
    airline=json.loads((ROOT/'manifests/tau2_local_airline_seed17_v1.json').read_text())['roles']['train'][:15]
    selected={'retail':retail,'airline':airline}
    # Header/persona scaffold only. Never bundle language-pack task overlays.
    members['data/tau2/multilingual/en/pack.yaml']=(upstream/'data/tau2/multilingual/en/pack.yaml').read_bytes()
    for domain,ids in selected.items():
        base=upstream/'data/tau2/domains'/domain
        for name in ('db.json','policy.md'):members[f'data/tau2/domains/{domain}/{name}']=(base/name).read_bytes()
        rows=train_projection((base/'tasks.json').read_text(),ids)
        members[f'data/tau2/domains/{domain}/tasks.json']=(json.dumps(rows,ensure_ascii=False)+'\n').encode()
        members[f'data/tau2/domains/{domain}/split_tasks.json']=(json.dumps({'train':ids})+'\n').encode()
    scope={'source_commit':upstream_commit,'project_commit':commit,'seed':17,'selected_train_ids':selected,
        'protected_independent_manifest_opened':False,'nontrain_task_objects_deserialized':0,
        'note':'Original official tasks.json bytes lexically scanned; only allowlisted train bodies JSON-decoded and packaged.',
        'files':{k:hashlib.sha256(v).hexdigest()for k,v in sorted(members.items())}}
    members['train-scope.json']=(json.dumps(scope,indent=2)+'\n').encode();buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz')as archive:
        for name,value in sorted(members.items()):
            m=tarfile.TarInfo(name);m.size=len(value);archive.addfile(m,io.BytesIO(value))
    data=buffer.getvalue();digest=hashlib.sha256(data).hexdigest();key='visual-intelligence/PROJECT_USER/trace-base/tau2-local-sim-step0-v1/source/train-only-'+digest+'.tar.gz'
    b=bucket();b.put_object(key,data)
    env={k:v for k,v in __import__('os').environ.items()if k.lower()not in ('http_proxy','https_proxy','all_proxy')}
    check=subprocess.run(['/usr/local/bin/ossutil','cat','oss://PROJECT_BUCKET/'+key],env=env,capture_output=True,check=True,timeout=180).stdout
    content,footer=check[:len(data)],check[len(data):]
    import re
    if footer and not re.fullmatch(rb'\s*[0-9]+(?:\.[0-9]+)?\(s\) elapsed\s*',footer):raise ValueError('Unexpected OSS CLI framing')
    if hashlib.sha256(content).hexdigest()!=digest:raise ValueError('Train source package OSS readback mismatch')
    result={'object_key':key,'sha256':digest,'bytes':len(data),'full_oss_readback_verified':True,'project_commit':commit,
        'upstream_commit':upstream_commit,'train_tasks':{k:len(v)for k,v in selected.items()},'protected_independent_manifest_opened':False,
        'nontrain_task_objects_deserialized':0,'raw_local_files_created':0}
    target=ROOT/'evidence/tau2_local_sim/train-only-package.json';target.write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':print(json.dumps(prepare()))
