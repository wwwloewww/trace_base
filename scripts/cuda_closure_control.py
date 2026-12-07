"""Scoped resident dispatch and OSS CLI archive verification; never requests a GPU."""
import hashlib,json,os,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/nebula'))
from prepare_webshop_job import bucket,sha,write
RUN=ROOT/'runs/alfworld/closure_cuda';PREFIX='visual-intelligence/PROJECT_USER/trace-base/closure-cuda-20261207/'

def asset(file,name=None):
    import oss2
    b=bucket();digest=sha(file);key=PREFIX+'assets/'+digest+'/'+(name or file.name)
    if not b.object_exists(key):oss2.resumable_upload(b,key,str(file),multipart_threshold=32*1024*1024,part_size=16*1024*1024,num_threads=4)
    h=hashlib.sha256();size=0;source=b.get_object(key)
    for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block);size+=len(block)
    assert h.hexdigest()==digest and size==file.stat().st_size
    return {'object_key':key,'sha256':digest,'size':size,'full_readback_verified':True}

def publish(slot,identity,assets,argv,*,env=None,timeout=86400,spec=None):
    folder=RUN/'jobs'/f'slot{slot:02d}-{identity}'
    if (folder/'plan.json').exists():return folder
    folder.mkdir(parents=True,exist_ok=True);b=bucket();prefix=PREFIX+'jobs/'+folder.name+'/'
    command={'id':identity,'assets':[{'path':p,'url':b.sign_url('GET',a['object_key'],172800),**{k:a[k] for k in ('size','sha256')}} for p,a in assets.items()],
        'argv':argv,'env':env or {},'timeout_seconds':timeout,
        'archive_put':b.sign_url('PUT',prefix+'output.tar.gz',172800,headers={'Content-Type':'application/octet-stream'}),
        'result_put':b.sign_url('PUT',prefix+'result.json',172800,headers={'Content-Type':'application/json'})}
    plan={'id':identity,'slot':slot,'archive_object':'oss://PROJECT_BUCKET/'+prefix+'output.tar.gz',
        'result_object':'oss://PROJECT_BUCKET/'+prefix+'result.json','asset_fingerprints':{p:{k:a[k] for k in ('size','sha256')} for p,a in assets.items()},'argv':argv,'spec':spec}
    write(folder/'plan.json',plan)
    b.put_object(PREFIX+f'slot{slot:02d}/request/current.json',json.dumps(command).encode(),headers={'Content-Type':'application/json'})
    return folder

def oss_json(uri):
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    try:r=subprocess.run(['/usr/local/bin/ossutil','cat',uri],capture_output=True,text=True,timeout=25,env=env)
    except subprocess.TimeoutExpired:
        print(json.dumps({'OSS_read_timeout':True,'operation':'cat','will_retry_next_poll':True}),flush=True);return None
    return json.JSONDecoder().raw_decode(r.stdout)[0] if not r.returncode else None

def collect(planfile):
    plan=json.loads(planfile.read_text());folder=RUN/'jobs'/f"slot{plan['slot']:02d}-{plan['id']}";folder.mkdir(parents=True,exist_ok=True)
    if planfile.parent!=folder and not (folder/'plan.json').exists():write(folder/'plan.json',plan)
    result=oss_json(plan['result_object'])
    if result is None:return None
    write(folder/'result.json',result)
    archive=folder/'output.tar.gz'
    if not archive.exists():
        pending=folder/'output.tar.gz.downloading';env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
        try:subprocess.run(['/usr/local/bin/ossutil','cp','-f',plan['archive_object'],str(pending)],check=True,capture_output=True,timeout=600,env=env)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
            print(json.dumps({'OSS_archive_read_interrupted':True,'job':folder.name,'will_retry_next_poll':True}),flush=True);return None
        assert pending.stat().st_size==result['archive_size'] and sha(pending)==result['archive_sha256']
        pending.replace(archive)
    assert archive.stat().st_size==result['archive_size'] and sha(archive)==result['archive_sha256']
    if not (folder/'retrieval.json').exists():
        with tarfile.open(archive) as tar:tar.extractall(folder/'retrieved',filter='data')
        write(folder/'retrieval.json',{**result,'full_oss_readback_verified':True})
    return result

if __name__=='__main__':
    for file in RUN.glob('slot*-setup-plan.json'):
        result=collect(file)
        print(file.name,result)
