"""New cross-model records, using only the retained H20s' operational mailboxes."""
import hashlib,io,json,os,re,subprocess,sys,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/nebula'))
from prepare_webshop_job import bucket,sha,write
from cuda_closure_control import oss_json
RUN=ROOT/'runs/alfworld/cross_model';PREFIX='visual-intelligence/PROJECT_OWNER/trace-base/cross-model-20261207/'

class SlotBusyError(RuntimeError):pass

def slot_ready(slot,state,entries,now=None):
    """A verified completion can precede the next idle heartbeat by 30s."""
    if not state or not -60<=(time.time() if now is None else now)-state.get('time',0)<=120:return False
    own=[(f,p) for f,p in entries if p['slot']==slot]
    if any(not (f.parent/'retrieval.json').exists() for f,p in own):return False
    if state.get('stage')=='idle':return True
    if state.get('stage') not in ('running','preparing'):return False
    for file,plan in own:
        if plan['id']==state.get('command_id'):
            return json.loads((file.parent/'retrieval.json').read_text()).get('full_oss_readback_verified') is True
    return False

def mailboxes():
    file=RUN/'mailboxes.json'
    return json.loads((file if file.exists() else ROOT/'runs/alfworld/closure_cuda/resident-mailboxes.json').read_text())

def asset(file,name=None):
    import oss2
    digest=sha(file);key=PREFIX+'assets/'+digest+'/'+(name or file.name)
    for attempt in range(3):
        try:
            b=bucket();b.timeout=25
            if not b.object_exists(key):oss2.resumable_upload(b,key,str(file),multipart_threshold=32*1024*1024,part_size=16*1024*1024,num_threads=4)
            h=hashlib.sha256();size=0;source=b.get_object(key)
            for block in iter(lambda:source.read(8*1024*1024),b''):h.update(block);size+=len(block)
            assert h.hexdigest()==digest and size==file.stat().st_size
            return {'object_key':key,'sha256':digest,'size':size,'full_readback_verified':True}
        except oss2.exceptions.RequestError:
            if attempt==2:raise
            time.sleep(2)

def ensure_published(planfile):
    folder=planfile.parent;marker=folder/'published.json'
    if marker.exists():return True
    plan=json.loads(planfile.read_text());request=RUN/'private'/(folder.name+'.json')
    boxes=mailboxes();b=bucket();b.timeout=20
    b.put_object(boxes[f"slot{plan['slot']:02d}"]['request_object'],request.read_bytes(),headers={'Content-Type':'application/json'})
    write(marker,{'published':True});return True

def publish(slot,identity,assets,argv,*,env=None,timeout=86400,spec=None):
    if not isinstance(identity, str) or not re.fullmatch(r'cross-[a-z0-9-]{1,94}', identity):
        raise ValueError('Resident command id must match cross-[a-z0-9-]{1,94}; validate before publishing')
    import fcntl
    locks=RUN/'dispatch-locks';locks.mkdir(parents=True,exist_ok=True)
    with (locks/f'slot{slot:02d}.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        for file in (RUN/'jobs').glob(f'slot{slot:02d}-*/plan.json'):
            other=json.loads(file.read_text())
            if other['id']!=identity and not (file.parent/'retrieval.json').exists():raise SlotBusyError(f'slot{slot:02d} has an outstanding command')
        return _publish_locked(slot,identity,assets,argv,env=env,timeout=timeout,spec=spec)

def _publish_locked(slot,identity,assets,argv,*,env=None,timeout=86400,spec=None):
    folder=RUN/'jobs'/f'slot{slot:02d}-{identity}';planfile=folder/'plan.json';private=RUN/'private';private.mkdir(parents=True,exist_ok=True,mode=0o700)
    requestfile=private/(folder.name+'.json');b=bucket()
    if not planfile.exists():
        folder.mkdir(parents=True,exist_ok=True);prefix=PREFIX+'jobs/'+folder.name+'/'
        command={'id':identity,'assets':[{'path':p,'url':b.sign_url('GET',a['object_key'],604800),**{k:a[k] for k in ('size','sha256')}} for p,a in assets.items()],
            'argv':argv,'env':env or {},'timeout_seconds':timeout,
            'archive_put':b.sign_url('PUT',prefix+'output.tar.gz',604800,headers={'Content-Type':'application/octet-stream'}),
            'result_put':b.sign_url('PUT',prefix+'result.json',604800,headers={'Content-Type':'application/json'})}
        write(requestfile,command);requestfile.chmod(0o600)
        write(planfile,{'id':identity,'slot':slot,'archive_object':'oss://PROJECT_BUCKET/'+prefix+'output.tar.gz',
            'result_object':'oss://PROJECT_BUCKET/'+prefix+'result.json','assets':assets,'argv':argv,'spec':spec})
    ensure_published(planfile)
    return folder

def collect(file):
    import fcntl
    with (file.parent/'retrieval.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return None
        return _collect_locked(file)

def _collect_tau2_counts(file,plan):
    """Verify the control archive in RAM; private user/judge logs never land on Mac."""
    folder=file.parent;receipt=folder/'retrieval.json'
    if receipt.exists():return json.loads(receipt.read_text())
    result=oss_json(plan['result_object'])
    if result is None:return None
    env={k:v for k,v in os.environ.items()if k.lower()not in ('http_proxy','https_proxy','all_proxy')}
    data=subprocess.run(['/usr/local/bin/ossutil','cat',plan['archive_object']],check=True,capture_output=True,timeout=600,env=env).stdout
    raw,footer=data[:result['archive_size']],data[result['archive_size']:]
    if footer and not re.fullmatch(rb'\s*[0-9]+(?:\.[0-9]+)?\(s\) elapsed\s*',footer):raise ValueError('Unexpected OSS CLI control framing')
    if len(raw)!=result['archive_size']or hashlib.sha256(raw).hexdigest()!=result['archive_sha256']:raise ValueError('Control archive full SHA/size mismatch')
    allowed={'output/tau2-local-complete.json','output/tau2-local-failed.json'};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz')as archive:
        for member in archive:
            if member.name not in allowed:continue
            if not member.isfile()or member.name in seen:raise ValueError('Invalid or repeated counts receipt')
            payload=json.loads(archive.extractfile(member).read());target=folder/'retrieved'/member.name
            target.parent.mkdir(parents=True,exist_ok=True);write(target,payload);seen.add(member.name)
    result.update(full_oss_readback_verified=True,control_archive_verified_in_RAM=True,raw_worker_logs_written_locally=False)
    write(folder/'result.json',result);write(receipt,result);return result


def _collect_locked(file):
    plan=json.loads(file.read_text());folder=file.parent
    if plan['id'].startswith(('cross-modern-tau2-local-determinism-','cross-modern-tau2-local-probe-')):
        return _collect_tau2_counts(file,plan)
    evicted=folder/'local-cache-evicted.json'
    if (folder/'retrieval.json').exists() and not evicted.exists():return json.loads((folder/'retrieval.json').read_text())
    # A durable OSS receipt remains valid after deliberate cache eviction.
    # Explicitly collecting that job again restores and verifies its cache.
    result=json.loads((folder/'retrieval.json').read_text()) if evicted.exists() and (folder/'retrieval.json').exists() else oss_json(plan['result_object'])
    if result is None:return None
    write(folder/'result.json',result);archive=folder/'output.tar.gz'
    if not archive.exists():
        pending=folder/'output.tar.gz.downloading';env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
        try:subprocess.run(['/usr/local/bin/ossutil','cp','-f',plan['archive_object'],str(pending)],check=True,capture_output=True,timeout=600,env=env)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError):return None
        assert sha(pending)==result['archive_sha256'] and pending.stat().st_size==result['archive_size'];pending.replace(archive)
    assert sha(archive)==result['archive_sha256'] and archive.stat().st_size==result['archive_size']
    with tarfile.open(archive) as tar:tar.extractall(folder/'retrieved',filter='data')
    result['full_oss_readback_verified']=True;write(folder/'retrieval.json',result)
    if evicted.exists():evicted.unlink()
    return result
