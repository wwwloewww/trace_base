"""Project-scoped command mailbox inside an already allocated GPU container."""
import argparse,hashlib,json,os,re,signal,subprocess,tarfile,threading,time,urllib.error,urllib.request
from pathlib import Path

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--control',type=Path,required=True);a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True);os.chdir(a.root)
    config=json.loads(a.control.read_text());opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    lock=a.root/'executor.lock';import fcntl
    handle=lock.open('w');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'slot':config['slot'],'stage':'idle','pid':os.getpid(),'time':time.time()};stopped=threading.Event()
    def put(url,data,kind):
        req=urllib.request.Request(url,data=data,method='PUT',headers={'Content-Type':kind})
        with opener.open(req,timeout=90) as response:assert response.status==200
    def heartbeat():
        while not stopped.is_set():
            row={**state,'time':time.time()}
            if state.get('log_path'):
                path=Path(state['log_path'])
                if path.exists():
                    with path.open('rb') as stream:stream.seek(max(0,path.stat().st_size-12000));tail=stream.read().decode(errors='replace')
                    row['worker_log_tail']=re.sub(r'https?://\S+','[URL_REDACTED]',tail)[-10000:]
            try:put(config['status_put'],json.dumps(row).encode(),'application/json')
            except Exception:pass
            stopped.wait(30)
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    def stop(*unused):stopped.set()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while not stopped.is_set():
            try:
                with opener.open(config['request_get'],timeout=30) as f:command=json.load(f)
            except urllib.error.HTTPError as e:
                if e.code!=404:state.update(mailbox_error=e.code)
                stopped.wait(3);continue
            except Exception:stopped.wait(3);continue
            identity = command.get('id') if isinstance(command, dict) else None
            if not isinstance(identity, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,100}', identity):
                state.update(mailbox_error='invalid_command_id')
                stopped.wait(3)
                continue
            job=a.root/'jobs'/identity;receipt=job/'receipt.json'
            if receipt.exists():stopped.wait(3);continue
            job.mkdir(parents=True,exist_ok=False);output=job/'output';output.mkdir()
            (job/'worker.log').touch()
            state.update(stage='preparing',command_id=identity,log_path=str(job/'worker.log'))
            code=1;error=None
            try:
                for asset in command.get('assets',[]):
                    relative=Path(asset['path']);assert not relative.is_absolute() and '..' not in relative.parts
                    destination=a.root/relative;destination.parent.mkdir(parents=True,exist_ok=True)
                    if destination.is_file() and destination.stat().st_size==asset['size'] and digest(destination)==asset['sha256']:continue
                    pending=destination.with_suffix(destination.suffix+'.pending')
                    with opener.open(asset['url'],timeout=180) as source,pending.open('wb') as f:
                        for block in iter(lambda:source.read(8*1024*1024),b''):f.write(block)
                    assert pending.stat().st_size==asset['size'] and digest(pending)==asset['sha256'];pending.replace(destination)
                argv=command['argv'];assert isinstance(argv,list) and all(isinstance(s,str) for s in argv)
                env={**os.environ,**command.get('env',{})};env['TRACE_JOB_OUTPUT']=str(output)
                state.update(stage='running')
                with (job/'worker.log').open('w') as log:
                    child=subprocess.Popen(argv,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT)
                    deadline=time.monotonic()+command.get('timeout_seconds',86400)
                    while child.poll() is None and not stopped.wait(2):
                        if time.monotonic()>deadline:child.terminate();child.wait(timeout=30);raise TimeoutError('command deadline')
                    if child.poll() is None:child.terminate();child.wait(timeout=30)
                    code=child.returncode
            except Exception as e:error=type(e).__name__
            outcome={'id':identity,'slot':config['slot'],'exit_code':code,'error_type':error,'time':time.time()}
            (output/'executor-result.json').write_text(json.dumps(outcome)+'\n')
            archive=job/'output.tar.gz'
            with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
                tar.add(output,arcname='output');tar.add(job/'worker.log',arcname='worker.log')
            outcome.update(archive_sha256=digest(archive),archive_size=archive.stat().st_size)
            for retry in range(3):
                try:
                    put(command['archive_put'],archive.read_bytes(),'application/octet-stream')
                    put(command['result_put'],json.dumps(outcome).encode(),'application/json');break
                except Exception:
                    if retry==2:state.update(stage='result_upload_failed');raise
                    time.sleep(3)
            receipt.write_text(json.dumps(outcome,indent=2)+'\n');state.clear();state.update(slot=config['slot'],stage='idle',last_result=outcome)
    finally:stopped.set();thread.join(timeout=5)

if __name__=='__main__':main()
