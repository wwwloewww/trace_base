"""Restore the existing verified OSS 32B cache to shared Jindo, never Mac/root."""
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        while data:=f.read(8*1024*1024):h.update(data)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True);p.parse_args()
    spec=json.loads(os.environ['MODERN_TAU2_MODEL_ASSETS'])
    if spec['revision']!='9216db5781bf21249d130ec9da846c4624c16137'or spec['model_id']!='Qwen/Qwen3-32B':raise ValueError('Wrong offline model')
    target=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/models/Qwen3-32B');target.mkdir(parents=True,exist_ok=True)
    def restore(item):
        name,entry=item
        if Path(name).name!=name:raise ValueError('Unsafe model cache member')
        file=target/name;reused=False
        if file.exists()and file.stat().st_size==entry['size']and digest(file)==entry['sha256']:reused=True
        else:
            for attempt in range(3):
                try:
                    h=hashlib.sha256();size=0
                    with urllib.request.urlopen(entry['url'],timeout=600)as source,file.open('wb')as sink:
                        while data:=source.read(8*1024*1024):sink.write(data);h.update(data);size+=len(data)
                    if size!=entry['size']or h.hexdigest()!=entry['sha256']:raise ValueError('OSS model bytes differ from frozen manifest')
                    for visibility in range(31):
                        try:valid=file.stat().st_size==size and digest(file)==entry['sha256']
                        except FileNotFoundError:valid=False
                        if valid:break
                        if visibility==30:raise ValueError('Jindo model cache failed full readback')
                        time.sleep(1)
                    break
                except (OSError,ValueError):
                    if attempt==2:raise
                    time.sleep(2)
        result={'name':name,'sha256':entry['sha256'],'bytes':entry['size'],'reused':reused,'jindo_full_readback_verified':True}
        print(json.dumps(result),flush=True);return name,result
    with concurrent.futures.ThreadPoolExecutor(max_workers=3)as pool:files=dict(pool.map(restore,spec['files'].items()))
    report={'passed':True,'model_id':spec['model_id'],'revision':spec['revision'],'directory':str(target),
        'files':files,'weights_on_shared_jindo':True,'models_loaded':0,'task_payloads_read':0,
        'independent_test_manifest_opened':False,'paid_API_requests':0}
    (target/'model-ready.json').write_text(json.dumps(report,indent=2)+'\n')
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-model-staged.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
