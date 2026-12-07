"""Submit a frozen request to an independently resident cross-model actor."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--spec',type=Path);a=p.parse_args()
    service=a.root/('service-'+a.model);service.mkdir(parents=True,exist_ok=True);ready=service/'ready.json';out=Path(os.environ['TRACE_JOB_OUTPUT']);child=None
    if not ready.exists():
        log=(service/'worker.log').open('ab');child=subprocess.Popen(['/workspace/trace-base-closure-cuda/.venv/bin/python',str(a.root/'runtime/cross_model_service.py'),
            '--root',str(a.root),'--model',a.model,'--preflight-output',str(out)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        for _ in range(900):
            if ready.exists():break
            if child.poll() is not None:
                print((service/'worker.log').read_text(errors='replace')[-7000:],flush=True);raise RuntimeError('Cross-model preflight service failed')
            time.sleep(1)
        else:raise TimeoutError('Cross-model startup deadline')
    if not a.spec:
        assert (out/'preflight.json').exists();print((out/'preflight.json').read_text(),flush=True);return
    spec=json.loads(a.spec.read_text());spec['output']=str(out);request=service/'requests'/(spec['id']+'.json');request.write_text(json.dumps(spec)+'\n');result=service/'results'/request.name;tick=0
    while not result.exists():
        if tick%15==0:
            progress=out/'progress.json'
            print(progress.read_text().strip() if progress.exists() else json.dumps({'waiting_for_actor':True,'operation':spec['operation']}),flush=True)
        tick+=1;time.sleep(2)
    shutil.copy2(service/'worker.log',out/'service.log');assert json.loads(result.read_text())['passed']
    print('Frozen cross-model request complete; GPU remains allocated',flush=True)

if __name__=='__main__':main()
