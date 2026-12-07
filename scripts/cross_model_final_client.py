"""Submit final evaluation to a separate resident, without stopping old actors."""
import argparse,json,os,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    service=a.root/('final-service-'+a.model);service.mkdir(parents=True,exist_ok=True);ready=service/'ready.json';out=Path(os.environ['TRACE_JOB_OUTPUT'])
    if not ready.exists():
        temporary=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/temp')/('final-'+a.model);temporary.mkdir(parents=True,exist_ok=True)
        env={**os.environ,'TMPDIR':str(temporary),'TMP':str(temporary),'TEMP':str(temporary)}
        log=(service/'worker.log').open('ab');child=subprocess.Popen(['/workspace/trace-base-closure-cuda/.venv/bin/python',str(a.root/'runtime/cross_model_final_service.py'),'--root',str(a.root),'--model',a.model],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        for _ in range(900):
            if ready.exists():break
            if child.poll() is not None:raise RuntimeError((service/'worker.log').read_text(errors='replace')[-7000:])
            time.sleep(1)
        else:raise TimeoutError('Final evaluator startup deadline')
    spec=json.loads(a.spec.read_text());spec['output']=str(out);request=service/'requests'/(spec['id']+'.json');temporary=request.with_suffix('.pending');temporary.write_text(json.dumps(spec)+'\n');temporary.replace(request)
    result=service/'results'/request.name;tick=0
    while not result.exists():
        if tick%15==0:
            progress=out/'progress.json';print(progress.read_text().strip() if progress.exists() else '{"waiting_for_final_actor":true}',flush=True)
        tick+=1;time.sleep(2)
    assert json.loads(result.read_text())['passed'];print('Final shard complete; model and GPU retained',flush=True)

if __name__=='__main__':main()
