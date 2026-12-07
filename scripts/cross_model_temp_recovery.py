"""Restart only this phase's idle/failed actor with JindoFS temporary storage.

Historical Qwen3-8B actors, platform holders, executors and model caches are
explicitly outside the exact process identity accepted by this script.
"""
import argparse,json,os,signal,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',choices=('A','B'),required=True);p.add_argument('--failed-id');a=p.parse_args()
    root=a.root;service=root/('service-'+a.model);ready=service/'ready.json';record=json.loads(ready.read_text());pid=record['pid']
    assert root==Path('/workspace/trace-base-closure-cuda/cross') and pid>1
    for request in (service/'requests').glob('*.json'):assert (service/'results'/request.name).exists(),'Actor has unfinished work; no signal sent'
    if a.failed_id:
        result=json.loads((service/'results'/(a.failed_id+'.json')).read_text());assert result['passed'] is False
        spec=json.loads((service/'requests'/(a.failed_id+'.json')).read_text());error=json.loads((Path(spec['output'])/'error.json').read_text())
        trace=error['traceback']
        assert 'Disk quota exceeded' in trace or ('Directory not empty' in trace and '/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/temp/' in trace)
    args=Path(f'/proc/{pid}/cmdline').read_bytes().decode().strip('\0').split('\0')
    assert args[1]==str(root/'runtime/cross_model_service.py')
    assert args[args.index('--root')+1]==str(root) and args[args.index('--model')+1]==a.model
    temporary=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-cross-model-20261207/temp')/('actor-'+a.model);temporary.mkdir(parents=True,exist_ok=True)
    test=temporary/('probe-'+str(os.getpid()));test.write_bytes(b'project temporary filesystem probe');assert test.read_bytes()==b'project temporary filesystem probe';test.unlink()
    os.kill(pid,signal.SIGTERM)
    for _ in range(100):
        status=Path(f'/proc/{pid}/status')
        if not status.exists() or 'State:\tZ' in status.read_text():break
        time.sleep(.1)
    else:raise TimeoutError('Failed current-phase actor did not exit; no force kill sent')
    ready.rename(service/f'ready.before-jindo-temp-{pid}.json');out=Path(os.environ['TRACE_JOB_OUTPUT'])
    env={**os.environ,'TMPDIR':str(temporary),'TMP':str(temporary),'TEMP':str(temporary),'OMP_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    log=(service/'worker.log').open('ab')
    child=subprocess.Popen(['/workspace/trace-base-closure-cuda/.venv/bin/python',str(root/'runtime/cross_model_service.py'),'--root',str(root),'--model',a.model,'--preflight-output',str(out)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    for _ in range(900):
        if ready.exists():break
        if child.poll() is not None:raise RuntimeError('Replacement current-phase actor failed; preserve its log')
        time.sleep(1)
    else:raise TimeoutError('Replacement actor startup deadline')
    value={'passed':True,'model':a.model,'previous_current_phase_actor_pid':pid,'replacement_pid':child.pid,'temporary_root':str(temporary),
        'only_idle_or_failed_current_phase_actor_restarted':True,'historical_actors_stopped':False,'platform_tasks_stopped':False,'weights_or_old_cache_deleted':False}
    (out/'temp-recovery.json').write_text(json.dumps(value)+'\n');print(json.dumps(value),flush=True)

if __name__=='__main__':main()
