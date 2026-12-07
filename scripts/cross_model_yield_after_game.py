"""Preserve complete games before repartitioning this goal's new B actor.

Run --dry-run first. It never touches historical actors, cached weights, platform
holders or executors. The active game is allowed to finish before handover.
"""
import argparse,hashlib,json,os,signal,time
from pathlib import Path

def read(path):return json.loads(path.read_text())

def rows(output):
    result={}
    for file in output.glob('*.json'):
        if len(file.stem)!=64:continue
        try:row=read(file)
        except (ValueError,OSError):continue
        if 'task_id' not in row:continue
        assert hashlib.sha256(row['task_id'].encode()).hexdigest()==file.stem
        assert row['model']=='B' and isinstance(row.get('attempts'),list)
        result[row['task_id']]=file
    return result

def matches(pid,script,root,model,job=None):
    try:args=Path(f'/proc/{pid}/cmdline').read_bytes().decode().strip('\0').split('\0')
    except (OSError,UnicodeError):return False
    if len(args)<2 or args[1]!=str(root/'runtime'/script):return False
    if '--root' not in args or args[args.index('--root')+1]!=str(root):return False
    if '--model' not in args or args[args.index('--model')+1]!=model:return False
    return job is None or ('--spec' in args and Path(args[args.index('--spec')+1]).name==job+'.json')

def main():
    p=argparse.ArgumentParser();p.add_argument('--job-id',required=True);p.add_argument('--slot',type=int,choices=(3,4),required=True);p.add_argument('--dry-run',action='store_true');p.add_argument('--wait-seconds',type=int,default=10800);a=p.parse_args()
    root=Path('/workspace/trace-base-closure-cuda/cross');service=root/'service-B';ready=service/'ready.json';request=service/'requests'/(a.job_id+'.json')
    assert a.job_id==f'cross-b-collect-r1a-s{a.slot}-v1-qfix-v1'
    spec=read(request);assert spec['model']=='B' and spec['operation']=='collect' and spec['split']=='train'
    output=Path(spec['output']);assert output.parent.name==a.job_id and output.is_relative_to(root.parent/'jobs')
    pid=read(ready)['pid'];assert matches(pid,'cross_model_service.py',root,'B')
    clients=[int(p.name) for p in Path('/proc').iterdir() if p.name.isdecimal() and matches(int(p.name),'cross_model_client.py',root,'B',a.job_id)]
    assert len(clients)==1 and not (service/'results'/request.name).exists(),'Unique active current-goal client required; no signal sent'
    before=rows(output);assert set(before)<=set(spec['items'])
    plan={'slot':a.slot,'job_id':a.job_id,'model':'B','current_goal_actor_pid':pid,'current_goal_client_pid':clients[0],
        'completed_games_now':len(before),'assigned_games':len(spec['items']),'handover':'wait for next complete game, preserve all complete JSON, stop only exact new actor/client',
        'historical_actors_cache_platform_jobs_or_executors_touched':False}
    print(json.dumps(plan),flush=True)
    if a.dry_run:return
    deadline=time.monotonic()+a.wait_seconds
    while len(rows(output))<=len(before):
        if (service/'results'/request.name).exists():print('{"original_request_completed_without_preemption":true}',flush=True);return
        if time.monotonic()>deadline:raise TimeoutError('No game boundary observed; no signal sent')
        time.sleep(.2)
    complete=rows(output)
    if len(complete)==len(spec['items']):print('{"original_cohort_completed_without_preemption":true}',flush=True);return
    assert matches(pid,'cross_model_service.py',root,'B') and matches(clients[0],'cross_model_client.py',root,'B',a.job_id)
    os.kill(pid,signal.SIGTERM)
    for _ in range(300):
        status=Path(f'/proc/{pid}/status')
        if not status.exists() or 'State:\tZ' in status.read_text():break
        time.sleep(.1)
    else:raise TimeoutError('Actor did not exit; no force-kill sent')
    # Preserve any interrupted next-game JSON separately; never pretend it is
    # a complete trajectory or delete the partial evidence.
    incomplete=[]
    for file in output.glob('*.json'):
        if len(file.stem)!=64:continue
        try:read(file)
        except ValueError:file.rename(file.with_suffix('.incomplete'));incomplete.append(file.stem)
    complete=rows(output);assert set(complete)<=set(spec['items'])
    value={**plan,'failure_class':'planned_repartition','complete_games_preserved':len(complete),'incomplete_files_preserved':incomplete,'sampling_parameters_changed':False}
    (output/'yielded-for-repartition.json').write_text(json.dumps(value)+'\n')
    (service/'results'/request.name).write_text(json.dumps({'passed':False,'yielded':True,'reason':'planned_repartition'})+'\n')
    if ready.exists() and read(ready)['pid']==pid:ready.rename(service/f'ready.before-repartition-{pid}.json')
    if matches(clients[0],'cross_model_client.py',root,'B',a.job_id):os.kill(clients[0],signal.SIGTERM)
    print(json.dumps(value),flush=True)

if __name__=='__main__':main()
