"""Keep the explicitly reserved GPU allocation without stopping model workers.

The original infrastructure-only holder has a self-imposed 24h return. Suspending
only that exact child before it returns leaves its platform parent waiting and
keeps detached resident GPU workers running. No job is cancelled or recreated.
"""
import os,re,signal,time
from pathlib import Path

def matches_holder(args,run_id):
    if not args or not re.fullmatch(r'python[0-9.]*',Path(args[0]).name):return False
    script=next((arg for arg in args[1:] if arg not in ('-u','-B','-s','-S','-E','-I')),None)
    return (script is not None and Path(script).name=='aispace_hold.py' and '--run-id' in args
        and args.index('--run-id')+1<len(args) and args[args.index('--run-id')+1]==run_id)

def retain(slot):
    assert slot in (1,2,3,4)
    run_id=f'trace-h20-hold-20261207-slot{slot:02d}';targets=[]
    for folder in Path('/proc').iterdir():
        if not folder.name.isdecimal() or int(folder.name)<=1:continue
        try:args=folder.joinpath('cmdline').read_bytes().decode().split('\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError,UnicodeDecodeError):continue
        if matches_holder(args,run_id):targets.append(int(folder.name))
    assert len(targets)==1,'Expected exactly the project infrastructure-only holder; no process was signalled'
    pid=targets[0]
    def state():return next(line for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('State:')).split()[1]
    before=state()
    if before not in ('T','t'):os.kill(pid,signal.SIGSTOP)
    for _ in range(20):
        if state() in ('T','t'):break
        time.sleep(.05)
    assert state() in ('T','t'),'Holder suspension not confirmed'
    return {'slot':slot,'original_infrastructure_holder_pid':pid,'previous_holder_state':before,'holder_state':state(),
        'self_imposed_24h_exit_prevented':True,'holder_process_terminated':False,'resident_model_workers_signalled':False,
        'platform_GPU_job_cancelled':False,'release_policy':'user explicitly requests stopping/releasing the platform task',
        'scope':'only the original stdlib reservation child is suspended; platform parent and detached CUDA executor remain running'}
