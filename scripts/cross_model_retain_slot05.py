"""Extend the fifth explicitly retained allocation; leave CUDA workers untouched."""
import argparse,json,os,re,signal,time
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--slot',type=int,choices=(5,6,8,9),default=5);parser.add_argument('--run-id',default='trace-h20-hold-20261207-slot05');options=parser.parse_args()
    targets=[];run_id=options.run_id
    assert re.fullmatch(r'trace-h20-hold-[0-9]{8}-slot'+f'{options.slot:02d}',run_id), 'Holder identity must match this explicitly retained slot'
    for folder in Path('/proc').iterdir():
        if not folder.name.isdecimal() or int(folder.name)<=1:continue
        try:args=folder.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError,UnicodeDecodeError):continue
        if not args or not re.fullmatch(r'python[0-9.]*',Path(args[0]).name):continue
        # torchrun's parent also mentions the entry file later in argv. Only
        # the direct script child is the infrastructure holder, as on slots1–4.
        script=next((arg for arg in args[1:] if arg not in ('-u','-B','-s','-S','-E','-I')),None)
        if script is None or Path(script).name!='aispace_hold.py':continue
        if '--run-id' not in args or args.index('--run-id')+1>=len(args) or args[args.index('--run-id')+1]!=run_id:continue
        targets.append(int(folder.name))
    assert len(targets)==1,'No signal sent: unique exact infrastructure holder required'
    pid=targets[0]
    def state():return next(line for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('State:')).split()[1]
    previous=state()
    if previous not in ('T','t'):os.kill(pid,signal.SIGSTOP)
    for _ in range(20):
        if state() in ('T','t'):break
        time.sleep(.05)
    assert state() in ('T','t')
    value={'slot':options.slot,'run_id':run_id,'original_infrastructure_holder_pid':pid,'previous_holder_state':previous,'holder_state':state(),
        'self_imposed_24h_exit_prevented':True,'holder_process_terminated':False,'resident_model_workers_signalled':False,'platform_GPU_job_cancelled':False,
        'release_policy':'explicit user instruction to release this retained H20'}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'retention.json').write_text(json.dumps(value)+'\n');print(json.dumps(value),flush=True)

if __name__=='__main__':main()
