"""Inspect or terminate only this goal's orphaned pip child after a timeout."""
import argparse
import json
import os
import signal
import subprocess
from pathlib import Path

BASE='/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210'


def main():
    p=argparse.ArgumentParser();p.add_argument('--terminate-pid',type=int);a=p.parse_args()
    rows=[]
    for line in subprocess.check_output(['ps','-eo','pid,ppid,stat,args'],text=True).splitlines()[1:]:
        values=line.strip().split(None,3)
        if len(values)!=4:continue
        pid,parent,state,command=values
        if (BASE+'/sources/software/pip-24.3.1-py3-none-any.whl' in command
                and 'from pip._internal.cli.main import main' in command
                and '--target '+BASE+'/vendor/deepplanning-deps' in command):
            rows.append({'pid':int(pid),'ppid':int(parent),'state':state,'owned_new_goal_pip_child':True})
    result={'matching_processes':rows,'terminated_pid':None,'GPU_holders_signalled':False,
            'historical_background_processes_signalled':False}
    if a.terminate_pid is not None:
        candidate=[x for x in rows if x['pid']==a.terminate_pid and x['ppid']==1]
        if len(candidate)!=1:raise ValueError('PID is not the exact orphaned new-goal pip child')
        os.kill(a.terminate_pid,signal.SIGTERM);result['terminated_pid']=a.terminate_pid
    target=Path(BASE)/'vendor/deepplanning-deps'
    result['target_exists']=target.exists()
    result['installed_distribution_count']=len(list(target.glob('*.dist-info'))) if target.exists() else 0
    result['project_pip_temp_directories']=[x.name for x in (Path(BASE)/'tmp/slot02').glob('pip-*')]
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'dependency-recovery.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
