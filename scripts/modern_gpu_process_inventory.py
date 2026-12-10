"""Inspect GPU allocation without stopping processes; optionally archive failed M1 logs."""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root',type=Path,required=True)
    p.add_argument('--training-directory',type=Path);a=p.parse_args()
    sys.path[:0]=[str(a.code_root/'src'),str(Path(__file__).resolve().parent)]
    from modern_collect_bfcl import write,archive_chunk,sha
    import torch
    free,total=torch.cuda.mem_get_info();props=torch.cuda.get_device_properties(0)
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory,gpu_uuid,process_name',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    processes=[]
    for fields in csv.reader(io.StringIO(query.stdout)):
        if len(fields)!=4:continue
        pid,memory,uuid,name=[x.strip() for x in fields];entry={'pid':int(pid),'used_memory_MiB':memory,'gpu_uuid':uuid,'process_name':name}
        proc=Path('/proc')/pid
        try:
            args=(proc/'cmdline').read_bytes().decode(errors='replace').split('\0')
            entry['argv_program']=args[0];entry['argv_script_or_mode']=args[1] if len(args)>1 else None
            # Never print arbitrary -c source, environment, or full argv.
            status=(proc/'status').read_text().splitlines()
            entry['status']={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in status if line.startswith(('Name:','State:','PPid:','Uid:'))}
            entry['cwd_is_project']=str((proc/'cwd').resolve()).startswith('/workspace/trace-base-closure-cuda')
        except (OSError,ValueError):entry['proc_details_accessible']=False
        processes.append(entry)
    result={'gpu_name':props.name,'gpu_uuid':str(getattr(props,'uuid','unavailable')),
        'free_GPU_bytes':free,'total_GPU_bytes':total,'visible_device_count':torch.cuda.device_count(),
        'processes':processes,'processes_stopped':0,'models_loaded':0,'test_tasks_read':0,'dev_tasks_read':0}
    if a.training_directory:
        base=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-modern-benchmarks-20261210/training/bfcl')
        if not a.training_directory.is_relative_to(base):raise ValueError('Training snapshot escaped BFCL directory')
        config=json.loads((a.training_directory/'training.json').read_text())
        if config['group']!='m1' or config['pool_manifest']['sha256']!='ac6b0fb3bb38881656fefcf9823da0caa4893bd41fa706de77fd98d8a32e2b8c':
            raise ValueError('Not the known failed first M1 attempt')
        if (a.training_directory/'completed.json').exists():raise ValueError('Attempt is completed; do not call it failed')
        files=[a.training_directory/name for name in ('training.json','steps.jsonl','draws.jsonl') if (a.training_directory/name).exists()]
        result['failed_attempt_files']={f.name:{'sha256':sha(f),'bytes':f.stat().st_size} for f in files}
        result['failed_attempt_archive']=archive_chunk(a.training_directory,files,a.training_directory/'failed-attempt.tar.gz',
            json.loads(os.environ['MODERN_FAILED_TRAIN_ARCHIVE']))
    write(Path(os.environ['TRACE_JOB_OUTPUT'])/'gpu-process-inventory.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('failed_attempt_archive',)}),flush=True)


if __name__=='__main__':main()
