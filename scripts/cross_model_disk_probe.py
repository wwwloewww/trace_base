"""Inspect storage capacities only; do not stop processes or delete any file."""
import json,os,shutil
from pathlib import Path

def main():
    rows=[]
    for name in ('/workspace','/jindofs_temp','/root','/mnt','/tmp','/dev/shm'):
        p=Path(name)
        if p.exists():
            u=shutil.disk_usage(p);rows.append({'path':name,'free':u.free,'total':u.total,'device':p.stat().st_dev})
    out=Path(os.environ['TRACE_JOB_OUTPUT']);(out/'disks.json').write_text(json.dumps(rows)+'\n');print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
