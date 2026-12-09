"""Read-only space/mount flags for choosing an executable project work disk."""
import json
import os
from pathlib import Path


def main():
    mounts=[]
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields=line.split();separator=fields.index('-')
        mounts.append({'path':fields[4],'flags':fields[5].split(','),'filesystem':fields[separator+1]})
    rows=[]
    for value in ['/dev/shm','/workspace','/mnt','/home','/jindofs_temp']:
        path=Path(value)
        if not path.exists():continue
        stat=os.statvfs(path)
        matching=[r for r in mounts if value==r['path'] or value.startswith(r['path'].rstrip('/')+'/')]
        owner=max(matching,key=lambda r:len(r['path']))
        rows.append({'path':value,'free_bytes':stat.f_bavail*stat.f_frsize,
                     'mount_path':owner['path'],'filesystem':owner['filesystem'],
                     'noexec':'noexec' in owner['flags'],'read_only':'ro' in owner['flags']})
    result={'filesystems':rows,'task_payloads_read':0,'mounts_changed':False}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'filesystem-probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
