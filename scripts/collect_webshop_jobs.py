"""Read W1 progress and verified end-of-run archives through OSS CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

def collect(folder):
    plan=json.loads((folder/'plan.json').read_text())
    result=subprocess.run(['/usr/local/bin/ossutil','cat',plan['status_object']],capture_output=True,text=True,timeout=30)
    if result.returncode:
        error=result.stdout+result.stderr
        return {'job':folder.name,'stage':'no_oss_status_yet' if '404' in error else 'oss_status_read_failed'}
    status,_=json.JSONDecoder().raw_decode(result.stdout)
    (folder/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    if status['stage'] not in ('finished','bootstrap_failed','runtime_incompatible'):
        return {'job':folder.name,**{k:status[k] for k in ('stage','name') if k in status}}
    archive=folder/'result.tar.gz'
    if not archive.exists():
        pending=folder/'result.pending'
        transfer=subprocess.run(['/usr/local/bin/ossutil','cp','-f',plan['result_object'],str(pending)],capture_output=True,timeout=180)
        if transfer.returncode:return {'job':folder.name,'stage':'archive_not_uploaded_yet','worker_exit':status.get('exit_code')}
        pending.replace(archive)
    with tarfile.open(archive) as tar:tar.extractall(folder/'retrieved',filter='data')
    archived=json.loads((folder/'retrieved/output/bootstrap-status.json').read_text())
    assert archived['attempt_id']==status['attempt_id'],'Archive belongs to a different attempt'
    receipt={'job':folder.name,'stage':'retrieved','worker_exit':status.get('exit_code'),
        'attempt_id':status['attempt_id'],'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
    (folder/'retrieval.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('folders',type=Path,nargs='+');a=p.parse_args()
    for folder in a.folders:print(json.dumps(collect(folder)),flush=True)

if __name__=='__main__':main()
