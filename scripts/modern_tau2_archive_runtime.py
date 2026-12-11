"""Archive the verified CPU software image from shared Jindo to private OSS."""
import argparse,json,os,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--code-root');p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parent))
    from modern_collect_bfcl import sha,verified_archive_upload
    root=Path('/jindofs_temp/users/PROJECT_USER_ID/trace-tau2-local-sim-step0-20261211/runtime')
    ready=json.loads((root/'cpu-software-ready.json').read_text());source=root/'cpu-software.tar.gz'
    if not ready['passed']or sha(source)!=ready['sha256']:raise ValueError('CPU software differs from the restored image')
    report={'passed':True,'software_sha256':ready['sha256'],'archive':verified_archive_upload(source,json.loads(os.environ['TAU2_RUNTIME_ARCHIVE'])),
            'task_payloads_in_software_archive':0,'models_in_software_archive':0,'paid_API_requests':0}
    (Path(os.environ['TRACE_JOB_OUTPUT'])/'tau2-runtime-archived.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
