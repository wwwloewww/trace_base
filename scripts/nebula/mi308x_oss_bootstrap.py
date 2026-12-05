"""Minimal signed-URL transfer bootstrap; contains no long-lived credentials."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import uuid
import re
import urllib.request

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    root = Path(__file__).resolve().parent
    config = json.loads((root/'private-transfer.json').read_text())
    work = root/'scratch'; work.mkdir(exist_ok=True)
    output = work/'output'; output.mkdir(exist_ok=True)
    model = work/'model'; model.mkdir(exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    def put(url, data, content_type):
        request = urllib.request.Request(url, data=data, method='PUT', headers={'Content-Type':content_type})
        with opener.open(request, timeout=120) as response:
            if response.status not in (200,201,204):raise RuntimeError('OSS_put_failed')
    def status(stage, **extra):
        record = {'stage':stage, 'time':time.time(), 'attempt_id':attempt_id, **extra}
        (output/'bootstrap-status.json').write_text(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
        try:put(config['status_put'], json.dumps(record).encode(), 'application/json')
        except Exception:print('{"status_upload":"failed"}', flush=True)
    attempt_id=uuid.uuid4().hex
    def upload_worker_diagnostic():
        if not config.get('worker_diagnostic_put'):return
        path=output/'worker.log'
        tail=path.read_text(errors='replace')[-65536:] if path.exists() else ''
        tail=re.sub(r'https?://[^\s\"\']+', '[URL_REDACTED]', tail)
        tail='\n'.join(line for line in tail.splitlines() if not any(k in line.lower() for k in ('accesskey','authorization','cookie','secret','environ')) )
        record={'attempt_id':attempt_id,'application_id':os.environ.get('APP_ID') or os.environ.get('APPLICATION_ID'),'hostname':os.environ.get('HOSTNAME'),'time':time.time(),'exit_code':exit_code,'worker_log_tail':tail}
        try:
            put(config['worker_diagnostic_put'],json.dumps(record).encode(),'application/json')
            print(json.dumps({'worker_diagnostic_uploaded':True,'attempt_id':attempt_id}),flush=True)
        except Exception as exc:print(json.dumps({'worker_diagnostic_uploaded':False,'error_type':type(exc).__name__,'attempt_id':attempt_id}),flush=True)
    exit_code = 1
    try:
        status('runtime_probe')
        check = subprocess.run([sys.executable,'-c',"import torch,transformers,safetensors; assert torch.version.hip; assert torch.cuda.is_available(); print(torch.__version__,torch.version.hip,transformers.__version__)"], capture_output=True, text=True)
        if check.returncode:
            status('runtime_incompatible', exit_code=check.returncode)
            # No request URLs or credentials appear in this fixed import check.
            (output/'runtime-import-error.txt').write_text(check.stderr)
            return 1
        (output/'runtime-version.txt').write_text(check.stdout)
        for name, entry in config['assets'].items():
            if Path(name).name != name:raise ValueError('invalid_asset_name')
            path=model/name
            digest=hashlib.sha256()
            with opener.open(entry['url'],timeout=180) as source, path.with_suffix(path.suffix+'.partial').open('wb') as dest:
                for block in iter(lambda: source.read(8*1024*1024),b''):
                    digest.update(block);dest.write(block)
            pending=path.with_suffix(path.suffix+'.partial')
            if digest.hexdigest()!=entry['sha256'] or pending.stat().st_size!=entry['size']:
                raise ValueError('asset_integrity_failure')
            pending.replace(path)
            status('asset_ready',name=name)
        status('smoke_running')
        env=os.environ.copy();env['PYTHONPATH']=str(root/'src');env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
        # Keep API calls local; no Bailian key is present in this package.
        cmd=[sys.executable,str(root/'scripts/nebula/mi308x_smoke.py'),'--repo-dir',str(root),
             '--model-dir',str(model),'--output-dir',str(output/'smoke'),'--api-base-url',config['api_base_url']]
        with (output/'worker.log').open('w') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=log,timeout=2400)
        exit_code=result.returncode
        upload_worker_diagnostic()
        status('finished',exit_code=exit_code)
    except Exception as exc:
        upload_worker_diagnostic()
        status('bootstrap_failed',error_type=type(exc).__name__)
    finally:
        archive=work/'output.tar.gz'
        with tarfile.open(archive,'w:gz') as handle:
            handle.add(output,arcname='output')
        try:
            put(config['result_put'],archive.read_bytes(),'application/octet-stream')
            print(json.dumps({'archive_uploaded':True,'exit_code':exit_code}),flush=True)
        except Exception as exc:
            print(json.dumps({'archive_uploaded':False,'error_type':type(exc).__name__}),flush=True)
    return exit_code

if __name__=='__main__':raise SystemExit(main())
