"""Remote pinned-asset staging and one-card 32B smoke; scoped OSS URLs only."""
import concurrent.futures,gc,hashlib,json,os,shutil,subprocess,sys,tarfile,time,urllib.request
from pathlib import Path
import oss2
ROOT=Path(__file__).resolve().parent
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None

def main():
 config=json.loads((ROOT/'private-transfer.json').read_text());work=ROOT/'scratch';work.mkdir(exist_ok=True);model=work/'model';model.mkdir(exist_ok=True);output=work/'output';output.mkdir(exist_ok=True)
 # Public ModelScope may redirect to its download CDN; no credentials accompany GETs.
 public=urllib.request.build_opener(urllib.request.ProxyHandler({}));signed=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
 def put(url,data,content_type,extra=None):
  h={'Content-Type':content_type,**(extra or {})};req=urllib.request.Request(url,data=data,method='PUT',headers=h)
  with signed.open(req,timeout=180) as r:return {k.lower():v for k,v in r.headers.items()}
 def status(stage,**extra):
  x={'stage':stage,'time':time.time(),**extra};(output/'bootstrap-status.json').write_text(json.dumps(x));print(json.dumps(x),flush=True)
  try:put(config['status_put'],json.dumps(x).encode(),'application/json')
  except Exception:print('{"status_upload":"failed"}',flush=True)
 code=1
 try:
  needed=sum(v['size'] for v in config['assets'].values())+10*1024**3;free=shutil.disk_usage(work).free
  (output/'disk.json').write_text(json.dumps({'free_bytes':free,'required_bytes':needed}));assert free>=needed,'insufficient_disk_for_model_and_outputs'
  status('remote_started_disk_ok',free_bytes=free)
  missing=[(n,r) for n,r in config['assets'].items() if not r.get('get_url')]
  def bandwidth(pair):
   name,r=pair;t=time.monotonic();count=0
   with public.open(urllib.request.Request(r['source_url'],headers={'Range':'bytes=0-16777215'}),timeout=30) as src:
    while count<16777216:
     if time.monotonic()-t>30:raise TimeoutError('bandwidth_probe_deadline')
     chunk=src.read(min(1024*1024,16777216-count))
     if not chunk:break
     count+=len(chunk)
   return {'file':name,'bytes':count,'seconds':time.monotonic()-t}
  start=time.monotonic()
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:probes=list(pool.map(bandwidth,missing[:2]))
  speed=sum(p['bytes'] for p in probes)/max(time.monotonic()-start,.001);(output/'bandwidth.json').write_text(json.dumps({'probes':probes,'aggregate_bytes_per_second':speed},indent=2))
  if missing and speed<4*1024*1024:raise RuntimeError('remote_bandwidth_below_4MiBps_fallback_local')
  status('bandwidth_passed',bytes_per_second=speed)
  verified={}
  for name,r in config['assets'].items():
   assert Path(name).name==name;path=model/name;sha=hashlib.sha256();crc=oss2.utils.Crc64();url=r.get('get_url') or r['source_url'];opener=signed if r.get('get_url') else public
   status('asset_downloading',name=name,size=r['size'])
   for attempt in range(3):
    try:
     with opener.open(url,timeout=180) as src,path.open('wb') as dest:
      sha=hashlib.sha256();crc=oss2.utils.Crc64()
      while chunk:=src.read(8*1024*1024):sha.update(chunk);crc.update(chunk);dest.write(chunk)
     if path.stat().st_size!=r['size'] or sha.hexdigest()!=r['sha256']:raise ValueError('pinned_asset_integrity_failure')
     break
    except (OSError,TimeoutError):
     if attempt==2:raise
   if not r.get('get_url'):
    status('asset_uploading',name=name)
    with path.open('rb') as f:headers=put(r['put_url'],f,'application/octet-stream',{'Content-Length':str(r['size']),'x-oss-meta-sha256':r['sha256']})
    if int(headers.get('x-oss-hash-crc64ecma','-1'))!=crc.crc:raise ValueError('OSS_CRC64_mismatch')
   record={'size':r['size'],'sha256':r['sha256'],'object_key':r['object_key'],'source_sha256_verified':True,'oss_crc64':str(crc.crc),'oss_crc64_verified':True,'full_readback_verified':bool(r.get('get_url'))};verified[name]=record
   (output/'verified-assets.json').write_text(json.dumps(verified,indent=2));status('asset_ready',name=name)
  manifest={'model_id':'Qwen/Qwen3-32B','revision':config['revision'],'bucket':'trace-example-bucket','status':'all_assets_source_sha256_and_oss_crc64_verified','files':verified}
  path=output/'teacher-assets.json';path.write_text(json.dumps(manifest,indent=2))
  status('smoke_running')
  env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
  cmd=[sys.executable,str(ROOT/'scripts/nebula/mi308x_32b_teacher.py'),'--model-dir',str(model),'--asset-manifest',str(path),'--inputs',str(ROOT/'inputs.jsonl'),'--output-dir',str(output/'smoke'),'--backend','probe']
  with (output/'worker.log').open('w') as log:result=subprocess.run(cmd,env=env,stdout=log,stderr=log,timeout=2400)
  code=result.returncode;status('finished',exit_code=code)
 except Exception as exc:status('bootstrap_failed',error_type=type(exc).__name__,error=str(exc)[:150])
 finally:
  archive=work/'output.tar.gz'
  with tarfile.open(archive,'w:gz') as t:t.add(output,arcname='output')
  try:put(config['result_put'],archive.read_bytes(),'application/octet-stream');print('{"archive_uploaded":true}',flush=True)
  except Exception:print('{"archive_uploaded":false}',flush=True)
 return code
if __name__=='__main__':raise SystemExit(main())
