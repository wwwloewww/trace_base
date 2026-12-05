"""Stage pinned teacher shards to OSS with bounded local cache and resume evidence."""
import concurrent.futures,configparser,hashlib,json,subprocess,threading,time
from pathlib import Path
import oss2
from safetensors import safe_open
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/diag-d5/qwen3-32b-staging'
CACHE=ROOT/'work/teacher/Qwen3-32B-staging'
LOCK=threading.Lock()

def atomic(path,value):
 pending=path.with_suffix(path.suffix+'.pending');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)

def main():
 RUN.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 pre=json.loads((ROOT/'runs/diag-d5/qwen3-32b-asset-preflight.json').read_text());revision=pre['revision'];metadata=ROOT/pre['metadata_dir'];index=json.loads((metadata/'model.safetensors.index.json').read_text())['weight_map']
 config=configparser.ConfigParser();config.read(Path.home()/'.ossutilconfig');c=config['Credentials']
 session=oss2.Session();session.session.trust_env=False
 bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket',session=session)
 prefix='visual-intelligence/example-namespace/trace-base/models/Qwen3-32B/'+revision+'/'
 manifest_path=ROOT/'manifests/teacher_qwen3_32b_assets_oss.json'
 manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'model_id':'Qwen/Qwen3-32B','revision':revision,'bucket':'trace-example-bucket','status':'staging','files':{}}
 assert manifest['revision']==revision
 state_path=RUN/'state.json';state=json.loads(state_path.read_text()) if state_path.exists() else {'revision':revision,'files':{}}
 def stage(name,status,**extra):
  with LOCK:
   state['files'][name]={'stage':status,'updated_at':time.time(),**extra};atomic(state_path,state)
  print(json.dumps({'file':name,'stage':status,**extra}),flush=True)
 def upload(name,path,sha,size,tensor_count=None):
  key=prefix+name;crc=oss2.utils.Crc64()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):crc.update(chunk)
  stage(name,'uploading',size=size)
  oss2.resumable_upload(bucket,key,str(path),headers={'x-oss-meta-sha256':sha},multipart_threshold=64*1024*1024,part_size=64*1024*1024,num_threads=2,store=oss2.ResumableStore(root=str(RUN/'upload-resume')))
  head=bucket.head_object(key)
  if head.content_length!=size or head.headers.get('x-oss-meta-sha256')!=sha or int(head.headers.get('x-oss-hash-crc64ecma','-1'))!=crc.crc:raise ValueError('OSS verification failed')
  record={'size':size,'sha256':sha,'object_key':key,'source_sha256_verified':True,'oss_crc64':str(crc.crc),'oss_crc64_verified':True,'full_readback_verified':False}
  if tensor_count is not None:record['tensor_count']=tensor_count
  with LOCK:manifest['files'][name]=record;atomic(manifest_path,manifest)
  stage(name,'oss_verified',size=size)
 def already(name):
  with LOCK:r=manifest['files'].get(name)
  if not r:return False
  try:h=bucket.head_object(r['object_key'])
  except oss2.exceptions.NoSuchKey:return False
  return h.content_length==r['size'] and h.headers.get('x-oss-meta-sha256')==r['sha256'] and h.headers.get('x-oss-hash-crc64ecma')==r['oss_crc64']
 for name,record in pre['files'].items():
  if already(name):continue
  path=metadata/name;data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==record['sha256'];upload(name,path,record['sha256'],len(data))
 def shard(record):
  name=record['name'];sha=record['lfs']['sha256'];size=record['size'];path=CACHE/name
  if already(name):
   if path.exists():path.unlink()
   stage(name,'oss_verified_resumed',size=size);return
  for attempt in range(3):
   stage(name,'downloading',attempt=attempt+1,size=size)
   # Official Qwen mirror; bytes must still match the pinned HF LFS SHA.
   url=f'https://modelscope.cn/models/Qwen/Qwen3-32B/resolve/master/{name}'
   with (RUN/(name+'.curl.log')).open('ab') as log:
    r=subprocess.run(['curl','--noproxy','*','--fail','--location','--retry','3','--retry-delay','2','--connect-timeout','30','--speed-limit','1024','--speed-time','120','--continue-at','-','--output',str(path),url],stdout=log,stderr=log)
   if r.returncode:
    stage(name,'download_retry',code=r.returncode);continue
   digest=hashlib.sha256()
   with path.open('rb') as f:
    for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
   if path.stat().st_size!=size or digest.hexdigest()!=sha:raise ValueError('official shard SHA/size mismatch: '+name)
   with safe_open(path,framework='numpy') as f:keys=set(f.keys())
   if keys!={k for k,v in index.items() if v==name}:raise ValueError('shard index coverage mismatch')
   stage(name,'local_sha256_verified',size=size)
   upload(name,path,sha,size,len(keys));path.unlink();stage(name,'complete_local_cache_removed',size=size);return
  raise RuntimeError('download failed after bounded retries: '+name)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(shard,r) for r in pre['weights']]
  for future in concurrent.futures.as_completed(futures):future.result()
 assert len(manifest['files'])==len(pre['files'])+len(pre['weights'])
 manifest.update(status='all_assets_source_sha256_and_oss_crc64_verified',weight_bytes=pre['total_weight_bytes'],tensor_count=len(index),weights_downloaded_and_staged=True)
 atomic(manifest_path,manifest);print(json.dumps({'status':manifest['status'],'files':len(manifest['files'])}),flush=True)
if __name__=='__main__':main()
