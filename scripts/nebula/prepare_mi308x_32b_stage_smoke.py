"""Package explicit 32B hashes and exact-object capabilities for remote staging."""
import configparser,json,shutil
from pathlib import Path
import oss2
ROOT=Path(__file__).resolve().parents[2]
def main():
 run='trace-d5-mi308x-32b-stage-smoke-20261203a';bundle=Path('/tmp')/run;bundle.mkdir(mode=0o700,exist_ok=False);folder=ROOT/'runs/diag-d5/qwen3-32b-staging/remote-smoke';folder.mkdir(exist_ok=False)
 pre=json.loads((ROOT/'runs/diag-d5/qwen3-32b-asset-preflight.json').read_text());existing=json.loads((ROOT/'manifests/teacher_qwen3_32b_assets_oss.json').read_text());revision=pre['revision']
 cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials'];session=oss2.Session();session.session.trust_env=False;bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket',session=session)
 asset_prefix='visual-intelligence/example-namespace/trace-base/models/Qwen3-32B/'+revision+'/'
 entries={n:{'size':r['size'],'sha256':r['sha256']} for n,r in pre['files'].items()};entries.update({r['name']:{'size':r['size'],'sha256':r['lfs']['sha256']} for r in pre['weights']})
 assets={}
 for name,r in entries.items():
  key=asset_prefix+name;entry={**r,'object_key':key,'source_url':'https://modelscope.cn/models/Qwen/Qwen3-32B/resolve/master/'+name}
  if name in existing['files']:
   h=bucket.head_object(key);assert h.content_length==r['size'] and h.headers.get('x-oss-meta-sha256')==r['sha256'];entry['get_url']=bucket.sign_url('GET',key,86400)
  else:entry['put_url']=bucket.sign_url('PUT',key,86400,headers={'Content-Type':'application/octet-stream','x-oss-meta-sha256':r['sha256']})
  assets[name]=entry
 prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+run+'/'
 transfer={'revision':revision,'assets':assets,'status_put':bucket.sign_url('PUT',prefix+'status.json',86400,headers={'Content-Type':'application/json'}),'result_put':bucket.sign_url('PUT',prefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'})}
 (bundle/'private-transfer.json').write_text(json.dumps(transfer));(bundle/'private-transfer.json').chmod(0o600)
 shutil.copytree(ROOT/'src/trace_base',bundle/'src/trace_base',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 (bundle/'scripts/nebula').mkdir(parents=True);shutil.copy2(ROOT/'scripts/nebula/mi308x_32b_teacher.py',bundle/'scripts/nebula/mi308x_32b_teacher.py');shutil.copy2(ROOT/'scripts/nebula/mi308x_32b_stage_bootstrap.py',bundle/'bootstrap.py');shutil.copy2(ROOT/'runs/diag-d5/teacher-probe-v2/inputs.jsonl',bundle/'inputs.jsonl')
 (bundle/'cluster.json').write_text(json.dumps({'worker':{'cpu':1600,'gpu':100,'memory':98304}}))
 plan={'run_id':run,'bundle':str(bundle),'result_object':'oss://trace-example-bucket/'+prefix+'result.tar.gz','status_object':'oss://trace-example-bucket/'+prefix+'status.json','model_id':'Qwen/Qwen3-32B','revision':revision,'gpu_count':1};(folder/'plan.json').write_text(json.dumps(plan,indent=2));print(plan)
if __name__=='__main__':main()
