"""Prepare (not submit) three Skill B jobs from a root-approved portable cache."""
import argparse,configparser,hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path
import oss2
from prepare_d5_v2_resume import configure_entry

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache-index',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args();index=json.loads(a.cache_index.read_text());fail=[e for e in index['entries'] if e['metadata']['kind']=='failure'];assert fail and all(e['metadata']['skill']=='B' for e in fail);assert any(e['metadata']['kind']=='anchor' for e in index['entries'])
 for e in index['entries']:assert hashlib.sha256((a.cache_index.parent/e['file']).read_bytes()).hexdigest()==e['sha256']
 a.output_root.mkdir(parents=True,exist_ok=False);archive=a.output_root/'cache.tar.gz'
 with tarfile.open(archive,'w:gz') as t:
  t.add(a.cache_index,arcname='index.json')
  for e in index['entries']:t.add(a.cache_index.parent/e['file'],arcname=e['file'])
 sha=hashlib.sha256(archive.read_bytes()).hexdigest();cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials'];bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket');key=f'visual-intelligence/example-namespace/trace-base/diagnostics/d5-v2-cache/{sha}/cache.tar.gz';bucket.put_object_from_file(key,str(archive));assert bucket.head_object(key).content_length==archive.stat().st_size
 for carrier in ['soft_prompt','kv_prefix','lora']:
  run=f'trace-d5-mi308x-smoke-v2-B-{carrier.replace("_","-")}-5of30-v1';bundle=Path('/tmp')/run;folder=a.output_root/carrier;folder.mkdir();subprocess.run([sys.executable,'scripts/nebula/prepare_mi308x_smoke_bundle.py','--bundle',str(bundle),'--run-id',run],check=True,stdout=subprocess.DEVNULL)
  t=json.loads((bundle/'private-transfer.json').read_text());t['assets']['d5-v2-cache.tar.gz']={'url':bucket.sign_url('GET',key,86400),'size':archive.stat().st_size,'sha256':sha};(bundle/'private-transfer.json').write_text(json.dumps(t))
  for source,dest in [('configs/diag-d5-v2-carrier-study.json','study-v2.json'),('manifests/student_assets_oss.json','student-assets.json'),('scripts/train_d5_soft_prompt.py','scripts/train_d5_soft_prompt.py'),('scripts/nebula/mi308x_d5_v2_smoke.py','scripts/nebula/mi308x_d5_v2_smoke.py')]:shutil.copy2(source,bundle/dest)
  bootstrap=bundle/'bootstrap.py';s=bootstrap.read_text();start=s.index('        cmd=[sys.executable');end=s.index('        with (output/',start);s=s[:start]+f"        cmd=[sys.executable,str(root/'scripts/nebula/mi308x_d5_v2_smoke.py'),'--repo-dir',str(root),'--model-dir',str(model),'--output-dir',str(output/'training'),'--carrier','{carrier}']\n"+s[end:];bootstrap.write_text(s.replace('timeout=2400','timeout=28800'));(bundle/'cluster.json').write_text(json.dumps({'worker':{'cpu':12800,'gpu':800,'memory':786432}}));configure_entry(bundle,carrier);plan=json.loads((bundle.parent/(run+'-plan.json')).read_text());plan.update(gpus=8,world_size=8,carrier=carrier,recipe='d5-v2',skill='B',stop_after_steps=5,max_steps=30,cache_index_sha256=hashlib.sha256(a.cache_index.read_bytes()).hexdigest(),stage='prepared_not_submitted');(folder/'plan.json').write_text(json.dumps(plan,indent=2))
 print('prepared_three_eight_gpu_smokes_not_submitted')
if __name__=='__main__':main()
