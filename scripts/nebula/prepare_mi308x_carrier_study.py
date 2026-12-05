"""Prepare nine first-segment jobs from an immutable, complete D5 cache index."""
import argparse,configparser,hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path
import oss2

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache-index',type=Path,required=True);p.add_argument('--microbatches',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[2];entries=json.loads(a.cache_index.read_text())['entries'];assert len(entries)==262
 counts={kind:sum(e['metadata']['kind']==kind for e in entries) for kind in ('failure','anchor')};assert counts=={'failure':76,'anchor':186}
 assert sum(e['metadata']['kind']=='failure' and e['metadata']['skill']=='A' for e in entries)==46
 for e in entries:assert hashlib.sha256((a.cache_index.parent/e['file']).read_bytes()).hexdigest()==e['sha256']
 spec=json.loads((root/'configs/diag-d5-carrier-study-v1.json').read_text());micro=json.loads(a.microbatches.read_text());assert all(micro[c] in (1,2,4,8) and spec['batch_per_population']%micro[c]==0 for c in spec['carriers'])
 a.output_root.mkdir(parents=True,exist_ok=False);archive=a.output_root/'training-cache.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  tar.add(a.cache_index,arcname='index.json')
  for e in entries:tar.add(a.cache_index.parent/e['file'],arcname=e['file'])
 sha=hashlib.sha256(archive.read_bytes()).hexdigest();index_sha=hashlib.sha256(a.cache_index.read_bytes()).hexdigest();key=f'visual-intelligence/example-namespace/trace-base/diagnostics/d5-formal-cache/{sha}/training-cache.tar.gz'
 cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');creds=cfg['Credentials'];bucket=oss2.Bucket(oss2.Auth(creds['accesskeyid'],creds['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket');bucket.put_object_from_file(key,str(archive));assert bucket.head_object(key).content_length==archive.stat().st_size
 plans=[]
 for carrier in spec['carriers']:
  for weight in spec['anchor_weights']:
   label=f'{carrier}-lambda{weight:g}';run=f'trace-d5-mi308x-smoke-formalA-{label.replace("_","-").replace(".","p")}-s17-seg1-v1';bundle=Path('/tmp')/run;folder=a.output_root/label;folder.mkdir()
   subprocess.run([sys.executable,str(root/'scripts/nebula/prepare_mi308x_smoke_bundle.py'),'--bundle',str(bundle),'--run-id',run],check=True,stdout=subprocess.DEVNULL)
   transfer=json.loads((bundle/'private-transfer.json').read_text());transfer['assets']['d5-training-cache.tar.gz']={'url':bucket.sign_url('GET',key,86400),'sha256':sha,'size':archive.stat().st_size};(bundle/'private-transfer.json').write_text(json.dumps(transfer))
   shutil.copy2(root/'configs/diag-d5-carrier-study-v1.json',bundle/'study.json');shutil.copy2(root/'manifests/student_assets_oss.json',bundle/'student-assets.json');shutil.copy2(root/'scripts/train_d5_soft_prompt.py',bundle/'scripts/train_d5_soft_prompt.py');shutil.copy2(root/'scripts/nebula/mi308x_carrier_segment.py',bundle/'scripts/nebula/mi308x_carrier_segment.py')
   text=(bundle/'bootstrap.py').read_text();start=text.index('        cmd=[sys.executable');end=text.index('        with (output/',start);text=text[:start]+f"        cmd=[sys.executable,str(root/'scripts/nebula/mi308x_carrier_segment.py'),'--repo-dir',str(root),'--model-dir',str(model),'--output-dir',str(output/'training'),'--carrier','{carrier}','--anchor-weight','{weight}','--microbatch','{micro[carrier]}']\n"+text[end:];text=text.replace('timeout=2400','timeout=28800');(bundle/'bootstrap.py').write_text(text)
   plan=json.loads((bundle.parent/(run+'-plan.json')).read_text());plan.update(carrier=carrier,anchor_weight=weight,microbatch=micro[carrier],cache_index_sha256=index_sha,cache_archive_sha256=sha,stage='formal_A_first10_of30',job_type='instant');(folder/'plan.json').write_text(json.dumps(plan,indent=2));plans.append({'folder':str(folder),'run_id':run})
 (a.output_root/'plans.json').write_text(json.dumps(plans,indent=2));print(json.dumps({'prepared':len(plans),'cache_entries':262,'cache_index_sha256':index_sha}))
if __name__=='__main__':main()
