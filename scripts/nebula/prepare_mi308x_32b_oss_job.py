"""Prepare a 32B-only OSS download job; never changes 8B student runtime."""
import argparse,configparser,json,shutil
from pathlib import Path
import oss2
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--folder',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--mode',choices=('batch','teacher'),required=True);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--backend',choices=('flash','efficient'),default='flash');p.add_argument('--sizing-inputs',type=Path);args=p.parse_args();assert 1<=args.batch_size<=32
 assert args.run_id.startswith('trace-d5-mi308x-32b-') and '/' not in args.run_id
 bundle=Path('/tmp')/args.run_id;bundle.mkdir(mode=0o700,exist_ok=False);args.folder.mkdir(parents=True,exist_ok=False)
 manifest=json.loads((ROOT/'manifests/teacher_qwen3_32b_assets_oss.json').read_text());assert manifest['status']=='all_assets_source_sha256_and_oss_crc64_verified'
 cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials'];bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket')
 prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+args.run_id+'/'
 transfer={'assets':{n:{'url':bucket.sign_url('GET',r['object_key'],86400),'size':r['size'],'sha256':r['sha256']} for n,r in manifest['files'].items()},'status_put':bucket.sign_url('PUT',prefix+'status.json',86400,headers={'Content-Type':'application/json'}),'result_put':bucket.sign_url('PUT',prefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'})}
 (bundle/'private-transfer.json').write_text(json.dumps(transfer));(bundle/'private-transfer.json').chmod(0o600);(bundle/'teacher-assets.json').write_text(json.dumps(manifest,indent=2));shutil.copy2(args.inputs,bundle/'inputs.jsonl')
 if args.sizing_inputs:shutil.copy2(args.sizing_inputs,bundle/'sizing-inputs.jsonl')
 shutil.copytree(ROOT/'src/trace_base',bundle/'src/trace_base',ignore=shutil.ignore_patterns('__pycache__','*.pyc'));(bundle/'scripts/nebula').mkdir(parents=True)
 script='mi308x_32b_batch_probe.py' if args.mode=='batch' else 'mi308x_32b_teacher.py';shutil.copy2(ROOT/'scripts/nebula'/script,bundle/'scripts/nebula'/script)
 s=(ROOT/'scripts/nebula/mi308x_oss_bootstrap.py').read_text();start=s.index('        cmd=[sys.executable');end=s.index('        with (output/',start)
 extra="'--repo-dir',str(root)," if args.mode=='batch' else f"'--backend','{args.backend}','--batch-size','{args.batch_size}',"
 if args.sizing_inputs:extra+="'--sizing-inputs',str(root/'sizing-inputs.jsonl'),"
 s=s[:start]+f"        cmd=[sys.executable,str(root/'scripts/nebula/{script}'),'--model-dir',str(model),'--asset-manifest',str(root/'teacher-assets.json'),'--inputs',str(root/'inputs.jsonl'),'--output-dir',str(output/'{args.mode}'),{extra}]\n"+s[end:]
 (bundle/'bootstrap.py').write_text(s);(bundle/'cluster.json').write_text(json.dumps({'worker':{'cpu':1600,'gpu':100,'memory':98304}}))
 plan={'run_id':args.run_id,'bundle':str(bundle),'mode':args.mode,'model_id':manifest['model_id'],'revision':manifest['revision'],'attention_backend':'native_rocm_'+args.backend,'result_object':'oss://trace-example-bucket/'+prefix+'result.tar.gz','status_object':'oss://trace-example-bucket/'+prefix+'status.json'};(args.folder/'plan.json').write_text(json.dumps(plan,indent=2));print(plan)
if __name__=='__main__':main()
