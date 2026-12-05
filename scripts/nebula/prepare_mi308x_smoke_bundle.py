"""Prepare a minimal Nebula upload directory with bounded OSS capabilities."""
import argparse
import configparser
import hashlib
import json
from pathlib import Path
import shutil
import tomllib
import oss2


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--run-id',required=True);args=p.parse_args()
    if not args.run_id.startswith('trace-d5-mi308x-smoke-') or '/' in args.run_id:raise ValueError('invalid run ID')
    root=Path(__file__).resolve().parents[2];dest=args.bundle
    dest.mkdir(parents=True,exist_ok=False);dest.chmod(0o700)
    cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials']
    bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket')
    assets=json.loads((root/'manifests/student_assets_oss.json').read_text())
    prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+args.run_id+'/'
    transfer={'assets':{n:{'url':bucket.sign_url('GET',r['object_key'],86400),'sha256':r['sha256'],'size':r['size']} for n,r in assets['files'].items()},
              'worker_diagnostic_put':bucket.sign_url('PUT',prefix+'worker-diagnostic.json',86400,headers={'Content-Type':'application/json'}),
              'result_put':bucket.sign_url('PUT',prefix+'result.tar.gz',86400,headers={'Content-Type':'application/octet-stream'}),
              'status_put':bucket.sign_url('PUT',prefix+'status.json',86400,headers={'Content-Type':'application/json'}),
              'api_base_url':tomllib.loads((root/'configs/diag-d5-rollout.toml').read_text())['api']['base_url']}
    secret=dest/'private-transfer.json';secret.write_text(json.dumps(transfer));secret.chmod(0o600)
    shutil.copytree(root/'src/trace_base',dest/'src/trace_base',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (dest/'scripts/nebula').mkdir(parents=True);(dest/'manifests').mkdir()
    shutil.copy2(root/'scripts/nebula/mi308x_smoke.py',dest/'scripts/nebula/mi308x_smoke.py')
    shutil.copy2(root/'scripts/nebula/mi308x_oss_bootstrap.py',dest/'bootstrap.py')
    for name in ('student_weights_expected.json','student_tokenizer.json'):
        shutil.copy2(root/'manifests'/name,dest/'manifests'/name)
    (dest/'cluster.json').write_text(json.dumps({'worker':{'cpu':1600,'gpu':100,'memory':98304}})+'\n')
    receipt={'run_id':args.run_id,'bundle':str(dest),'result_object':'oss://trace-example-bucket/'+prefix+'result.tar.gz',
             'status_object':'oss://trace-example-bucket/'+prefix+'status.json','capability_lifetime_seconds':86400,
             'contains_long_lived_credentials':False,'contains_benchmark':False,'status':'prepared_not_submitted'}
    (dest.parent/(args.run_id+'-plan.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
