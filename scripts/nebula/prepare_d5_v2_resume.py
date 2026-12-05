"""Prepare a unique eight-GPU resume bundle; never submit it automatically."""
import argparse,configparser,hashlib,json,py_compile,shutil
from pathlib import Path
from urllib.parse import unquote,urlparse
import oss2


def configure_entry(bundle,carrier):
    bootstrap=bundle/'bootstrap.py';s=bootstrap.read_text()
    start=s.index('        cmd=[sys.executable');end=s.index('        with (output/',start)
    s=s[:start]+f"        cmd=[sys.executable,str(root/'scripts/nebula/mi308x_d5_v2_smoke.py'),'--repo-dir',str(root),'--model-dir',str(model),'--output-dir',str(output/'training'),'--carrier','{carrier}']\n"+s[end:]
    bootstrap.write_text(s.replace('timeout=2400','timeout=28800'))
    for path in ['bootstrap.py','scripts/nebula/mi308x_d5_v2_smoke.py','scripts/train_d5_soft_prompt.py']:
        py_compile.compile(str(bundle/path),doraise=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--target-step',type=int,required=True);p.add_argument('--worker-cpu',type=int,default=64);p.add_argument('--worker-memory',type=int,default=393216);p.add_argument('--allocator-config');p.add_argument('--trim-memory-cache',action='store_true');a=p.parse_args()
    assert a.run_id.startswith('trace-d5-mi308x-smoke-') and '/' not in a.run_id
    prior=json.loads((a.source/'plan.json').read_text());report=json.loads((a.source/'retrieved/output/training/training.json').read_text());start=report['completed_steps'];steps=a.target_step-start
    assert 1<=steps<=5 and a.target_step<=30 and report['configuration']['recipe']=='d5-v2'
    assert (a.source/'retrieved/output/training/state.pt').is_file()
    a.output.mkdir(parents=True,exist_ok=False);bundle=Path('/tmp')/a.run_id;shutil.copytree(prior['bundle'],bundle)
    shutil.copy2('scripts/nebula/mi308x_oss_bootstrap.py',bundle/'bootstrap.py');shutil.copy2('scripts/nebula/mi308x_d5_v2_smoke.py',bundle/'scripts/nebula/mi308x_d5_v2_smoke.py')
    shutil.copy2('scripts/train_d5_soft_prompt.py',bundle/'scripts/train_d5_soft_prompt.py')
    configure_entry(bundle,prior['carrier'])
    spec=json.loads((bundle/'study-v2.json').read_text());spec.update(resume_step=start,run_steps=steps)
    if a.allocator_config:spec['allocator_config']=a.allocator_config
    if a.trim_memory_cache:spec['trim_memory_cache']=True
    (bundle/'study-v2.json').write_text(json.dumps(spec,indent=2));(bundle/'cluster.json').write_text(json.dumps({'worker':{'cpu':a.worker_cpu*100,'gpu':800,'memory':a.worker_memory}}))
    cfg=configparser.ConfigParser();cfg.read(Path.home()/'.ossutilconfig');c=cfg['Credentials'];bucket=oss2.Bucket(oss2.Auth(c['accesskeyid'],c['accesskeysecret']),'https://oss-cn-zhangjiakou.aliyuncs.com','trace-example-bucket')
    transfer=json.loads((bundle/'private-transfer.json').read_text())
    for asset in transfer['assets'].values():asset['url']=bucket.sign_url('GET',unquote(urlparse(asset['url']).path).lstrip('/'),86400)
    archive=a.source/'result.tar.gz';key=prior['result_object'].split('oss://trace-example-bucket/')[1]
    transfer['assets']['d5-v2-resume.tar.gz']={'url':bucket.sign_url('GET',key,86400),'size':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
    prefix='visual-intelligence/example-namespace/trace-base/diagnostics/'+a.run_id+'/'
    plan={**prior,'run_id':a.run_id,'bundle':str(bundle),'resume_step':start,'target_step':a.target_step,'training_identity':report['identity'],'worker_cpu':a.worker_cpu,'worker_memory':a.worker_memory,'status':'prepared_not_submitted','final_bundle_compile_passed':True}
    for field,name,ctype in [('result','result.tar.gz','application/octet-stream'),('status','status.json','application/json'),('worker_diagnostic','worker-diagnostic.json','application/json')]:
        transfer[field+'_put']=bucket.sign_url('PUT',prefix+name,86400,headers={'Content-Type':ctype});plan[field+'_object']='oss://trace-example-bucket/'+prefix+name
    (bundle/'private-transfer.json').write_text(json.dumps(transfer));(a.output/'plan.json').write_text(json.dumps(plan,indent=2));print(a.run_id)
if __name__=='__main__':main()
